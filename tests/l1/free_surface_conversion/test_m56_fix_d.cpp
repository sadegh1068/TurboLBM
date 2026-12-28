#include <doctest/doctest.h>

#include <cmath>
#include <cstring>

#include "m56_dseries.hpp"

using namespace turbolbm_m56;

namespace {

constexpr double kUnitBound = 3e-9;
constexpr int kDropSteps = 3000;
constexpr double kDropBound = 25.0;
constexpr double kLateDriftBound = 2e-5;

}

TEST_CASE("fix D D1: shares of 2^-29 seeded in fluid cells at rest are kept by one step: the exact M_tot is unchanged to the rounding of the conversion; the earlier kernels lose their sum") {
    constexpr std::uint32_t L = 10;
    const turbolbm::test::m54::Dims dims{L, L, L};
    turbolbm_m55::Par par;
    turbolbm_m54::Single& s = turbolbm_m55::rig(dims, par);
    turbolbm_m54::Case c;
    c.dims = dims;
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    c.kind = turbolbm::test::m54::closed_box_kind(dims);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n)
        if (c.kind[n] != turbolbm::test::m54::FsKind::wall) c.phi_in[n] = 1.0f;
    s.load(c);
    sm::Driver& d = s.drv;
    d.setup();
    std::vector<float> mex(N, 0.0f);
    std::size_t seeded = 0;
    for (std::uint32_t z = 3; z <= 6; ++z)
        for (std::uint32_t y = 3; y <= 6; ++y)
            for (std::uint32_t x = 3; x <= 6; ++x) {
                mex[turbolbm::test::m54::index_of(dims, x, y, z)] = std::ldexp(1.0f, -29);
                ++seeded;
            }
    d.write_field("excess_mass", turbolbm_m54::bytes_of_f32(mex));
    const MassSums before = mass_total(d);
    REQUIRE_MESSAGE((before.n_f == 512 && before.n_i == 0), "the box holds " << before.n_f << " fluid and " << before.n_i << " interface cells (expected 512 and 0)");
    d.run(1, "writing");
    const MassSums after = mass_total(d);
    turbolbm::Fixed128 df = after.raw;
    df += -before.raw;
    const double drift = df.to_double(after.s);
    const double lost = static_cast<double>(seeded) * 18.0 * std::ldexp(1.0, -29);
    CHECK_MESSAGE(std::fabs(drift) <= kUnitBound, "the exact M_tot changed by " << drift << " over one step (bound " << kUnitBound << "); the earlier kernels lose the seeded sum " << lost);
    CHECK_MESSAGE(lost > 500.0 * kUnitBound, "control: the seeded sum " << lost << " is not far above the bound " << kUnitBound);
    MESSAGE("D1: M_tot change over one step " << drift << " (seeded sum " << lost << ", bound " << kUnitBound << ")");
}

TEST_CASE("fix D D2a: on the random boxes of the published sequence every fluid cell holds m = rho bit for bit after P4', mark_epsilon 0 and 0.01") {
    constexpr int kL = 10;
    constexpr int kSteps = 12;
    std::size_t fluid_checked = 0, bad = 0;
    for (const float eps : {0.0f, 0.01f})
        for (std::uint64_t seed = 100; seed < 103; ++seed) {
            Box ref = make_box(kL, seed);
            ref.eps = eps;
            DevBox dev(kL, 0.0, false, static_cast<double>(eps));
            dev.start(ref);
            sm::Driver& d = dev.drv();
            const Words W = dev.words();
            for (int st = 0; st < kSteps; ++st) {
                p1(ref, make_step_data(ref, seed, st));
                dev.write(ref);
                run_pass(d, "p2");
                run_pass(d, "p3");
                run_pass(d, "p4");
                p2(ref);
                p3(ref);
                p4(ref, true);
                const Snapshot snap = snapshot(d);
                std::size_t b = 0;
                for (std::size_t n = 0; n < snap.mass.size(); ++n) {
                    if (W.value(snap.words, n, "phase") != PH_F) continue;
                    ++fluid_checked;
                    b += std::memcmp(&snap.mass[n], &snap.rho[n], 4) != 0 ? 1u : 0u;
                }
                bad += b;
                CHECK_MESSAGE(b == 0, "eps " << eps << ", seed " << seed << ", step " << st << ": " << b << " fluid cells hold m != rho");
            }
        }
    CHECK_MESSAGE(fluid_checked > 10000, "fluid cells checked: " << fluid_checked << " (PROVISIONAL non-vacuity bound)");
    CHECK(bad == 0);
}

TEST_CASE("fix D D2b: in a moving drop on the device every fluid cell holds m = rho (the density of the fused pass) bit for bit after every step, mark_epsilon 0 and 0.01") {
    constexpr std::uint32_t L = 24;
    constexpr double R = 6.0;
    std::size_t fluid_checked = 0, bad = 0;
    for (const double eps : {0.0, 0.01}) {
        turbolbm_m55::Par par;
        par.eps = eps;
        par.sigma = 0.01;
        par.force = {0.0, 0.0, -1e-4};
        md::ModelConfig cfg = turbolbm_m55::config_of_par({L, L, L}, par);
        cfg.params["omega"] = md::ParamValue{{1.0 / 0.56}, false};
        turbolbm_m54::Single s(cfg);
        turbolbm_m54::Case c;
        c.dims = {L, L, L};
        const std::size_t N = static_cast<std::size_t>(L) * L * L;
        c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
        c.phi_in.assign(N, 0.0f);
        c.rho.assign(N, 1.0f);
        c.u.assign(3 * N, 0.0f);
        for (std::uint32_t z = 0; z < L; ++z)
            for (std::uint32_t y = 0; y < L; ++y)
                for (std::uint32_t x = 0; x < L; ++x) {
                    const double dx = x - 11.5, dy = y - 11.5, dz = z - 11.5;
                    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double v = std::min(std::max(R - r + 0.5, 0.0), 1.0);
                    const std::size_t n = turbolbm::test::m54::index_of(c.dims, x, y, z);
                    c.phi_in[n] = static_cast<float>(v);
                    if (v > 0.0) c.u[0 * N + n] = 0.03f;
                }
        s.load(c);
        sm::Driver& d = s.drv;
        d.setup();
        const Words W(s.built.registry);
        for (int st = 0; st < 60; ++st) {
            turbolbm_m55::step_p0_fused(d);
            const std::vector<float> rho = turbolbm_m54::f32_of_bytes(d.read_field("rho"));
            run_pass(d, "p2");
            run_pass(d, "p3");
            run_pass(d, "p4");
            const Snapshot snap = snapshot(d);
            std::size_t b = 0;
            for (std::size_t n = 0; n < N; ++n) {
                if (W.value(snap.words, n, "phase") != PH_F) continue;
                ++fluid_checked;
                b += std::memcmp(&snap.mass[n], &rho[n], 4) != 0 ? 1u : 0u;
            }
            bad += b;
            CHECK_MESSAGE(b == 0, "eps " << eps << ", step " << st << ": " << b << " fluid cells hold m != rho of the fused pass");
        }
    }
    CHECK_MESSAGE(fluid_checked > 50000, "fluid cells checked: " << fluid_checked << " (PROVISIONAL non-vacuity bound)");
    CHECK(bad == 0);
}

TEST_CASE("fix D D4: periodic drop at rest, no gravity, tau 0.56, 32^3 R = 10: the exact mass total drifts by rounding only: D <= kDropBound over 3000 steps, mark_epsilon 0 and 0.01") {
    constexpr std::uint32_t L = 32;
    double maxD[2] = {0.0, 0.0}, late[2] = {0.0, 0.0};
    int i = 0;
    for (const double eps : {0.0, 0.01}) {
        turbolbm_m55::Par par;
        par.eps = eps;
        md::ModelConfig cfg = turbolbm_m55::config_of_par({L, L, L}, par);
        cfg.params["omega"] = md::ParamValue{{1.0 / 0.56}, false};
        turbolbm_m54::Single s(cfg);
        turbolbm_m54::Case c;
        c.dims = {L, L, L};
        const std::size_t N = static_cast<std::size_t>(L) * L * L;
        c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
        c.phi_in.assign(N, 0.0f);
        c.rho.assign(N, 1.0f);
        c.u.assign(3 * N, 0.0f);
        for (std::uint32_t z = 0; z < L; ++z)
            for (std::uint32_t y = 0; y < L; ++y)
                for (std::uint32_t x = 0; x < L; ++x) {
                    constexpr int S = 8;
                    int inside = 0;
                    for (int k = 0; k < S; ++k)
                        for (int j = 0; j < S; ++j)
                            for (int ii = 0; ii < S; ++ii) {
                                const double px = x - 0.5 + (ii + 0.5) / S - 15.5, py = y - 0.5 + (j + 0.5) / S - 15.5, pz = z - 0.5 + (k + 0.5) / S - 15.5;
                                inside += px * px + py * py + pz * pz < 100.0 ? 1 : 0;
                            }
                    c.phi_in[turbolbm::test::m54::index_of(c.dims, x, y, z)] = static_cast<float>(inside) / static_cast<float>(S * S * S);
                }
        s.load(c);
        s.drv.setup();
        const DSeries ds = run_d_series(s.drv, kDropSteps, 10, results_dir() / (eps == 0.0 ? "m5_6_fix_d_drop_eps0.csv" : "m5_6_fix_d_drop_eps001.csv"));
        maxD[i] = ds.max_D;
        late[i] = ds.drift[kDropSteps / 10 - 1] - ds.drift[99];
        ++i;
    }
    MESSAGE("D4: periodic drop at rest, " << kDropSteps << " steps: max D = " << maxD[0] << " at mark_epsilon 0, " << maxD[1] << " at 0.01 (bound " << kDropBound << "); M_tot(3000) - M_tot(1000) = " << late[0] << " and " << late[1] << " (bound " << kLateDriftBound << ")");
    CHECK_MESSAGE(maxD[0] <= kDropBound, "mark_epsilon 0: max D " << maxD[0]);
    CHECK_MESSAGE(maxD[1] <= kDropBound, "mark_epsilon 0.01: max D " << maxD[1]);
    CHECK_MESSAGE(std::fabs(late[0]) <= kLateDriftBound, "mark_epsilon 0: M_tot drifted by " << late[0] << " between steps 1000 and 3000");
    CHECK_MESSAGE(std::fabs(late[1]) <= kLateDriftBound, "mark_epsilon 0.01: M_tot drifted by " << late[1] << " between steps 1000 and 3000");
}
