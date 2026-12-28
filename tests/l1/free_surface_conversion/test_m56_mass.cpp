#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

constexpr int kL = 32;
constexpr int kSteps = 500;
constexpr int kEvery = 10;
constexpr double kDBound = 150.0;

float sphere_fill(int x, int y, int z) {
    constexpr int S = 8;
    int inside = 0;
    for (int k = 0; k < S; ++k)
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < S; ++i) {
                const double px = x - 0.5 + (i + 0.5) / S, py = y - 0.5 + (j + 0.5) / S, pz = z - 0.5 + (k + 0.5) / S;
                const double r2 = (px - 15.5) * (px - 15.5) + (py - 15.5) * (py - 15.5) + (pz - 15.5) * (pz - 15.5);
                inside += r2 < 100.0 ? 1 : 0;
            }
    return static_cast<float>(inside) / static_cast<float>(S * S * S);
}

turbolbm_m54::Case case_11_1a() {
    turbolbm_m54::Case c;
    c.dims = {kL, kL, kL};
    const std::size_t N = static_cast<std::size_t>(kL) * kL * kL;
    c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (int z = 0; z < kL; ++z)
        for (int y = 0; y < kL; ++y)
            for (int x = 0; x < kL; ++x) {
                const std::size_t n = turbolbm::test::m54::index_of(c.dims, x, y, z);
                const float v = sphere_fill(x, y, z);
                c.phi_in[n] = v;
                if (v > 0.0f) {
                    c.u[0 * N + n] = 0.05f;
                    c.u[1 * N + n] = 0.03f;
                    c.u[2 * N + n] = 0.02f;
                }
            }
    return c;
}

}

TEST_CASE("case 11.1a: 500 steps, D <= 150 every 10 steps; the recount of the receivers from phase equals the count of P4'; the device M_tot equals the host recomputation exactly") {
    turbolbm_m55::Par par;
    par.sigma = 0.01;
    Single& s = turbolbm_m55::rig({kL, kL, kL}, par);
    s.load(case_11_1a());
    sm::Driver& d = s.drv;
    d.setup();
    const Words W(s.built.registry);
    Box topo;
    build_topology(topo, kL);
    const std::size_t N = topo.N;

    const std::filesystem::path csv = results_dir() / "m5_6_mass.csv";
    std::ofstream out(csv);
    out << "step,mass,drift,D,n_f,n_i,n_g,mean_n_fi,mass_no_excess,D_no_excess\n";
    out.precision(17);

    MassSums m0 = mass_total(d);
    REQUIRE_MESSAGE(m0.n_f + m0.n_i + m0.n_g == N, "census at t = 0: " << m0.n_f << " F, " << m0.n_i << " I, " << m0.n_g << " G cells of " << N);
    REQUIRE(m0.s == 40);
    CHECK_MESSAGE(m0.n_f > 2000, "the drop of radius 10 holds about 4000 cells: " << m0.n_f << " F cells at t = 0");

    const turbolbm::Fixed128 noexc0 = [&] {
        const Snapshot s0 = snapshot(d);
        return mass_total_host(s0, recount(topo, phase_codes(W, s0.words)), m0.s, false);
    }();
    double sum_nfi = 0.0;
    std::size_t evaluations = 0, raw_mismatch = 0, census_mismatch = 0, ctl_wrong_receivers = 0, ctl_no_excess = 0, phase_changes = 0;
    double max_D = 0.0, max_D_noexc = 0.0;
    std::size_t fluid_mismatch = 0;
    std::vector<std::uint8_t> phase_prev;
    for (int t = 0; t <= kSteps; t += kEvery) {
        if (t > 0) d.run(kEvery, "writing");
        REQUIRE(d.step() == static_cast<std::uint64_t>(t));
        const MassSums ms = mass_total(d);
        const Snapshot snap = snapshot(d);
        const std::vector<std::uint8_t> phase = phase_codes(W, snap.words);
        const std::vector<std::uint8_t> c = recount(topo, phase);

        std::uint64_t nf = 0, ni = 0, ng = 0;
        for (const std::uint8_t p : phase) {
            nf += p == PH_F ? 1u : 0u;
            ni += p == PH_I ? 1u : 0u;
            ng += p == PH_G ? 1u : 0u;
        }
        if (nf != ms.n_f || ni != ms.n_i || ng != ms.n_g) ++census_mismatch;
        CHECK_MESSAGE((nf == ms.n_f && ni == ms.n_i && ng == ms.n_g), "t = " << t << ": census of the device " << ms.n_f << "/" << ms.n_i << "/" << ms.n_g << ", host " << nf << "/" << ni << "/" << ng);
        if (!phase_prev.empty())
            for (std::size_t n = 0; n < N; ++n) phase_changes += phase[n] != phase_prev[n] ? 1u : 0u;
        phase_prev = phase;

        const turbolbm::Fixed128 host = mass_total_host(snap, c, ms.s);
        raw_mismatch += host == ms.raw ? 0u : 1u;
        CHECK_MESSAGE((host == ms.raw), "t = " << t << ": M_tot of the device " << ms.mass << " differs from the host sum in units 2^-40");
        const turbolbm::Fixed128 wrong = mass_total_host(snap, recount(topo, phase, true), ms.s);
        const turbolbm::Fixed128 noexc = mass_total_host(snap, c, ms.s, false);
        ctl_wrong_receivers += wrong == ms.raw ? 0u : 1u;
        ctl_no_excess += noexc == ms.raw ? 0u : 1u;

        const turbolbm::Fixed128 fluid_raw = fluid_mass_host(snap, phase, ms.s);
        fluid_mismatch += fluid_raw.to_double(ms.s) == ms.fluid_mass ? 0u : 1u;
        CHECK_MESSAGE(fluid_raw.to_double(ms.s) == ms.fluid_mass, "t = " << t << ": the reporting sum of phi rho " << ms.fluid_mass << " differs from the host sum " << fluid_raw.to_double(ms.s));

        sum_nfi += static_cast<double>(nf + ni);
        ++evaluations;
        const double mean_nfi = sum_nfi / static_cast<double>(evaluations);
        const auto D_of = [&](const turbolbm::Fixed128& raw, const turbolbm::Fixed128& raw0) {
            turbolbm::Fixed128 diff = raw;
            diff += -raw0;
            return std::fabs(diff.to_double(ms.s)) / (std::ldexp(1.0, -24) * std::sqrt(std::max(static_cast<double>(t), 100.0) * mean_nfi));
        };
        const double D = D_of(ms.raw, m0.raw);
        const double Dn = D_of(noexc, noexc0);
        max_D = std::max(max_D, D);
        max_D_noexc = std::max(max_D_noexc, Dn);
        out << t << ',' << ms.mass << ',' << ms.mass - m0.mass << ',' << D << ',' << ms.n_f << ',' << ms.n_i << ',' << ms.n_g << ',' << mean_nfi << ',' << noexc.to_double(ms.s) << ',' << Dn << '\n';
        CHECK_MESSAGE(D <= kDBound, "t = " << t << ": D = " << D << " exceeds the bound " << kDBound << " (mass drift " << ms.mass - m0.mass << ")");
    }
    out.close();
    MESSAGE("case 11.1a run to t = " << kSteps << " (the reference run is 2000 steps, the short run 500): max D = " << max_D << " (bound 150, C_ref 14.01), data " << csv.string());
    CHECK(raw_mismatch == 0);
    CHECK(census_mismatch == 0);
    CHECK(fluid_mismatch == 0);
    CHECK_MESSAGE(phase_changes >= 200, "phase changes between evaluations: " << phase_changes << " (PROVISIONAL non-vacuity bound)");
    CHECK_MESSAGE(ctl_wrong_receivers >= 1, "control: the host M_tot with receivers F only never differs from the device value: the exact comparison cannot detect a wrong receiver set");
    CHECK_MESSAGE(ctl_no_excess >= 1, "control: the host M_tot without c m_ex never differs from the device value: no mass is in transit at any evaluation, the case is vacuous for the excess term");
    MESSAGE("control: D without the term c m_ex reaches " << max_D_noexc << " (the chapter's bound is 150)");
}

TEST_CASE("the recount of the receivers from phase after P4' equals the count P4' used, in every cell (a COPIED module tree whose fs_p4.clh writes its receiver count recv into a scratch field p4_count)") {
    const TreeCopy tree;
    make_counting_p4(tree);
    turbolbm_m55::Par par;
    par.sigma = 0.01;
    TreeRig rig(tree.registry(), turbolbm_m55::config_of_par({kL, kL, kL}, par));
    rig.load(case_11_1a());
    sm::Driver& d = rig.drv;
    d.setup();
    const Words W(rig.built.registry);
    Box topo;
    build_topology(topo, kL);
    const std::size_t N = topo.N;
    std::size_t bad_cells = 0, nonzero = 0, evaluations = 0, interface_cells = 0;
    for (int t = 10; t <= 100; t += 10) {
        d.run(10, "writing");
        const std::vector<std::uint8_t> phase = phase_codes(W, d.read_field("celltype"));
        const std::vector<std::uint8_t> c = recount(topo, phase);
        const std::vector<float> p4c = turbolbm_m54::f32_of_bytes(d.read_field("p4_count"));
        REQUIRE(p4c.size() == N);
        std::size_t bad = 0;
        for (std::size_t n = 0; n < N; ++n) {
            bad += p4c[n] != static_cast<float>(c[n]) ? 1u : 0u;
            nonzero += c[n] != 0 ? 1u : 0u;
            interface_cells += phase[n] == PH_I ? 1u : 0u;
        }
        bad_cells += bad;
        ++evaluations;
        CHECK_MESSAGE(bad == 0, "t = " << t << ": the recount from phase differs from the count of P4' in " << bad << " cells");
        const std::vector<std::uint8_t> wrong = recount(topo, phase, true);
        std::size_t diff = 0;
        for (std::size_t n = 0; n < N; ++n) diff += p4c[n] != static_cast<float>(wrong[n]) ? 1u : 0u;
        CHECK_MESSAGE(diff > 0, "control: the F-only recount equals the count of P4' at t = " << t << " (the case cannot tell the receiver sets apart)");
    }
    CHECK(bad_cells == 0);
    CHECK_MESSAGE(nonzero > 1000 * evaluations, "non-vacuity: cells with a receiver: " << nonzero);
    (void)interface_cells;
}
