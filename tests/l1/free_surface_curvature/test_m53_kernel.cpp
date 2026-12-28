#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "curv_device_rig.hpp"

using namespace turbolbm::test::m53;

namespace {

std::vector<double> negated_fill(std::vector<double> f) {
    for (double& v : f) v = 1.0 - v;
    return f;
}

struct Static {
    CurvCase c;
    CurvResult r;
    HostField h;
    float kappa_t = 0.0f;
    std::size_t expected_interface = 0;
};

const Static& static_run(int R, bool bubble) {
    static std::map<int, std::unique_ptr<Static>> memo;
    const int key = R * 2 + (bubble ? 1 : 0);
    auto it = memo.find(key);
    if (it != memo.end()) return *it->second;
    auto s = std::make_unique<Static>();
    const int L = 2 * R + 8;
    std::vector<double> f = sphere_fill(R, sphere_centre(R), L);
    if (bubble) f = negated_fill(std::move(f));
    s->c = make_curv_case({L, L, L}, std::move(f));
    s->expected_interface = interface_cells(s->c.phi, s->c.dims).size();
    s->kappa_t = static_cast<float>((bubble ? 1.0 : -1.0) / R);
    s->r = run_single(s->c, s->kappa_t);
    s->h = host_reference(s->c, s->r);
    return *memo.emplace(key, std::move(s)).first->second;
}

}

TEST_CASE("fs_curvature static sphere: R = 8, 16, drop and bubble, box (2R+8)^3, centre offset (0.31, 0.17, -0.23): E and bias within the thresholds, sign, agreement with the double reference") {
    std::vector<std::string> summary;
    for (const int R : {8, 16})
        for (const bool bubble : {false, true}) {
            const Static& s = static_run(R, bubble);
            std::size_t open_cells = 0;
            for (std::size_t n = 0; n < s.c.N(); ++n) open_cells += (s.c.wall[n] == 0 && s.r.phi[n] > 0.0f && s.r.phi[n] < 1.0f) ? 1u : 0u;
            REQUIRE(s.r.n_interface == open_cells);
            CHECK(s.r.n_interface <= s.expected_interface);
            CHECK(static_cast<double>(s.expected_interface - s.r.n_interface) <= 0.03 * static_cast<double>(s.expected_interface));
            REQUIRE(s.r.sums.count == s.r.n_interface);
            const double N = static_cast<double>(s.r.sums.count);
            const double E = s.r.sums.abs_dev * R / N;
            const double mean = (bubble ? 1.0 : -1.0) * s.r.sums.sum * R / N;
            const double bias = std::abs(mean - 1.0);
            for (const SphereLimit& lim : kSphereLimits)
                if (lim.R == R) {
                    CHECK(100.0 * E <= lim.E_pct);
                    CHECK(100.0 * bias <= lim.bias_pct);
                }
            CHECK((bubble ? s.r.sums.sum > 0.0 : s.r.sums.sum < 0.0));
            std::vector<float> dev;
            std::vector<double> host;
            for (const std::size_t n : s.h.cells) {
                dev.push_back(s.r.kappa[n]);
                host.push_back(s.h.kappa[n]);
            }
            const DevDiff dd = dev_diff(dev, host);
            CHECK(dd.nonfinite == 0);
            CHECK(dd.median <= kDevMedian);
            CHECK(dd.mean <= kDevMean);
            CHECK(dd.max <= kDevMax);
            const SphereStats sh = sphere_stats(host, R, bubble ? 1.0 : -1.0);
            CHECK(100.0 * std::abs(E - sh.E) <= kDevEpct);
            CHECK(std::abs(mean - sh.mean) <= kDevMeanKR);
            std::size_t stray = 0;
            for (std::size_t n = 0; n < s.c.N(); ++n) stray += (s.r.phase[n] != turbolbm::test::m54::PI && s.r.kappa[n] != 0.0f) ? 1u : 0u;
            CHECK(stray == 0);
            summary.push_back(row({static_cast<double>(R), bubble ? 1.0 : 0.0, N, 100.0 * E, 100.0 * sh.E, 100.0 * bias, mean,
                                   R == 8 ? kSphereLimits[0].E_pct : kSphereLimits[1].E_pct, R == 8 ? kSphereLimits[0].bias_pct : kSphereLimits[1].bias_pct}));
            std::vector<std::string> rows;
            for (const std::size_t n : s.h.cells) {
                const Dims3 q = unlin(s.c.dims, n);
                rows.push_back(row({static_cast<double>(q[0]), static_cast<double>(q[1]), static_cast<double>(q[2]), static_cast<double>(s.r.phi[n]), static_cast<double>(s.r.kappa[n]), s.h.kappa[n]}));
            }
            write_csv("m53_static_curvature", std::string("static_R") + std::to_string(R) + (bubble ? "_bubble" : "_drop") + ".csv", "x,y,z,phi,kappa_device,kappa_host", rows);
        }
    write_csv("m53_error_vs_R", "error_vs_R_kernel.csv", "R,bubble,ncells,E_device_pct,E_host_pct,bias_pct,mean_sgn_kappa_R,E_limit_pct,bias_limit_pct", summary);
}

TEST_CASE("field equals sums: the curvature field summed on the host equals sum, |kappa - kappa_t| summed on the host equals abs_dev, the number of cells of the type I equals count") {
    for (const int R : {8, 16})
        for (const bool bubble : {false, true}) {
            const Static& s = static_run(R, bubble);
            std::vector<double> v, a;
            for (std::size_t n = 0; n < s.c.N(); ++n) {
                if (s.r.phase[n] != turbolbm::test::m54::PI) continue;
                v.push_back(static_cast<double>(s.r.kappa[n]));
                a.push_back(std::abs(static_cast<double>(s.r.kappa[n]) - static_cast<double>(s.kappa_t)));
            }
            double absum = 0.0;
            for (const double x : v) absum += std::abs(x);
            CHECK(static_cast<std::uint64_t>(v.size()) == s.r.sums.count);
            CHECK(std::abs(compensated_sum(v) - s.r.sums.sum) <= kSumRel * std::max(1.0, absum));
            const double ad = compensated_sum(a);
            CHECK(std::abs(ad - s.r.sums.abs_dev) <= kAbsDevRel * std::max(1.0, ad));
        }
}

TEST_CASE("fs_curvature: kappa_t only enters abs_dev (sum and count unchanged), the result of a call does not depend on the previous call, no field is needed") {
    const Static& s = static_run(8, false);
    Single with(s.c, true);
    const sm::FsCurvatureSums a = with.drv.fs_curvature(-0.125f);
    const sm::FsCurvatureSums b = with.drv.fs_curvature(0.5f);
    const sm::FsCurvatureSums a2 = with.drv.fs_curvature(-0.125f);
    CHECK(a.count == b.count);
    CHECK(a.sum == b.sum);
    CHECK(a.abs_dev != b.abs_dev);
    CHECK(a2.abs_dev == a.abs_dev);
    CHECK(a2.sum == a.sum);
    CHECK(a2.count == a.count);
    CHECK(std::abs(b.abs_dev - (0.5 * static_cast<double>(b.count) - b.sum)) <= 1e-3 * static_cast<double>(b.count));
    Single without(s.c, false);
    const sm::FsCurvatureSums c = without.drv.fs_curvature(-0.125f);
    CHECK(c.count == a.count);
    CHECK(c.sum == a.sum);
    CHECK(c.abs_dev == a.abs_dev);
}

TEST_CASE("fs_curvature next to walls: a drop cut by the floor and the side wall; the stencil enters with phi_0 for wall cells, never candidates; kappa = 0 where fewer than 6 candidates remain") {
    const int R = 8, L = 24;
    const Vec3 centre{L / 2 + 0.31, L / 2 + 0.17, 2.77};
    CurvCase c = make_curv_case({L, L, L}, sphere_fill(R, centre, L));
    for (std::size_t n = 0; n < c.N(); ++n)
        if (c.wall[n] != 0) c.phi[n] = 0.0;
    const CurvResult r = run_single(c, -1.0f / R);
    const HostField h = host_reference(c, r);
    REQUIRE(h.cells.size() > 100);
    std::vector<float> dev;
    std::vector<double> host, cond;
    std::size_t wall_adjacent = 0, zero_expected = 0, zero_wrong = 0, nonzero_wall_adjacent = 0;
    for (std::size_t i = 0; i < h.cells.size(); ++i) {
        const std::size_t n = h.cells[i];
        dev.push_back(r.kappa[n]);
        host.push_back(h.kappa[n]);
        cond.push_back(h.detail[i].cond_scaled);
        const Dims3 q = unlin(c.dims, n);
        bool wa = false;
        for (int k = 0; k < 27 && !wa; ++k) wa = k != 13 && c.wall[lin(c.dims, q[0] + sdx(k), q[1] + sdy(k), q[2] + sdz(k))] != 0;
        wall_adjacent += wa ? 1u : 0u;
        const bool no_curv = h.detail[i].no_normal || h.detail[i].n_cand < 6;
        if (no_curv) {
            ++zero_expected;
            zero_wrong += r.kappa[n] == 0.0f ? 0u : 1u;
        }
        nonzero_wall_adjacent += (wa && r.kappa[n] != 0.0f) ? 1u : 0u;
    }
    CHECK(wall_adjacent > 20);
    CHECK(zero_expected > 0);
    CHECK(zero_wrong == 0);
    CHECK(nonzero_wall_adjacent > 0);
    const DevDiff dd = dev_diff(dev, host);
    CHECK(dd.nonfinite == 0);
    const CondGate gate = cond_gate(dev, host, cond);
    MESSAGE("wall cells (kernel): n " << gate.n << "  mean |dev - ref| " << gate.mean_err << "  max " << gate.max_err << "  max error / (2^-24 cond) " << gate.max_ratio);
    CHECK(gate.flagged == 0);
    {
        std::size_t victim = 0;
        for (std::size_t i = 0; i < cond.size(); ++i)
            if (cond[i] > cond[victim]) victim = i;
        REQUIRE(cond[victim] > 0.0);
        std::vector<float> bad = dev;
        bad[victim] += static_cast<float>(10.0 * kDevCondFactor * 0x1p-24 * cond[victim]);
        const CondGate gb = cond_gate(bad, host, cond);
        CHECK(gb.flagged == 1);
        CHECK(gb.first_flagged == victim);
    }
    CHECK(r.sums.count == h.cells.size());
}

TEST_CASE("BlockGroup::fs_curvature: the sums and the field of a 2 x 2 partition equal the single block bit for bit (exact sums, halo of the fill level current)") {
    const Static& s = static_run(8, false);
    const CurvResult g = run_group(s.c, Cuts{{11}, {13}, {}}, s.kappa_t);
    CHECK(g.sums.count == s.r.sums.count);
    CHECK(g.sums.sum == s.r.sums.sum);
    CHECK(g.sums.abs_dev == s.r.sums.abs_dev);
    REQUIRE(g.kappa.size() == s.r.kappa.size());
    CHECK(std::memcmp(g.kappa.data(), s.r.kappa.data(), g.kappa.size() * sizeof(float)) == 0);
    const CurvResult g2 = run_group(s.c, Cuts{{}, {}, {12}}, s.kappa_t);
    CHECK(g2.sums.sum == s.r.sums.sum);
    CHECK(g2.sums.count == s.r.sums.count);
    CHECK(std::memcmp(g2.kappa.data(), s.r.kappa.data(), g2.kappa.size() * sizeof(float)) == 0);
}

TEST_CASE("cylinder (exact volume fractions): fs_curvature of a cylinder along z, kappa_theo = -1/(2R), E and bias within the frozen reference; the middle layer agrees with the oracle") {
    const int R = 8, L = 2 * R + 8, Lz = 12;
    CurvCase c = make_curv_case({L, L, Lz}, cylinder_fill(R, L, Lz));
    for (std::size_t n = 0; n < c.N(); ++n)
        if (c.wall[n] != 0) c.phi[n] = 0.0;
    const CurvResult r = run_single(c, -1.0f / (2.0f * R));
    const HostField h = host_reference(c, r);
    std::vector<double> kd, kh;
    std::size_t layer_cells = 0;
    for (std::size_t i = 0; i < h.cells.size(); ++i) {
        const Dims3 q = unlin(c.dims, h.cells[i]);
        if (q[2] < 2 || q[2] > Lz - 3) continue;
        kd.push_back(static_cast<double>(r.kappa[h.cells[i]]));
        kh.push_back(h.kappa[h.cells[i]]);
        ++layer_cells;
    }
    REQUIRE(layer_cells == static_cast<std::size_t>(oracle().i("cyl_ncells")[0]) * static_cast<std::size_t>(Lz - 4));
    const SphereStats sd = sphere_stats(kd, 2.0 * R, -1.0), sh = sphere_stats(kh, 2.0 * R, -1.0);
    CHECK(100.0 * sd.E <= kCylE_pct[0]);
    CHECK(100.0 * sd.bias() <= kCylBias_pct[0]);
    CHECK(100.0 * std::abs(sd.E - sh.E) <= kDevEpct);
    CHECK(std::abs(sd.mean - sh.mean) <= kDevMeanKR);
    CHECK(sd.mean > 0.0);
    std::vector<float> kdf;
    for (const double k : kd) kdf.push_back(static_cast<float>(k));
    const DevDiff dd = dev_diff(kdf, kh);
    CHECK(dd.nonfinite == 0);
    CHECK(dd.median <= kDevMedian);
    CHECK(dd.mean <= kDevMean);
    CHECK(dd.max <= kDevMax);
    const auto cidx = oracle().i("c8_idx");
    const auto ck = oracle().d("c8_k64_bits");
    std::vector<float> dm;
    std::vector<double> om;
    for (std::size_t i = 0; i < cidx.size(); ++i) {
        const std::size_t n = static_cast<std::size_t>(cidx[i]) + static_cast<std::size_t>(L) * static_cast<std::size_t>(L) * static_cast<std::size_t>(Lz / 2);
        REQUIRE(r.phase[n] == turbolbm::test::m54::PI);
        dm.push_back(r.kappa[n]);
        om.push_back(ck[i]);
    }
    const DevDiff dmid = dev_diff(dm, om);
    CHECK(dmid.median <= kDevMedian);
    CHECK(dmid.mean <= kDevMean);
    CHECK(dmid.max <= kDevMax);
    std::vector<std::string> rows;
    for (std::size_t i = 0; i < h.cells.size(); ++i) {
        const Dims3 q = unlin(c.dims, h.cells[i]);
        if (q[2] != Lz / 2) continue;
        rows.push_back(row({static_cast<double>(q[0]), static_cast<double>(q[1]), static_cast<double>(r.phi[h.cells[i]]), static_cast<double>(r.kappa[h.cells[i]]), h.kappa[h.cells[i]], -1.0 / (2.0 * R)}));
    }
    write_csv("m53_static_curvature", "cylinder_R8_midlayer.csv", "x,y,phi,kappa_device,kappa_host,kappa_theo", rows);
}

TEST_CASE("fs_curvature (kappa_t = 0): inclined planes in a 32^3 box with a wall border: |mean kappa| <= 0.017 at 0, 10, 45 degrees and <= 1e-6 at 0 and 45 degrees over the cells whose stencil holds no wall") {
    const auto theta = oracle().d("pl_theta_bits");
    const auto delta = oracle().d("pl_delta_bits");
    constexpr int kOffsets = 3;
    std::vector<std::string> rows;
    for (const std::size_t a : {std::size_t{0}, std::size_t{3}, std::size_t{6}}) {
        std::vector<double> kd, kh;
        for (int j = 0; j < kOffsets; ++j) {
            CurvCase c = make_curv_case({32, 32, 32}, plane_fill(theta[a], delta[static_cast<std::size_t>(j)]));
            for (std::size_t n = 0; n < c.N(); ++n)
                if (c.wall[n] != 0) c.phi[n] = 0.0;
            const CurvResult r = run_single(c, 0.0f);
            const HostField h = host_reference(c, r);
            for (const std::size_t n : h.cells) {
                const Dims3 q = unlin(c.dims, n);
                if (q[0] < 2 || q[1] < 2 || q[2] < 2 || q[0] > 29 || q[1] > 29 || q[2] > 29) continue;
                kd.push_back(static_cast<double>(r.kappa[n]));
                kh.push_back(h.kappa[n]);
            }
        }
        REQUIRE(kd.size() > 1000);
        const double mean = compensated_sum(kd) / static_cast<double>(kd.size());
        const double mean_host = compensated_sum(kh) / static_cast<double>(kh.size());
        const bool symmetric = theta[a] == 0.0 || theta[a] == 45.0;
        CHECK(std::abs(mean) <= kPlaneMaxMean);
        if (symmetric) CHECK(std::abs(mean) <= kPlaneSymmetricMaxMean);
        CHECK(std::abs(mean - mean_host) <= kDevPlaneMean);
        rows.push_back(row({theta[a], static_cast<double>(kd.size()), mean, mean_host, kPlaneMaxMean, symmetric ? kPlaneSymmetricMaxMean : kPlaneMaxMean}));
    }
    write_csv("m53_plane_device", "plane_kernel.csv", "theta_deg,stencils,mean_kappa_device,mean_kappa_host,limit_any_angle,limit_this_angle", rows);
}

TEST_CASE("BlockGroup negative control: with the halo of fill_level stale (ghost cells written 0 after setup, test-only path) the 2 x 2 field differs from the single block at cells next to the cuts only") {
    const Static& s = static_run(8, false);
    const CurvResult g = run_group(s.c, Cuts{{11}, {13}, {}}, s.kappa_t, true);
    REQUIRE(g.kappa.size() == s.r.kappa.size());
    std::size_t differ = 0, far_from_cut = 0;
    for (std::size_t n = 0; n < g.kappa.size(); ++n) {
        if (std::memcmp(&g.kappa[n], &s.r.kappa[n], sizeof(float)) == 0) continue;
        ++differ;
        const Dims3 q = unlin(s.c.dims, n);
        const bool next_to_cut = q[0] == 10 || q[0] == 11 || q[1] == 12 || q[1] == 13;
        far_from_cut += next_to_cut ? 0u : 1u;
    }
    CHECK(differ > 0);
    CHECK(far_from_cut == 0);
    CHECK((g.sums.sum != s.r.sums.sum || g.sums.abs_dev != s.r.sums.abs_dev || g.sums.count != s.r.sums.count));
}
