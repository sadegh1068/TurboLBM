#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "curv_device_rig.hpp"

using namespace turbolbm::test::m53;

namespace {

std::vector<float> run_dev(const std::vector<float>& phi, const std::vector<std::uint32_t>& cand) { return shared_device_kappa().run(phi, cand); }

std::vector<double> negated_fill(std::vector<double> f) {
    for (double& v : f) v = 1.0 - v;
    return f;
}

void append_stencil(std::vector<float>& phi, std::vector<std::uint32_t>& cand, const double* st, std::uint32_t mask) {
    for (int i = 0; i < 27; ++i) phi.push_back(static_cast<float>(st[i]));
    cand.push_back(mask);
}

}

TEST_CASE("device library: inverse-PLIC spheres R = 8, 16 (drop and bubble): kappa against the double reference, E, bias and sign within the documented thresholds") {
    std::vector<std::string> rows;
    for (const int R : {8, 16}) {
        const int L = 2 * R + 8;
        const Dims3 d{L, L, L};
        const std::vector<double> drop = sphere_fill(R, sphere_centre(R), L);
        for (const bool bubble : {false, true}) {
            const Packed p = pack_field(bubble ? negated_fill(drop) : drop, d);
            REQUIRE(p.cand.size() == static_cast<std::size_t>(oracle().i("sph_ncells")[static_cast<std::size_t>(sphere_slot(R))]));
            const std::vector<float> dev = run_dev(p.phi, p.cand);
            REQUIRE(dev.size() == p.host.size());
            const DevDiff dd = dev_diff(dev, p.host);
            CHECK(dd.nonfinite == 0);
            CHECK(dd.median <= kDevMedian);
            CHECK(dd.mean <= kDevMean);
            CHECK(dd.max <= kDevMax);
            const std::vector<double> kd(dev.begin(), dev.end());
            const double sgn = bubble ? 1.0 : -1.0;
            const SphereStats sdv = sphere_stats(kd, R, sgn), sh = sphere_stats(p.host, R, sgn);
            for (const SphereLimit& lim : kSphereLimits)
                if (lim.R == R) {
                    CHECK(100.0 * sdv.E <= lim.E_pct);
                    CHECK(100.0 * sdv.bias() <= lim.bias_pct);
                }
            CHECK(100.0 * std::abs(sdv.E - sh.E) <= kDevEpct);
            CHECK(std::abs(sdv.mean - sh.mean) <= kDevMeanKR);
            double sum = 0.0;
            for (const double k : kd) sum += k;
            CHECK((bubble ? sum > 0.0 : sum < 0.0));
            rows.push_back(row({static_cast<double>(R), bubble ? 1.0 : 0.0, static_cast<double>(p.cand.size()), 100.0 * sdv.E, 100.0 * sh.E,
                                100.0 * oracle().d("sph_E64_bits")[2 * static_cast<std::size_t>(sphere_slot(R)) + (bubble ? 1 : 0)], 100.0 * sdv.bias(), dd.median, dd.mean, dd.max}));
        }
    }
    write_csv("m53_error_vs_R", "error_vs_R_device_library.csv", "R,bubble,ncells,E_device_pct,E_host_pct,E_oracle64_pct,bias_device_pct,dk_median,dk_mean,dk_max", rows);
}

TEST_CASE("device library: inclined planes, |mean kappa| <= 0.017 at every angle and <= 1e-6 at 0 and 45 degrees; the mean agrees with the oracle's first 100 offsets") {
    const auto theta = oracle().d("pl_theta_bits");
    const auto delta = oracle().d("pl_delta_bits");
    const auto mean64 = oracle().d("pl_mean64_bits");
    constexpr int kOffsets = 100;
    const Dims3 d{32, 32, 32};
    std::vector<std::string> rows;
    for (std::size_t a = 0; a < theta.size(); ++a) {
        const bool symmetric = theta[a] == 0.0 || theta[a] == 45.0;
        std::vector<float> phi;
        std::vector<std::uint32_t> cand;
        std::vector<double> host32;
        for (int j = 0; j < kOffsets; ++j) {
            const Packed p = pack_field(plane_fill(theta[a], delta[static_cast<std::size_t>(j)]), d, nullptr, 1, true);
            phi.insert(phi.end(), p.phi.begin(), p.phi.end());
            cand.insert(cand.end(), p.cand.begin(), p.cand.end());
            host32.insert(host32.end(), p.host.begin(), p.host.end());
        }
        REQUIRE(cand.size() > 10000);
        const std::vector<float> dev = run_dev(phi, cand);
        std::vector<double> kd(dev.begin(), dev.end());
        std::size_t bad = 0;
        double kmax = 0.0;
        for (const double k : kd) {
            bad += std::isfinite(k) ? 0u : 1u;
            kmax = std::max(kmax, std::abs(k));
        }
        CHECK(bad == 0);
        const double mean = compensated_sum(kd) / static_cast<double>(kd.size());
        CHECK(std::abs(mean) <= kPlaneMaxMean);
        if (symmetric) CHECK(std::abs(mean) <= kPlaneSymmetricMaxMean);
        const double mean_host32 = compensated_sum(host32) / static_cast<double>(host32.size());
        CHECK(std::abs(mean - mean_host32) <= kDevPlaneMean);
        CHECK(std::abs(mean_host32 - mean64[3 * a + 1]) <= kOraclePlaneMean);
        MESSAGE("plane " << theta[a] << " deg: dev " << mean << "  ref on float stencils " << mean_host32 << "  oracle " << mean64[3 * a + 1] << "  |dev - ref32| " << std::abs(mean - mean_host32) << "  |dev - oracle| " << std::abs(mean - mean64[3 * a + 1]));
        CHECK(kmax <= 0.03);
        rows.push_back(row({theta[a], static_cast<double>(kd.size()), mean, mean64[3 * a + 1], mean64[3 * a + 2], kmax, kPlaneMaxMean, symmetric ? kPlaneSymmetricMaxMean : kPlaneMaxMean}));
    }
    write_csv("m53_plane_device", "plane_device.csv", "theta_deg,stencils,mean_kappa_device,mean_kappa_oracle64_first100,mean_kappa_oracle64_all400,max_abs_kappa_device,limit_any_angle,limit_this_angle", rows);
}

TEST_CASE("device library: symmetric neighbourhoods (exact gradient 0) give kappa = 0 exactly in all 48 orientations, with the centre bit of the mask set or clear") {
    const auto phi = oracle().f("g55_phi");
    const auto cand = oracle().i("g55_cand");
    const std::size_t K = cand.size();
    REQUIRE(K == 11);
    std::vector<float> in;
    std::vector<std::uint32_t> mask;
    for (std::size_t k = 0; k < K; ++k)
        for (const std::uint32_t extra : {0u, kCentreBit})
            for (int perm = 0; perm < 6; ++perm)
                for (int flips = 0; flips < 8; ++flips) {
                    double a[27], b[27];
                    for (int i = 0; i < 27; ++i) a[i] = static_cast<double>(phi[27 * k + static_cast<std::size_t>(i)]);
                    std::uint32_t co;
                    transform_stencil(a, static_cast<std::uint32_t>(cand[k]) | extra, perm, flips, b, co);
                    append_stencil(in, mask, b, co);
                }
    const std::vector<float> dev = run_dev(in, mask);
    REQUIRE(dev.size() == K * 2 * 48);
    std::size_t nonzero = 0;
    for (const float k : dev) nonzero += (k == 0.0f) ? 0u : 1u;
    CHECK(nonzero == 0);
    std::vector<float> in2;
    std::vector<std::uint32_t> mask2;
    std::vector<int> expect_zero;
    for (std::size_t k = 5; k <= 7; ++k)
        for (const double dl : {1e-5, 1e-4, 2e-4, 1e-2, 5e-2}) {
            double st[27];
            for (int i = 0; i < 27; ++i) st[i] = static_cast<double>(phi[27 * k + static_cast<std::size_t>(i)]);
            const int fx = stencil_index(1, 0, 0);
            st[fx] = st[fx] + dl <= 1.0 ? st[fx] + dl : st[fx] - dl;
            append_stencil(in2, mask2, st, static_cast<std::uint32_t>(cand[k]));
            expect_zero.push_back(4.0 * dl < 0x1p-10 * 0.75 ? 1 : (4.0 * dl > 0x1p-10 * 1.5 ? 0 : -1));
        }
    const std::vector<float> dev2 = run_dev(in2, mask2);
    for (std::size_t i = 0; i < dev2.size(); ++i) {
        if (expect_zero[i] == 1) CHECK(dev2[i] == 0.0f);
        CHECK(std::isfinite(dev2[i]));
        CHECK(std::abs(dev2[i]) <= kClampBound);
    }
}

TEST_CASE("device library: random neighbourhoods (0, 1, U(0,1), point-symmetric, walls entering with phi_0) give a finite kappa with |kappa| <= 1") {
    std::mt19937_64 rng(20261120);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    constexpr int N = 20000;
    std::vector<float> in;
    std::vector<std::uint32_t> mask;
    for (int t = 0; t < N; ++t) {
        double st[27];
        std::uint32_t cand = kAllCand;
        for (int i = 0; i < 27; ++i) {
            const double r = u(rng);
            st[i] = r < 0.25 ? 0.0 : (r < 0.5 ? 1.0 : u(rng));
        }
        st[13] = u(rng);
        if (u(rng) < 0.3)
            for (int i = 0; i < 13; ++i) st[26 - i] = st[i];
        for (int i = 0; i < 27; ++i)
            if (i != 13 && u(rng) < 0.1) {
                st[i] = st[13];
                cand &= ~(1u << i);
            }
        append_stencil(in, mask, st, cand);
    }
    const std::vector<float> dev = run_dev(in, mask);
    std::size_t bad = 0, over = 0;
    for (const float k : dev) {
        bad += std::isfinite(k) ? 0u : 1u;
        over += std::abs(k) > kClampBound ? 1u : 0u;
    }
    CHECK(bad == 0);
    CHECK(over == 0);
}

TEST_CASE("frame guard device library: normals within 3e-2 rad of +-r (an R = 8 sphere stencil) give a finite kappa equal to the double reference") {
    const auto phi = oracle().f("grd_phi");
    const auto cand = oracle().i("grd_cand");
    const auto k64 = oracle().d("grd_k64_bits");
    const std::size_t K = cand.size();
    REQUIRE(K == 16);
    std::vector<float> in(phi.begin(), phi.end());
    std::vector<std::uint32_t> mask(cand.begin(), cand.end());
    const std::vector<float> dev = run_dev(in, mask);
    REQUIRE(dev.size() == K);
    for (std::size_t k = 0; k < K; ++k) {
        CHECK(std::isfinite(dev[k]));
        CHECK(std::abs(static_cast<double>(dev[k]) - k64[k]) <= kDevGuard);
    }
}

TEST_CASE("device library: fewer than 6 candidates give kappa = 0 exactly (the centre bit of the mask never counts); the full set of a free sphere cell does not") {
    const int R = 8, L = 24;
    const Dims3 d{L, L, L};
    const std::vector<double> f = sphere_fill(R, sphere_centre(R), L);
    const auto cells = interface_cells(f, d);
    std::mt19937_64 rng(2111);
    std::vector<float> in;
    std::vector<std::uint32_t> mask;
    std::vector<int> keep_of;
    for (std::size_t c = 0; c < cells.size(); c += 4) {
        const Dims3 q = unlin(d, cells[c]);
        double st[27];
        const std::uint32_t all = gather27(f, d, q[0], q[1], q[2], st);
        std::vector<int> cands;
        for (int i = 0; i < 27; ++i)
            if (i != 13 && ((all >> i) & 1u) && st[i] > 0.0 && st[i] < 1.0) cands.push_back(i);
        REQUIRE(cands.size() >= 8);
        append_stencil(in, mask, st, all);
        keep_of.push_back(-1);
        for (int keep = 0; keep <= 5; ++keep) {
            std::shuffle(cands.begin(), cands.end(), rng);
            std::uint32_t m = 0;
            for (int j = 0; j < keep; ++j) m |= 1u << cands[static_cast<std::size_t>(j)];
            for (const std::uint32_t extra : {0u, kCentreBit}) {
                append_stencil(in, mask, st, m | extra);
                keep_of.push_back(keep);
            }
        }
    }
    const std::vector<float> dev = run_dev(in, mask);
    REQUIRE(dev.size() == keep_of.size());
    std::size_t full = 0, full_nonzero = 0, few_wrong = 0;
    for (std::size_t i = 0; i < dev.size(); ++i) {
        if (keep_of[i] < 0) {
            ++full;
            full_nonzero += (dev[i] != 0.0f && std::isfinite(dev[i])) ? 1u : 0u;
        } else {
            few_wrong += dev[i] == 0.0f ? 0u : 1u;
        }
    }
    CHECK(few_wrong == 0);
    CHECK(full_nonzero == full);
}

TEST_CASE("device library: near-collinear candidate sets (N' = 8, rank 2) are truncated by the pivot rule: |kappa| <= 1, finite, equal to the double reference") {
    const auto phi = oracle().f("col_phi");
    const auto cand = oracle().i("col_cand");
    const auto k64 = oracle().d("col_k64_bits");
    REQUIRE(cand.size() == 200);
    const std::vector<float> dev = run_dev(std::vector<float>(phi.begin(), phi.end()), std::vector<std::uint32_t>(cand.begin(), cand.end()));
    for (std::size_t k = 0; k < dev.size(); ++k) {
        CHECK(std::isfinite(dev[k]));
        CHECK(std::abs(dev[k]) <= kClampBound);
        CHECK(std::abs(static_cast<double>(dev[k]) - k64[k]) <= kDevCollinear);
    }
}

TEST_CASE("device library: the result is clamped to |kappa| <= 1 (stencils whose unclamped curvature is above 1.5 give exactly +-1)") {
    const auto phi = oracle().f("clp_phi");
    const auto cand = oracle().i("clp_cand");
    const auto sign = oracle().i("clp_sign");
    REQUIRE(cand.size() >= 8);
    const std::vector<float> dev = run_dev(std::vector<float>(phi.begin(), phi.end()), std::vector<std::uint32_t>(cand.begin(), cand.end()));
    for (std::size_t k = 0; k < dev.size(); ++k) CHECK(dev[k] == static_cast<float>(sign[k]));
}

TEST_CASE("device library: wall neighbours (phi substituted by phi_0, candidate bit clear) are never candidates; kappa agrees with the double reference") {
    const int R = 8, L = 24;
    const Dims3 d{L, L, L};
    const std::vector<double> f = sphere_fill(R, sphere_centre(R), L);
    const auto cells = interface_cells(f, d);
    std::mt19937_64 rng(77);
    std::vector<float> in;
    std::vector<std::uint32_t> mask;
    std::vector<double> host, cond;
    for (std::size_t c = 0; c < cells.size(); c += 3) {
        const Dims3 q = unlin(d, cells[c]);
        double st[27];
        std::uint32_t cand = gather27(f, d, q[0], q[1], q[2], st);
        for (int i = 0; i < 27; ++i)
            if (sdx(i) == 1) {
                st[i] = st[13];
                cand &= ~(1u << i);
            }
        append_stencil(in, mask, st, cand);
        float sf[27];
        for (int i = 0; i < 27; ++i) sf[i] = static_cast<float>(st[i]);
        const HostKappa hk = kappa_host(sf, cand);
        host.push_back(hk.kappa);
        cond.push_back(hk.cond_scaled);
    }
    const std::vector<float> dev = run_dev(in, mask);
    const DevDiff dd = dev_diff(dev, host);
    CHECK(dd.nonfinite == 0);
    const CondGate gate = cond_gate(dev, host, cond);
    MESSAGE("wall cells (library): n " << gate.n << "  mean |dev - ref| " << gate.mean_err << "  max " << gate.max_err << "  max error / (2^-24 cond) " << gate.max_ratio);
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
    std::vector<std::uint32_t> all(mask.size(), kAllCand);
    const std::vector<float> dev_all = run_dev(in, all);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < dev.size(); ++i) changed += std::abs(dev[i] - dev_all[i]) > 1e-4f ? 1u : 0u;
    CHECK(changed > dev.size() / 10);
}

TEST_CASE("symmetry device library: the curvature of a sphere centred on a cell is invariant under mirror and axis permutation to 1e-5; an off-centre sphere is not") {
    for (const int R : {8, 16}) {
        const int L = 2 * R + 8, c = L / 2;
        const Dims3 d{L, L, L};
        const Packed p = pack_field(sphere_fill_symmetric(R, c, L), d, nullptr, 1, false);
        const std::vector<float> dev = run_dev(p.phi, p.cand);
        std::vector<float> field(static_cast<std::size_t>(L) * L * L, 0.0f);
        for (std::size_t i = 0; i < p.cells.size(); ++i) field[p.cells[i]] = dev[i];
        double worst = 0.0;
        for (int op = 0; op < 6; ++op)
            for (std::size_t i = 0; i < p.cells.size(); ++i) {
                const Dims3 q = symmetry_image(op, c, unlin(d, p.cells[i]));
                worst = std::max(worst, std::abs(static_cast<double>(dev[i]) - static_cast<double>(field[lin(d, q[0], q[1], q[2])])));
            }
        CHECK(worst <= kSymDevice);
    }
    {
        const int R = 8, L = 24, c = 12;
        const Dims3 d{L, L, L};
        const Packed p = pack_field(sphere_fill(R, sphere_centre(R), L), d, nullptr, 1, false);
        const std::vector<float> dev = run_dev(p.phi, p.cand);
        std::vector<float> field(static_cast<std::size_t>(L) * L * L, 0.0f);
        for (std::size_t i = 0; i < p.cells.size(); ++i) field[p.cells[i]] = dev[i];
        double worst = 0.0;
        for (std::size_t i = 0; i < p.cells.size(); ++i) {
            const Dims3 q = symmetry_image(0, c, unlin(d, p.cells[i]));
            worst = std::max(worst, std::abs(static_cast<double>(dev[i]) - static_cast<double>(field[lin(d, q[0], q[1], q[2])])));
        }
        CHECK(worst > 1e-3);
    }
}

TEST_CASE("device library: a centre or a candidate with a fill level of 1e-9 gives kappa within kDevMax of the double reference (precision of V in fs_plic_d0 for V0 < 1e-7)") {
    const int R = 8, L = 24;
    const Dims3 d{L, L, L};
    const std::vector<double> f = sphere_fill(R, sphere_centre(R), L);
    const auto cells = interface_cells(f, d);
    std::vector<float> in;
    std::vector<std::uint32_t> mask;
    std::vector<double> host;
    for (std::size_t c = 0; c < cells.size(); c += 2) {
        const Dims3 q = unlin(d, cells[c]);
        double st[27];
        const std::uint32_t all = gather27(f, d, q[0], q[1], q[2], st);
        for (const int variant : {0, 1}) {
            double v[27];
            for (int i = 0; i < 27; ++i) v[i] = st[i];
            if (variant == 0) {
                v[13] = 1e-9;
            } else {
                int first = -1;
                for (int i = 0; i < 27 && first < 0; ++i)
                    if (i != 13 && ((all >> i) & 1u) && st[i] > 0.0 && st[i] < 1.0) first = i;
                REQUIRE(first >= 0);
                v[first] = 1e-9;
            }
            append_stencil(in, mask, v, all);
            host.push_back(kappa_host(&in[in.size() - 27], all).kappa);
        }
    }
    const std::vector<float> dev = run_dev(in, mask);
    const DevDiff dd = dev_diff(dev, host);
    CHECK(dd.nonfinite == 0);
    CHECK(dd.max <= kDevMax);
    CHECK(dd.mean <= kDevMean);
}

TEST_CASE("device library: fs_plic_d0 equals the FP32 port of the oracle (fold of V0 below 0.5 without cancellation) within 4 ulp on fill levels from 1e-7 to 1 - 1e-7; the port with the old fold does not") {
    namespace be = turbolbm::backend;
    const std::vector<float> V0 = oracle().f("fold_V0");
    const std::vector<float> nn = oracle().f("fold_n");
    const std::vector<float> port = oracle().f("fold_d0");
    const std::vector<float> oldf = oracle().f("fold_d0_oldfold");
    const std::size_t n = V0.size();
    REQUIRE(n > 500);
    REQUIRE(nn.size() == 3 * n);
    REQUIRE(port.size() == n);
    REQUIRE(oldf.size() == n);

    be::Device& dev = be::test_device();
    be::fresh_cache_dir("m53_plic_fold");
    const std::string kern = R"CL(
KERNEL void tst_plic(GLOBAL float* v0, GLOBAL float* nrm, GLOBAL float* out, uint n) {
  size_t i = get_global_id(0);
  if (i < n) out[i] = fs_plic_d0(v0[i], nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]);
}
)CL";
    const std::string src = std::string(be::portability_prologue()) + "\n" + turbolbm::test::m52::read_text(plic_clh_path()) + "\n" + kern;
    const std::vector<be::KernelSignature> sigs{{"tst_plic", {{"v0", turbolbm::ArgType::buffer}, {"nrm", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}, {"n", turbolbm::ArgType::u32}}}};
    auto prog = dev.build(src, sigs, be::BuildOptions{});
    auto queue = dev.queue();
    auto b0 = dev.allocate(be::BufferDesc{n * 4u, false});
    auto bn = dev.allocate(be::BufferDesc{n * 12u, false});
    auto bo = dev.allocate(be::BufferDesc{n * 4u, false});
    queue->write(*b0, 0, n * 4u, V0.data());
    queue->write(*bn, 0, n * 12u, nn.data());
    be::Kernel& k = prog->kernel("tst_plic");
    k.set("v0", *b0);
    k.set("nrm", *bn);
    k.set("out", *bo);
    k.set("n", static_cast<std::uint32_t>(n));
    be::Launch l;
    l.dims = 1;
    l.global = {(n + 63) / 64 * 64, 1, 1};
    l.local = {64, 1, 1};
    queue->launch(k, l).wait();
    std::vector<float> dev_d0(n);
    queue->read(*bo, 0, n * 4u, dev_d0.data()).wait();
    queue->finish();

    auto ulps = [](float a, float b) {
        const double scale = std::max(std::fabs(static_cast<double>(a)), 0.05);
        const double ulp = std::ldexp(1.0, std::ilogb(scale) - 23);
        return std::fabs(static_cast<double>(a) - static_cast<double>(b)) / ulp;
    };
    double worst = 0.0, worst_old = 0.0;
    int small_checked = 0;
    for (std::size_t i = 0; i < n; ++i) {
        REQUIRE(std::isfinite(dev_d0[i]));
        worst = std::max(worst, ulps(dev_d0[i], port[i]));
        worst_old = std::max(worst_old, ulps(dev_d0[i], oldf[i]));
        if (V0[i] < 0.25f) ++small_checked;
    }
    CAPTURE(worst);
    CAPTURE(worst_old);
    MESSAGE("fs_plic_d0 fold guard: worst device-port difference " << worst << " ulp, worst device-old-fold difference " << worst_old << " ulp");
    CHECK(small_checked >= 200);
    CHECK(worst <= 4.0);
    CHECK(worst_old > 4.0);
}
