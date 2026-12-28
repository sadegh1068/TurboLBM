#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../../common/m53_curv_rig.hpp"

using namespace turbolbm::test::m53;

namespace {

struct FieldKappa {
    std::vector<std::size_t> cells;
    std::vector<double> kappa;
    std::vector<HostKappa> detail;
};

FieldKappa host_field(const std::vector<double>& f, const Dims3& d, const std::vector<std::uint8_t>* wall = nullptr) {
    FieldKappa r;
    r.cells = interface_cells(f, d, wall);
    r.kappa.reserve(r.cells.size());
    r.detail.reserve(r.cells.size());
    for (const std::size_t n : r.cells) {
        const Dims3 p = unlin(d, n);
        double st[27];
        const std::uint32_t cand = gather27(f, d, p[0], p[1], p[2], st, wall);
        const HostKappa h = kappa_host(st, cand);
        r.kappa.push_back(h.kappa);
        r.detail.push_back(h);
    }
    return r;
}

std::vector<double> negated_fill(std::vector<double> f) {
    for (double& v : f) v = 1.0 - v;
    return f;
}

}

TEST_CASE("normal (host reference): Parker-Youngs weights 4, 2, 1 over the 26 neighbours, pointing out of the liquid, centre value not used") {
    struct One {
        int dx, dy, dz;
    };
    for (const One o : {One{1, 0, 0}, One{0, -1, 0}, One{0, 0, 1}, One{1, 1, 0}, One{-1, 0, 1}, One{1, 1, 1}, One{-1, 1, -1}}) {
        double st[27] = {};
        st[13] = 0.5;
        st[stencil_index(o.dx, o.dy, o.dz)] = 1.0;
        const HostKappa h = kappa_host(st, kAllCand);
        REQUIRE_FALSE(h.no_normal);
        const double len = std::sqrt(static_cast<double>(o.dx * o.dx + o.dy * o.dy + o.dz * o.dz));
        CHECK(h.n[0] == doctest::Approx(-o.dx / len).epsilon(1e-14).scale(1.0));
        CHECK(h.n[1] == doctest::Approx(-o.dy / len).epsilon(1e-14).scale(1.0));
        CHECK(h.n[2] == doctest::Approx(-o.dz / len).epsilon(1e-14).scale(1.0));
    }
    for (const double phi0 : {0.0, 0.3, 0.5, 1.0}) {
        double st[27] = {};
        st[13] = phi0;
        st[stencil_index(1, 0, 0)] = 1.0;
        st[stencil_index(0, 1, 1)] = 1.0;
        st[stencil_index(-1, -1, -1)] = 1.0;
        const HostKappa h = kappa_host(st, kAllCand);
        const double inv = 1.0 / std::sqrt(11.0);
        CHECK(h.n[0] == doctest::Approx(-3.0 * inv).epsilon(1e-14).scale(1.0));
        CHECK(h.n[1] == doctest::Approx(-1.0 * inv).epsilon(1e-14).scale(1.0));
        CHECK(h.n[2] == doctest::Approx(-1.0 * inv).epsilon(1e-14).scale(1.0));
    }
    for (const double theta : {0.0, 45.0}) {
        const double t = theta * 3.14159265358979323846 / 180.0;
        const std::vector<double> f = plane_fill(theta, 0.123);
        const Dims3 d{32, 32, 32};
        const auto cells = interface_cells(f, d);
        REQUIRE_FALSE(cells.empty());
        double worst = 0.0;
        for (const std::size_t n : cells) {
            const Dims3 p = unlin(d, n);
            double st[27];
            const std::uint32_t cand = gather27(f, d, p[0], p[1], p[2], st);
            const HostKappa h = kappa_host(st, cand);
            worst = std::max({worst, std::abs(h.n[0]), std::abs(h.n[1] + std::sin(t)), std::abs(h.n[2] - std::cos(t))});
        }
        CHECK(worst < 1e-12);
    }
    const std::vector<double> drop = sphere_fill_symmetric(8, 12, 24);
    const Dims3 d24{24, 24, 24};
    double st[27];
    for (int z = 11; z <= 13; ++z)
        for (int y = 11; y <= 13; ++y) {
            const std::size_t n = lin(d24, 20, y, z);
            if (!(drop[n] > 0.0 && drop[n] < 1.0)) continue;
            gather27(drop, d24, 20, y, z, st);
            CHECK(kappa_host(st, kAllCand).n[0] > 0.9);
            double sb[27];
            for (int i = 0; i < 27; ++i) sb[i] = 1.0 - st[i];
            CHECK(kappa_host(sb, kAllCand).n[0] < -0.9);
        }
}

TEST_CASE("normal guard (host reference): symmetric stencils have no normal and kappa = 0 in any orientation; the threshold is g.g = 2^-20") {
    const auto phi = oracle().f("g55_phi");
    const auto cand = oracle().i("g55_cand");
    const std::size_t K = cand.size();
    REQUIRE(K == 11);
    for (std::size_t k = 0; k < K; ++k) {
        for (const std::uint32_t extra : {0u, kCentreBit}) {
            for (int perm = 0; perm < 6; ++perm)
                for (int flips = 0; flips < 8; ++flips) {
                    double in[27], out[27];
                    for (int i = 0; i < 27; ++i) in[i] = static_cast<double>(phi[27 * k + static_cast<std::size_t>(i)]);
                    std::uint32_t co;
                    transform_stencil(in, static_cast<std::uint32_t>(cand[k]) | extra, perm, flips, out, co);
                    const HostKappa h = kappa_host(out, co);
                    CHECK(h.no_normal);
                    CHECK(h.kappa == 0.0);
                }
        }
    }
    {
        const auto kng = oracle().f("g55_k32_noguard");
        std::size_t nonzero = 0;
        for (const float k : kng) nonzero += (k != 0.0f) ? 1u : 0u;
        CHECK(nonzero >= 5);
    }
    double st[27] = {};
    st[13] = 0.5;
    st[stencil_index(1, 0, 0)] = 0x1p-12;
    CHECK(kappa_host(st, kAllCand).no_normal);
    st[stencil_index(1, 0, 0)] = std::nextafter(0x1p-12, 1.0);
    CHECK_FALSE(kappa_host(st, kAllCand).no_normal);
    st[stencil_index(1, 0, 0)] = 1e-5;
    CHECK(kappa_host(st, kAllCand).no_normal);
    st[stencil_index(1, 0, 0)] = 1e-2;
    {
        const HostKappa h = kappa_host(st, kAllCand);
        CHECK_FALSE(h.no_normal);
        CHECK(std::isfinite(h.kappa));
    }
}

TEST_CASE("frame guard (host reference): n = +-r gives a finite frame and the oracle kappa; the guard acts below 1.8 degrees") {
    const auto phi = oracle().f("grd_phi");
    const auto cand = oracle().i("grd_cand");
    const auto ang = oracle().d("grd_angle_bits");
    const auto k64 = oracle().d("grd_k64_bits");
    const auto k32 = oracle().f("grd_k32");
    const auto k32n = oracle().f("grd_k32_noguard");
    const std::size_t K = cand.size();
    REQUIRE(K == 16);
    std::size_t switched = 0, noguard_wrong = 0;
    for (std::size_t k = 0; k < K; ++k) {
        const HostKappa h = kappa_host(&phi[27 * k], static_cast<std::uint32_t>(cand[k]));
        CHECK_FALSE(h.no_normal);
        CHECK(std::isfinite(h.kappa));
        CHECK(std::abs(h.kappa - (k64[k])) <= kHostVsOracle);
        const bool expect_switch = ang[k] < 0.0312;
        CHECK(h.frame_switched == expect_switch);
        switched += h.frame_switched ? 1u : 0u;
        CHECK(std::abs(static_cast<double>(k32[k]) - k64[k]) < kDevGuard);
        noguard_wrong += std::abs(static_cast<double>(k32n[k]) - k64[k]) >= kDevGuard || !std::isfinite(k32n[k]) ? 1u : 0u;
    }
    CHECK(switched == 14);
    CHECK(noguard_wrong >= 2);
}

TEST_CASE("fallback (host reference): fewer than 6 candidates give kappa = 0, rank-deficient fits truncate, the clamp is 1") {
    {
        const std::vector<double> f = sphere_fill(8, sphere_centre(8), 24);
        const Dims3 d{24, 24, 24};
        const auto cells = interface_cells(f, d);
        std::mt19937_64 rng(20261120);
        std::size_t nonzero_full = 0, tested = 0;
        for (std::size_t c = 0; c < cells.size(); c += 5) {
            const Dims3 p = unlin(d, cells[c]);
            double st[27];
            const std::uint32_t all = gather27(f, d, p[0], p[1], p[2], st);
            std::vector<int> cands;
            for (int i = 0; i < 27; ++i)
                if (i != 13 && ((all >> i) & 1u) && st[i] > 0.0 && st[i] < 1.0) cands.push_back(i);
            REQUIRE(cands.size() >= 8);
            nonzero_full += kappa_host(st, all).kappa != 0.0 ? 1u : 0u;
            for (std::size_t keep = 0; keep <= 5; ++keep) {
                std::shuffle(cands.begin(), cands.end(), rng);
                std::uint32_t mask = 0;
                for (std::size_t j = 0; j < keep; ++j) mask |= 1u << cands[j];
                for (const std::uint32_t extra : {0u, kCentreBit}) {
                    const HostKappa h = kappa_host(st, mask | extra);
                    CHECK(h.n_cand == static_cast<int>(keep));
                    CHECK(h.kappa == 0.0);
                }
            }
            ++tested;
        }
        CHECK(nonzero_full == tested);
    }
    {
        const auto phi = oracle().f("col_phi");
        const auto cand = oracle().i("col_cand");
        const auto k64 = oracle().d("col_k64_bits");
        REQUIRE(cand.size() == 200);
        for (std::size_t k = 0; k < cand.size(); ++k) {
            const HostKappa h = kappa_host(&phi[27 * k], static_cast<std::uint32_t>(cand[k]));
            CHECK(h.n_cand == 8);
            CHECK(h.used < 5);
            CHECK(std::abs(h.kappa) <= kClampBound);
            CHECK(std::abs(h.kappa - (k64[k])) <= kHostVsOracle);
        }
    }
    {
        const auto phi = oracle().f("clp_phi");
        const auto cand = oracle().i("clp_cand");
        const auto sign = oracle().i("clp_sign");
        REQUIRE(cand.size() >= 8);
        for (std::size_t k = 0; k < cand.size(); ++k) {
            const HostKappa h = kappa_host(&phi[27 * k], static_cast<std::uint32_t>(cand[k]));
            CHECK(h.kappa == static_cast<double>(sign[k]));
        }
    }
}

TEST_CASE("static sphere (host reference): E, bias and sign of R = 8, 16 within the documented thresholds; R = 4, 32 reproduce the oracle") {
    std::vector<std::string> rows;
    for (const int R : {4, 8, 16, 32}) {
        const int L = 2 * R + 8;
        const Dims3 d{L, L, L};
        const std::vector<double> drop = sphere_fill(R, sphere_centre(R), L);
        const FieldKappa fd = host_field(drop, d);
        const FieldKappa fb = host_field(negated_fill(drop), d);
        const int s = sphere_slot(R);
        REQUIRE(fd.cells.size() == static_cast<std::size_t>(oracle().i("sph_ncells")[static_cast<std::size_t>(s)]));
        const SphereStats sd = sphere_stats(fd.kappa, R, -1.0), sb = sphere_stats(fb.kappa, R, 1.0);
        const auto E64 = oracle().d("sph_E64_bits"), M64 = oracle().d("sph_mean64_bits");
        CHECK(std::abs(sd.E - (E64[2 * static_cast<std::size_t>(s)])) <= kHostVsOracle);
        CHECK(std::abs(sb.E - (E64[2 * static_cast<std::size_t>(s) + 1])) <= kHostVsOracle);
        CHECK(std::abs(sd.mean - (M64[2 * static_cast<std::size_t>(s)])) <= kHostVsOracle);
        CHECK(std::abs(sb.mean - (M64[2 * static_cast<std::size_t>(s) + 1])) <= kHostVsOracle);
        CHECK(std::abs(sd.E - (sb.E)) <= kHostVsOracle);
        double sum_d = 0.0, sum_b = 0.0;
        for (const double k : fd.kappa) sum_d += k;
        for (const double k : fb.kappa) sum_b += k;
        CHECK(sum_d < 0.0);
        CHECK(sum_b > 0.0);
        for (const SphereLimit& lim : kSphereLimits)
            if (lim.R == R) {
                CHECK(100.0 * sd.E <= lim.E_pct);
                CHECK(100.0 * sb.E <= lim.E_pct);
                CHECK(100.0 * sd.bias() <= lim.bias_pct);
                CHECK(100.0 * sb.bias() <= lim.bias_pct);
            }
        rows.push_back(row({static_cast<double>(R), static_cast<double>(fd.cells.size()), 100.0 * sd.E, 100.0 * sb.E, sd.mean, sd.bias() * 100.0,
                            R == 8 ? kSphereLimits[0].E_pct : (R == 16 ? kSphereLimits[1].E_pct : 0.0), R == 8 ? kSphereLimits[0].bias_pct : (R == 16 ? kSphereLimits[1].bias_pct : 0.0)}));
        if (R == 8 || R == 16) {
            const char* pre = R == 8 ? "s8" : "s16";
            const auto idx = oracle().i((std::string(pre) + "_idx").c_str());
            const auto phi_o = oracle().d((std::string(pre) + "_phi_bits").c_str());
            const auto k_o = oracle().d((std::string(pre) + "_k64_bits").c_str());
            REQUIRE(idx.size() == fd.cells.size());
            const auto ord = oracle_order(idx);
            double dphi = 0.0, dk = 0.0;
            for (std::size_t i = 0; i < idx.size(); ++i) {
                REQUIRE(fd.cells[i] == static_cast<std::size_t>(idx[ord[i]]));
                dphi = std::max(dphi, std::abs(drop[fd.cells[i]] - phi_o[ord[i]]));
                dk = std::max(dk, std::abs(fd.kappa[i] - k_o[ord[i]]));
            }
            CHECK(dphi < 1e-13);
            CHECK(dk < kHostVsOracle);
        }
    }
    write_csv("m53_error_vs_R", "error_vs_R_host.csv", "R,ncells,E_drop_pct,E_bubble_pct,mean_kappa_R,bias_pct,E_limit_pct,bias_limit_pct", rows);
}

TEST_CASE("inclined plane (host reference): |mean kappa| <= 0.017 at every angle, <= 1e-6 at 0 and 45 degrees; the oracle's 400 offsets meet the same bounds") {
    const auto theta = oracle().d("pl_theta_bits");
    const auto delta = oracle().d("pl_delta_bits");
    const auto mean64 = oracle().d("pl_mean64_bits");
    const auto abs64 = oracle().d("pl_meanabs64_bits");
    REQUIRE(theta.size() == 7);
    REQUIRE(delta.size() == 400);
    constexpr int kOffsets = 100;
    const Dims3 d{32, 32, 32};
    std::vector<std::string> rows;
    for (std::size_t a = 0; a < theta.size(); ++a) {
        const bool symmetric = theta[a] == 0.0 || theta[a] == 45.0;
        CHECK(std::abs(mean64[3 * a + 2]) <= kPlaneMaxMean);
        if (symmetric) CHECK(std::abs(mean64[3 * a + 2]) <= kPlaneSymmetricMaxMean);
        std::vector<double> ks;
        for (int j = 0; j < kOffsets; ++j) {
            const std::vector<double> f = plane_fill(theta[a], delta[static_cast<std::size_t>(j)]);
            const FieldKappa fk = host_field(f, d);
            ks.insert(ks.end(), fk.kappa.begin(), fk.kappa.end());
        }
        REQUIRE(ks.size() > 10000);
        const double mean = compensated_sum(ks) / static_cast<double>(ks.size());
        double mabs = 0.0, kmax = 0.0;
        for (const double k : ks) {
            mabs += std::abs(k);
            kmax = std::max(kmax, std::abs(k));
        }
        mabs /= static_cast<double>(ks.size());
        CHECK(std::abs(mean) <= kPlaneMaxMean);
        if (symmetric) CHECK(std::abs(mean) <= kPlaneSymmetricMaxMean);
        CHECK(std::abs(mean - (mean64[3 * a + 1])) <= kHostVsOracle);
        CHECK(std::abs(mabs - (abs64[3 * a + 1])) <= kHostVsOracle);
        CHECK(kmax <= 0.03);
        rows.push_back(row({theta[a], static_cast<double>(ks.size()), mean, mabs, kmax, kPlaneMaxMean, symmetric ? kPlaneSymmetricMaxMean : kPlaneMaxMean}));
    }
    write_csv("m53_plane_host", "plane_host.csv", "theta_deg,stencils,mean_kappa,mean_abs_kappa,max_abs_kappa,limit_any_angle,limit_this_angle", rows);
}

TEST_CASE("sphere curvature invariant under the lattice symmetries (host reference): mirror and axis permutation give the same kappa to 1e-12; an off-centre sphere does not") {
    for (const int R : {8, 16}) {
        const int L = 2 * R + 8, c = L / 2;
        const Dims3 d{L, L, L};
        const std::vector<double> f = sphere_fill_symmetric(R, c, L);
        const FieldKappa fk = host_field(f, d);
        REQUIRE(fk.cells.size() > 1000);
        std::vector<double> field(f.size(), 0.0);
        for (std::size_t i = 0; i < fk.cells.size(); ++i) field[fk.cells[i]] = fk.kappa[i];
        double worst = 0.0;
        for (int op = 0; op < 6; ++op)
            for (std::size_t i = 0; i < fk.cells.size(); ++i) {
                const Dims3 q = symmetry_image(op, c, unlin(d, fk.cells[i]));
                worst = std::max(worst, std::abs(fk.kappa[i] - field[lin(d, q[0], q[1], q[2])]));
            }
        CHECK(worst <= kSymHost);
        CHECK(oracle().d("sym_max64_bits")[R == 8 ? 0 : 1] <= kSymHost);
    }
    {
        const int R = 8, L = 24, c = 12;
        const Dims3 d{L, L, L};
        const std::vector<double> f = sphere_fill(R, sphere_centre(R), L);
        const FieldKappa fk = host_field(f, d);
        std::vector<double> field(f.size(), 0.0);
        for (std::size_t i = 0; i < fk.cells.size(); ++i) field[fk.cells[i]] = fk.kappa[i];
        double worst = 0.0;
        for (std::size_t i = 0; i < fk.cells.size(); ++i) {
            const Dims3 q = symmetry_image(0, c, unlin(d, fk.cells[i]));
            worst = std::max(worst, std::abs(fk.kappa[i] - field[lin(d, q[0], q[1], q[2])]));
        }
        CHECK(worst > 1e-3);
    }
}

TEST_CASE("exact fill levels of the cylinder (host test code): the disc-square area is exact (total area pi R^2, oracle cell values) and kappa of a cylinder is -1/(2R) within the frozen reference") {
    for (const int R : {8, 16}) {
        const int L = 2 * R + 8, Lz = 5;
        const Dims3 d{L, L, Lz};
        const std::vector<double> f = cylinder_fill(R, L, Lz);
        double area = 0.0;
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) area += f[lin(d, x, y, 2)];
        CHECK(std::abs(area - 3.14159265358979323846 * R * R) < 1e-9);
        const FieldKappa fk = host_field(f, d);
        std::vector<double> mid, kmid;
        std::vector<std::size_t> idx;
        for (std::size_t i = 0; i < fk.cells.size(); ++i)
            if (unlin(d, fk.cells[i])[2] == 2) {
                kmid.push_back(fk.kappa[i]);
                idx.push_back(fk.cells[i]);
            }
        const int s = R == 8 ? 0 : 1;
        REQUIRE(kmid.size() == static_cast<std::size_t>(oracle().i("cyl_ncells")[static_cast<std::size_t>(s)]));
        const SphereStats st = sphere_stats(kmid, 2.0 * R, -1.0);
        CHECK(std::abs(st.E - (oracle().d("cyl_E64_bits")[static_cast<std::size_t>(s)])) <= kHostVsOracle);
        CHECK(std::abs(st.mean - (oracle().d("cyl_mean64_bits")[static_cast<std::size_t>(s)])) <= kHostVsOracle);
        CHECK(100.0 * st.E <= kCylE_pct[s]);
        CHECK(100.0 * st.bias() <= kCylBias_pct[s]);
        for (const double k : kmid) CHECK(k < 0.0);
        if (R == 8) {
            const auto cidx = oracle().i("c8_idx");
            const auto cphi = oracle().d("c8_phi_bits");
            const auto ck = oracle().d("c8_k64_bits");
            REQUIRE(cidx.size() == idx.size());
            const auto ord = oracle_order(cidx);
            double dphi = 0.0, dk = 0.0;
            for (std::size_t i = 0; i < idx.size(); ++i) {
                const Dims3 p = unlin(d, idx[i]);
                REQUIRE(static_cast<std::size_t>(cidx[ord[i]]) == static_cast<std::size_t>(p[0]) + static_cast<std::size_t>(L) * static_cast<std::size_t>(p[1]));
                dphi = std::max(dphi, std::abs(f[idx[i]] - cphi[ord[i]]));
                dk = std::max(dk, std::abs(kmid[i] - ck[ord[i]]));
            }
            CHECK(dphi < 1e-12);
            CHECK(dk < kHostVsOracle);
        }
    }
}
