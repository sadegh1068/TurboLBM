#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>

#include "model/subgrid_wale/wale_ref.hpp"
#include "rgl_1_rig.hpp"

using namespace turbolbm_rgl1;

namespace {

namespace wl = turbolbm::model::wale;

std::uint32_t fbits(float f) { return std::bit_cast<std::uint32_t>(f); }
std::uint64_t dbits(double f) { return std::bit_cast<std::uint64_t>(f); }

Sym6 sym_of(const Mat3& m) {
    Sym6 s{};
    for (int k = 0; k < 6; ++k) s[static_cast<std::size_t>(k)] = m[static_cast<std::size_t>(kPa[k])][static_cast<std::size_t>(kPb[k])];
    return s;
}

}

TEST_CASE("moments 0 to 2 of the reconstruction equal those of BGK and SRT-Guo; the reconstruction without the first-order term does not") {
    Rng rng(14003);
    double worst = 0.0, worst_ref = 0.0, worst_without = 0.0;
    int forced_states = 0;
    for (int n = 0; n < 1300; ++n) {
        const Lat& l = n < 1000 ? d3q19() : d2q9();
        const bool forced = n % 4 != 0;
        const Case c = random_case(rng, l, forced);
        forced_states += forced ? 1 : 0;
        const std::vector<double> reg = rg::collide(l, c.pop, c.s, c.omega, nullptr, 1.0);
        const std::vector<double> srt = srt_guo(l, c.pop, c.s, c.omega);
        REQUIRE(reg.size() == static_cast<std::size_t>(l.q));
        const Mom a = moments_of(l, reg), b = moments_of(l, srt);
        worst = std::max(worst, std::fabs(a.rho - b.rho));
        for (std::size_t k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(a.j[k] - b.j[k]));
        for (std::size_t k = 0; k < 6; ++k) worst = std::max(worst, std::fabs(a.pi[k] - b.pi[k]));
        const std::vector<double> ref = ref_collide(l, c.pop, c.s, c.omega);
        for (std::size_t i = 0; i < reg.size(); ++i) worst_ref = std::max(worst_ref, std::fabs(reg[i] - ref[i]));
        if (forced) {
            RefOptions o;
            o.first_order = false;
            const Mom w = moments_of(l, ref_collide(l, c.pop, c.s, c.omega, o));
            for (std::size_t k = 0; k < 3; ++k) worst_without = std::max(worst_without, std::fabs(w.j[k] - b.j[k]));
        }
    }
    CHECK(forced_states > 900);
    CHECK_MESSAGE(worst <= 1e-14, "largest moment difference against SRT-Guo: " << worst);
    CHECK_MESSAGE(worst_ref <= 1e-14, "largest population difference against the independent reconstruction: " << worst_ref);
    CHECK_MESSAGE(worst_without > 1e-6, "without the first-order term the momentum differs by only " << worst_without << ": the comparison cannot tell the term apart");
    INFO("momentum difference without the first-order term: " << worst_without);
}

TEST_CASE("mixing and the tau of the finite-difference term: a linear velocity field is reproduced for any sigma with tau = 1/omega, not with tau - 1/2") {
    const Lat& l = d3q19();
    Rng rng(14004);
    double worst = 0.0, worst_mix = 0.0, worst_control = 0.0;
    for (int n = 0; n < 60; ++n)
        for (const double omega : {1.0, 1.5, 1.9988}) {
            Mat3 G{};
            for (int k = 0; k < 6; ++k) {
                const double v = rng.uni(-1e-3, 1e-3);
                G[static_cast<std::size_t>(kPa[k])][static_cast<std::size_t>(kPb[k])] = G[static_cast<std::size_t>(kPb[k])][static_cast<std::size_t>(kPa[k])] = v;
            }
            const double tr = (G[0][0] + G[1][1] + G[2][2]) / 3.0;
            for (std::size_t a = 0; a < 3; ++a) G[a][a] -= tr;
            const Vec3 x0{rng.uni(-10, 10), rng.uni(-10, 10), rng.uni(-10, 10)};
            rg::State s;
            s.rho = rng.uni(0.98, 1.02);
            for (std::size_t a = 0; a < 3; ++a) s.u[a] = G[a][0] * x0[0] + G[a][1] * x0[1] + G[a][2] * x0[2];
            const Sym6 S = sym_of(G);
            const double tau = 1.0 / omega;
            std::vector<double> pop = feq_sh(l, s.rho, s.u);
            for (int i = 0; i < l.q; ++i) {
                double h = 0.0;
                for (std::size_t a = 0; a < 3; ++a)
                    for (std::size_t b = 0; b < 3; ++b) h += H2c(l, i, static_cast<int>(a), static_cast<int>(b)) * G[a][b];
                pop[static_cast<std::size_t>(i)] -= W(l, i) * s.rho * tau / kCs2 * h;
            }
            const std::vector<double> feq = feq_sh(l, s.rho, s.u);
            Vec3 a1{};
            Sym6 pi{};
            rg::moments(l, pop, feq, s, a1, pi);
            Sym6 want{};
            for (std::size_t k = 0; k < 6; ++k) want[k] = -2.0 * s.rho * kCs2 * tau * S[k];
            for (std::size_t k = 0; k < 6; ++k) worst = std::max(worst, std::fabs(pi[k] - want[k]));
            const Sym6 mixed = rg::mix(pi, S, 0.5, s.rho, omega);
            for (std::size_t k = 0; k < 6; ++k) worst_mix = std::max(worst_mix, std::fabs(mixed[k] - pi[k]));
            if (omega > 1.99) {
                const Sym6 wrong = rg::mix(pi, S, 0.5, s.rho, 1.0 / (tau - 0.5));
                double num = 0.0, den = 0.0;
                for (std::size_t k = 0; k < 6; ++k) {
                    num = std::max(num, std::fabs(wrong[k] - pi[k]));
                    den = std::max(den, std::fabs(pi[k]));
                }
                worst_control = std::max(worst_control, den > 0.0 ? num / den : 0.0);
            }
        }
    CHECK_MESSAGE(worst <= 1e-14, "largest |Pi~ - (-2 rho cs^2 tau S)|: " << worst);
    CHECK_MESSAGE(worst_mix <= 1e-14, "largest |mix(Pi~, S, 0.5) - Pi~|: " << worst_mix);
    CHECK_MESSAGE(worst_control > 0.4, "the tau - 1/2 variant differs from Pi~ by only " << worst_control << " of max|Pi~| at omega = 1.9988 (expected: more than 40 %)");
}

TEST_CASE("b mixing at sigma = 1 returns Pi~ bit for bit (mix in double; the float twin of the whole collision with a finite s_fd equals the one without)") {
    Rng rng(14005);
    for (int n = 0; n < 1000; ++n) {
        Sym6 pi{}, s{};
        for (std::size_t k = 0; k < 6; ++k) {
            pi[k] = rng.uni(-1.0, 1.0) * std::pow(10.0, rng.uni(-8.0, 2.0));
            s[k] = rng.uni(-1.0, 1.0) * std::pow(10.0, rng.uni(-8.0, 3.0));
        }
        const double rho = rng.uni(0.5, 1.5), omega = rng.uni(0.5, 1.9997);
        const Sym6 m = rg::mix(pi, s, 1.0, rho, omega);
        for (std::size_t k = 0; k < 6; ++k) CHECK_MESSAGE(dbits(m[k]) == dbits(pi[k]), "component " << k << ": " << m[k] << " against " << pi[k]);
    }
    {
        const Sym6 pi{1e-3, 2e-3, -1e-3, 5e-4, 1e-4, -2e-4}, s{1e-3, -2e-3, 1e-3, 5e-4, 3e-4, 2e-4};
        const Sym6 m = rg::mix(pi, s, 0.999, 1.0, 1.9);
        bool differs = false;
        for (std::size_t k = 0; k < 6; ++k) differs = differs || dbits(m[k]) != dbits(pi[k]);
        CHECK(differs);
    }
    for (const Lat* l : {&d3q19(), &d2q9()}) {
        Rng r2(14006);
        std::size_t differing = 0, compared = 0;
        for (int n = 0; n < 300; ++n) {
            const Case c = random_case(r2, *l, n % 2 == 0);
            const std::vector<float> pop = to_float(c.pop);
            float sfd[6];
            for (float& x : sfd) x = static_cast<float>(r2.uni(-1e-3, 1e-3));
            const float omega = static_cast<float>(c.omega);
            const std::vector<float> a = rg::collide_device(*l, pop, c.s, omega, sfd, 1.0f);
            const std::vector<float> b = rg::collide_device(*l, pop, c.s, omega, nullptr, 1.0f);
            REQUIRE(a.size() == b.size());
            for (std::size_t i = 0; i < a.size(); ++i) {
                ++compared;
                differing += fbits(a[i]) != fbits(b[i]) ? 1u : 0u;
            }
            const std::vector<float> d = rg::collide_device(*l, pop, c.s, omega, sfd, 0.999f);
            bool any = false;
            for (std::size_t i = 0; i < a.size(); ++i) any = any || fbits(a[i]) != fbits(d[i]);
            CHECK_MESSAGE(any, "sigma 0.999 gives the same populations as sigma 1: the bit-identity check cannot fail");
        }
        CHECK_MESSAGE(differing == 0u, std::string(l->name) << ": " << differing << " of " << compared << " populations differ between sigma = 1 with s_fd and without");
    }
}

TEST_CASE("a rest state: collide_device returns +0.0 (bit pattern 0) in every direction, D3Q19 and D2Q9, sigma 1 and 0.9, omega 1.0 and 1.9997, with and without the force path") {
    for (const Lat* l : {&d3q19(), &d2q9()})
        for (const float sigma : {1.0f, 0.9f})
            for (const float omega : {1.0f, 1.9997f})
                for (const bool force_path : {false, true})
                    for (const bool with_sfd : {false, true}) {
                        INFO(l->name << " sigma " << sigma << " omega " << omega << (force_path ? " force path" : " no force") << (with_sfd ? " s_fd zeros" : " s_fd nullptr"));
                        if (!with_sfd && sigma != 1.0f) continue;
                        const std::vector<float> pop(static_cast<std::size_t>(l->q), 0.0f);
                        rg::State s;
                        s.forcing = force_path;
                        const float zeros[6] = {0, 0, 0, 0, 0, 0};
                        const std::vector<float> out = rg::collide_device(*l, pop, s, omega, with_sfd ? zeros : nullptr, sigma);
                        REQUIRE(out.size() == static_cast<std::size_t>(l->q));
                        std::size_t bad = 0;
                        for (const float v : out) bad += fbits(v) != 0u ? 1u : 0u;
                        CHECK_MESSAGE(bad == 0u, bad << " of " << out.size() << " populations are not +0.0");
                    }
    {
        const Lat& l = d3q19();
        std::vector<float> pop(static_cast<std::size_t>(l.q), 0.0f);
        pop[1] = 1e-3f;
        pop[2] = 1e-3f;
        rg::State s;
        const std::vector<float> out = rg::collide_device(l, pop, s, 1.5f, nullptr, 1.0f);
        std::size_t nz = 0;
        for (const float v : out) nz += fbits(v) != 0u ? 1u : 0u;
        CHECK(nz > 0u);
    }
}

TEST_CASE("float twin: collide_device against collide on 10 000 random states, sigma 1 and 0.9, with and without force") {
    Rng rng(14007);
    double worst_ratio = 0.0;
    std::size_t over = 0;
    for (int n = 0; n < 10000; ++n) {
        const Lat& l = d3q19();
        const bool forced = n % 3 != 0;
        const Case c = random_case(rng, l, forced);
        const double sigma = n % 2 == 0 ? 1.0 : 0.9;
        Sym6 sfd{};
        for (double& x : sfd) x = rng.uni(-1e-3, 1e-3);
        const bool use_sfd = sigma != 1.0 || n % 4 == 0;
        const float omega = static_cast<float>(c.omega);
        const std::vector<double> d = rg::collide(l, c.pop, c.s, static_cast<double>(omega), use_sfd ? &sfd : nullptr, sigma);
        const std::vector<float> popf = to_float(c.pop);
        float sf[6];
        for (std::size_t k = 0; k < 6; ++k) sf[k] = static_cast<float>(sfd[k]);
        const std::vector<float> f = rg::collide_device(l, popf, c.s, omega, use_sfd ? sf : nullptr, static_cast<float>(sigma));
        REQUIRE(f.size() == d.size());
        const double bound = 1e-6 * max_abs(c.fneq) + 1e-7;
        for (std::size_t i = 0; i < d.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(f[i]) - d[i]);
            worst_ratio = std::max(worst_ratio, diff / bound);
            over += diff > bound ? 1u : 0u;
        }
    }
    CHECK_MESSAGE(over == 0u, over << " populations outside 1e-6 max|f_neq| + 1e-7; the largest ratio to the bound is " << worst_ratio);
}

TEST_CASE("strain: S = (g + g^T) / 2, exact for quadratics through the stencil rows (wall, node, absent)") {
    Rng rng(14008);
    {
        double g[3][3];
        for (auto& row : g)
            for (double& x : row) x = rng.uni(-1.0, 1.0);
        const Sym6 s = rg::strain(g);
        for (int k = 0; k < 6; ++k) CHECK(std::fabs(s[static_cast<std::size_t>(k)] - 0.5 * (g[kPa[k]][kPb[k]] + g[kPb[k]][kPa[k]])) <= 1e-16);
    }
    const auto node = [](double v1) { return wl::Side{wl::Nb::node, v1, false, 0.0}; };
    const auto node2 = [](double v1, double v2) { return wl::Side{wl::Nb::node, v1, true, v2}; };
    const auto wall = [](double v) { return wl::Side{wl::Nb::wall, v, false, 0.0}; };
    const auto absent = []() { return wl::Side{wl::Nb::absent, 0.0, false, 0.0}; };
    struct Quad {
        double c0, c1, c2;
        double operator()(double x) const { return c0 + c1 * x + c2 * x * x; }
    };
    const auto d = [&](int row, const Quad& q) -> double {
        switch (row) {
            case 0: return wl::ddx(node(q(-1.0)), q(0.0), node(q(1.0)));
            case 1: return wl::ddx(node(q(-1.0)), q(0.0), wall(q(0.5)));
            case 2: return wl::ddx(wall(q(-0.5)), q(0.0), node(q(1.0)));
            case 3: return wl::ddx(wall(q(-0.5)), q(0.0), wall(q(0.5)));
            case 4: return wl::ddx(node2(q(-1.0), q(-2.0)), q(0.0), absent());
            default: return wl::ddx(absent(), q(0.0), node2(q(1.0), q(2.0)));
        }
    };
    double worst = 0.0;
    for (int n = 0; n < 300; ++n) {
        const int row[3] = {rng.index(6), rng.index(6), rng.index(6)};
        double g[3][3], exact[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const Quad q{rng.uni(-1, 1), rng.uni(-1, 1), rng.uni(-1, 1)};
                g[i][j] = d(row[j], q);
                exact[i][j] = q.c1;
            }
        const Sym6 s = rg::strain(g);
        for (int k = 0; k < 6; ++k) worst = std::max(worst, std::fabs(s[static_cast<std::size_t>(k)] - 0.5 * (exact[kPa[k]][kPb[k]] + exact[kPb[k]][kPa[k]])));
    }
    CHECK_MESSAGE(worst <= 1e-13, "largest error of a strain component built from the rows: " << worst);
}
