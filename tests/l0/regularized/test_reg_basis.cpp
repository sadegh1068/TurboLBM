#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "base/error.hpp"
#include "rgl_1_rig.hpp"

using namespace turbolbm_rgl1;

namespace {

double combo(const Lat& l, int i, int pair, int sign) {
    return H3c(l, i, kPairP[pair].a, kPairP[pair].b, kPairP[pair].g) + sign * H3c(l, i, kPairQ[pair].a, kPairQ[pair].b, kPairQ[pair].g);
}

double inner(const Lat& l, const std::function<double(int)>& f, const std::function<double(int)>& g) {
    double s = 0.0;
    for (int i = 0; i < l.q; ++i) s += W(l, i) * f(i) * g(i);
    return s;
}

}

TEST_CASE("D3Q19 third-order basis: six combinations orthogonal to orders 0 to 2 and to each other, norms 2 cs^6 and 6 cs^6, H_xyz and H_xxx vanish, a single H_xxy is not orthogonal to H_yzz") {
    const Lat& l = d3q19();
    REQUIRE(l.q == 19);
    double worst_inner = 0.0;
    for (int p = 0; p < 3; ++p)
        for (const int sg : {+1, -1}) {
            const auto h = [&](int i) { return combo(l, i, p, sg); };
            INFO("pair " << p << (sg > 0 ? " sum" : " difference"));
            worst_inner = std::max(worst_inner, std::fabs(inner(l, h, [](int) { return 1.0; })));
            for (int a = 0; a < 3; ++a) worst_inner = std::max(worst_inner, std::fabs(inner(l, h, [&](int i) { return cc(l, i, a); })));
            for (int k = 0; k < 6; ++k) worst_inner = std::max(worst_inner, std::fabs(inner(l, h, [&](int i) { return H2c(l, i, kPa[k], kPb[k]); })));
            const double norm = inner(l, h, h);
            const double want = (sg > 0 ? 2.0 : 6.0) * kCs6;
            CHECK_MESSAGE(std::fabs(norm - want) <= 1e-15 * want, "norm " << norm << " against " << want);
        }
    for (int p = 0; p < 3; ++p)
        for (const int sg : {+1, -1})
            for (int p2 = 0; p2 < 3; ++p2)
                for (const int sg2 : {+1, -1}) {
                    if (p == p2 && sg == sg2) continue;
                    worst_inner = std::max(worst_inner, std::fabs(inner(l, [&](int i) { return combo(l, i, p, sg); }, [&](int i) { return combo(l, i, p2, sg2); })));
                }
    CHECK_MESSAGE(worst_inner <= 1e-15, "largest inner product of a combination with orders 0 to 2 or another combination: " << worst_inner);

    for (int i = 0; i < l.q; ++i) {
        INFO("direction " << i);
        CHECK(H3c(l, i, 0, 1, 2) == 0.0);
        CHECK(H3c(l, i, 0, 0, 0) == 0.0);
        CHECK(H3c(l, i, 1, 1, 1) == 0.0);
        CHECK(H3c(l, i, 2, 2, 2) == 0.0);
    }
    const double xy = inner(l, [&](int i) { return H3c(l, i, 0, 0, 1); }, [&](int i) { return H3c(l, i, 1, 2, 2); });
    CHECK_MESSAGE(std::fabs(xy + kCs6) <= 1e-15, "sum_i w_i H_xxy H_yzz = " << xy << " against -cs^6 = " << -kCs6);
}

TEST_CASE("D2Q9: H_xxy and H_xyy are orthogonal to orders 0 to 2 and to each other, norms 2 cs^6") {
    const Lat& l = d2q9();
    REQUIRE(l.q == 9);
    const std::function<double(int)> hs[2] = {[&](int i) { return H3c(l, i, 0, 0, 1); }, [&](int i) { return H3c(l, i, 0, 1, 1); }};
    double worst = 0.0;
    for (const auto& h : hs) {
        worst = std::max(worst, std::fabs(inner(l, h, [](int) { return 1.0; })));
        for (int a = 0; a < 2; ++a) worst = std::max(worst, std::fabs(inner(l, h, [&](int i) { return cc(l, i, a); })));
        for (int k = 0; k < 6; ++k)
            if (kPa[k] < 2 && kPb[k] < 2) worst = std::max(worst, std::fabs(inner(l, h, [&](int i) { return H2c(l, i, kPa[k], kPb[k]); })));
        CHECK_MESSAGE(std::fabs(inner(l, h, h) - 2.0 * kCs6) <= 1e-15 * 2.0 * kCs6, "norm " << inner(l, h, h) << " against " << 2.0 * kCs6);
    }
    worst = std::max(worst, std::fabs(inner(l, hs[0], hs[1])));
    CHECK_MESSAGE(worst <= 1e-15, "largest inner product: " << worst);
}

TEST_CASE("recursion: third() equals an independent evaluation from the full tensor a3; the projections return coefficient times norm; moments 0 to 2 are unchanged; other lattices throw") {
    const Lat& l = d3q19();
    Rng rng(14002);
    double worst_coef = 0.0, worst_proj = 0.0, worst_mom = 0.0;
    for (int n = 0; n < 1000; ++n) {
        Sym6 a2;
        for (double& x : a2) x = rng.uni(-1e-2, 1e-2);
        Vec3 u{};
        for (double& x : u) x = rng.uni(-0.1, 0.1);
        const std::vector<double> got = rg::third(l, a2, u);
        const std::vector<double> want = coefficients_d3q19(a2, u);
        REQUIRE(got.size() == 6u);
        for (std::size_t k = 0; k < 6; ++k) worst_coef = std::max(worst_coef, std::fabs(got[k] - want[k]));

        std::vector<double> f3(static_cast<std::size_t>(l.q), 0.0);
        for (int i = 0; i < l.q; ++i)
            for (int p = 0; p < 3; ++p) {
                const double hs = combo(l, i, p, +1), hd = combo(l, i, p, -1);
                f3[static_cast<std::size_t>(i)] += W(l, i) * (hs * got[static_cast<std::size_t>(2 * p)] + hd * got[static_cast<std::size_t>(2 * p + 1)]);
            }
        for (int p = 0; p < 3; ++p)
            for (const int sg : {+1, -1}) {
                double proj = 0.0;
                for (int i = 0; i < l.q; ++i) proj += f3[static_cast<std::size_t>(i)] * combo(l, i, p, sg);
                const double norm = (sg > 0 ? 2.0 : 6.0) * kCs6;
                worst_proj = std::max(worst_proj, std::fabs(proj - got[static_cast<std::size_t>(2 * p + (sg > 0 ? 0 : 1))] * norm));
            }
        const Mom m = moments_of(l, f3);
        worst_mom = std::max(worst_mom, std::fabs(m.rho - 1.0));
        for (const double x : m.j) worst_mom = std::max(worst_mom, std::fabs(x));
        for (const double x : m.pi) worst_mom = std::max(worst_mom, std::fabs(x));
    }
    CHECK_MESSAGE(worst_coef <= 1e-15, "largest |third - independent tensor evaluation|: " << worst_coef);
    CHECK_MESSAGE(worst_proj <= 1e-14, "largest |projection - coefficient x norm|: " << worst_proj);
    CHECK_MESSAGE(worst_mom <= 1e-16, "largest moment of order 0 to 2 of the third-order part: " << worst_mom);

    for (int n = 0; n < 200; ++n) {
        Sym6 a2;
        for (double& x : a2) x = rng.uni(-1e-2, 1e-2);
        Vec3 u{rng.uni(-0.1, 0.1), rng.uni(-0.1, 0.1), 0.0};
        const std::vector<double> got = rg::third(d2q9(), a2, u), want = coefficients_d2q9(a2, u);
        REQUIRE(got.size() == 2u);
        CHECK(std::fabs(got[0] - want[0]) <= 1e-15);
        CHECK(std::fabs(got[1] - want[1]) <= 1e-15);
    }
    for (const char* name : {"d3q15", "d3q27"}) {
        INFO(name);
        CHECK_THROWS_AS((void)rg::third(turbolbm::lattice(name), Sym6{}, Vec3{}), turbolbm::Error);
    }
}
