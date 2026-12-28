#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../../common/m52_plic_rig.hpp"

using namespace turbolbm::test::m52;
using turbolbm::model::fs::plic_d0_analytic;
using turbolbm::model::fs::plic_volume;

namespace {

const turbolbm::test::Npz& oracle() {
    static const turbolbm::test::Npz z(oracle_path());
    return z;
}

constexpr double kFs36Tol = 1e-12;
constexpr double kD0OracleTol = 1e-9;
constexpr double kTargetedDoubleTol = 1e-8;

}

TEST_CASE("host round trip V0 -> d0 -> V0 over the set, 1e-12") {
    const Fs36 s = load_fs36(oracle());
    REQUIRE(s.V0.size() > 15000);
    CHECK(std::count(s.V0.begin(), s.V0.end(), 0.0) > 100);
    CHECK(std::count(s.V0.begin(), s.V0.end(), 0.5) > 100);
    CHECK(std::count(s.V0.begin(), s.V0.end(), 1.0) > 100);
    CHECK(std::count(s.V0.begin(), s.V0.end(), 1e-12) > 100);
    CHECK(std::count(s.V0.begin(), s.V0.end(), 0.5 - 1e-12) > 100);
    std::size_t nonfinite = 0, out_of_range = 0, worst_i = 0;
    double worst = 0.0;
    for (std::size_t i = 0; i < s.V0.size(); ++i) {
        const double d0 = plic_d0_analytic(s.V0[i], s.n[i]);
        if (!std::isfinite(d0)) {
            ++nonfinite;
            continue;
        }
        if (std::abs(d0) > 0.5 * l1_norm(s.n[i]) * (1.0 + 1e-14)) ++out_of_range;
        const double e = volume_error(d0, s.n[i], s.V0[i]);
        if (e > worst) {
            worst = e;
            worst_i = i;
        }
    }
    INFO("worst sample " << worst_i << ": V0 = " << s.V0[worst_i] << ", n = " << s.n[worst_i][0] << " " << s.n[worst_i][1] << " " << s.n[worst_i][2]);
    CHECK(nonfinite == 0);
    CHECK(out_of_range == 0);
    CHECK(worst <= kFs36Tol);
}

TEST_CASE("forward volume against exact rational arithmetic, cases (3) and (4) at n1 = 1e-5 .. 1e-12") {
    const Fwd e = load_fwd(oracle(), "exact");
    REQUIRE(e.V0.size() > 250);
    std::array<double, 4> worst{};
    const double n1s[4] = {1e-5, 1e-7, 1e-9, 1e-12};
    for (std::size_t i = 0; i < e.V0.size(); ++i) {
        const double err = std::abs(plic_volume(e.d0[i], e.n[i]) - e.V0[i]);
        for (std::size_t k = 0; k < 4; ++k)
            if (e.n[i][0] < 2.0 * n1s[k] && e.n[i][0] > 0.5 * n1s[k]) worst[k] = std::max(worst[k], err);
    }
    for (std::size_t k = 0; k < 4; ++k) {
        INFO("n1 = " << n1s[k] << ": max error " << worst[k]);
        CHECK(worst[k] <= 1e-15);
    }
}

TEST_CASE("host analytic inverse equals the numpy oracle") {
    const Fs36 s = load_fs36(oracle());
    double worst = 0.0;
    std::size_t worst_i = 0;
    for (std::size_t i = 0; i < s.V0.size(); ++i) {
        const double e = std::abs(plic_d0_analytic(s.V0[i], s.n[i]) - s.d0[i]);
        if (!(e <= worst)) {
            worst = e;
            worst_i = i;
        }
    }
    INFO("worst sample " << worst_i << " V0 = " << s.V0[worst_i]);
    CHECK(worst <= kD0OracleTol);
}

TEST_CASE("host forward volume of 7.2.1: oracle and numerical integration") {
    const Fwd f = load_fwd(oracle(), "fwd");
    REQUIRE(f.V0.size() == 3000);
    double worst = 0.0;
    for (std::size_t i = 0; i < f.V0.size(); ++i) worst = std::max(worst, std::abs(plic_volume(f.d0[i], f.n[i]) - f.V0[i]));
    CHECK(worst <= kFs36Tol);

    const Fwd g = load_fwd(oracle(), "num");
    REQUIRE(g.V0.size() == 40);
    double worst_num = 0.0;
    for (std::size_t i = 0; i < g.V0.size(); ++i) worst_num = std::max(worst_num, std::abs(plic_volume(g.d0[i], g.n[i]) - g.V0[i]));
    CHECK(worst_num <= 5e-7);
}

TEST_CASE("host forward volume: limits, centre, monotonic in d0, symmetric") {
    std::mt19937_64 rng(520);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int k = 0; k < 200; ++k) {
        Vec3 n = unit({u(rng), u(rng), u(rng)});
        if (k < 6) n = std::array<Vec3, 6>{{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0.6, -0.8}, {0.57735026918962573, 0.57735026918962573, -0.57735026918962573}, {0.70710678118654746, 0.70710678118654746, 0}}}[k];
        const double S = l1_norm(n);
        CHECK(plic_volume(0.0, n) == doctest::Approx(0.5).epsilon(1e-15));
        CHECK(plic_volume(-0.5 * S, n) == 0.0);
        CHECK(plic_volume(0.5 * S, n) == doctest::Approx(1.0).epsilon(1e-15));
        CHECK(plic_volume(-0.5 * S - 0.25, n) == 0.0);
        CHECK(plic_volume(0.5 * S + 0.25, n) == doctest::Approx(1.0).epsilon(1e-15));
        double prev = -1.0;
        bool monotonic = true, odd = true;
        for (int j = 0; j <= 100; ++j) {
            const double d0 = -0.5 * S + S * j / 100.0;
            const double v = plic_volume(d0, n);
            monotonic = monotonic && v >= prev;
            odd = odd && std::abs(plic_volume(d0, n) + plic_volume(-d0, n) - 1.0) <= 1e-14;
            prev = v;
        }
        CHECK(monotonic);
        CHECK(odd);
    }
}

TEST_CASE("host degenerate normals: 1D and 2D closed forms of 7.3.6") {
    const double s2 = std::sqrt(0.5);
    std::mt19937_64 rng(521);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int k = 0; k < 400; ++k) {
        const double V0 = k < 5 ? std::array<double, 5>{0.0, 0.5, 1.0, 1e-12, 1.0 - 1e-12}[k] : u(rng);
        const double V = 0.5 - std::abs(V0 - 0.5);
        const double sgn = V0 > 0.5 ? 1.0 : (V0 < 0.5 ? -1.0 : 0.0);
        CHECK(std::abs(plic_d0_analytic(V0, {0.0, 0.0, 1.0}) - (V0 - 0.5)) <= 1e-15);
        CHECK(std::abs(plic_d0_analytic(V0, {-1.0, 0.0, 0.0}) - (V0 - 0.5)) <= 1e-15);
        const double d = std::sqrt(V);
        CHECK(std::abs(plic_d0_analytic(V0, {0.0, s2, s2}) - sgn * (std::sqrt(2.0) / 2 - d)) <= 1e-14);
        const double d2 = std::sqrt(2 * V * 0.6 * 0.8);
        const double d2f = d2 <= 0.6 ? d2 : V * 0.8 + 0.3;
        CHECK(std::abs(plic_d0_analytic(V0, {0.6, 0.0, -0.8}) - sgn * (0.7 - d2f)) <= 1e-14);
    }
    const double s3 = std::sqrt(1.0 / 3.0), half_S = 1.5 * s3;
    CHECK(plic_d0_analytic(0.5, {s3, s3, s3}) == doctest::Approx(0.0).epsilon(1e-15));
    CHECK(plic_d0_analytic(0.0, {s3, s3, s3}) == doctest::Approx(-half_S).epsilon(1e-14));
    CHECK(plic_d0_analytic(1.0, {s3, s3, s3}) == doctest::Approx(half_S).epsilon(1e-14));
}

TEST_CASE("host analytic inverse depends on |n_i| only and is odd in V0 - 1/2") {
    std::mt19937_64 rng(522);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    for (int k = 0; k < 300; ++k) {
        const Vec3 n = unit({u(rng), u(rng), u(rng)});
        const double V0 = static_cast<double>(rng() >> 44) / 1048576.0;
        const double d = plic_d0_analytic(V0, n);
        CHECK(plic_d0_analytic(1.0 - V0, n) == -d);
        CHECK(plic_d0_analytic(V0, {-n[0], n[1], -n[2]}) == d);
        CHECK(std::abs(plic_d0_analytic(V0, {n[2], n[0], n[1]}) - d) <= 1e-13);
        CHECK(std::abs(plic_d0_analytic(V0, {n[1], n[2], n[0]}) - d) <= 1e-13);
    }
}

TEST_CASE("host analytic on the targeted set of 7.6.7 in double, all five cases, no non-finite") {
    const Tgt t = load_tgt(oracle());
    REQUIRE(t.V0.size() == 15120);
    std::array<std::size_t, 6> per_case{};
    for (const std::int32_t c : t.cas) ++per_case[static_cast<std::size_t>(c)];
    for (std::size_t c = 1; c <= 5; ++c) CHECK(per_case[c] > 500);
    for (const std::int32_t group : {0, 1}) {
        std::size_t nonfinite = 0, count = 0, worst_i = 0;
        double worst = 0.0;
        for (std::size_t i = 0; i < t.V0.size(); ++i) {
            if (t.group[i] != group) continue;
            ++count;
            const Vec3 n = unit(as_double(t.n[i]));
            const double d0 = plic_d0_analytic(static_cast<double>(t.V0[i]), n);
            if (!std::isfinite(d0)) {
                ++nonfinite;
                continue;
            }
            const double e = volume_error(d0, n, static_cast<double>(t.V0[i]));
            if (e > worst) {
                worst = e;
                worst_i = i;
            }
        }
        INFO("group " << group << ", " << count << " samples, worst sample " << worst_i << ", V0 = " << t.V0[worst_i]);
        CHECK(count == (group == 0 ? 8400u : 6720u));
        CHECK(nonfinite == 0);
        CHECK(worst <= kTargetedDoubleTol);
    }
}

TEST_CASE("host analytic: subnormal n1 (2^-130) and n1 = 0 give the volume of the two-dimensional normal") {
    const double tiny[] = {0.0, std::ldexp(1.0, -149), std::ldexp(1.0, -130), std::ldexp(1.0, -127), std::ldexp(1.0, -120)};
    for (const double n1 : tiny) {
        for (const double a2 : {0.1, 0.6, 1.0 / std::sqrt(2.0)}) {
            const double a3 = std::sqrt(1.0 - a2 * a2 - n1 * n1);
            const Vec3 n{n1, a2, a3};
            const double m2 = a2 / l1_norm(n), m3 = a3 / l1_norm(n);
            const double Vthr = m2 / (2 * m3);
            for (const double rel : {0.0, 1e-7, -1e-7, 1e-6, -1e-6}) {
                for (const double V : {Vthr * (1 + rel), 1e-30, 0.25, 0.5 - 1e-12}) {
                    if (!(V > 0.0 && V <= 0.5)) continue;
                    for (const double V0 : {V, 1.0 - V}) {
                        const double d0 = plic_d0_analytic(V0, n);
                        INFO("n1 = " << n1 << " n2 = " << a2 << " V0 = " << V0);
                        CHECK(std::isfinite(d0));
                        CHECK(volume_error(d0, n, V0) <= kTargetedDoubleTol);
                    }
                }
            }
        }
    }
}

TEST_CASE("misprint of [PLIC] eq. 26: the corrected case-(2) condition is used, the printed one fails 13 percent of the set") {
    const Fs36 s = load_fs36(oracle());
    std::size_t printed_fail = 0, prod_fail_on_those = 0, rig_fail = 0;
    for (std::size_t i = 0; i < s.V0.size(); ++i) {
        const double dc = ref_d0(s.V0[i], s.n[i], Variant::corrected);
        if (!(std::abs(dc - s.d0[i]) <= 1e-9) || volume_error(dc, s.n[i], s.V0[i]) > 1e-12) ++rig_fail;
        const double dp = ref_d0(s.V0[i], s.n[i], Variant::printed_eq26);
        if (volume_error(dp, s.n[i], s.V0[i]) > 1e-9) {
            ++printed_fail;
            if (volume_error(plic_d0_analytic(s.V0[i], s.n[i]), s.n[i], s.V0[i]) > 1e-12) ++prod_fail_on_those;
        }
    }
    CHECK(rig_fail == 0);
    CHECK(printed_fail > 1000);
    CHECK(prod_fail_on_those == 0);
}

TEST_CASE("negative control: case (5) without the guard n1 + n2 <= n3 returns volume 1/6 for V0 = 0 on the space diagonal") {
    const double s3 = std::sqrt(1.0 / 3.0);
    const Vec3 diag{s3, s3, s3};
    const double bad = ref_d0(0.0, diag, Variant::no_guard);
    CHECK(volume_error(bad, diag, 0.0) > 0.1);
    CHECK(volume_error(ref_d0(0.0, diag, Variant::corrected), diag, 0.0) <= 1e-12);
    const double d0 = plic_d0_analytic(0.0, diag);
    CHECK(d0 == doctest::Approx(-1.5 * s3).epsilon(1e-14));
    CHECK(volume_error(d0, diag, 0.0) <= 1e-12);
    const double d1 = plic_d0_analytic(1.0, diag);
    CHECK(d1 == doctest::Approx(1.5 * s3).epsilon(1e-14));
    for (const Vec3 n : {Vec3{0.5, 0.5, std::sqrt(0.5)}, Vec3{0.4, 0.5, std::sqrt(1 - 0.41)}, Vec3{0.3, 0.6, std::sqrt(1 - 0.45)}}) {
        const double n1 = std::min({n[0], n[1], n[2]}), n3 = std::max({n[0], n[1], n[2]});
        const double n2 = l1_norm(n) - n1 - n3;
        const double V = 1.0 - (n1 + n2) / (2.0 * n3);
        if (V <= 0.0 || V > 0.5) continue;
        CHECK(volume_error(plic_d0_analytic(V, n), n, V) <= 1e-12);
        CHECK(volume_error(plic_d0_analytic(1.0 - V, n), n, 1.0 - V) <= 1e-12);
    }
}
