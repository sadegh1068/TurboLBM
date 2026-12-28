#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>

#include "cum_1_rig.hpp"

using namespace turbolbm_cum1;

namespace {

constexpr int kStates = 400;

CVec random_force(Rng& rng) { return {1e-3 * rng.gauss(), 1e-3 * rng.gauss(), 1e-3 * rng.gauss()}; }

}

TEST_CASE("direction map: n(i, j, k) is a permutation of 0..26 and the D3Q27 velocity of n(i, j, k) is (i, j, k)") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q27");
    REQUIRE(lat.q == 27);
    std::array<int, 27> seen{};
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const int n = cm::direction(i, j, k);
                REQUIRE(n >= 0);
                REQUIRE(n < 27);
                ++seen[static_cast<std::size_t>(n)];
                CHECK(lat.c[static_cast<std::size_t>(n)][0] == i);
                CHECK(lat.c[static_cast<std::size_t>(n)][1] == j);
                CHECK(lat.c[static_cast<std::size_t>(n)][2] == k);
                CHECK(std::fabs(lat.w[static_cast<std::size_t>(n)] - weight(i, j, k)) <= 1e-15);
            }
    for (const int s : seen) CHECK(s == 1);
}

TEST_CASE("plain operator (eqs. (42)-(96), rates 3 to 10 at 1): round trip, mass and momentum with a force, product equilibrium fixed point, axis exchange, cyclic permutation and reflection") {
    Rng rng(1);
    double trip = 0.0, mass = 0.0, mom = 0.0, fixed = 0.0, sym = 0.0, feq_change = 0.0;
    const AxisMap maps[3] = {[](int i, int j, int k) { return std::array<int, 3>{j, i, k}; },
                             [](int i, int j, int k) { return std::array<int, 3>{k, i, j}; },
                             [](int i, int j, int k) { return std::array<int, 3>{-i, j, k}; }};
    for (int s = 0; s < kStates; ++s) {
        const CPop g = random_g(rng);
        const CVec F = random_force(rng);
        const CVec u = {0.1 * rng.gauss(), 0.1 * rng.gauss(), 0.1 * rng.gauss()};
        trip = std::max(trip, max_diff(cm::backward(cm::forward(g, u), u), g));
        for (const double w2 : {1.0, 1.6}) {
            const CPop out = cm::collide_plain(g, F, 1.9, w2);
            const M42 a = moments42(g, {0, 0, 0}), b = moments42(out, {0, 0, 0});
            mass = std::max(mass, std::fabs(b.rho - a.rho));
            for (std::size_t c = 0; c < 3; ++c) mom = std::max(mom, std::fabs(b.m[c] - (a.m[c] + F[c])));
            for (const AxisMap& m : maps) sym = std::max(sym, max_diff(cm::collide_plain(carry(g, m), carry(F, m), 1.9, w2), carry(out, m)));
        }
        const double rho = 1.0 + 0.05 * rng.gauss();
        const CVec ue = {0.1 * rng.gauss(), 0.1 * rng.gauss(), 0.1 * rng.gauss()};
        const CPop feq = cm::product_equilibrium(rho, ue);
        fixed = std::max(fixed, max_diff(cm::collide_plain(feq, {0, 0, 0}, 1.9, 1.0), feq));
        const CPop f2 = feq2(rho, ue);
        feq_change = std::max(feq_change, max_diff(cm::collide_plain(f2, {0, 0, 0}, 1.9, 1.0), f2));
    }
    MESSAGE("round trip " << trip << ", mass " << mass << ", momentum - F " << mom << ", product-equilibrium fixed point " << fixed << ", symmetry " << sym << ", change of the CORE-4 equilibrium " << feq_change);
    CHECK(trip <= 1e-14);
    CHECK(mass <= 1e-14);
    CHECK(mom <= 1e-14);
    CHECK(fixed <= 1e-14);
    CHECK(sym <= 1e-14);
    CHECK(feq_change > 1e-4);
}

TEST_CASE("(shifted deviation form) against the plain operator: below 1e-14 in double with and without a force (omega_2 = 1 and 1.6); the float form of the device order within 2e-7") {
    Rng rng(2);
    double d64 = 0.0, d32 = 0.0, scale = 0.0;
    for (int s = 0; s < kStates; ++s) {
        const CPop g = random_g(rng);
        const bool forced = s % 2 == 1;
        const CVec F = forced ? random_force(rng) : CVec{0, 0, 0};
        const M42 m = moments42(g, F);
        const CPop gs = shifted(g);
        const CPop w = weights();
        for (const double w2 : {1.0, 1.6}) {
            const CPop ref = cm::collide_plain(g, F, 1.9, w2);
            const CPop out = cm::collide_shifted<double>(gs, m.rho, m.u, forced ? F.data() : nullptr, 1.9, w2);
            std::array<float, 27> gf{};
            for (std::size_t n = 0; n < 27; ++n) gf[n] = static_cast<float>(gs[n]);
            const std::array<float, 3> uf = {static_cast<float>(m.u[0]), static_cast<float>(m.u[1]), static_cast<float>(m.u[2])};
            const std::array<float, 3> Ff = {static_cast<float>(F[0]), static_cast<float>(F[1]), static_cast<float>(F[2])};
            const std::array<float, 27> of = cm::collide_shifted<float>(gf, static_cast<float>(m.rho), uf, forced ? Ff.data() : nullptr, 1.9f, static_cast<float>(w2));
            for (std::size_t n = 0; n < 27; ++n) {
                d64 = std::max(d64, std::fabs(out[n] + w[n] - ref[n]));
                d32 = std::max(d32, std::fabs(static_cast<double>(of[n]) + w[n] - ref[n]));
                scale = std::max(scale, std::fabs(ref[n] - g[n]));
            }
        }
    }
    MESSAGE("section 6 against the plain operator: double " << d64 << ", float " << d32 << " (largest change f* - f " << scale << ")");
    CHECK(d64 <= 1e-14);
    CHECK(d32 <= 2e-7);
}

TEST_CASE("rest state (): f-bar = 0, rho = 1, u = 0: every output +0 in float and double, with the force fragment (F = 0) and without") {
    const std::array<float, 27> zf{};
    const std::array<float, 3> u0f{};
    const float F0f[3] = {0.0f, 0.0f, 0.0f};
    for (const float w1 : {1.9f, 1.0f, 0.6f})
        for (const float w2 : {1.0f, 1.6f}) {
            const std::array<float, 27> a = cm::collide_shifted<float>(zf, 1.0f, u0f, nullptr, w1, w2);
            const std::array<float, 27> b = cm::collide_shifted<float>(zf, 1.0f, u0f, F0f, w1, w2);
            for (std::size_t n = 0; n < 27; ++n) {
                CHECK(std::bit_cast<std::uint32_t>(a[n]) == 0u);
                CHECK(std::bit_cast<std::uint32_t>(b[n]) == 0u);
            }
            const std::array<double, 27> c = cm::collide_shifted<double>(CPop{}, 1.0, CVec{}, nullptr, w1, w2);
            for (const double x : c) CHECK(std::bit_cast<std::uint64_t>(x) == 0u);
        }
}

TEST_CASE("the second-order deviations a equal Pi-tilde (sum c c (f - f_eq) + (u F + F u) / 2, f_eq)") {
    Rng rng(3);
    double d = 0.0, scale = 0.0;
    constexpr int pa[6] = {0, 1, 2, 0, 0, 1}, pb[6] = {0, 1, 2, 1, 2, 2};
    for (int s = 0; s < kStates; ++s) {
        const CPop g = random_g(rng);
        const CVec F = random_force(rng);
        const M42 m = moments42(g, F);
        const std::array<double, 6> a = cm::second_order(shifted(g), m.u);
        const CPop feq = feq2(m.rho, m.u);
        for (int c = 0; c < 6; ++c) {
            double pi = 0.0;
            for (int i = -1; i <= 1; ++i)
                for (int j = -1; j <= 1; ++j)
                    for (int k = -1; k <= 1; ++k) {
                        const int v[3] = {i, j, k};
                        const std::size_t n = static_cast<std::size_t>(cm::direction(i, j, k));
                        pi += v[pa[c]] * v[pb[c]] * (g[n] - feq[n]);
                    }
            pi += 0.5 * (m.u[static_cast<std::size_t>(pa[c])] * F[static_cast<std::size_t>(pb[c])] + F[static_cast<std::size_t>(pa[c])] * m.u[static_cast<std::size_t>(pb[c])]);
            d = std::max(d, std::fabs(a[static_cast<std::size_t>(c)] - pi));
            scale = std::max(scale, std::fabs(pi));
        }
    }
    MESSAGE("|a - Pi-tilde| " << d << " (max |Pi-tilde| " << scale << ")");
    CHECK(scale > 1e-3);
    CHECK(d <= 1e-14);
}

TEST_CASE("prescribed cell: with rho and u not the moments of the populations (mismatch 1e-4) the output mass is sum f-bar and the output momentum (1 + sum f-bar) u_b; f* moves by at most about the mismatch") {
    Rng rng(4);
    double mass64 = 0.0, mom64 = 0.0, mass32 = 0.0, mom32 = 0.0, move = 0.0;
    for (int s = 0; s < kStates; ++s) {
        const CPop g = random_g(rng);
        const M42 m = moments42(g, {0, 0, 0});
        const CPop gs = shifted(g);
        double sum = 0.0;
        for (const double x : gs) sum += x;
        const double rb = m.rho * (1.0 + 1e-4 * rng.gauss());
        const CVec ub = {m.u[0] + 1e-4 * rng.gauss(), m.u[1] + 1e-4 * rng.gauss(), m.u[2] + 1e-4 * rng.gauss()};
        const CPop out = cm::collide_shifted<double>(gs, rb, ub, nullptr, 1.9, 1.0);
        const CPop own = cm::collide_shifted<double>(gs, m.rho, m.u, nullptr, 1.9, 1.0);
        const M42 o = moments42(out, {0, 0, 0});
        mass64 = std::max(mass64, std::fabs(o.rho - sum));
        for (std::size_t c = 0; c < 3; ++c) mom64 = std::max(mom64, std::fabs(o.m[c] - (1.0 + sum) * ub[c]));
        move = std::max(move, max_diff(out, own));
        std::array<float, 27> gf{};
        for (std::size_t n = 0; n < 27; ++n) gf[n] = static_cast<float>(gs[n]);
        const std::array<float, 3> uf = {static_cast<float>(ub[0]), static_cast<float>(ub[1]), static_cast<float>(ub[2])};
        const std::array<float, 27> of = cm::collide_shifted<float>(gf, static_cast<float>(rb), uf, nullptr, 1.9f, 1.0f);
        CPop od{};
        for (std::size_t n = 0; n < 27; ++n) od[n] = of[n];
        const M42 o32 = moments42(od, {0, 0, 0});
        double sumf = 0.0;
        for (const float x : gf) sumf += x;
        mass32 = std::max(mass32, std::fabs(o32.rho - sumf));
        for (std::size_t c = 0; c < 3; ++c) mom32 = std::max(mom32, std::fabs(o32.m[c] - (1.0 + sumf) * uf[c]));
    }
    MESSAGE("mass " << mass64 << " / " << mass32 << ", momentum " << mom64 << " / " << mom32 << " (double / float), largest change against the populations' own moments " << move);
    CHECK(mass64 <= 1e-14);
    CHECK(mom64 <= 1e-14);
    CHECK(mass32 <= 1e-6);
    CHECK(mom32 <= 1e-6);
    CHECK(move <= 2e-4);
}

TEST_CASE("the reduction to D3Q19: empty corners, the weights of D3Q19, the 19 moments unchanged; the collision conserves mass, adds the force to the momentum, and its second-order moments are those of D3Q27") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const CPop w = weights(), wp = cm::prune(w);
    for (std::size_t k = 0; k < 27; ++k) CHECK(std::fabs(wp[k] - (k < 19 ? lat.w[k] : 0.0)) <= 1e-15);
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const auto n = static_cast<std::size_t>(cm::direction(i, j, k));
                CHECK((i * j * k != 0) == (n >= 19));
                if (n < 19) CHECK((lat.c[n][0] == i && lat.c[n][1] == j && lat.c[n][2] == k));
            }
    const auto moment = [](const CPop& f, int a, int b, int c) {
        double m = 0.0;
        for (int i = -1; i <= 1; ++i)
            for (int j = -1; j <= 1; ++j)
                for (int k = -1; k <= 1; ++k) m += f[static_cast<std::size_t>(cm::direction(i, j, k))] * std::pow(i, a) * std::pow(j, b) * std::pow(k, c);
        return m;
    };
    Rng rng(3);
    double moments = 0.0, mass = 0.0, mom = 0.0, plain = 0.0, f32 = 0.0, change = 0.0;
    for (int s = 0; s < kStates; ++s) {
        const CPop g = cm::prune(random_g(rng));
        const CVec F = random_force(rng);
        const CPop full = cm::collide_plain(g, F, 1.9, 0.7), out = cm::prune(full);
        int n = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                for (int c = 0; c < 3; ++c) {
                    if (a * b * c != 0) continue;
                    ++n;
                    moments = std::max(moments, std::fabs(moment(out, a, b, c) - moment(full, a, b, c)));
                }
        CHECK(n == 19);
        mass = std::max(mass, std::fabs(moment(out, 0, 0, 0) - moment(g, 0, 0, 0)));
        mom = std::max({mom, std::fabs(moment(out, 1, 0, 0) - moment(g, 1, 0, 0) - F[0]), std::fabs(moment(out, 0, 1, 0) - moment(g, 0, 1, 0) - F[1]), std::fabs(moment(out, 0, 0, 1) - moment(g, 0, 0, 1) - F[2])});
        const double rho = moment(g, 0, 0, 0);
        const CVec u = {(moment(g, 1, 0, 0) + F[0] / 2) / rho, (moment(g, 0, 1, 0) + F[1] / 2) / rho, (moment(g, 0, 0, 1) + F[2] / 2) / rho};
        CPop gs{};
        std::array<float, 27> gf{};
        for (std::size_t k = 0; k < 19; ++k) gs[k] = g[k] - lat.w[k];
        for (std::size_t k = 0; k < 19; ++k) gf[k] = static_cast<float>(gs[k]);
        const CPop d = cm::collide_shifted_q19<double>(gs, rho, u, F.data(), 1.9, 0.7);
        const std::array<float, 3> uf = {static_cast<float>(u[0]), static_cast<float>(u[1]), static_cast<float>(u[2])}, Ff = {static_cast<float>(F[0]), static_cast<float>(F[1]), static_cast<float>(F[2])};
        const std::array<float, 27> e = cm::collide_shifted_q19<float>(gf, static_cast<float>(rho), uf, Ff.data(), 1.9f, 0.7f);
        for (std::size_t k = 0; k < 19; ++k) {
            plain = std::max(plain, std::fabs(d[k] + lat.w[k] - out[k]));
            f32 = std::max(f32, std::fabs(static_cast<double>(e[k]) + lat.w[k] - out[k]));
            change = std::max(change, std::fabs(out[k] - g[k]));
        }
        for (std::size_t k = 19; k < 27; ++k) CHECK((out[k] == 0.0 && d[k] == 0.0 && e[k] == 0.0f));
    }
    MESSAGE("19 moments " << moments << ", mass " << mass << ", momentum - F " << mom << ", shifted form against the plain operator: double " << plain << ", float " << f32 << " (largest change " << change << ")");
    CHECK(moments < 1e-14);
    CHECK(mass < 1e-14);
    CHECK(mom < 1e-14);
    CHECK(plain < 1e-14);
    CHECK(f32 < 5e-7);
    CHECK(change > 1e-3);
    const std::array<float, 27> z = cm::collide_shifted_q19<float>({}, 1.0f, {0.0f, 0.0f, 0.0f}, nullptr, 1.9f, 1.0f);
    for (const float x : z) CHECK((x == 0.0f && !std::signbit(x)));
}
