#include <doctest/doctest.h>

#include <algorithm>
#include <numeric>
#include <random>

#include "scatter_reference.hpp"

using namespace turbolbm_m56;

namespace {

constexpr int kL = 10;
constexpr int kSteps = 12;

std::vector<std::size_t> permutation(std::size_t n, std::uint64_t seed) {
    std::vector<std::size_t> v(n);
    std::iota(v.begin(), v.end(), std::size_t{0});
    Rng r(seed);
    for (std::size_t i = n; i > 1; --i) std::swap(v[i - 1], v[r.below(i)]);
    return v;
}

struct Tally {
    std::size_t changes = 0, gi = 0;
};

std::size_t changed(const std::vector<Fl>& a, const std::vector<Fl>& b) {
    std::size_t c = 0;
    for (std::size_t i = 0; i < a.size(); ++i) c += a[i] != b[i] ? 1u : 0u;
    return c;
}

}

TEST_CASE("the host boxes are not vacuous: type changes, GI cells occur; the invariants and the census hold after every step; the drift of M_tot is at round-off (provisional sanity bound 1e-4)") {
    Tally all;
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        Box b = make_box(kL, seed);
        REQUIRE(inv1_violations(b) == 0);
        Tally t;
        double drift = 0.0;
        const double m0 = m_tot(b);
        for (int st = 0; st < kSteps; ++st) {
            const std::vector<Fl> before = b.flag;
            p1(b, make_step_data(b, seed, st));
            p2(b);
            for (const Fl f : b.flag) t.gi += f == Fl::GI ? 1u : 0u;
            p3(b);
            p4(b);
            {
                std::size_t bad = 0;
                for (std::size_t n = 0; n < b.N; ++n) {
                    std::uint32_t c = 0;
                    for (std::size_t q = 0; q < 18; ++q) c += (b.flag[b.nb[n][q]] == Fl::F || b.flag[b.nb[n][q]] == Fl::I) ? 1u : 0u;
                    bad += c != b.cnt[n] ? 1u : 0u;
                }
                CHECK_MESSAGE(bad == 0, "step " << st << ": the recount from phase differs from the count of P4' in " << bad << " cells");
            }
            t.changes += changed(before, b.flag);
            CHECK(inv1_violations(b) == 0);
            (void)census(b);
            drift = std::max(drift, std::fabs(m_tot(b) - m0) / m0);
        }
        INFO("seed " << seed << ": type changes " << t.changes << ", GI cells " << t.gi << ", max relative drift of M_tot " << drift);
        CHECK(t.changes >= 300);
        CHECK(t.gi >= 100);
        CHECK(drift < 1e-4);
        all.changes += t.changes;
        all.gi += t.gi;
    }
    MESSAGE("three boxes, " << kSteps << " steps: " << all.changes << " type changes, " << all.gi << " GI cell-steps");
}

TEST_CASE("the live gather emulation of P2', P3', P4' in random cell orders (one live state, a cell sees the writes of the cells before it) equals the scatter form of the published sequence bit for bit") {
    std::size_t runs = 0, equal = 0;
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        for (std::uint64_t order = 0; order < 3; ++order) {
            Box ref = make_box(kL, seed);
            Box liv = ref;
            bool ok = true;
            for (int st = 0; st < kSteps; ++st) {
                p1(ref, make_step_data(ref, seed, st));
                liv = ref;
                p2(ref);
                p3(ref);
                p4(ref);
                Live l = live_of(liv);
                for (const std::size_t n : permutation(liv.N, 31 * seed + 7 * order + st)) live_p2(l, liv, n);
                for (const std::size_t n : permutation(liv.N, 37 * seed + 11 * order + st)) live_p3(l, liv, n);
                for (const std::size_t n : permutation(liv.N, 41 * seed + 13 * order + st)) live_p4(l, liv, n);
                for (std::size_t n = 0; n < liv.N; ++n) liv.flag[n] = fl_of(l.ph[n], l.mk[n]);
                ok = ok && same_state(ref, liv);
                liv = ref;
            }
            ++runs;
            equal += ok ? 1u : 0u;
        }
    }
    CHECK_MESSAGE(equal == runs, equal << " of " << runs << " runs equal to the scatter form");
}

TEST_CASE("negative control of the bit-identity: the scatter form with receivers F, I, IF only (no GI) differs from the full receiver set in every box") {
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        Box full = make_box(kL, seed), ctl = full;
        std::size_t differing_steps = 0;
        for (int st = 0; st < kSteps; ++st) {
            p1(full, make_step_data(full, seed, st));
            ctl = full;
            p2(full);
            p3(full);
            p4(full, true);
            p2(ctl);
            p3(ctl);
            p4(ctl, false);
            differing_steps += same_state(full, ctl) ? 0u : 1u;
            ctl = full;
        }
        CHECK_MESSAGE(differing_steps >= 3, "seed " << seed << ": the control differs in " << differing_steps << " of " << kSteps << " steps (PROVISIONAL: at least 3)");
    }
}

TEST_CASE("negative control of the order independence: P3' fused with P4' (cell by cell, a finalised GI cell is a qualifying neighbour of the next one) differs from the published sequence in most steps") {
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        Box ref = make_box(kL, seed), liv = ref;
        std::size_t differing_steps = 0, steps_with_gi = 0;
        for (int st = 0; st < kSteps; ++st) {
            p1(ref, make_step_data(ref, seed, st));
            liv = ref;
            p2(ref);
            const bool has_gi = std::any_of(ref.flag.begin(), ref.flag.end(), [](Fl f) { return f == Fl::GI; });
            p3(ref);
            p4(ref);
            Live l = live_of(liv);
            for (std::size_t n = 0; n < liv.N; ++n) live_p2(l, liv, n);
            for (const std::size_t n : permutation(liv.N, 53 * seed + st)) {
                live_p3(l, liv, n);
                live_p4(l, liv, n);
            }
            for (std::size_t n = 0; n < liv.N; ++n) liv.flag[n] = fl_of(l.ph[n], l.mk[n]);
            if (has_gi) {
                ++steps_with_gi;
                differing_steps += same_state(ref, liv) ? 0u : 1u;
            }
        }
        CHECK_MESSAGE(differing_steps >= 2, "seed " << seed << ": the fused variant differs in " << differing_steps << " of " << steps_with_gi << " steps with GI cells (PROVISIONAL: at least 2; numpy: 6 of 6 runs)");
    }
}

TEST_CASE("negative control of the invariant check: a box with one F cell next to a G cell is reported by inv1_violations, the census refuses a transitional type") {
    Box b = make_box(kL, 100);
    REQUIRE(inv1_violations(b) == 0);
    std::size_t f = b.N, g = b.N;
    for (std::size_t n = 0; n < b.N && f == b.N; ++n)
        if (b.flag[n] == Fl::F) f = n;
    REQUIRE(f < b.N);
    g = b.nb[f][0];
    b.flag[g] = Fl::G;
    CHECK(inv1_violations(b) >= 1);
    b.flag[g] = Fl::IF;
    CHECK_THROWS(census(b));
}
