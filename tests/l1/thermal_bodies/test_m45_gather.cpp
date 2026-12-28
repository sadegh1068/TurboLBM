#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <span>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "sim/core/activation_gather.hpp"

namespace {

enum Cls : int { F = 0, W = 1, E = 2 };

struct Grid {
    static constexpr std::uint32_t nx = 16, ny = 12;
    std::vector<int> before, after;
    std::vector<float> T, Tin;
    Grid() : before(nx * ny, F), after(nx * ny, F), T(nx * ny), Tin(nx * ny, 0.0f) {
        for (std::size_t n = 0; n < T.size(); ++n) T[n] = 1.0f + 0.37f * static_cast<float>(n % 7) + 0.0113f * static_cast<float>(n);
    }
    static std::size_t at(int x, int y) { return static_cast<std::size_t>(((x % 16) + 16) % 16) + 16 * static_cast<std::size_t>(((y % 12) + 12) % 12); }
    void both(int x, int y, int c) { before[at(x, y)] = after[at(x, y)] = c; }
};

struct Oracle {
    std::vector<std::uint64_t> qt;
    float Ta;
};
Oracle oracle_of(const Grid& g, std::size_t cell, bool count_eq, bool allow_covered, float T_ref) {
    const turbolbm::Lattice& hl = turbolbm::lattice("d2q9");
    const turbolbm::Lattice& tl = turbolbm::lattice("d2q5");
    const int cx = static_cast<int>(cell % 16), cy = static_cast<int>(cell / 16);
    Oracle o;
    float acc = 0.0f;
    for (int k = 1; k < tl.q; ++k) {
        const std::size_t m = Grid::at(cx + tl.c[static_cast<std::size_t>(k)][0], cy + tl.c[static_cast<std::size_t>(k)][1]);
        const bool fluid_both = g.before[m] == F && g.after[m] == F;
        const bool eq_both = g.before[m] == E && g.after[m] == E;
        const bool covered_now = g.before[m] == F && g.after[m] == W;
        if (!(fluid_both || (count_eq && eq_both) || (allow_covered && covered_now))) continue;
        o.qt.push_back(m);
        acc += eq_both ? g.Tin[m] : g.T[m];
    }
    if (!o.qt.empty()) {
        o.Ta = acc / static_cast<float>(o.qt.size());
        return o;
    }
    acc = 0.0f;
    int cnt = 0;
    for (int k = 1; k < hl.q; ++k) {
        const std::size_t m = Grid::at(cx + hl.c[static_cast<std::size_t>(k)][0], cy + hl.c[static_cast<std::size_t>(k)][1]);
        if (g.before[m] == F && g.after[m] == F) {
            acc += g.T[m];
            ++cnt;
        }
    }
    o.Ta = cnt > 0 ? acc / static_cast<float>(cnt) : T_ref;
    return o;
}

template <class AG>
void run_case() {
    Grid g;
    g.before[Grid::at(3, 3)] = W;
    g.both(4, 3, E);
    g.Tin[Grid::at(4, 3)] = 2.25f;
    g.after[Grid::at(3, 4)] = W;
    g.before[Grid::at(8, 3)] = W;
    for (const auto& d : {std::pair<int, int>{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) g.both(8 + d.first, 3 + d.second, W);
    g.before[Grid::at(12, 8)] = W;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            if (dx != 0 || dy != 0) g.both(12 + dx, 8 + dy, W);
    g.before[Grid::at(3, 8)] = W;

    std::vector<std::uint64_t> cells;
    for (std::size_t n = 0; n < g.before.size(); ++n)
        if (g.before[n] != g.after[n]) cells.push_back(n);
    const std::function<bool(std::uint64_t)> fb = [&](std::uint64_t n) { return g.before[n] == F; };
    const std::function<bool(std::uint64_t)> fa = [&](std::uint64_t n) { return g.after[n] == F; };
    const std::function<bool(std::uint64_t)> eb = [&](std::uint64_t n) { return g.before[n] == E; };
    const std::function<bool(std::uint64_t)> ea = [&](std::uint64_t n) { return g.after[n] == E; };
    const AG gather(turbolbm::lattice("d2q9"), turbolbm::lattice("d2q5"), std::array<std::uint32_t, 3>{16, 12, 1}, std::array<bool, 3>{true, true, true}, std::span<const std::uint64_t>(cells), fb, fa, eb, ea);

    const float T_ref = 1.0f;
    CHECK(gather.empty_count() == 1);
    const std::vector<std::uint64_t>& need = gather.needed_T();
    std::vector<float> Tn, Tinn;
    for (const std::uint64_t n : need) {
        Tn.push_back(g.T[n]);
        Tinn.push_back(g.Tin[n]);
    }
    const std::vector<float> Ta = gather.T_a(Tn, Tinn, T_ref);
    REQUIRE(Ta.size() == cells.size());
    std::size_t checked = 0, bad_q = 0, bad_T = 0;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (!gather.uncovered(i)) continue;
        const Oracle o = oracle_of(g, cells[i], true, false, T_ref);
        ++checked;
        bad_q += gather.q_T(i) != o.qt ? 1u : 0u;
        bad_T += std::memcmp(&Ta[i], &o.Ta, sizeof(float)) != 0 ? 1u : 0u;
    }
    CHECK(checked == 4);
    CHECK(bad_q == 0);
    CHECK(bad_T == 0);
    const std::size_t a = Grid::at(3, 3);
    const float good = oracle_of(g, a, true, false, T_ref).Ta;
    CHECK(oracle_of(g, a, false, false, T_ref).Ta != good);
    CHECK(oracle_of(g, a, true, true, T_ref).Ta != good);
    CHECK(oracle_of(g, Grid::at(12, 8), true, false, T_ref).Ta == T_ref);
    CHECK(oracle_of(g, Grid::at(8, 3), true, false, T_ref).qt.empty());
}

template <class AG>
constexpr bool has_thermal_gather = requires(const turbolbm::Lattice& l, std::span<const std::uint64_t> c, const std::function<bool(std::uint64_t)>& f) {
    AG(l, l, std::array<std::uint32_t, 3>{}, std::array<bool, 3>{}, c, f, f, f, f);
};

template <class AG>
void body() {
    if constexpr (has_thermal_gather<AG>) {
        run_case<AG>();
    } else {
        FAIL("turbolbm::sim::ActivationGather has no constructor with the thermal lattice and the prescribed-equilibrium predicates, q_T, needed_T, T_a (interface N4 of tests/l1/thermal_bodies/thermal_body_rig.hpp)");
    }
}

}

TEST_CASE("ActivationGather thermal stencil: Q_T, the prescribed neighbour, the fallback to Q and to T_ref, bit for bit against the host oracle of the documented text") { body<turbolbm::sim::ActivationGather>(); }
