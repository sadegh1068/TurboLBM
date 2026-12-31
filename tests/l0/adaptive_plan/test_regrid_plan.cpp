#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "sim/refine/regrid_plan.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

using Signals = std::vector<std::map<std::uint32_t, rf::BlockSignal>>;
using Ids = std::vector<std::uint32_t>;

std::vector<rf::Signals> flat(const Signals& signals) {   // as plan_regrid takes them
    std::vector<rf::Signals> v;
    for (const auto& level : signals) v.emplace_back(level.begin(), level.end());
    return v;
}

constexpr std::uint32_t self = 1u << 13;

constexpr std::uint32_t toward(int dx, int dy, int dz = 0) { return 1u << ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1)); }

rf::BlockSignal sig(float max, std::uint32_t hi, std::uint32_t lo) {
    rf::BlockSignal s;
    s.max = max;
    s.reach_hi = hi;
    s.reach_lo = lo;
    return s;
}
rf::BlockSignal hot(float max, std::uint32_t mask = self) { return sig(max, mask, mask); }

// Blocks of 4 cells; nx, ny, nz are candidates of level 1.
rf::PlanSpec make(int dim, std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, std::uint32_t levels, bool periodic = false, std::uint32_t capacity = 100000) {
    rf::PlanSpec s;
    s.dim = dim;
    s.block = 4;
    s.root = {4 * nx, 4 * ny, dim == 3 ? 4 * nz : 1};
    s.periodic = {periodic, periodic, periodic};
    s.levels = levels;
    s.capacity.assign(levels, capacity);
    return s;
}

std::uint32_t id_of(const rf::PlanSpec& s, std::uint32_t level, std::uint32_t i, std::uint32_t j, std::uint32_t k = 0) {
    const auto n = s.candidates(level);
    return i + n[0] * (j + n[1] * k);
}

Ids ids(const rf::LevelPlan& p) {
    Ids v;
    for (const auto& t : p.tiles) v.push_back(t.first);
    return v;
}

Ids sorted(Ids v) {
    std::sort(v.begin(), v.end());
    return v;
}

// ---- The slow reference. What it takes for granted:
//  - a wanted active tile counts as held; the count of idle evaluations goes on while a tile is on only for a child;
//  - a block without its own signal has the maximum 0;
//  - only blocks that the sensor wants count as blocked, through any chain of parents;
//  - a request (held, then wanted, then in its dwell time; by maximum, level, id) gets slots for itself and all missing ancestors, or none;
//  - a refused wanted block counts as dropped; so does a missing ancestor of a refused held or wanted block when its level was too full for the request, or when one of its own parents counts.
struct Reference {
    const rf::PlanSpec& s;
    const std::vector<rf::ActiveTiles>& active;
    const Signals& signals;

    using C3 = std::array<int, 3>;
    C3 size(std::uint32_t l) const {
        C3 n{1, 1, 1};
        for (int a = 0; a < s.dim; ++a) n[a] = static_cast<int>(s.root[a] / s.block) << (l - 1);
        return n;
    }
    std::uint32_t count(std::uint32_t l) const {
        const C3 n = size(l);
        return static_cast<std::uint32_t>(n[0] * n[1] * n[2]);
    }
    C3 coord(std::uint32_t l, std::uint32_t id) const {
        const C3 n = size(l);
        const int i = static_cast<int>(id);
        return {i % n[0], (i / n[0]) % n[1], i / (n[0] * n[1])};
    }
    // Gathers: does the block or a neighbour point here?
    bool reached(std::uint32_t l, std::uint32_t id, bool hi) const {
        const C3 n = size(l), c = coord(l, id);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    if (s.dim == 2 && dz != 0) continue;
                    C3 b{c[0] + dx, c[1] + dy, c[2] + dz};
                    bool exists = true;
                    for (int a = 0; a < s.dim; ++a) {
                        if (s.periodic[a]) b[a] = (b[a] + n[a]) % n[a];
                        else if (b[a] < 0 || b[a] >= n[a]) exists = false;
                    }
                    if (!exists) continue;
                    const auto it = signals[l - 1].find(static_cast<std::uint32_t>(b[0] + n[0] * (b[1] + n[1] * b[2])));
                    if (it != signals[l - 1].end() && ((hi ? it->second.reach_hi : it->second.reach_lo) & toward(-dx, -dy, -dz)) != 0) return true;
                }
        return false;
    }
    // The tiles of level l - 1 under the block of candidate id of level l, grown by 2 cells: cell by cell on every axis.
    std::set<std::uint32_t> parents(std::uint32_t l, std::uint32_t id) const {
        if (l == 1) return {};
        const C3 c = coord(l, id), fine = size(l), coarse = size(l - 1);
        const int b = static_cast<int>(s.block);
        std::array<std::set<int>, 3> on{std::set<int>{0}, std::set<int>{0}, std::set<int>{0}};
        for (int a = 0; a < s.dim; ++a) {
            on[a].clear();
            const int cells = b * fine[a];
            for (int x = c[a] * b - 2; x < (c[a] + 1) * b + 2; ++x) {
                if (!s.periodic[a] && (x < 0 || x >= cells)) continue;
                on[a].insert((x + cells) % cells / (2 * b));
            }
        }
        std::set<std::uint32_t> out;
        for (const int z : on[2])
            for (const int y : on[1])
                for (const int x : on[0]) out.insert(static_cast<std::uint32_t>(x + coarse[0] * (y + coarse[1] * z)));
        return out;
    }
    bool eligible(std::uint32_t l, std::uint32_t id) const { return s.eligible.size() < l || s.eligible[l - 1].empty() || s.eligible[l - 1][id] != 0; }
    bool can_exist(std::uint32_t l, std::uint32_t id) const {
        if (!eligible(l, id)) return false;
        for (const std::uint32_t p : parents(l, id))
            if (!can_exist(l - 1, p)) return false;
        return true;
    }

    using Set = std::set<std::pair<std::uint32_t, std::uint32_t>>;   // (level, id)

    // The block and everything below it that nesting asks for, on or not.
    Set family(std::uint32_t l, std::uint32_t id) const {
        Set out{{l, id}};
        for (const std::uint32_t p : parents(l, id)) out.merge(family(l - 1, p));
        return out;
    }
    static Set missing(const Set& on, const Set& family) {
        Set out;
        for (const auto& t : family)
            if (on.count(t) == 0) out.insert(t);
        return out;
    }
    static std::size_t on_level(const Set& set, std::uint32_t l) {
        return static_cast<std::size_t>(std::count_if(set.begin(), set.end(), [&](const auto& t) { return t.first == l; }));
    }
    bool short_of_slots(const Set& on, const Set& add, std::uint32_t l) const { return on_level(add, l) > 0 && on_level(on, l) + on_level(add, l) > s.capacity[l - 1]; }
    bool room(const Set& on, const Set& add) const {
        for (std::uint32_t l = 1; l <= s.levels; ++l)
            if (short_of_slots(on, add, l)) return false;
        return true;
    }

    std::vector<rf::LevelPlan> plan() const {
        struct Ask {
            int turn;   // 0 held, 1 wanted, 2 in its dwell time
            bool wanted;
            float value;
        };
        std::map<std::pair<std::uint32_t, std::uint32_t>, Ask> asks;   // ordered by level, then id
        std::vector<rf::LevelPlan> out(s.levels);
        const auto idle = [&](std::uint32_t l, std::uint32_t id) {
            const auto t = active[l - 1].find(id);
            return t == active[l - 1].end() || reached(l, id, true) || reached(l, id, false) ? 0u : t->second + 1;
        };
        for (std::uint32_t l = 1; l <= s.levels; ++l)
            for (std::uint32_t id = 0; id < count(l); ++id) {
                const bool used = active[l - 1].count(id) != 0, wanted = reached(l, id, true);
                if (!used && !wanted) continue;
                const int turn = !used ? 1 : idle(l, id) == 0 ? 0 : 2;
                if (turn == 2 && idle(l, id) >= s.dwell) continue;
                const auto m = signals[l - 1].find(id);
                if (can_exist(l, id)) asks[{l, id}] = {turn, wanted, m == signals[l - 1].end() ? 0.0f : m->second.max};
                else if (wanted) ++out[l - 1].blocked;
            }
        Set on, dropped;
        while (!asks.empty()) {
            auto best = asks.begin();
            for (auto it = asks.begin(); it != asks.end(); ++it)
                if (it->second.turn < best->second.turn || (it->second.turn == best->second.turn && it->second.value > best->second.value)) best = it;
            const auto tile = best->first;
            const Ask ask = best->second;
            asks.erase(best);
            const Set add = missing(on, family(tile.first, tile.second));
            if (room(on, add)) {
                on.insert(add.begin(), add.end());
                continue;
            }
            if (ask.turn == 2) continue;
            if (ask.wanted) dropped.insert(tile);
            for (const auto& t : add) {   // coarse levels first
                if (t == tile) continue;
                bool counts = short_of_slots(on, add, t.first);
                for (const std::uint32_t p : parents(t.first, t.second)) counts = counts || (on.count({t.first - 1, p}) == 0 && dropped.count({t.first - 1, p}) != 0);
                if (counts) dropped.insert(t);
            }
        }
        for (const auto& t : on) out[t.first - 1].tiles[t.second] = idle(t.first, t.second);
        for (const auto& t : dropped) out[t.first - 1].dropped += on.count(t) == 0 ? 1u : 0u;
        return out;
    }

    // What the rule promises of any result: no wanted block that can exist is off although there is room for it and its missing parents, and no tile is on without a reason.
    int broken_promises(const std::vector<rf::LevelPlan>& plan) const {
        Set on, reasons;
        for (std::uint32_t l = 1; l <= s.levels; ++l)
            for (const auto& t : plan[l - 1].tiles) on.insert({l, t.first});
        int bad = 0;
        for (std::uint32_t l = 1; l <= s.levels; ++l)
            for (std::uint32_t id = 0; id < count(l); ++id) {
                const bool wanted = reached(l, id, true);
                if (on.count({l, id}) == 0) {
                    if (wanted && can_exist(l, id) && room(on, missing(on, family(l, id)))) ++bad;
                } else if (wanted || (active[l - 1].count(id) != 0 && (reached(l, id, false) || active[l - 1].at(id) + 1 < s.dwell))) {
                    reasons.merge(family(l, id));
                }
            }
        return bad + static_cast<int>(missing(reasons, on).size());
    }
};

// Nesting, eligibility and capacity of a result; returns the number of violations.
int violations(const rf::PlanSpec& s, const std::vector<rf::LevelPlan>& plan) {
    const std::vector<rf::ActiveTiles> none(s.levels);
    const Signals quiet(s.levels);
    const Reference ref{s, none, quiet};
    int bad = 0;
    for (std::uint32_t l = 1; l <= s.levels; ++l) {
        if (plan[l - 1].tiles.size() > s.capacity[l - 1]) ++bad;
        for (const auto& t : plan[l - 1].tiles) {
            if (!ref.eligible(l, t.first)) ++bad;
            for (const std::uint32_t p : ref.parents(l, t.first))
                if (plan[l - 2].tiles.count(p) == 0) ++bad;
        }
    }
    return bad;
}

bool same(const std::vector<rf::LevelPlan>& a, const std::vector<rf::LevelPlan>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t l = 0; l < a.size(); ++l)
        if (a[l].tiles != b[l].tiles || a[l].dropped != b[l].dropped || a[l].blocked != b[l].blocked) return false;
    return true;
}

std::vector<rf::ActiveTiles> tiles_of(const std::vector<rf::LevelPlan>& p) {
    std::vector<rf::ActiveTiles> v;
    for (const auto& l : p) v.push_back(l.tiles);
    return v;
}

}  // namespace

TEST_CASE("AMR plan: candidate counts") {
    auto s = make(3, 3, 2, 1, 3);
    CHECK(s.candidates(1) == std::array<std::uint32_t, 3>{3, 2, 1});
    CHECK(s.candidates(3) == std::array<std::uint32_t, 3>{12, 8, 4});
    s = make(2, 3, 2, 1, 3);
    CHECK(s.candidates(3) == std::array<std::uint32_t, 3>{12, 8, 1});
}

TEST_CASE("AMR plan: a bit switches on the neighbour it points to") {
    for (const int dim : {2, 3}) {
        CAPTURE(dim);
        const auto s = make(dim, 5, 5, 5, 1);
        const std::uint32_t k = dim == 3 ? 2 : 0;
        const std::uint32_t mid = id_of(s, 1, 2, 2, k);
        CHECK(ids(rf::plan_regrid(s, {{}}, {{{mid, hot(1, self)}}})[0]) == Ids{mid});
        CHECK(ids(rf::plan_regrid(s, {{}}, {{{mid, hot(1, toward(1, 0))}}})[0]) == Ids{id_of(s, 1, 3, 2, k)});
        CHECK(ids(rf::plan_regrid(s, {{}}, {{{mid, hot(1, toward(-1, 1))}}})[0]) == Ids{id_of(s, 1, 1, 3, k)});
        // A bit with dz != 0 means nothing in 2D.
        const Ids up = ids(rf::plan_regrid(s, {{}}, {{{mid, hot(1, toward(0, -1, 1))}}})[0]);
        CHECK(up == (dim == 3 ? Ids{id_of(s, 1, 2, 1, 3)} : Ids{}));
        // Below the upper threshold nothing is switched on.
        CHECK(rf::plan_regrid(s, {{}}, {{{mid, sig(1, 0, self)}}})[0].tiles.empty());
    }
}

TEST_CASE("AMR plan: neighbours wrap on periodic axes only") {
    for (const int dim : {2, 3}) {
        CAPTURE(dim);
        auto s = make(dim, 4, 4, 4, 1);
        const Signals corner{{{0, hot(1, toward(-1, -1))}}};
        CHECK(rf::plan_regrid(s, {{}}, flat(corner))[0].tiles.empty());
        s.periodic = {true, false, false};
        CHECK(rf::plan_regrid(s, {{}}, flat(corner))[0].tiles.empty());
        CHECK(ids(rf::plan_regrid(s, {{}}, {{{0, hot(1, toward(-1, 0))}}})[0]) == Ids{3});
        s.periodic = {true, true, false};
        CHECK(ids(rf::plan_regrid(s, {{}}, flat(corner))[0]) == Ids{15});
    }
    // One block on a periodic axis is its own neighbour.
    CHECK(ids(rf::plan_regrid(make(2, 1, 1, 1, 1, true), {{}}, {{{0, hot(1, toward(1, 1))}}})[0]) == Ids{0});
}

TEST_CASE("AMR plan: hold and dwell") {
    auto s = make(2, 4, 4, 1, 1);
    s.dwell = 3;
    std::vector<rf::ActiveTiles> a{{{5, 0}}};
    const Signals quiet{{}}, held{{{4, sig(0.5f, 0, toward(1, 0))}}};
    a = tiles_of(rf::plan_regrid(s, a, flat(quiet)));
    CHECK(a[0] == rf::ActiveTiles{{5, 1}});
    a = tiles_of(rf::plan_regrid(s, a, flat(quiet)));
    CHECK(a[0] == rf::ActiveTiles{{5, 2}});
    CHECK(rf::plan_regrid(s, a, flat(quiet))[0].tiles.empty());           // the third evaluation in a row
    CHECK(rf::plan_regrid(s, a, flat(held))[0].tiles == rf::ActiveTiles{{5, 0}});   // held by a neighbour: the count starts again
    s.dwell = 1;
    CHECK(rf::plan_regrid(s, {{{5, 0}}}, flat(quiet))[0].tiles.empty());
}

TEST_CASE("AMR plan: parents of a child, 2D and 3D, with and without wrap") {
    // Candidate (2, 3) of level 2 is the low half in x and the high half in y of tile (1, 1).
    auto s = make(2, 4, 4, 1, 2);
    auto p = rf::plan_regrid(s, {{}, {}}, {{}, {{id_of(s, 2, 2, 3), hot(1)}}});
    CHECK(ids(p[0]) == sorted({id_of(s, 1, 0, 1), id_of(s, 1, 1, 1), id_of(s, 1, 0, 2), id_of(s, 1, 1, 2)}));
    CHECK(ids(p[1]) == Ids{id_of(s, 2, 2, 3)});
    // At the corner nothing is needed beyond the walls; with periodic axes the tiles of the far side are.
    CHECK(ids(rf::plan_forced(s, {{}, {0}})[0]) == Ids{0});
    s = make(2, 4, 4, 1, 2, true);
    CHECK(ids(rf::plan_forced(s, {{}, {0}})[0]) == Ids{0, 3, 12, 15});

    s = make(3, 4, 4, 4, 2);
    CHECK(rf::plan_forced(s, {{}, {id_of(s, 2, 2, 3, 4)}})[0].tiles.size() == 8);
    p = rf::plan_forced(s, {{}, {id_of(s, 2, 7, 0, 5)}});   // x and y at an end, z inside: tiles k = 2 and 3
    CHECK(ids(p[0]) == sorted({id_of(s, 1, 3, 0, 2), id_of(s, 1, 3, 0, 3)}));
    s.periodic = {false, true, false};
    p = rf::plan_forced(s, {{}, {id_of(s, 2, 7, 0, 5)}});
    CHECK(ids(p[0]) == sorted({id_of(s, 1, 3, 0, 2), id_of(s, 1, 3, 0, 3), id_of(s, 1, 3, 3, 2), id_of(s, 1, 3, 3, 3)}));
}

TEST_CASE("AMR plan: a block wanted through a neighbour outside the active tiles gets its parents in the same plan") {
    const auto s = make(2, 6, 1, 1, 2);
    // Tile 2 of level 1 is on; its candidate 5 of level 2 points to candidate 6, under tile 3, which is off.
    const auto p = rf::plan_regrid(s, {{{2, 0}}, {}}, {{{2, hot(1)}}, {{id_of(s, 2, 5, 0), hot(1, toward(1, 0))}}});
    CHECK(ids(p[0]) == Ids{2, 3});
    CHECK(ids(p[1]) == Ids{6});
}

TEST_CASE("AMR plan: a child keeps its parent on; the idle count of the parent goes on") {
    const auto s = make(2, 4, 1, 1, 2);
    const std::uint32_t child = id_of(s, 2, 0, 0);
    std::vector<rf::ActiveTiles> a{{{0, 0}}, {{child, 0}}};
    const Signals on{{}, {{child, sig(0.5f, 0, self)}}};
    for (std::uint32_t i = 1; i <= 4; ++i) {
        a = tiles_of(rf::plan_regrid(s, a, flat(on)));
        CHECK(a[0] == rf::ActiveTiles{{0, i}});
        CHECK(a[1] == rf::ActiveTiles{{child, 0}});
    }
    // The child leaves after its dwell time; the parent leaves with it.
    a = tiles_of(rf::plan_regrid(s, a, {{}, {}}));
    CHECK(a[0].size() == 1);
    a = tiles_of(rf::plan_regrid(s, a, {{}, {}}));
    CHECK(a[0].empty());
    CHECK(a[1].empty());
}

TEST_CASE("AMR plan: eligibility") {
    for (const int dim : {2, 3}) {
        CAPTURE(dim);
        auto s = make(dim, 4, 4, 4, 3);
        const std::uint32_t k = dim == 3 ? 1 : 0;
        s.eligible.resize(3);
        s.eligible[0].assign(dim == 3 ? 64 : 16, 1);
        s.eligible[0][id_of(s, 1, 0, 1, k)] = 0;
        auto p = rf::plan_regrid(s, {{}, {}, {}}, {{{id_of(s, 1, 0, 1, k), hot(1)}}, {}, {}});
        CHECK(p[0].tiles.empty());
        CHECK(p[0].blocked == 1);
        // (2, 2) of level 2 needs tile (0, 1) as well; (3, 3) does not.
        p = rf::plan_regrid(s, {{}, {}, {}}, {{}, {{id_of(s, 2, 2, 2, 2 * k), hot(2)}, {id_of(s, 2, 3, 3, 2 * k), hot(1)}}, {}});
        CHECK(ids(p[1]) == Ids{id_of(s, 2, 3, 3, 2 * k)});
        CHECK(p[1].blocked == 1);
        CHECK(p[1].dropped == 0);
        // Through a grandparent: (6, 5) of level 3 needs (2, 2) of level 2. Nothing is switched on for it.
        p = rf::plan_regrid(s, {{}, {}, {}}, {{}, {}, {{id_of(s, 3, 6, 5, 4 * k), hot(1)}}});
        CHECK(p[0].tiles.empty());
        CHECK(p[1].tiles.empty());
        CHECK(p[2].tiles.empty());
        CHECK(p[2].blocked == 1);
    }
}

TEST_CASE("AMR plan: capacity") {
    auto s = make(2, 8, 1, 1, 1);
    s.capacity = {3};
    // The held tile 7 stays; the new ones follow by maximum, then by id.
    auto p = rf::plan_regrid(s, {{{7, 0}}}, {{{0, hot(2)}, {1, hot(3)}, {2, hot(2)}, {3, hot(1)}, {7, sig(0.1f, 0, self)}}});
    CHECK(ids(p[0]) == Ids{0, 1, 7});
    CHECK(p[0].dropped == 2);
    // A tile in its dwell time keeps a free slot, but makes room for a wanted tile and is then not counted.
    p = rf::plan_regrid(s, {{{7, 0}}}, {{{0, hot(2)}, {1, hot(3)}}});
    CHECK(p[0].tiles == rf::ActiveTiles{{0, 0}, {1, 0}, {7, 1}});
    p = rf::plan_regrid(s, {{{7, 0}}}, {{{0, hot(2)}, {1, hot(3)}, {2, hot(2)}}});
    CHECK(p[0].tiles == rf::ActiveTiles{{0, 0}, {1, 0}, {2, 0}});
    CHECK(p[0].dropped == 0);
    // A NaN ranks last and does not upset the order.
    p = rf::plan_regrid(s, {{}}, {{{0, hot(std::numeric_limits<float>::quiet_NaN())}, {1, hot(3)}, {2, hot(2)}, {3, hot(1)}}});
    CHECK(ids(p[0]) == Ids{1, 2, 3});
}

TEST_CASE("AMR plan: capacity and nesting") {
    auto s = make(2, 8, 1, 1, 2);
    s.capacity = {2, 8};
    // The child with maximum 9 brings tile 0, which beats tile 5; candidate 13 of level 2 needs tiles 6 and 7, comes last, and finds no slots for them.
    auto p = rf::plan_regrid(s, {{}, {}}, {{{4, hot(5)}, {5, hot(4)}}, {{0, hot(9)}, {13, hot(3)}}});
    CHECK(ids(p[0]) == Ids{0, 4});
    CHECK(ids(p[1]) == Ids{0});
    CHECK(p[0].dropped == 3);
    CHECK(p[1].dropped == 1);
    // Fewer slots than tiles in use (a changed capacity): the parent goes and takes its active child with it.
    s.capacity = {1, 8};
    p = rf::plan_regrid(s, {{{0, 0}, {7, 0}}, {{0, 0}, {15, 0}}}, {{{0, sig(1, 0, self)}, {7, sig(2, 0, self)}}, {{0, sig(1, 0, self)}, {15, sig(1, 0, self)}}});
    CHECK(ids(p[0]) == Ids{7});
    CHECK(ids(p[1]) == Ids{15});
    s.capacity = {0, 8};
    p = rf::plan_forced(s, {{}, {0}});
    CHECK(p[0].tiles.empty());
    CHECK(p[1].tiles.empty());
    CHECK(p[0].dropped == 1);
    CHECK(p[1].dropped == 1);
}

TEST_CASE("AMR plan: no parent is switched on for a child without a slot") {
    auto s = make(2, 8, 1, 1, 3);
    // Level 2 has one slot: candidate 1 (maximum 9) takes it, candidate 8 does not. Tiles 3 and 4 of level 1 were for candidate 8 only.
    s.capacity = {8, 1, 8};
    const Signals two{{}, {{1, hot(9)}, {8, hot(3)}}, {}};
    auto p = rf::plan_regrid(s, {{}, {}, {}}, flat(two));
    CHECK(ids(p[0]) == Ids{0, 1});
    CHECK(ids(p[1]) == Ids{1});
    CHECK(p[0].dropped == 0);
    CHECK(p[1].dropped == 1);
    // A tile in use keeps its dwell time, and goes when that is over; a tile that the sensor wants stays.
    CHECK(rf::plan_regrid(s, {{{3, 0}}, {}, {}}, flat(two))[0].tiles == rf::ActiveTiles{{0, 0}, {1, 0}, {3, 1}});
    CHECK(ids(rf::plan_regrid(s, {{{3, 1}}, {}, {}}, flat(two))[0]) == Ids{0, 1});
    CHECK(ids(rf::plan_regrid(s, {{}, {}, {}}, flat({{{4, hot(1)}}, two[1], {}}))[0]) == Ids{0, 1, 4});
    // Over two levels: no slot on level 3, so its parents go, and then theirs.
    s.capacity = {8, 8, 0};
    p = rf::plan_forced(s, {{}, {}, {16}});
    CHECK(p[0].tiles.empty());
    CHECK(p[1].tiles.empty());
    CHECK(p[2].dropped == 1);
    // The child without a slot does not keep tile 5 of level 1 from its slot.
    s = make(2, 8, 1, 1, 2);
    s.capacity = {1, 0};
    p = rf::plan_regrid(s, {{}, {}}, {{{5, hot(1)}}, {{0, hot(9)}}});
    CHECK(ids(p[0]) == Ids{5});
    CHECK(p[0].dropped == 0);
    CHECK(p[1].dropped == 1);
}

TEST_CASE("AMR plan: a request that does not fit leaves its slots to the next one") {
    // Candidate 18 of level 2 (maximum 9) lacks the parents 0, 1 and 4, and level 1 has two free slots. They must go to candidate 15 (maximum 5), now and in every later plan.
    auto s = make(2, 4, 4, 1, 2);
    s.capacity = {3, 16};
    const Signals signals{{{5, sig(1, 0, self)}, {15, hot(5)}}, {{18, hot(9)}}};
    std::vector<rf::ActiveTiles> a{{{5, 0}}, {}};
    for (int turn = 0; turn < 3; ++turn) {
        const auto p = rf::plan_regrid(s, a, flat(signals));
        CHECK(ids(p[0]) == Ids{5, 15});
        CHECK(p[1].tiles.empty());
        CHECK(p[0].dropped == 3);
        CHECK(p[1].dropped == 1);
        a = tiles_of(p);
    }
    // With one more slot the family of candidate 18 fits, and candidate 15 is refused.
    s.capacity = {4, 16};
    const auto p = rf::plan_regrid(s, {{{5, 0}}, {}}, flat(signals));
    CHECK(ids(p[0]) == Ids{0, 1, 4, 5});
    CHECK(ids(p[1]) == Ids{18});
    CHECK(p[0].dropped == 1);
}

TEST_CASE("AMR plan: bad input is refused") {
    const auto good = make(2, 4, 4, 1, 1);
    CHECK_THROWS_AS(rf::plan_forced(good, {{16}}), turbolbm::Error);
    CHECK_THROWS_AS(rf::plan_regrid(good, {{{16, 0}}}, {{}}), turbolbm::Error);
    CHECK_THROWS_AS(rf::plan_regrid(good, {{}}, {{{16, hot(1)}}}), turbolbm::Error);
    CHECK_THROWS_AS(rf::plan_regrid(good, {{}}, {{{5, hot(1)}, {4, hot(1)}}}), turbolbm::Error);   // not in ascending order
    CHECK_THROWS_AS(rf::plan_regrid(good, {{}}, {{{5, hot(1)}, {5, hot(1)}}}), turbolbm::Error);
    auto s = good;
    s.root[0] = 18;
    CHECK_THROWS_AS(rf::plan_forced(s, {{}}), turbolbm::Error);
    s = good;
    s.capacity.clear();
    CHECK_THROWS_AS(rf::plan_forced(s, {{}}), turbolbm::Error);
    s = good;
    s.eligible = {{1, 1}};
    CHECK_THROWS_AS(rf::plan_forced(s, {{}}), turbolbm::Error);
    CHECK_THROWS_AS((void)rf::possible_tiles(s, 1), turbolbm::Error);
    s = make(3, 1024, 1024, 1024, 3);
    s.capacity = {1, 1, 1};
    CHECK_THROWS_AS(rf::plan_forced(s, {{}}), turbolbm::Error);   // 2^36 candidates on level 3
}

TEST_CASE("AMR plan: random sequences agree with the slow reference") {
    std::mt19937 rng(20261223);
    const auto draw = [&](std::uint32_t lo, std::uint32_t hi) { return lo + static_cast<std::uint32_t>(rng() % (hi - lo + 1)); };
    int plans = 0, mismatches = 0, broken = 0, promises = 0;
    std::uint64_t tiles = 0, dropped = 0, blocked = 0;
    for (int trial = 0; trial < 500; ++trial) {
        const int dim = trial % 2 == 0 ? 2 : 3;
        const std::uint32_t top = dim == 2 ? 5 : 2;
        auto s = make(dim, draw(1, top), draw(1, top), draw(1, top), draw(1, dim == 2 || trial % 8 == 1 ? 3 : 2));
        for (int a = 0; a < dim; ++a) s.periodic[a] = draw(0, 1) == 1;
        s.dwell = draw(1, 3);
        std::vector<std::uint32_t> n;
        for (std::uint32_t l = 1; l <= s.levels; ++l) {
            const auto c = s.candidates(l);
            n.push_back(c[0] * c[1] * c[2]);
            s.capacity[l - 1] = draw(0, 2) == 0 ? n.back() : draw(0, draw(0, 1) == 0 ? n.back() : std::min(n.back(), 12u));
        }
        if (draw(0, 1) == 1) {
            s.eligible.resize(s.levels);
            for (std::uint32_t l = 1; l <= s.levels; ++l)
                if (draw(0, 2) != 0)
                    for (std::uint32_t i = 0; i < n[l - 1]; ++i) s.eligible[l - 1].push_back(draw(0, 11) != 0 ? 1 : 0);
        }
        std::vector<rf::ActiveTiles> active(s.levels);
        if (draw(0, 3) == 0)   // tiles in use that break the rules, as after a change of capacity or eligibility
            for (std::uint32_t l = 1; l <= s.levels; ++l)
                for (std::uint32_t i = 0; i < n[l - 1]; ++i)
                    if (draw(0, 3) == 0) active[l - 1][i] = draw(0, 3);
        for (int turn = 0; turn < 5; ++turn) {
            Signals signals(s.levels);
            const std::uint32_t rare = draw(1, 12);
            for (std::uint32_t l = 1; l <= s.levels; ++l)
                for (std::uint32_t i = 0; i < n[l - 1]; ++i) {
                    if (draw(0, 4) == 0) continue;   // not evaluated
                    rf::BlockSignal b;
                    b.max = static_cast<float>(draw(0, 6));   // few values, many ties
                    if (draw(0, rare) == 0) b.reach_hi = static_cast<std::uint32_t>(rng() & rng() & rng()) & 0x7FFFFFFu;
                    b.reach_lo = draw(0, 9) == 0 ? 0u : b.reach_hi;
                    if (draw(0, rare) == 0) b.reach_lo |= static_cast<std::uint32_t>(rng() & rng() & rng()) & 0x7FFFFFFu;
                    signals[l - 1][i] = b;
                }
            const auto got = rf::plan_regrid(s, active, flat(signals));
            ++plans;
            const Reference ref{s, active, signals};
            if (!same(got, ref.plan())) ++mismatches;
            promises += ref.broken_promises(got);
            if (violations(s, got) != 0) ++broken;
            for (const auto& l : got) {
                tiles += l.tiles.size();
                dropped += l.dropped;
                blocked += l.blocked;
            }
            active = tiles_of(got);
        }
        // The forced plan is the plan of a sensor that asks for the same blocks from an empty start.
        std::vector<std::set<std::uint32_t>> choice(s.levels);
        Signals as_signal(s.levels);
        for (std::uint32_t l = 1; l <= s.levels; ++l)
            for (std::uint32_t i = 0; i < n[l - 1]; ++i)
                if (draw(0, 5) == 0) {
                    choice[l - 1].insert(i);
                    as_signal[l - 1][i] = hot(0);
                }
        const std::vector<rf::ActiveTiles> none(s.levels);
        const auto forced = rf::plan_forced(s, choice);
        ++plans;
        const Reference ref{s, none, as_signal};
        if (!same(forced, ref.plan())) ++mismatches;
        promises += ref.broken_promises(forced);
        if (violations(s, forced) != 0) ++broken;
    }
    MESSAGE(plans << " plans, " << tiles << " tiles, " << dropped << " dropped, " << blocked << " blocked");
    CHECK(mismatches == 0);
    CHECK(broken == 0);
    CHECK(promises == 0);
    CHECK(tiles > 0);
    CHECK(dropped > 0);
    CHECK(blocked > 0);
}

// Prints the time of one plan (no assertion: the machine may be busy): 110 592 candidates on level 1, all evaluated, and about 2 000 active tiles.
TEST_CASE("AMR plan: time of a large plan" * doctest::skip()) {
    auto s = make(3, 48, 48, 48, 2, true);
    s.capacity = {2500, 2500};
    Signals signals(2);
    for (std::uint32_t k = 0; k < 48; ++k)
        for (std::uint32_t j = 0; j < 48; ++j)
            for (std::uint32_t i = 0; i < 48; ++i) {
                const bool in = i >= 4 && i < 16 && j >= 4 && j < 16 && k >= 4 && k < 18;
                signals[0][id_of(s, 1, i, j, k)] = in ? hot(1.0f + static_cast<float>(i), 0x7FFFFFFu) : hot(0.01f, 0);
            }
    auto active = tiles_of(rf::plan_regrid(s, {{}, {}}, flat(signals)));
    for (const auto& t : active[0]) {
        const std::uint32_t i = t.first % 48, j = t.first / 48 % 48, k = t.first / 2304;
        const bool in = i > 5 && i < 12 && j > 5 && j < 12 && k > 5 && k < 11;
        for (std::uint32_t c = 0; c < 8; ++c)
            signals[1][id_of(s, 2, 2 * i + (c & 1u), 2 * j + (c >> 1 & 1u), 2 * k + (c >> 2))] = in ? hot(2, 0x7FFFFFFu) : hot(0.01f, 0);
    }
    active = tiles_of(rf::plan_regrid(s, active, flat(signals)));
    const auto t0 = std::chrono::steady_clock::now();
    const auto p = rf::plan_regrid(s, active, flat(signals));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    MESSAGE(signals[0].size() << " and " << signals[1].size() << " signals, " << p[0].tiles.size() << " and " << p[1].tiles.size() << " tiles: " << ms << " ms");
    CHECK(violations(s, p) == 0);
}
