#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <ostream>
#include <random>
#include <set>
#include <vector>

#include <doctest/doctest.h>

#include "sim/refine/regrid_plan.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

using Sets = std::vector<std::set<std::uint32_t>>;

Sets ids(const std::vector<rf::LevelPlan>& plan) {
    Sets s;
    for (const auto& p : plan) {
        s.emplace_back();
        for (const auto& t : p.tiles) s.back().insert(t.first);
    }
    return s;
}

double cost(const rf::PlanSpec& spec, const Sets& s, const std::vector<rf::ActiveTiles>& active, const std::vector<rf::FillCost>& costs) {
    double e = 0.0;
    for (std::uint32_t l = 1; l <= costs.size(); ++l) {
        const auto n = spec.candidates(l);
        for (std::uint32_t id = 0; id < n[0] * n[1] * n[2]; ++id) {
            const bool in = s[l - 1].count(id) != 0;
            if (in) e += costs[l - 1].tile * (active[l - 1].count(id) != 0 ? 0.9 : 1.0);
            const std::array<std::uint32_t, 3> c{id % n[0], id / n[0] % n[1], id / n[0] / n[1]};
            for (int a = 0; a < spec.dim; ++a) {
                std::array<std::uint32_t, 3> b = c;
                if (++b[a] == n[a]) {
                    if (!spec.periodic[a]) continue;
                    b[a] = 0;
                }
                if (in == (s[l - 1].count(b[0] + n[0] * (b[1] + n[1] * b[2])) != 0)) continue;
                e += costs[l - 1].face[a];
            }
        }
    }
    return e;
}

// All blocks that can have a tile: eligible with all the parents they need.
Sets possible(rf::PlanSpec spec) {
    std::vector<std::set<std::uint32_t>> all(spec.levels);
    for (std::uint32_t l = 1; l <= spec.levels; ++l) {
        const auto n = spec.candidates(l);
        spec.capacity[l - 1] = n[0] * n[1] * n[2];
        for (std::uint32_t id = 0; id < spec.capacity[l - 1]; ++id) all[l - 1].insert(id);
    }
    return ids(rf::plan_forced(spec, all));
}
// The cost of these. All blocks of the domain on every level (and alone > 0): `alone` per tile of the finest level only. Else `settled` per tile, the faces to blocks that cannot have one and `level` per level.
double cost_of_all(const rf::PlanSpec& spec, const Sets& all, const std::vector<rf::ActiveTiles>& active, std::vector<rf::FillCost> costs) {
    bool domain = true;
    for (std::uint32_t l = 1; l <= spec.levels; ++l) {
        const auto n = spec.candidates(l);
        domain = domain && all[l - 1].size() == n[0] * n[1] * n[2];
    }
    double e = 0.0;
    if (domain && costs.back().alone > 0.0) {
        for (const std::uint32_t id : all.back()) e += costs.back().alone * (active.back().count(id) != 0 ? 0.9 : 1.0);
        return e / rf::kFillMargin;   // wins below so many times the other set
    }
    for (auto& c : costs) {
        c.tile = c.settled;
        e += c.level;
    }
    return e + cost(spec, all, active, costs);
}
double levels_in_use(const Sets& s, const std::vector<rf::FillCost>& costs) {
    double e = 0.0;
    for (std::size_t l = 0; l < costs.size(); ++l)
        if (!s[l].empty()) e += costs[l].level;
    return e;
}
rf::FillCost one(double tile, double face, double settled, double alone, double level = 0.0) { return {tile, {face, face, 0.0}, settled, alone, level}; }

constexpr std::uint32_t kSelf = 1u << 13;
rf::BlockSignal signal(float max, std::uint32_t hi, std::uint32_t lo) {
    rf::BlockSignal s;
    s.max = max;
    s.reach_hi = hi;
    s.reach_lo = lo;
    return s;
}

}  // namespace

TEST_CASE("AMR fill_plan: the cheapest set around the tiles of the plan") {
    std::mt19937 gen(7);
    const auto real = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(gen); };
    const auto pick = [&](int n) { return static_cast<std::uint32_t>(std::uniform_int_distribution<int>(0, n - 1)(gen)); };
    int filled = 0, all = 0, two = 0, compared = 0, partly = 0;
    for (int run = 0; run < 400; ++run) {
        rf::PlanSpec spec;
        spec.dim = run % 3 == 0 ? 3 : 2;
        spec.block = 8;
        spec.levels = run % 4 == 3 ? 2 : 1;
        if (spec.levels == 2) spec.dim = 2;
        spec.root = spec.levels == 2 ? std::array<std::uint32_t, 3>{16, 16, 1} : spec.dim == 3 ? std::array<std::uint32_t, 3>{24, 16, 16} : std::array<std::uint32_t, 3>{32, 24, 1};
        for (int a = 0; a < spec.dim; ++a) spec.periodic[a] = pick(2) == 0;
        std::vector<std::uint32_t> count;
        std::vector<rf::FillCost> costs;
        for (std::uint32_t l = 1; l <= spec.levels; ++l) {
            const auto n = spec.candidates(l);
            count.push_back(n[0] * n[1] * n[2]);
            spec.capacity.push_back(count.back());
            costs.push_back({1.0, {real(0.0, 1.5), real(0.0, 1.0), real(0.0, 1.0)}, 1.0, 0.0, 0.0});   // `settled` as `tile`: all tiles are cheaper only where the cut says so
            auto& face = costs.back().face;
            if (spec.dim == 2) face[2] = 0.0;
            while (face[0] + face[1] + face[2] < 0.5) face[0] += 0.25;   // cheaper faces: no gap is looked at (its own case below)
        }
        const bool cheap = run % 2 == 1;   // all tiles together cost less than each on its own
        if (cheap)
            for (auto& c : costs) {
                c.settled = real(0.3, 1.0);
                c.alone = run % 4 == 1 ? real(0.3, 1.2) : 0.0;
                c.level = real(0.0, 2.0);
            }
        if (run % 5 == 0) {
            spec.eligible.emplace_back(count[0], std::uint8_t{1});
            spec.eligible[0][pick(static_cast<int>(count[0]))] = 0;
        }
        std::vector<rf::ActiveTiles> active(spec.levels);
        std::vector<std::set<std::uint32_t>> want(spec.levels);
        for (std::uint32_t l = 0; l < spec.levels; ++l) {
            for (std::uint32_t i = 0; i < 1 + count[l] / 4; ++i) want[l].insert(pick(static_cast<int>(count[l])));
            for (std::uint32_t i = 0; i < count[l] / 3; ++i) active[l].emplace(pick(static_cast<int>(count[l])), 0u);
        }
        std::vector<rf::LevelPlan> plan = rf::plan_forced(spec, want);
        const Sets base = ids(plan);
        if (std::all_of(base.begin(), base.end(), [](const auto& s) { return s.empty(); })) continue;
        rf::fill_plan(spec, plan, active, costs);
        const Sets got = ids(plan);

        std::vector<std::pair<std::uint32_t, std::uint32_t>> free;
        for (std::uint32_t l = 0; l < spec.levels; ++l)
            for (std::uint32_t id = 0; id < count[l]; ++id)
                if (base[l].count(id) == 0) free.emplace_back(l, id);
        if (free.size() > 15) continue;
        double best = cost(spec, base, active, costs);
        for (std::uint32_t m = 1; m < 1u << free.size(); ++m) {
            Sets s = base;
            std::vector<std::set<std::uint32_t>> forced(spec.levels);
            for (std::size_t i = 0; i < free.size(); ++i)
                if ((m >> i & 1u) != 0) s[free[i].first].insert(free[i].second);
            if (spec.levels == 2 || !spec.eligible.empty()) {   // the rules of nesting and eligibility are those of plan_forced
                for (std::size_t l = 0; l < s.size(); ++l) forced[l] = s[l];
                if (cost(spec, s, active, costs) >= best) continue;
                if (ids(rf::plan_forced(spec, forced)) != s) continue;
            }
            best = std::min(best, cost(spec, s, active, costs));
        }
        const Sets every = possible(spec);
        for (std::uint32_t l = 1; l <= spec.levels; ++l) CHECK(rf::possible_tiles(spec, l) == every[l - 1].size());
        const double together = cost_of_all(spec, every, active, costs), other = best + levels_in_use(base, costs);
        if (std::abs(together - other) > 1e-6 * other) {
            if (together < other) {
                CHECK(got == every);
                if (cheap) ++compared;
                if (cheap && every[0].size() < count[0]) ++partly;
            } else CHECK(cost(spec, got, active, costs) == doctest::Approx(best).epsilon(1e-5));
        }
        std::uint32_t more = 0, total = 0;
        for (std::uint32_t l = 0; l < spec.levels; ++l) {
            for (const std::uint32_t id : base[l]) CHECK(got[l].count(id) == 1);
            CHECK(plan[l].filled == got[l].size() - base[l].size());
            more += plan[l].filled;
            total += static_cast<std::uint32_t>(got[l].size());
            for (const auto& [id, idle] : plan[l].tiles)
                if (base[l].count(id) == 0) CHECK(idle == rf::kFilled);
        }
        if (more != 0) ++filled;
        if (more != 0 && spec.levels == 2) ++two;
        if (more != 0 && total == count[0] + (spec.levels == 2 ? count[1] : 0u)) ++all;
    }
    CHECK(filled > 50);   // the cases are not trivial
    CHECK(two > 5);
    CHECK(all > 5);
    CHECK(compared > 5);
    CHECK(partly > 0);
}

TEST_CASE("AMR fill_plan: capacity, all tiles, a filled tile is given back") {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.root = {64, 64, 1};
    spec.capacity = {64};
    const std::vector<rf::ActiveTiles> none(1);
    const auto ring = [&] {   // the 8 blocks around block (3, 3)
        std::vector<std::set<std::uint32_t>> want(1);
        for (std::uint32_t y = 2; y < 5; ++y)
            for (std::uint32_t x = 2; x < 5; ++x)
                if (x != 3 || y != 3) want[0].insert(x + 8 * y);
        return rf::plan_forced(spec, want);
    };
    auto plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.3, 1.0, 0.0)});   // the hole costs 1, its 4 faces 1.2
    CHECK(plan[0].tiles.size() == 9);
    CHECK(plan[0].filled == 1);
    plan = ring();
    rf::fill_plan(spec, plan, {{{64, 0}, {0xFFFFFFFEu, 0}}}, std::vector<rf::FillCost>{one(1.0, 0.3, 1.0, 0.0)});   // tiles in use that the level does not have count for nothing
    CHECK(plan[0].tiles.size() == 9);
    CHECK(plan[0].tiles.at(3 + 8 * 3) == rf::kFilled);
    CHECK(plan[0].tiles.at(2 + 8 * 2) == 0u);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 1.0, 0.0)});   // 0.8
    CHECK(plan[0].filled == 0);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 9.0, 0.179)});   // 64 * 0.179 = 11.46 against 1.03 (8 + 16 * 0.2) = 11.54
    CHECK(plan[0].filled == 56);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 9.0, 0.181)});   // 11.58
    CHECK(plan[0].filled == 0);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 9.0, 0.182, 0.5)});   // the launches of the level: 1.03 * 11.7 = 12.05
    CHECK(plan[0].filled == 56);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 0.17, 0.0)});   // `alone` = 0: `settled`, 10.88 against 11.2 without the margin
    CHECK(plan[0].filled == 56);
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.2, 0.179, 0.0)});   // 11.46
    CHECK(plan[0].filled == 0);
    spec.capacity = {20};   // faces that cost much would fill all; the capacity leaves less, or nothing
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 9.0, 0.0, 1e-6)});   // all together almost free, but not all fit
    CHECK(plan[0].tiles.size() <= 20);
    CHECK(plan[0].filled >= 1);
    spec.capacity = {64};
    // Without a signal the added tile goes at the next evaluation, while the others of the plan stay one more.
    plan = ring();
    rf::fill_plan(spec, plan, none, std::vector<rf::FillCost>{one(1.0, 0.3, 1.0, 0.0)});
    const auto next = rf::plan_regrid(spec, {plan[0].tiles}, {});
    CHECK(next[0].tiles.size() == 8);
    CHECK(next[0].tiles.count(3 + 8 * 3) == 0);
}

TEST_CASE("AMR fill_plan: all tiles are compared also when some blocks cannot have one") {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.root = {64, 64, 1};
    spec.capacity = {64};
    spec.eligible = {std::vector<std::uint8_t>(64, 1)};
    spec.eligible[0][63] = 0;   // the corner (7, 7) of a domain that is not periodic: 2 faces
    std::vector<std::set<std::uint32_t>> want(1);
    for (std::uint32_t y = 2; y < 5; ++y)
        for (std::uint32_t x = 2; x < 5; ++x)
            if (x != 3 || y != 3) want[0].insert(x + 8 * y);
    for (const auto& [settled, filled] : {std::pair<double, std::uint32_t>{0.169, 55}, {0.173, 0}}) {   // 63 * settled + 2 * 0.2 (`alone` is for whole domains only) against 8 + 16 * 0.2 = 11.2: 11.05 and 11.30
        CAPTURE(settled);
        auto plan = rf::plan_forced(spec, want);
        rf::fill_plan(spec, plan, std::vector<rf::ActiveTiles>(1), std::vector<rf::FillCost>{one(1.0, 0.2, settled, 1e-6)});
        CHECK(plan[0].filled == filled);
        CHECK(plan[0].tiles.count(63) == 0);
    }
    // Two levels: the blocks of level 2 that need the missing parent cannot exist either, although they are eligible themselves.
    spec.levels = 2;
    spec.root = {32, 32, 1};
    spec.capacity = {16, 64};
    spec.eligible = {std::vector<std::uint8_t>(16, 1), {}};
    spec.eligible[0][15] = 0;
    const Sets every = possible(spec);
    CHECK(rf::possible_tiles(spec, 1) == 15);
    CHECK(rf::possible_tiles(spec, 2) == 64 - 9);
    CHECK(every[0].size() == 15);
    CHECK(every[1].size() == 64 - 9);   // the 4 blocks in the parent (3, 3) and the 5 beside it, whose rim of 2 cells reaches into it
    std::vector<std::set<std::uint32_t>> few(2);
    few[1] = {0, 18};
    auto plan = rf::plan_forced(spec, few);
    rf::fill_plan(spec, plan, std::vector<rf::ActiveTiles>(2), std::vector<rf::FillCost>{one(1.0, 0.2, 0.01, 0.0), one(1.0, 0.2, 0.0, 0.0)});
    CHECK(ids(plan) == every);
}

TEST_CASE("AMR fill_plan: with every block possible the tiles of the finest level alone cost anything") {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.levels = 2;
    spec.root = {32, 32, 1};
    spec.capacity = {16, 64};
    std::vector<std::set<std::uint32_t>> few(2);
    few[1] = {27};   // (3, 3) of level 2 with four parents away from the edges of the domain: 1 tile and 4 faces, 4 tiles and 8 faces: 5 + 12 * 0.2 = 7.4, with the margin 7.62
    for (const auto& [alone, all] : {std::pair<double, bool>{0.118, true}, {0.120, false}}) {
        CAPTURE(alone);
        auto plan = rf::plan_forced(spec, few);
        REQUIRE(plan[0].tiles.size() == 4);
        rf::fill_plan(spec, plan, std::vector<rf::ActiveTiles>(2), std::vector<rf::FillCost>{one(1.0, 0.2, 50.0, 50.0), one(1.0, 0.2, 50.0, alone)});
        CHECK(plan[1].tiles.size() == (all ? 64u : 1u));
        CHECK(plan[0].tiles.size() == (all ? 16u : 4u));
    }
}

TEST_CASE("AMR fill_cost: the ratios between the costs, and the share of the regrids") {
    const rf::FillCost c = rf::fill_cost(3, 16, 1, 0);
    CHECK(c.face[0] / c.tile == doctest::Approx(0.90).epsilon(0.02));
    CHECK(c.face[1] / c.tile == doctest::Approx(0.56).epsilon(0.02));
    CHECK(c.face[2] / c.tile == doctest::Approx(0.70).epsilon(0.02));
    for (const int dim : {2, 3})
        for (const std::uint32_t block : {8u, 16u})
            for (const std::uint32_t level : {1u, 2u}) {
                const rf::FillCost never = rf::fill_cost(dim, block, level, 0), often = rf::fill_cost(dim, block, level, 10), rare = rf::fill_cost(dim, block, level, 100);
                CHECK(often.tile > rare.tile);
                CHECK(rare.tile > never.tile);
                CHECK(never.alone > 0.0);
                CHECK(never.alone < never.tile);
                if (dim == 2) CHECK(2 * (never.face[0] + never.face[1]) <= 0.9 * never.tile);   // no gap is filled in 2D
            }
}

TEST_CASE("AMR fill_plan with the measured costs, 2D: no hole of one block is filled with 8 cells per block or more, with 4 it is") {
    for (const std::uint32_t block : {4u, 8u, 16u, 32u})
        for (const std::uint64_t every : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{16}, std::uint64_t{40}, std::uint64_t{80}}) {
            if (block == 4 && every != 80) continue;   // there it depends on the interval
            CAPTURE(block);
            CAPTURE(every);
            rf::PlanSpec spec;
            spec.dim = 2;
            spec.block = block;
            spec.levels = 1;
            spec.root = {8 * block, 8 * block, 1};
            spec.capacity = {63};   // not all blocks: the comparison with them does not decide
            std::vector<std::set<std::uint32_t>> ring(1);
            for (std::uint32_t y = 2; y < 5; ++y)
                for (std::uint32_t x = 2; x < 5; ++x)
                    if (x != 3 || y != 3) ring[0].insert(x + 8 * y);
            auto plan = rf::plan_forced(spec, ring);
            REQUIRE(plan[0].tiles.size() == 8);
            rf::fill_plan(spec, plan, std::vector<rf::ActiveTiles>(1), std::vector<rf::FillCost>{rf::fill_cost(2, block, 1, every)});
            ring[0].insert(3 + 8 * 3);
            CHECK(plan[0].filled == (block == 4 ? 1u : 0u));
            if (block == 4) CHECK(ids(plan) == ring);
        }
}

TEST_CASE("AMR plan_regrid: a filled tile takes no place because of a value between the thresholds") {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.root = {64, 64, 1};
    spec.capacity = {9};
    const std::uint32_t hole = 3 + 8 * 3, fresh = 6 + 8 * 6;
    std::vector<rf::ActiveTiles> active(1);
    std::vector<std::map<std::uint32_t, rf::BlockSignal>> sig(1);
    const auto flat = [](const auto& v) { return std::vector<rf::Signals>{rf::Signals(v[0].begin(), v[0].end())}; };
    for (std::uint32_t y = 2; y < 5; ++y)
        for (std::uint32_t x = 2; x < 5; ++x) {
            const std::uint32_t id = x + 8 * y;
            active[0][id] = id == hole ? rf::kFilled : 0u;
            sig[0][id] = signal(0.04f, 0, kSelf);
        }
    sig[0][fresh] = signal(0.06f, kSelf, kSelf);
    auto next = rf::plan_regrid(spec, active, flat(sig));
    CHECK(next[0].dropped == 0);
    CHECK(next[0].tiles.count(fresh) == 1);
    CHECK(next[0].tiles.count(hole) == 0);
    CHECK(next[0].tiles.size() == 9);
    spec.capacity = {64};   // with room for all it is no reason either
    next = rf::plan_regrid(spec, active, flat(sig));
    CHECK(next[0].tiles.count(hole) == 0);
    CHECK(next[0].tiles.size() == 9);
    sig[0][hole - 1] = signal(0.04f, 0, kSelf | 1u << 14);   // nor is the lower threshold of a neighbour that points to it
    CHECK(rf::plan_regrid(spec, active, flat(sig))[0].tiles.count(hole) == 0);
    // Above `refine`, its own value or one that points to it: an ordinary tile from now on.
    sig[0][hole - 1] = signal(0.06f, kSelf | 1u << 14, kSelf | 1u << 14);
    next = rf::plan_regrid(spec, active, flat(sig));
    REQUIRE(next[0].tiles.count(hole) == 1);
    CHECK(next[0].tiles.at(hole) == 0u);
    sig[0][hole - 1] = signal(0.04f, 0, kSelf);
    sig[0][hole] = signal(0.06f, kSelf, kSelf);
    next = rf::plan_regrid(spec, active, flat(sig));
    REQUIRE(next[0].tiles.count(hole) == 1);
    CHECK(next[0].tiles.at(hole) == 0u);
    sig[0][hole] = signal(0.04f, 0, kSelf);
    CHECK(rf::plan_regrid(spec, {next[0].tiles}, flat(sig))[0].tiles.count(hole) == 1);   // and held by the lower threshold like the others
}

TEST_CASE("AMR plan_regrid: the count of a tile that was not filled never becomes kFilled") {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.root = {64, 64, 1};
    spec.capacity = {64};
    spec.dwell = 0xFFFFFFFFu;
    CHECK(rf::kFilled == 0xFFFFFFFFu);
    std::vector<rf::ActiveTiles> active{{{9u, rf::kFilled - 3}}};
    for (int i = 0; i < 6; ++i) {
        const auto next = rf::plan_regrid(spec, active, std::vector<rf::Signals>(1));
        REQUIRE(next[0].tiles.count(9) == 1);
        CHECK(next[0].tiles.at(9) == std::min(rf::kFilled - 1, active[0].at(9) + 1));
        active = {next[0].tiles};
    }
}

TEST_CASE("AMR fill_plan: time of a large grid" * doctest::skip(true)) {
    rf::PlanSpec spec;
    spec.dim = 2;
    spec.block = 8;
    spec.levels = 2;
    spec.root = {2048, 2048, 1};
    spec.capacity = {65536, 262144};
    std::vector<std::set<std::uint32_t>> want(2);
    std::mt19937 gen(1);
    for (int k = 0; k < 40; ++k) {   // discs
        const double x = gen() % 512, y = gen() % 512, r = 5 + gen() % 25;
        for (std::uint32_t j = 0; j < 512; ++j)
            for (std::uint32_t i = 0; i < 512; ++i)
                if (const double d = std::hypot(i - x, j - y); d < r && d > r - 4) want[1].insert(i + 512 * j);
    }
    for (const double b : {0.2, 0.5, 1.0, 2.0, 4.0}) {
        auto plan = rf::plan_forced(spec, want);
        const auto t = std::chrono::steady_clock::now();
        rf::fill_plan(spec, plan, std::vector<rf::ActiveTiles>(2), std::vector<rf::FillCost>{one(1.0, b, 1.0, 0.0), one(2.0, 2 * b, 2.0, 0.0)});
        MESSAGE("face ", b, ": ", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(), " ms, tiles ", plan[1].tiles.size(), ", filled ", plan[1].filled);
    }
}
