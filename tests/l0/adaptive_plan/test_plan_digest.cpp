#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "sim/refine/regrid_plan.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

struct Batch {
    std::uint64_t digest = 14695981039346656037ull;   // FNV-1a over the 32-bit numbers of the plans
    int filled = 0, all = 0, dropped = 0, blocked = 0;   // plans of that kind
    void add(std::uint32_t v) { digest = (digest ^ v) * 1099511628211ull; }
};

Batch batch(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto draw = [&](std::uint32_t n) { return static_cast<std::uint32_t>(rng() % n); };   // the distributions of the library differ between implementations
    Batch out;
    for (int run = 0; run < 1000; ++run) {
        rf::PlanSpec s;
        s.dim = draw(2) == 0 ? 2 : 3;
        s.block = 8;
        s.levels = 1 + draw(2);
        s.dwell = 1 + draw(3);
        for (std::size_t a = 0; a < 3; ++a) {
            s.root[a] = a < static_cast<std::size_t>(s.dim) ? 8 * (1 + draw(s.dim == 2 ? 9 : 4)) : 1;
            s.periodic[a] = a < static_cast<std::size_t>(s.dim) && draw(2) == 0;
        }
        const bool limited = draw(3) == 0, scarce = draw(3) == 0, alone = draw(2) == 0, exact = draw(2) == 0;
        std::vector<std::uint32_t> count;
        for (std::uint32_t l = 1; l <= s.levels; ++l) {
            const std::array<std::uint32_t, 3> n = s.candidates(l);
            count.push_back(n[0] * n[1] * n[2]);
            s.capacity.push_back(scarce ? 1 + draw(count.back()) : count.back());
            s.eligible.emplace_back();
            for (std::uint32_t i = 0; limited && i < count.back(); ++i) s.eligible.back().push_back(draw(12) != 0 ? 1 : 0);
        }
        std::vector<rf::FillCost> costs;   // whole numbers give sets of equal cost, the others sums that are rounded
        for (std::uint32_t l = 1; l <= s.levels; ++l) {
            const double steps = l == 1 ? 1.0 : 2.0, unit = exact ? 1.0 : 1.137;
            const auto some = [&](std::uint32_t lo, std::uint32_t n) { return steps * unit * static_cast<double>(lo + draw(n)); };
            costs.push_back({some(8, 4), {some(1, 12), some(1, 12), s.dim == 3 ? some(1, 12) : 0.0}, some(7, 3), alone ? some(5, 4) : 0.0, some(0, 20)});
        }
        const std::uint32_t rare = 2 + draw(12);
        std::vector<rf::ActiveTiles> active;
        for (int turn = 0; turn < 4; ++turn) {
            std::vector<rf::Signals> signals(s.levels);
            for (std::uint32_t l = 1; l <= s.levels; ++l)
                for (std::uint32_t i = 0; i < count[l - 1]; ++i) {
                    if (draw(5) == 0) continue;   // not evaluated
                    rf::BlockSignal b;
                    b.max = static_cast<float>(draw(5));
                    if (draw(rare) == 0) b.reach_hi = static_cast<std::uint32_t>(rng() & rng()) & 0x7FFFFFFu;
                    b.reach_lo = b.reach_hi;
                    if (draw(rare) == 0) b.reach_lo |= static_cast<std::uint32_t>(rng() & rng()) & 0x7FFFFFFu;
                    signals[l - 1].emplace_back(i, b);
                }
            std::vector<rf::LevelPlan> plan = rf::plan_regrid(s, active, signals);
            rf::fill_plan(s, plan, active, costs);
            active.clear();
            bool filled = false, all = true, dropped = false, blocked = false;
            for (std::uint32_t l = 1; l <= s.levels; ++l) {
                const rf::LevelPlan& p = plan[l - 1];
                for (const std::uint32_t v : {p.dropped, p.blocked, p.filled, static_cast<std::uint32_t>(p.tiles.size())}) out.add(v);
                for (const auto& [id, idle] : p.tiles) {
                    out.add(id);
                    out.add(idle);
                }
                filled = filled || p.filled != 0;
                all = all && p.tiles.size() == count[l - 1];
                dropped = dropped || p.dropped != 0;
                blocked = blocked || p.blocked != 0;
                active.push_back(p.tiles);
            }
            out.filled += filled;
            out.all += all;
            out.dropped += dropped;
            out.blocked += blocked;
        }
    }
    return out;
}

}  // namespace

TEST_CASE("AMR plan_regrid and fill_plan: the stored sets of 12000 random plans") {
    // A change of the planner that is meant to change its sets needs new numbers here.
    const std::array<std::uint64_t, 3> stored{0xb766ecdbfeb9eb80ull, 0xa1f16a6e5ced0444ull, 0x2f89e97f7e4eb5abull};
    for (std::uint32_t seed = 1; seed <= stored.size(); ++seed) {
        CAPTURE(seed);
        const Batch b = batch(seed);
        MESSAGE("of 4000 plans " << b.filled << " with filled tiles, " << b.all << " with all blocks, " << b.dropped << " with dropped, " << b.blocked << " with blocked ones");
        CHECK(b.digest == stored[seed - 1]);
        for (const int kind : {b.filled, b.all, b.dropped, b.blocked}) CHECK(kind > 100);
    }
}
