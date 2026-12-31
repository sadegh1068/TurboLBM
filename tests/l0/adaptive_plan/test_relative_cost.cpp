#include <doctest/doctest.h>

#include <vector>

#include "sim/refine/regrid_plan.hpp"

using turbolbm::sim::refine::LevelLoad;
using turbolbm::sim::refine::relative_cost;

TEST_CASE("AMR: the cost estimate follows the measured times") {
    struct Row {
        int dim;
        std::uint32_t block;
        std::uint64_t root;
        std::vector<LevelLoad> levels;
        double measured, off;
    };
    const Row rows[] = {{3, 8, 2048000, {{1638400, 870000}}, 0.566, 0.15},   {3, 8, 2048000, {{6553600, 930000}}, 1.192, 0.05},   {3, 8, 2048000, {{11763712, 1080000}}, 1.894, 0.06},
                        {3, 16, 2457600, {{3932160, 890000}}, 0.635, 0.12},  {3, 16, 2457600, {{7864320, 800000}}, 0.921, 0.05},  {3, 16, 2621440, {{5046272, 230000}}, 0.528, 0.08},
                        {2, 8, 262144, {{123904, 13872}}, 0.415, 0.10},      {2, 8, 262144, {{133120, 14992}, {219136, 23304}}, 0.137, 0.35},
                        // stored whole (rr, runs through the front end, regrids included)
                        {3, 8, 2048000, {{5513216, 578560, true}}, 0.755, 0.06},    {3, 8, 2048000, {{8413184, 720896, true}}, 1.085, 0.06},     {3, 16, 2048000, {{7536640, 491520, true}}, 0.800, 0.10},
                        {3, 16, 2048000, {{11829248, 573440, true}}, 1.173, 0.05},  {3, 16, 2359296, {{5505024, 245760, true}}, 0.468, 0.10},    {2, 8, 294912, {{68864, 2896, true}}, 0.260, 0.10},
                        {2, 8, 294912, {{505344, 13824, true}}, 0.660, 0.10},       {2, 8, 294912, {{1155072, 3072, true}}, 1.200, 0.10}};
    for (const Row& r : rows) {
        const double c = relative_cost(r.dim, r.block, r.root, r.levels);
        CAPTURE(r.block);
        CAPTURE(r.root);
        CHECK(c == doctest::Approx(r.measured).epsilon(r.off));
    }
}

TEST_CASE("AMR: limits of the cost estimate") {
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{0, 0}}) == doctest::Approx(1.0 / 16).epsilon(0.01));          // no tile: the root alone
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{0, 0}, {0, 0}}) == doctest::Approx(1.0 / 256).epsilon(0.01));
    const LevelLoad all{std::uint64_t{8} << 24, 0};
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{all}) > 1.0);   // everything refined: never cheaper than the uniform grid
    CHECK(relative_cost(3, 32, 1u << 24, std::vector<LevelLoad>{all}) > 1.0);
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{std::uint64_t{8} << 24, 0, true, true}}) == 1.0);   // stored whole and coupled to nothing: it is a uniform grid then
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{std::uint64_t{8} << 24, 0, true, false}}) > 1.0);
    CHECK(relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{std::uint64_t{7} << 24, 0, true, true}}) != 1.0);
    double last = 0.0;
    for (std::uint64_t n = 1; n <= 8; ++n) {   // more tiles cost more
        const double c = relative_cost(3, 16, 1u << 24, std::vector<LevelLoad>{{n << 24, 100000}});
        CHECK(c > last);
        last = c;
    }
}

TEST_CASE("AMR: the cost is that of the uniform grid only when nothing but the last level is stepped") {
    const std::uint64_t root = 1u << 24;
    const LevelLoad one{8 * root, 0, true, true}, two{64 * root, 0, true, true};
    const auto cost = [&](std::vector<LevelLoad> v) { return relative_cost(3, 16, root, v); };
    CHECK(cost({one}) == 1.0);
    CHECK(cost({{8 * root, 0, true, false}, two}) == 1.0);
    LevelLoad x = two;
    x.alone = false;
    CHECK(cost({one, x}) > 1.0);   // `alone` of a level that is not the last one says nothing
    x = two;
    x.ghosts = 1000;
    CHECK(cost({one, x}) != 1.0);
    x = two;
    x.cells -= 32 * 32 * 32;
    CHECK(cost({one, x}) != 1.0);
}
