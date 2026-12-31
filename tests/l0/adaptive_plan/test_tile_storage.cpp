#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "sim/refine/regrid_plan.hpp"

namespace rf = turbolbm::sim::refine;

TEST_CASE("AMR tile_storage: the estimate for the coupler decides at the edge of the memory") {
    for (const std::uint64_t block : {4u, 8u, 16u}) {
        CAPTURE(block);
        rf::TileDemand d;
        const std::uint64_t in = 2 * block, all = in + 4;
        d.candidates = 1000;
        d.inside = in * in * in;
        d.cells = all * all * all;
        d.bytes = 100 * d.cells;
        d.largest = 76 * d.cells;
        const double level = 100.0 * static_cast<double>(d.candidates * d.inside), lists = 0.3 * 100.0 * static_cast<double>(d.candidates * (d.cells - d.inside));
        CHECK(lists / level == doctest::Approx(block == 16 ? 0.13 : block == 8 ? 0.29 : 0.71).epsilon(0.03));
        rf::TileMemory m;
        m.root = 1000000;
        const double buffer = 4.0 * static_cast<double>(d.candidates * d.inside);   // f32
        for (const double part : {0.995, 1.005}) {
            CAPTURE(part);
            m.device = static_cast<std::uint64_t>(part * (level + lists + buffer + 1e6) / 0.85);
            const rf::TileStorage s = rf::tile_storage(std::vector<rf::TileDemand>{d}, m);
            REQUIRE(s.whole.size() == 1);
            CHECK(static_cast<bool>(s.whole[0]) == (part > 1.0));
        }
    }
}

namespace {

// Levels of `per` bytes per cell, 76 of them in the largest buffer; every level has 8 times the candidates of the one before it.
std::vector<rf::TileDemand> demand(std::size_t levels, std::uint64_t candidates, std::uint64_t block, std::uint64_t per) {
    std::vector<rf::TileDemand> v;
    for (std::size_t l = 0; l < levels; ++l, candidates *= 8) {
        const std::uint64_t in = 2 * block, all = in + 4, cells = all * all * all;
        v.push_back({candidates, cells, per * cells, 76 * cells, in * in * in});
    }
    return v;
}

}  // namespace

TEST_CASE("AMR tile_storage: two levels of a jet on 8 GB, level 1 is whole with WALE too") {
    // Root 320 x 256 x 32, block 16, max_tiles (200, 580): the footprints of the registry are 93 bytes per cell, and 97 with the eddy viscosity of WALE.
    const std::vector<std::uint32_t> wanted = {200, 580};
    for (const std::uint64_t mib : {8151u, 8192u})   // two sizes that 8 GB cards report
        for (const std::uint64_t per : {93u, 97u}) {
            CAPTURE(mib);
            CAPTURE(per);
            const std::vector<rf::TileDemand> d = demand(2, 640, 16, per);
            rf::TileMemory m{per * 320 * 256 * 32, mib << 20, (mib << 20) / 4, false};
            const rf::TileStorage s = rf::tile_storage(d, m, wanted), slots = rf::tile_storage(d, m, wanted, true);
            CHECK(s.whole == std::vector<bool>{true, false});
            CHECK(slots.whole == std::vector<bool>{false, false});
            CHECK(s.capacity[0] == 640u);
            CHECK(s.bytes == per * 640 * 32768);
            if (per == 97) CHECK(s.capacity[1] == slots.capacity[1]);   // level 1 is whole by the last step, which takes nothing from level 2
            else CHECK(s.capacity[1] < slots.capacity[1]);              // level 1 takes less than half of the budget and all its candidates come first
            CHECK(rf::tile_storage(d, m, std::vector<std::uint32_t>{200, 5120}).whole[0] == (per == 93));   // no room beside all tiles of level 2; at 93 bytes level 1 takes less than half of the budget
            m.max_alloc = 1500000000;   // less than the populations of level 1
            CHECK(rf::tile_storage(d, m, wanted).whole == std::vector<bool>{false, false});
        }
}

TEST_CASE("AMR tile_storage: the last step takes no tiles from a finer level, and the sum stays within the memory") {
    // `least`: the tiles from the first part of the rule alone, in which a level takes at most half of what is left of the budget.
    std::mt19937 rng(5);
    std::size_t more = 0, same = 0;
    for (int i = 0; i < 4000; ++i) {
        const std::size_t levels = 2 + rng() % 3;
        const std::vector<rf::TileDemand> d = demand(levels, 1 + rng() % 2000, std::uint64_t{4} << rng() % 3, 80 + rng() % 40);
        const rf::TileMemory m{1000000ull * (rng() % 1000), (1ull << 30) * (1 + rng() % 24), rng() % 2 == 0 ? 0 : (1ull << 30) * (1 + rng() % 6), rng() % 4 == 0};
        std::vector<std::uint32_t> wanted;
        for (std::size_t l = 0; l < levels && i % 2 == 0; ++l) wanted.push_back(1 + rng() % 3000);
        const rf::TileStorage now = rf::tile_storage(d, m, wanted);
        if (std::find(now.whole.begin(), now.whole.end(), false) == now.whole.end()) continue;   // all levels whole: the first part
        std::size_t n = 0;
        rf::TileMemory rest = m;
        for (double left = static_cast<double>(rf::tile_budget(m)); n + 1 < levels; ++n) {
            const double bytes = static_cast<double>(d[n].bytes) / static_cast<double>(d[n].cells) * static_cast<double>(d[n].inside * d[n].candidates);
            const bool fits = m.max_alloc == 0 || 76.0 * static_cast<double>(d[n].inside * d[n].candidates) <= static_cast<double>(m.max_alloc);
            if (!fits || static_cast<double>(d[n].inside * d[n].candidates) >= 4294967294.0 || bytes > 0.5 * left) break;
            left -= bytes;
            rest.root += static_cast<std::uint64_t>(bytes);
        }
        const std::vector<std::uint32_t> slots = rf::default_capacity(std::span(d).subspan(n), rest);
        double sum = static_cast<double>(m.root);
        std::size_t whole = 0;
        for (std::size_t l = 0; l < levels; ++l) {
            const std::uint64_t least = l < n ? d[l].candidates : slots[l - n], tiles = wanted.empty() ? now.capacity[l] : std::min<std::uint64_t>(wanted[l], d[l].candidates);
            CHECK(now.capacity[l] >= least);
            if (l < n) CHECK(static_cast<bool>(now.whole[l]));
            if (!now.whole[l]) CHECK(now.capacity[l] == least);
            whole += now.whole[l] ? 1u : 0u;
            CHECK(static_cast<bool>(now.whole[l]) == (l < whole));   // from the coarse end
            const double cells = static_cast<double>(now.whole[l] ? d[l].candidates * d[l].inside : tiles * d[l].cells), per = static_cast<double>(d[l].bytes) / static_cast<double>(d[l].cells);
            sum += per * cells + 0.3 * per * static_cast<double>((d[l].cells - d[l].inside) * (now.whole[l] ? d[l].candidates : tiles));
        }
        CHECK(whole < levels);
        if (whole > n) CHECK(sum <= (m.cpu ? 0.25 : 0.85) * static_cast<double>(m.device) * (1.0 + 1e-9));
        ++(whole > n ? more : same);
    }
    CHECK(more > 100u);
    CHECK(same > 100u);
}
