#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include "base/error.hpp"
#include "sim/refine/tiles.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

rf::TileSpec spec(int dim, std::array<std::uint32_t, 3> root, std::uint32_t level, std::uint32_t cap, std::array<bool, 3> per = {true, true, true}) {
    rf::TileSpec s;
    s.dim = dim;
    s.root = root;
    s.level = level;
    s.block = 4;
    s.capacity = cap;
    s.periodic = per;
    return s;
}

}  // namespace

TEST_CASE("AMR tiles: candidates, ids, storage and the owner of a global cell") {
    rf::TileGrid g(spec(3, {8, 12, 16}, 2, 5));
    CHECK(g.candidates() == std::array<std::uint32_t, 3>{4, 6, 8});
    CHECK(g.cells() == std::array<std::uint32_t, 3>{32, 48, 64});
    CHECK(g.stored_shape() == std::array<std::uint32_t, 3>{12, 12, 60});
    CHECK(g.id({3, 5, 7}) == 4u * 6u * 8u - 1u);
    CHECK(g.index(g.id({1, 4, 6})) == std::array<std::uint32_t, 3>{1, 4, 6});
    CHECK(g.neighbour(g.id({0, 0, 0}), {-1, 0, 1}) == g.id({3, 0, 1}));
    const std::vector<std::uint32_t> t = {g.id({2, 1, 0}), g.id({0, 0, 0})};
    g.assign(t);
    CHECK(g.locate({16 + 3, 8 + 7, 5}) == g.stored(0, {2 + 3, 2 + 7, 2 + 5}));
    CHECK(g.locate({0, 0, 0}) == g.stored(1, {2, 2, 2}));
    CHECK(g.locate({8, 0, 0}) == rf::kNoTile);
    const auto x = g.coord0(g.id({1, 0, 0}), {2, 2, 2});   // the first interior cell of the second tile: 2 cells of level 0 from the edge at -0.5
    CHECK(x[0] == doctest::Approx(-0.5 + 2.0 + 0.125));
    rf::TileGrid walls(spec(2, {8, 8, 1}, 1, 2, {false, true, true}));
    CHECK(walls.neighbour(walls.id({0, 0, 0}), {-1, 0, 0}) == rf::kNoTile);
    CHECK(walls.neighbour(walls.id({0, 0, 0}), {0, -1, 0}) == walls.id({0, 1, 0}));
}

TEST_CASE("AMR tiles: a change of the set removes, adds into the lowest free slots, and closes the holes; random sets") {
    rf::TileGrid g(spec(2, {24, 24, 1}, 1, 20));
    std::mt19937 rng(3);
    for (int round = 0; round < 300; ++round) {
        std::vector<std::uint32_t> all(g.candidate_count());
        for (std::uint32_t i = 0; i < all.size(); ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(rng() % 21);
        const std::vector<std::uint32_t> before = g.slots();
        const rf::TileChange c = g.plan(all);
        CHECK(g.slots() == before);
        std::set<std::uint32_t> want(all.begin(), all.end()), have(c.slots.begin(), c.slots.end());
        CHECK(want == have);
        CHECK(c.slots.size() == all.size());
        std::vector<std::uint32_t> content(20, rf::kNoTile);   // replays the change on a model of the storage
        for (std::size_t s = 0; s < before.size(); ++s)
            if (want.count(before[s]) != 0) content[s] = before[s];
        for (const rf::TileMove& m : c.moved) {
            CHECK(content[m.from] == m.id);
            CHECK(content[m.to] == rf::kNoTile);
            content[m.to] = m.id;
            content[m.from] = rf::kNoTile;
        }
        for (const std::uint32_t id : c.added) {
            const std::size_t s = static_cast<std::size_t>(std::find(c.slots.begin(), c.slots.end(), id) - c.slots.begin());
            CHECK(content[s] == rf::kNoTile);
            content[s] = id;
        }
        content.resize(c.slots.size());
        CHECK(content == c.slots);
        g.assign(c.slots);
        CHECK(g.plan(all).empty());
        CHECK(g.plan(all).moved.empty());
    }
}

TEST_CASE("AMR tiles: refusals of a grid and of a set, and the nesting rule") {
    const auto kind = [](auto&& go) {
        try {
            go();
        } catch (const turbolbm::Error& e) {
            return static_cast<int>(e.kind());
        }
        return -1;
    };
    const int cfg = static_cast<int>(turbolbm::ErrorKind::Configuration), arg = static_cast<int>(turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind([] { rf::TileGrid g(spec(2, {10, 8, 1}, 1, 1)); }) == cfg);
    CHECK(kind([] { rf::TileGrid g(spec(2, {8, 8, 1}, 1, 0)); }) == cfg);
    CHECK(kind([] { rf::TileGrid g(spec(3, {512, 512, 512}, 16, 1)); }) == cfg);   // 2^66 candidates: the product of the axes has no place in 64 bits
    CHECK(kind([] {
              rf::TileSpec s = spec(2, {10, 10, 1}, 1, 1);
              s.block = 5;
              rf::TileGrid g(s);
          }) == cfg);
    const rf::TileGrid p(spec(2, {16, 16, 1}, 1, 16)), c(spec(2, {16, 16, 1}, 2, 16));
    CHECK(kind([&] { (void)p.plan(std::vector<std::uint32_t>{1, 1}); }) == arg);
    CHECK(kind([&] { (void)p.plan(std::vector<std::uint32_t>{16}); }) == arg);
    CHECK(kind([&] { (void)p.plan(std::vector<std::uint32_t>(17, 0)); }) == arg);
    // the child (2, 2) is the low corner block of the parent tile (1, 1): it needs the tiles (0..1, 0..1)
    const std::vector<std::uint32_t> child = {c.id({2, 2, 0})};
    CHECK(rf::nesting_error(p, std::vector<std::uint32_t>{p.id({0, 0, 0}), p.id({1, 0, 0}), p.id({0, 1, 0}), p.id({1, 1, 0})}, c, child).empty());
    CHECK_FALSE(rf::nesting_error(p, std::vector<std::uint32_t>{p.id({1, 0, 0}), p.id({0, 1, 0}), p.id({1, 1, 0})}, c, child).empty());
}

TEST_CASE("AMR tiles: a level stored whole gives every cell one place, and the ghost cells of a tile are the cells beside it") {
    for (const int dim : {2, 3})
        for (const std::uint32_t block : {4u, 6u, 8u}) {
            CAPTURE(dim);
            CAPTURE(block);
            rf::TileSpec s = spec(dim, {2 * block, 3 * block, dim == 3 ? 2 * block : 1}, 1, 3, {true, false, true});
            s.block = block;
            s.whole = true;
            rf::TileGrid g(s);
            const std::array<std::uint32_t, 3> n = g.cells(), t = g.tile_shape();
            CHECK(g.stored_shape() == n);
            CHECK(g.brick()[0] != 0u);
            std::vector<std::uint8_t> seen(g.stored_cells(), 0);
            std::size_t twice = 0, parts = 0;
            for (std::uint32_t z = 0; z < n[2]; ++z)
                for (std::uint32_t y = 0; y < n[1]; ++y)
                    for (std::uint32_t x = 0; x < n[0]; ++x) {
                        const std::uint32_t at = g.at({x, y, z});
                        REQUIRE(at < seen.size());
                        twice += seen[at]++;
                        parts += at != g.axis_part(0, x) + g.axis_part(1, y) + g.axis_part(2, z);
                    }
            CHECK(twice == 0u);   // as many places as cells: each is taken once
            CHECK(parts == 0u);

            const std::vector<std::uint32_t> use = {g.id({1, 0, 0}), g.id({0, 2, 0})};
            const rf::TileChange c = g.plan(use);
            CHECK(c.slots == std::vector<std::uint32_t>{use[0], use[1]});   // ascending
            CHECK(c.moved.empty());
            g.assign(c.slots);
            CHECK(g.plan(use).empty());
            const std::uint32_t w = 2 * block, z0 = dim == 3 ? 1 : 0;
            CHECK(g.places()[0] == std::array<std::uint32_t, 4>{w, 0, 0, 0});
            CHECK(g.places()[1] == std::array<std::uint32_t, 4>{0, 2 * w, 0, 0});
            CHECK(g.locate({w, 1, z0}) == g.at({w, 1, z0}));
            CHECK(g.locate({0, 1, z0}) == rf::kNoTile);   // no tile in use holds it, but it has a place
            std::size_t wrong = 0;
            for (std::uint32_t k = 0; k < t[2]; ++k)
                for (std::uint32_t j = 0; j < t[1]; ++j)
                    for (std::uint32_t i = 0; i < t[0]; ++i) {   // tile (1, 0, 0): x and z wrap, below y = 0 there is nothing
                        const std::uint32_t got = g.stored(0, {i, j, k});
                        const std::uint32_t z = dim == 3 ? (k + n[2] - 2) % n[2] : 0;
                        wrong += got != (j < 2 ? rf::kNoTile : g.at({(w + i + n[0] - 2) % n[0], j - 2, z}));
                    }
            CHECK(wrong == 0u);
        }
}
