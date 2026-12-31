#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "sim/refine/tile_lists.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

rf::TileGrid grid(int dim, std::uint32_t B, bool periodic, std::mt19937& rng) {
    rf::TileSpec s;
    s.dim = dim;
    s.block = B;
    s.root = {4 * B, 3 * B, dim == 3 ? 3 * B : 1};
    s.periodic = {periodic, periodic, periodic};
    s.capacity = 36;
    rf::TileGrid g(s);
    std::vector<std::uint32_t> ids;
    for (std::uint32_t i = 0; i < g.candidate_count(); ++i)
        if (rng() % 3 != 0) ids.push_back(i);
    g.assign(ids);
    return g;
}

}

TEST_CASE("The groups of the prolongation hold every parent cell once, with the stencil of the plain table") {
    std::mt19937 rng(7);
    for (const int dim : {2, 3})
        for (const std::uint32_t B : {4u, 6u, 8u, 10u, 16u})
            for (const bool periodic : {true, false}) {
                CAPTURE(dim);
                CAPTURE(B);
                CAPTURE(periodic);
                const rf::TileGrid g = grid(dim, B, periodic, rng);
                const rf::TileTables t = rf::TileLists(g.spec()).tables(g, nullptr);
                const rf::StencilGroup limit = rf::StencilGroup::of(dim);
                const std::size_t n = dim == 3 ? 27 : 9, groups = t.group_cells.size() / limit.cells;
                REQUIRE(t.parent_count > 0);
                REQUIRE(t.group_cells.size() == groups * limit.cells);
                REQUIRE(t.group_ghosts.size() == groups * limit.parents * 4);
                std::map<std::array<std::uint32_t, 3>, std::uint32_t> entry;
                for (std::size_t i = 0; i < t.ghosts.size(); i += 4) entry[{t.ghosts[i], t.ghosts[i + 1], t.ghosts[i + 2]}] = t.ghosts[i + 3];
                std::size_t found = 0, bad = 0;
                for (std::size_t i = 0; i < t.group_ghosts.size(); i += 4) {
                    const std::uint32_t w = t.group_ghosts[i + 3], corner = w & 255u, row = (w >> 8) & 255u, layer = (w >> 16) & 255u;
                    if (w == 0) continue;
                    const auto it = entry.find({t.group_ghosts[i], t.group_ghosts[i + 1], t.group_ghosts[i + 2]});
                    REQUIRE(it != entry.end());
                    const std::size_t cells = i / 4 / limit.parents * limit.cells;
                    for (std::uint32_t s = 0; s < n; ++s) {
                        const std::uint32_t c = corner + s % 3 + row * (s / 3 % 3) + layer * (s / 9);
                        REQUIRE(c < limit.cells);
                        bad += t.group_cells[cells + c] == t.parent_stencil[it->second * n + s] ? 0u : 1u;
                    }
                    entry.erase(it);   // once only
                    ++found;
                }
                CHECK(bad == 0u);
                CHECK(found == t.parent_count);
                // every cell of the snapshot knows its place
                for (std::size_t i = 0; i < t.snap_cells.size(); i += 4) bad += t.snap_cells[i + 3] == i / 4 ? 0u : 1u;
                CHECK(bad == 0u);
            }
}

TEST_CASE("The stencils of the prolongation name the right parent cells, and a parent cell under a tile has one place in the snapshot") {
    std::mt19937 rng(23);
    for (const bool whole : {false, true})
        for (const int dim : {2, 3})
            for (const std::uint32_t B : {4u, 6u, 8u, 16u})
                for (const bool periodic : {true, false}) {
                    CAPTURE(whole);
                    CAPTURE(dim);
                    CAPTURE(B);
                    CAPTURE(periodic);
                    rf::TileSpec spec = grid(dim, B, periodic, rng).spec();
                    spec.whole = whole;
                    rf::TileGrid g(spec);
                    std::vector<std::uint32_t> ids;
                    for (std::uint32_t i = 0; i < g.candidate_count(); ++i)
                        if (rng() % 3 != 0) ids.push_back(i);
                    g.assign(ids);
                    rf::KeptCells kept;   // of some tiles
                    for (std::uint32_t i = 0; i < g.candidate_count(); i += 3) {
                        kept[i].resize(B * B * (dim == 3 ? B : 1));
                        for (std::uint8_t& c : kept[i]) c = rng() % 5 == 0 ? 1 : 0;
                    }
                    const rf::TileTables t = rf::TileLists(spec).tables(g, nullptr, false, kept);
                    const rf::StencilGroup limit = rf::StencilGroup::of(dim);
                    const std::size_t last = dim == 3 ? 2 : 1;
                    std::map<std::array<std::uint32_t, 3>, std::set<std::int32_t>> covered;   // the places of the cells under tiles
                    std::size_t bad = 0, foreign = 0;
                    for (std::size_t i = 0; i < t.group_ghosts.size(); i += 4) {
                        const std::uint32_t w = t.group_ghosts[i + 3], corner = w & 255u, row = (w >> 8) & 255u, layer = (w >> 16) & 255u;
                        if (w == 0) continue;
                        std::array<std::int64_t, 3> c{};   // the parent cell; its first child is an even cell of the level
                        std::uint32_t own = rf::kNoTile;
                        if (whole) {
                            for (std::size_t a = 0; a <= last; ++a) c[a] = t.group_ghosts[i + a] / 2;
                        } else {
                            own = g.slots()[t.group_ghosts[i + last] / g.tile_shape()[last]];
                            for (std::size_t a = 0; a <= last; ++a) c[a] = static_cast<std::int64_t>(g.index(own)[a]) * B + t.group_ghosts[i + a] % g.tile_shape()[a] / 2 - 1;
                        }
                        for (std::uint32_t s = 0; s < (dim == 3 ? 27u : 9u); ++s) {
                            const std::array<std::int64_t, 3> d = {static_cast<std::int64_t>(s % 3) - 1, static_cast<std::int64_t>(s / 3 % 3) - 1, dim == 2 ? 0 : static_cast<std::int64_t>(s / 9) - 1};
                            std::array<std::uint32_t, 3> e{}, tile{};
                            bool outside = false;
                            for (std::size_t a = 0; a <= last; ++a) {
                                const std::int64_t n = g.cells()[a] / 2, v = c[a] + d[a];
                                outside = outside || (!periodic && (v < 0 || v >= n));
                                e[a] = static_cast<std::uint32_t>((v % n + n) % n);
                                tile[a] = e[a] / B;
                            }
                            const std::int32_t at = t.group_cells[i / 4 / limit.parents * limit.cells + corner + s % 3 + row * (s / 3 % 3) + layer * (s / 9)];
                            if (outside || at < 0) {
                                bad += outside && at == -1 ? 0u : 1u;
                                continue;
                            }
                            for (std::size_t a = 0; a < 3; ++a) bad += t.snap_cells[4 * static_cast<std::size_t>(at) + a] == e[a] ? 0u : 1u;
                            if (g.slot_of(g.id(tile)) == rf::kNoTile) continue;
                            covered[e].insert(at);
                            foreign += !whole && g.id(tile) != own ? 1u : 0u;
                        }
                    }
                    CHECK(bad == 0u);
                    if (!whole) CHECK(foreign > 0u);
                    std::set<std::int32_t> places;
                    for (const auto& [cell, at] : covered) {
                        bad += at.size() == 1 ? 0u : 1u;
                        places.insert(at.begin(), at.end());
                    }
                    CHECK(bad == 0u);
                    // the restriction finds these places: every one once, with the cell it restricts
                    const rf::RestrictionBlock block = rf::RestrictionBlock::of(dim);
                    std::set<std::int32_t> written;
                    REQUIRE(t.shell_places.size() == t.shell.size() / 2 * block.cells);
                    for (std::size_t i = 0; i < t.shell_places.size(); ++i) {
                        if (t.shell_places[i] == rf::kNoTile) continue;
                        const std::uint32_t head = t.shell[i / block.cells * 2], first = head & ((1u << 30) - 1), thin = head >> 30, j = static_cast<std::uint32_t>(i % block.cells);
                        std::array<std::uint32_t, 3> n = {block.side, block.side, dim == 3 ? block.side : 1u};
                        n[thin] = 2;
                        const std::uint32_t cells = B * B * (dim == 3 ? B : 1), c = first % cells;
                        const std::array<std::uint32_t, 3> in = {c % B + j % n[0], c / B % B + j / n[0] % n[1], c / (B * B) + j / (n[0] * n[1])}, tile = g.index(g.slots()[first / cells]);
                        for (std::size_t a = 0; a < 3; ++a) bad += t.snap_cells[4 * static_cast<std::size_t>(t.shell_places[i]) + a] == tile[a] * (a <= last ? B : 1) + in[a] ? 0u : 1u;
                        bad += written.insert(static_cast<std::int32_t>(t.shell_places[i])).second ? 0u : 1u;
                    }
                    CHECK(bad == 0u);
                    CHECK(places == written);
                }
}

TEST_CASE("The blocks of the restriction hold every covered cell near an open side and every kept cell once") {
    std::mt19937 rng(11);
    for (const int dim : {2, 3})
        for (const std::uint32_t B : {4u, 6u, 8u, 10u, 16u})
            for (const std::uint32_t shell : {2u, 3u}) {
                CAPTURE(dim);
                CAPTURE(B);
                CAPTURE(shell);
                const rf::TileGrid g = grid(dim, B, false, rng);
                const std::uint32_t Bz = dim == 3 ? B : 1, per = B * B * Bz;
                rf::KeptCells kept;   // of some tiles, in use or not
                for (std::uint32_t id = 0; id < g.candidate_count(); id += 2) {
                    kept[id].resize(per);
                    for (std::uint32_t i = 0; i < 5; ++i) kept[id][rng() % per] = 1;
                }
                const rf::TileTables t = rf::TileLists(g.spec(), shell).tables(g, nullptr, true, kept);
                const rf::RestrictionBlock block = rf::RestrictionBlock::of(dim);
                std::set<std::uint32_t> want, got;
                for (std::uint32_t slot = 0; slot < g.active(); ++slot)
                    for (std::uint32_t c = 0; c < per; ++c) {
                        const std::array<std::uint32_t, 3> at = {c % B, c / B % B, c / (B * B)};
                        const auto it = kept.find(g.slots()[slot]);
                        bool near = it != kept.end() && it->second[c] != 0;
                        for (int d = 0; d < 27; ++d) {
                            const std::array<int, 3> s = {d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1};
                            if (d == 13 || (dim == 2 && s[2] != 0)) continue;
                            const std::uint32_t nb = g.neighbour(g.slots()[slot], s);
                            if (nb == rf::kNoTile || g.slot_of(nb) != rf::kNoTile) continue;
                            bool in = true;
                            for (std::size_t a = 0; a < 3; ++a) in = in && (s[a] == 0 || (s[a] < 0 ? at[a] < shell : at[a] + shell >= B));
                            near = near || in;
                        }
                        if (near) want.insert(slot * per + c);
                    }
                bool once = true, inside = true;
                for (std::size_t i = 0; i < t.shell.size(); i += 2) {
                    const std::uint32_t thin = t.shell[i] >> 30, first = t.shell[i] & 0x3fffffffu, c = first % per;
                    const std::array<std::uint32_t, 3> n = {thin == 0 ? 2 : block.side, thin == 1 ? 2 : block.side, thin == 2 ? 2 : block.side};
                    REQUIRE(thin < static_cast<std::uint32_t>(dim));
                    for (std::uint32_t b = 0; b < block.cells; ++b) {
                        if ((t.shell[i + 1] >> b & 1u) == 0u) continue;
                        const std::uint32_t x = c % B + b % n[0], y = c / B % B + b / n[0] % n[1], z = c / (B * B) + b / (n[0] * n[1]);
                        inside = inside && x < B && y < B && z < Bz;
                        once = got.insert(first / per * per + x + B * (y + B * z)).second && once;
                    }
                }
                CHECK(inside);
                CHECK(once);
                CHECK(got == want);
            }
}

TEST_CASE("The kept cells are those around fluid cells without a fluid child, and those that a kept cell of the parent level reads") {
    std::mt19937 rng(5);
    for (const int dim : {2, 3})
        for (const bool periodic : {true, false})
            for (const std::uint32_t reach : {1u, 2u})
                for (const bool second : {false, true}) {
                    CAPTURE(dim);
                    CAPTURE(periodic);
                    CAPTURE(reach);
                    CAPTURE(second);
                    using I3 = std::array<int, 3>;
                    const int B = 4, r = static_cast<int>(reach), z = dim == 3 ? 1 : 0, corners = dim == 3 ? 8 : 4;
                    rf::TileSpec up;
                    up.dim = dim;
                    up.block = 4;
                    up.root = {16, 12, dim == 3 ? 12u : 1u};
                    up.periodic = {periodic, periodic, periodic};
                    up.capacity = 1;
                    rf::TileSpec spec = up;
                    spec.level = second ? 2 : 1;
                    const rf::TileGrid above(up), g(spec);
                    const I3 n = {static_cast<int>(g.candidates()[0]) * B, static_cast<int>(g.candidates()[1]) * B, dim == 3 ? static_cast<int>(g.candidates()[2]) * B : 1};
                    std::set<I3> solid, want, got;   // solid: parent cells whose children are all walls, and some with a part of them only
                    std::set<I3> part, wall;         // wall: parent cells that are no fluid themselves
                    const auto any = [&] { return I3{static_cast<int>(rng() % static_cast<unsigned>(n[0])), static_cast<int>(rng() % static_cast<unsigned>(n[1])), static_cast<int>(rng() % static_cast<unsigned>(n[2]))}; };
                    for (int i = 0; i < 6; ++i) solid.insert(any());
                    for (int i = 0; i < 6; ++i) part.insert(any());
                    for (const I3& c : solid)
                        if (rng() % 3 == 0) wall.insert(c);
                    solid.insert(I3{0, 0, 0});   // through the ends
                    std::vector<std::uint32_t> walls;
                    const auto tile = [&](const I3& c) { return g.id({static_cast<std::uint32_t>(c[0] / B), static_cast<std::uint32_t>(c[1] / B), static_cast<std::uint32_t>(c[2] / B)}); };
                    for (const std::set<I3>* some : {&solid, &part})
                        for (const I3& c : *some)
                            if (std::find(walls.begin(), walls.end(), tile(c)) == walls.end()) walls.push_back(tile(c));
                    const auto child = [&](std::uint32_t id, std::array<std::uint32_t, 3> c) {
                        const std::array<std::uint32_t, 3> v = g.index(id);
                        const I3 p = {static_cast<int>(4 * v[0] + c[0] / 2), static_cast<int>(4 * v[1] + c[1] / 2), dim == 3 ? static_cast<int>(4 * v[2] + c[2] / 2) : 0};
                        return solid.count(p) == 0 && (part.count(p) == 0 || (c[0] + c[1] + c[2]) % 2 == 0);
                    };
                    const auto parent = [&](std::array<std::uint32_t, 3> p) { return wall.count(I3{static_cast<int>(p[0]), static_cast<int>(p[1]), static_cast<int>(p[2])}) == 0; };
                    const auto put = [&](I3 c) {
                        for (std::size_t a = 0; a < 3; ++a) {
                            if (periodic) c[a] = (c[a] + n[a]) % n[a];
                            if (c[a] < 0 || c[a] >= n[a]) return;
                        }
                        want.insert(c);
                    };
                    for (const I3& c : solid) {
                        if (wall.count(c) != 0) continue;
                        for (int dz = -r * z; dz <= r * z; ++dz)
                            for (int dy = -r; dy <= r; ++dy)
                                for (int dx = -r; dx <= r; ++dx) put({c[0] + dx, c[1] + dy, c[2] + dz});
                    }
                    rf::KeptCells first;
                    if (second) {
                        for (int i = 0; i < 3; ++i) {
                            const std::uint32_t id = rng() % above.candidate_count(), c = rng() % (dim == 3 ? 64u : 16u);
                            first[id].resize(dim == 3 ? 64 : 16);
                            first[id][c] = 1;
                            const std::array<std::uint32_t, 3> v = above.index(id);
                            const I3 p = {static_cast<int>(4 * v[0] + c % 4), static_cast<int>(4 * v[1] + c / 4 % 4), dim == 3 ? static_cast<int>(4 * v[2] + c / 16) : 0};
                            for (int s = 0; s < corners; ++s)
                                for (int dz = -r * z; dz <= r * z; ++dz)
                                    for (int dy = -r; dy <= r; ++dy)
                                        for (int dx = -r; dx <= r; ++dx) put({2 * p[0] + (s & 1) + dx, 2 * p[1] + (s >> 1 & 1) + dy, 2 * p[2] + (s >> 2) + dz});
                        }
                    }
                    for (const auto& [id, cells] : rf::kept_cells(g, walls, child, parent, second ? &above : nullptr, first, reach)) {
                        const std::array<std::uint32_t, 3> v = g.index(id);
                        REQUIRE(cells.size() == (dim == 3 ? 64u : 16u));
                        for (std::uint32_t c = 0; c < cells.size(); ++c)
                            if (cells[c] != 0) got.insert(I3{static_cast<int>(4 * v[0] + c % 4), static_cast<int>(4 * v[1] + c / 4 % 4), dim == 3 ? static_cast<int>(4 * v[2] + c / 16) : 0});
                    }
                    CHECK(!want.empty());
                    CHECK(got == want);
                }
}

TEST_CASE("The rows of a parent that rest are those with covered cells only that no restriction inside a run writes") {
    // On the root and on a parent that is a tile level itself, against the plain rule for every cell.
    std::mt19937 rng(17);
    std::size_t by_kept = 0, partly = 0;   // rows that make their steps for a kept cell alone; tiles with rows of both kinds
    for (const int dim : {2, 3})
        for (const std::uint32_t B : {4u, 6u, 8u, 16u})
            for (const bool periodic : {true, false})
                for (const std::uint32_t shell : {2u, 3u})
                    for (const std::uint32_t level : {1u, 2u}) {
                        if (level == 1 && B % 4 != 0) continue;   // the root takes no list
                        if (level == 2 && dim == 3 && B == 16) continue;   // large
                        CAPTURE(dim);
                        CAPTURE(B);
                        CAPTURE(periodic);
                        CAPTURE(shell);
                        CAPTURE(level);
                        rf::TileSpec spec;
                        spec.dim = dim;
                        spec.block = B;
                        spec.root = level == 1 ? std::array<std::uint32_t, 3>{5 * B, 4 * B, dim == 3 ? 4 * B : 1} : std::array<std::uint32_t, 3>{2 * B, 2 * B, dim == 3 ? 2 * B : 1};
                        spec.periodic = {periodic, periodic, periodic};
                        spec.whole = true;
                        rf::TileSpec up = spec;
                        spec.level = level;
                        rf::TileGrid g(spec), above(up);   // above: the parent when it is a tile level
                        std::vector<std::uint32_t> ids, some;
                        for (std::uint32_t i = 0; i < g.candidate_count(); ++i)
                            if (rng() % 12 != 0) ids.push_back(i);
                        for (std::uint32_t i = 0; i < above.candidate_count(); ++i)
                            if (i != 1) some.push_back(i);
                        const std::uint32_t Bz = dim == 3 ? B : 1, per = B * B * Bz;
                        g = [&] { spec.capacity = g.candidate_count(); rf::TileGrid full(spec); full.assign(ids); return full; }();
                        above = [&] { up.capacity = above.candidate_count(); rf::TileGrid full(up); full.assign(some); return full; }();
                        rf::KeptCells kept;   // of some tiles, in use or not
                        for (std::uint32_t id = 0; id < g.candidate_count(); id += 3) {
                            kept[id].resize(per);
                            for (std::uint32_t i = 0; i < 2; ++i) kept[id][rng() % per] = 1;
                        }
                        const std::array<std::uint32_t, 3> n = {g.candidates()[0] * B, g.candidates()[1] * B, g.candidates()[2] * Bz};
                        const auto edge = [&](const std::array<std::uint32_t, 3>& c) {   // a cell that no tile covers lies within `shell` cells
                            const int r = static_cast<int>(shell), rz = dim == 3 ? r : 0;
                            for (int k = -rz; k <= rz; ++k)
                                for (int j = -r; j <= r; ++j)
                                    for (int i = -r; i <= r; ++i) {
                                        std::array<int, 3> v = {static_cast<int>(c[0]) + i, static_cast<int>(c[1]) + j, static_cast<int>(c[2]) + k};
                                        bool in = true;
                                        for (std::size_t a = 0; a < 3; ++a) {
                                            const int m = static_cast<int>(n[a]);
                                            if (periodic) v[a] = (v[a] + m) % m;
                                            in = in && v[a] >= 0 && v[a] < m;
                                        }
                                        if (in && g.slot_of(g.id({static_cast<std::uint32_t>(v[0]) / B, static_cast<std::uint32_t>(v[1]) / B, static_cast<std::uint32_t>(v[2]) / Bz})) == rf::kNoTile) return true;
                                    }
                            return false;
                        };
                        // 0: rests, 1: makes its steps, 2: only because it is kept
                        const auto plain = [&](const std::array<std::uint32_t, 3>& c) {
                            const std::uint32_t id = g.id({c[0] / B, c[1] / B, c[2] / Bz});
                            if (g.slot_of(id) == rf::kNoTile || edge(c)) return 1;
                            const auto it = kept.find(id);
                            return it != kept.end() && it->second[c[0] % B + B * (c[1] % B + B * (c[2] % Bz))] != 0 ? 2 : 0;
                        };
                        // The cells of the parent that make steps, by their place in memory.
                        std::map<std::uint32_t, std::array<std::uint32_t, 3>> cells;
                        const std::uint32_t row = level == 2 || B % 8 == 0 ? 8 : 4;
                        for (std::uint32_t z = 0; z < n[2]; ++z)
                            for (std::uint32_t y = 0; y < n[1]; ++y)
                                for (std::uint32_t x = 0; x < n[0]; ++x)
                                    if (level == 1) cells[x + n[0] * (y + n[1] * z)] = {x, y, z};
                                    else if (above.slot_of(above.id({x / (2 * B), y / (2 * B), z / (2 * Bz)})) != rf::kNoTile) cells[above.at({x, y, z})] = {x, y, z};
                        std::vector<std::uint32_t> rest, step;
                        std::map<std::uint32_t, std::set<bool>> kinds;
                        for (auto it = cells.begin(); it != cells.end();) {
                            const std::uint32_t first = it->first;
                            const std::array<std::uint32_t, 3> c = it->second;
                            int what = 0;
                            for (std::uint32_t i = 0; i < row; ++i, ++it) {
                                REQUIRE(it->first == first + i);
                                const int w = plain(it->second);
                                what = w == 1 || what == 1 ? 1 : std::max(what, w);
                            }
                            (what == 0 ? rest : step).push_back(first);
                            by_kept += what == 2 ? 1u : 0u;
                            if (const std::uint32_t id = g.id({c[0] / B, c[1] / B, c[2] / Bz}); g.slot_of(id) != rf::kNoTile) kinds[id].insert(what == 0);
                        }
                        for (const auto& [id, k] : kinds) partly += k.size() == 2 ? 1u : 0u;
                        const rf::TileLists lists(spec, shell);
                        const auto resting = lists.resting(g, kept);
                        const auto got = level == 1 ? lists.parent_rows(g, resting, row) : rf::TileLists(up, shell).rows(above, resting);
                        if (level == 1 && rest.empty()) {
                            CHECK(got.all);
                            continue;
                        }
                        CHECK_FALSE(got.all);
                        CHECK(got.skipped == rest.size());
                        REQUIRE(got.first >= rest.size() + step.size());
                        rest.insert(rest.end(), step.begin(), step.end());
                        std::vector<std::uint32_t> own;   // without the ghost cells
                        std::copy_if(got.rows.begin(), got.rows.end(), std::back_inserter(own), [](std::uint32_t r) { return (r & turbolbm::model::kGhostRow) == 0u; });
                        CHECK(own == rest);
                    }
    CHECK(by_kept > 0u);
    CHECK(partly > 0u);
}

TEST_CASE("A step of a level stored whole takes the rows of its tiles and every row with a cell of the inner ghost layer, then those with cells of the outer one only") {
    std::mt19937 rng(23);
    for (const int dim : {2, 3})
        for (const std::uint32_t B : {4u, 6u, 8u})
            for (const bool periodic : {true, false})
                for (const std::uint32_t one_in : {2u, 6u, 0u}) {   // so many of the tiles are left out; 0: all but one
                    CAPTURE(dim);
                    CAPTURE(B);
                    CAPTURE(periodic);
                    CAPTURE(one_in);
                    rf::TileSpec spec;
                    spec.dim = dim;
                    spec.block = B;
                    spec.root = {4 * B, 3 * B, dim == 3 ? 3 * B : 1};
                    spec.periodic = {periodic, periodic, periodic};
                    spec.whole = true;
                    spec.capacity = 36;
                    rf::TileGrid g(spec);
                    std::vector<std::uint32_t> ids;
                    for (std::uint32_t i = 0; i < g.candidate_count(); ++i)
                        if (one_in == 0 ? i != 4 : rng() % one_in != 0) ids.push_back(i);
                    if (ids.size() == g.candidate_count()) ids.pop_back();
                    g.assign(ids);
                    // Per row of 8 cells of the memory: the lowest layer of its cells, 0 in a tile, 3 beyond the ghost layers.
                    const std::array<std::uint32_t, 3> n = g.cells();
                    const int R = static_cast<int>(2 * B), Rz = dim == 3 ? R : 1, out = dim == 3 ? 2 : 0;
                    std::vector<int> layer(static_cast<std::size_t>(g.stored_cells()) / 8, 3);
                    for (const std::uint32_t id : ids)
                        for (int z = -out; z < Rz + out; ++z)
                            for (int y = -2; y < R + 2; ++y)
                                for (int x = -2; x < R + 2; ++x) {
                                    const std::array<int, 3> p = {x, y, z}, size = {R, R, Rz};
                                    std::array<std::uint32_t, 3> c{};
                                    int far = 0;
                                    bool in = true;
                                    for (std::size_t a = 0; a < 3; ++a) {
                                        const int m = static_cast<int>(n[a]);
                                        int v = static_cast<int>(g.index(id)[a]) * size[a] + p[a];
                                        far = std::max({far, -p[a], p[a] - size[a] + 1});
                                        if (periodic) v = (v + m) % m;
                                        in = in && v >= 0 && v < m;
                                        c[a] = static_cast<std::uint32_t>(v);
                                    }
                                    if (in) layer[g.at(c) / 8] = std::min(layer[g.at(c) / 8], far);
                                }
                    std::array<std::vector<std::uint32_t>, 3> want;
                    for (std::uint32_t r = 0; r < layer.size(); ++r)
                        if (layer[r] < 3) want[static_cast<std::size_t>(layer[r])].push_back(8 * r);
                    const auto got = rf::TileLists(spec, 2).rows(g);
                    REQUIRE_FALSE(got.all);
                    CHECK(got.skipped == 0u);
                    for (std::size_t l = 1; l < 3; ++l)
                        for (std::uint32_t& r : want[l]) r += turbolbm::model::kGhostRow;
                    std::vector<std::uint32_t> first = want[0];
                    first.insert(first.end(), want[1].begin(), want[1].end());
                    std::sort(first.begin(), first.end());   // in the order of the memory
                    REQUIRE(got.first == first.size());
                    CHECK(std::equal(first.begin(), first.end(), got.rows.begin()));
                    CHECK(std::vector<std::uint32_t>(got.rows.begin() + got.first, got.rows.end()) == want[2]);
                }
}

TEST_CASE("Every ghost cell of a tile is either a copy of a cell of an active tile or has a parent stencil") {
    for (const int dim : {2, 3}) {
        rf::TileSpec spec;
        spec.dim = dim;
        spec.block = 4;
        spec.root = {16, 12, dim == 3 ? 12u : 1u};
        spec.periodic = {true, true, true};
        spec.capacity = 10;
        rf::TileGrid g(spec);
        const std::vector<std::uint32_t> t = {0, 1, 4, 11, 7};
        g.assign(t);
        const rf::TileLists lists(g.spec());
        const rf::TileTables tab = lists.tables(g, nullptr);
        std::vector<std::uint32_t> pairs;   // (source, destination), as copy_siblings computes them
        const std::vector<std::uint32_t> cells = lists.sibling_cells(), nb = lists.neighbours(g);
        for (std::uint32_t s = 0; s < g.active(); ++s)
            for (std::size_t i = 0; i < cells.size(); i += 2) {
                const std::uint32_t from = nb[27 * s + (cells[i + 1] >> 27)];
                if (from != rf::kNoTile) pairs.insert(pairs.end(), {from * g.tile_cells() + (cells[i + 1] & 0x7ffffffu), s * g.tile_cells() + cells[i]});
            }
        const auto T = g.tile_shape();
        std::set<std::uint32_t> seen;
        const std::array<std::uint32_t, 3> S = g.stored_shape();
        for (std::size_t i = 0; i < tab.ghosts.size(); i += 4)
            for (std::uint32_t c = 0; c < (dim == 3 ? 8u : 4u); ++c) CHECK(seen.insert(tab.ghosts[i] + (c & 1u) + S[0] * (tab.ghosts[i + 1] + ((c >> 1) & 1u) + S[1] * (tab.ghosts[i + 2] + (c >> 2)))).second);
        // the global cell of a stored cell; ghost cells through the periodic end
        const auto global = [&](std::uint32_t n) {
            const std::uint32_t s = n / g.tile_cells(), m = n % g.tile_cells();
            const std::array<std::uint32_t, 3> l = {m % T[0], (m / T[0]) % T[1], m / (T[0] * T[1])}, at = g.index(g.slots()[s]);
            std::array<std::uint32_t, 3> c{0, 0, 0};
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) c[a] = (at[a] * 8 + l[a] + g.cells()[a] - 2) % g.cells()[a];
            return c;
        };
        for (std::size_t i = 0; i < pairs.size(); i += 2) {
            CHECK(seen.insert(pairs[i + 1]).second);
            CHECK(global(pairs[i]) == global(pairs[i + 1]));
            CHECK(g.locate(global(pairs[i])) == pairs[i]);
        }
        CHECK(seen.size() == t.size() * (g.tile_cells() - 8 * 8 * (dim == 3 ? 8 : 1)));
        // the stencil centre of a ghost cell is its parent cell
        const std::size_t nst = dim == 3 ? 27 : 9;
        std::size_t bad = 0;
        for (std::size_t i = 0; i < tab.ghosts.size(); i += 4) {
            const auto c = global(tab.ghosts[i] + S[0] * (tab.ghosts[i + 1] + S[1] * tab.ghosts[i + 2]));
            const std::int32_t s = tab.parent_stencil[tab.ghosts[i + 3] * nst + nst / 2];
            REQUIRE(s >= 0);
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) bad += tab.snap_cells[static_cast<std::size_t>(s) * 4 + a] == c[a] / 2 ? 0u : 1u;
        }
        CHECK(bad == 0u);
    }
}

// The two rules for the strain beside an edge, that of a fixed patch and that of tiles, mark the same cells of the parent.
TEST_CASE("Tiles that fill a box mark the same parent cells as a fixed patch over the box") {
    using U3 = std::array<std::uint32_t, 3>;
    struct Box {
        U3 lo, hi;   // tiles; the domain has 5 x 4 x 4
        bool periodic;
    };
    const std::vector<Box> boxes = {{{1, 1, 1}, {3, 3, 3}, false}, {{0, 0, 0}, {2, 3, 2}, false}, {{0, 0, 0}, {2, 3, 2}, true}, {{0, 1, 0}, {5, 2, 4}, true}, {{0, 0, 0}, {5, 1, 4}, false}, {{4, 2, 3}, {5, 4, 4}, true}, {{1, 0, 0}, {2, 4, 4}, true}};
    for (const int dim : {2, 3})
        for (const std::uint32_t B : {4u, 6u})
            for (std::size_t i = 0; i < boxes.size(); ++i) {
                CAPTURE(dim);
                CAPTURE(B);
                CAPTURE(i);
                const Box& b = boxes[i];
                rf::TileSpec spec;
                spec.dim = dim;
                spec.block = B;
                spec.root = {5 * B, 4 * B, dim == 3 ? 4 * B : 1};
                spec.periodic = {b.periodic, b.periodic, b.periodic};
                spec.capacity = 80;
                rf::TileGrid g(spec);
                std::vector<std::uint32_t> ids;
                for (std::uint32_t id = 0; id < g.candidate_count(); ++id) {
                    const U3 at = g.index(id);
                    bool in = true;
                    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) in = in && at[a] >= b.lo[a] && at[a] < b.hi[a];
                    if (in) ids.push_back(id);
                }
                g.assign(ids);
                rf::CouplerSpec sp;
                sp.lat = &turbolbm::lattice(dim == 3 ? "d3q19" : "d2q9");
                sp.shape_c = spec.root;
                sp.periodic_c = spec.periodic;
                for (std::size_t a = 0; a < 3; ++a) {
                    const bool on = a < static_cast<std::size_t>(dim);
                    sp.lo[a] = on ? b.lo[a] * B : 0;
                    sp.hi[a] = on ? b.hi[a] * B : 1;
                    const bool low = sp.lo[a] == 0, high = sp.hi[a] == sp.shape_c[a];
                    sp.pad_lo[a] = !on || (low && (high || !b.periodic)) ? 0 : 2;
                    sp.pad_hi[a] = !on || (high && (low || !b.periodic)) ? 0 : 2;
                    sp.shape_f[a] = on ? 2 * (sp.hi[a] - sp.lo[a]) + sp.pad_lo[a] + sp.pad_hi[a] : 1;
                }
                const auto cells = [](const std::vector<std::uint32_t>& list) {
                    std::set<U3> out;
                    for (std::size_t c = 0; c < list.size(); c += 4) CHECK(out.insert({list[c], list[c + 1], list[c + 2]}).second);
                    return out;
                };
                const std::set<U3> want = cells(rf::edge_cells(sp));
                CHECK_FALSE(want.empty());
                CHECK(cells(rf::TileLists(spec).edge_cells(g, nullptr)) == want);
            }
}
