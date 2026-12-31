#pragma once

/* For tests that compare engines with different storage: the storage of every level is chosen per engine, so TURBOLBM_TEST_TILES does not choose it. (It still sets how early start() lets the finest level
   change to the plain order.) Sets of tiles that change, and the comparison of two engines bit for bit. */

#include <algorithm>
#include <cmath>
#include <set>

#include <doctest/doctest.h>

#include "../adaptive_engine/rig.hpp"

namespace adaptive_rig {

using Engine = rf::MultiLevelEngine;
using Ids = std::vector<std::uint32_t>;

/* The operator new of this program (test_whole_storage.cpp) fails once, at the allocation number g_fail_at of the thread that sets it, counted from 1. 0: never. */
inline thread_local std::uint64_t g_allocations = 0, g_fail_at = 0;

struct Check {
    std::uint32_t interval = 0;   // 0: none
    double limit = 1.0 / std::numbers::sqrt3;
};

inline Flow flow(const char* lattice, const char* collision, const char* subgrid = "", md::Elem storage = md::Elem::f32, bool scalar = false) {
    Flow f;
    f.lattice = lattice;
    f.collision = collision;
    f.subgrid = subgrid;
    f.storage = storage;
    f.scalar = scalar;
    f.root = f.dim() == 2 ? U3{24, 24, 1} : U3{16, 16, 16};
    return f;
}

inline rf::TileGrid grid(const Flow& f, std::uint32_t level) { return rf::TileGrid(tile_spec(f, level, 1)); }

/* whole[l - 1]: the storage of level l. Every tile has a slot. root_limit, fine_limit: the speed limit of the health check of the unrefined grid alone and of the finest level alone.
   checks: the health check of every level, the unrefined grid first. */
inline std::unique_ptr<Engine> engine(const Flow& f, const std::vector<bool>& whole, double root_limit = 0.0, double fine_limit = 0.0, const std::vector<Check>& checks = {}) {
    std::vector<Engine::PatchSetup> s;
    Flow root = f;
    if (root_limit > 0.0) root.health_velocity = root_limit;
    s.push_back(level_setup(f, uniform_geometry(f, 0), options(root)));
    for (std::uint32_t l = 1; l <= whole.size(); ++l) {
        rf::TileSpec t = tile_spec(f, l, grid(f, l).candidate_count());
        t.whole = whole[l - 1];
        Flow fine = f;
        if (fine_limit > 0.0 && l == whole.size()) fine.health_velocity = fine_limit;
        s.push_back(level_setup(f, rf::tile_level_geometry(t), options(fine)));
        s.back().tiles = t;
    }
    for (std::size_t l = 0; l < checks.size(); ++l) {
        s[l].driver_opt.health_interval = checks[l].interval;
        s[l].driver_opt.health_velocity = checks[l].limit;
    }
    auto e = std::make_unique<Engine>(be::test_device(), modules(), std::move(s));
    e->set_spoil_due(f.spoil);
    for (std::uint32_t l = 1; l <= whole.size(); ++l) REQUIRE(e->tile_grid(l).spec().whole == whole[l - 1]);
    return e;
}

/* Walls made of whole root cells: a slab whose sides are edges of tiles of level 1, a box inside a tile, and one that crosses an edge. */
inline Solid walls(const Flow& f) {
    const bool flat = f.dim() == 2;
    return [flat](std::uint32_t level, U3 c) {
        const auto in = [&](std::size_t a, std::uint32_t lo, std::uint32_t hi) { return (c[a] >> level) >= lo && (c[a] >> level) < hi; };
        if (flat) return (in(0, 4, 8) && in(1, 8, 12)) || (in(0, 13, 15) && in(1, 13, 15)) || (in(0, 18, 22) && in(1, 3, 5));
        return (in(0, 4, 8) && in(1, 4, 8) && in(2, 0, 4)) || (in(0, 9, 11) && in(1, 9, 11) && in(2, 9, 11)) || (in(0, 10, 14) && in(1, 1, 3) && in(2, 6, 9));
    };
}

/* A box whose faces lie inside root cells. Every level decides by the centres of its own cells, so fluid cells of level 1 lie over solid parents. */
inline Solid box_between_cells(const Flow& f) {
    const bool flat = f.dim() == 2;
    return [flat](std::uint32_t level, U3 c) {
        const auto off = [&](std::size_t a, double centre) { return std::abs((c[a] + 0.5) / static_cast<double>(1u << level) - centre); };
        return off(0, 6.5) < 3.1 && off(1, 8.4) < 2.2 && (flat || off(2, 6.5) < 3.1);
    };
}

/* The tiles `one` of level 1 with the parents that the tiles `two` of level 2 need. */
inline Sets nested(const Flow& f, const Ids& one, const Ids& two) {
    const rf::TileGrid g1 = grid(f, 1), g2 = grid(f, 2);
    std::set<std::uint32_t> need(one.begin(), one.end());
    const U3 n = g1.cells();
    for (const std::uint32_t id : two) {
        const U3 at = g2.index(id);
        for (const U3& corner : box_cells({3, 3, f.dim() == 2 ? 1u : 3u})) {
            U3 tile{0, 0, 0};
            for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) {
                const std::uint32_t offset[3] = {n[a] - 2, f.block / 2, f.block + 1};
                tile[a] = (at[a] * f.block + offset[corner[a]]) % n[a] / (2 * f.block);
            }
            need.insert(g1.id(tile));
        }
    }
    Sets s{Ids(need.begin(), need.end()), two};
    REQUIRE(rf::nesting_error(g1, s[0], g2, s[1]).empty());
    return s;
}

/* Sets of one level: one tile, two that touch, boxes, one of them across the periodic side, all, all but one, none, tiles that touch at edges and corners only, a pair across the periodic side, all, a box. */
inline std::vector<Sets> one_level(const Flow& f) {
    const rf::TileGrid g = grid(f, 1);
    const U3 n = g.candidates();
    const bool flat = f.dim() == 2;
    const auto box = [&](std::uint32_t lo, std::uint32_t w) { return box_tiles(g, {lo, lo, flat ? 0 : lo}, {lo + w, lo + w, flat ? 1 : lo + w}); };
    Ids board, pair = {g.id({1, 1, 0}), g.id({2, 1, 0})};
    for (const std::uint32_t id : all_tiles(g))
        if (const U3 i = g.index(id); (i[0] + i[1] + i[2]) % 2 == 0) board.push_back(id);
    Ids but_one = all_tiles(g);
    but_one.erase(std::find(but_one.begin(), but_one.end(), g.id({1, 2, 0})));
    const std::uint32_t w = std::min(3u, n[0]);
    return {{{g.id({1, 1, 0})}}, {pair}, {box(0, w)}, {box(n[0] - 1, w)}, {all_tiles(g)}, {but_one}, {{}}, {board}, {{g.id({0, 0, 0}), g.id({n[0] - 1, 0, 0})}}, {all_tiles(g)}, {box(1, w)}};
}

/* Two levels. From set 2 to 3, and from 7 to 8, level 2 changes alone. Set 5 lies across the periodic side. */
inline std::vector<Sets> two_levels(const Flow& f) {
    const rf::TileGrid g1 = grid(f, 1), g2 = grid(f, 2);
    const U3 m = g2.candidates();
    const std::uint32_t flat = f.dim() == 2 ? 1 : 0;
    const auto box2 = [&](std::uint32_t lo, std::uint32_t w) { return box_tiles(g2, {lo, lo, flat ? 0 : lo}, {lo + w, lo + w, flat ? 1 : lo + w}); };
    const Ids three = box_tiles(g1, {0, 0, 0}, {3, 3, flat ? 1u : 3u});
    const Ids all1 = all_tiles(g1), all2 = all_tiles(g2);
    return {{three, {}},
            nested(f, three, {g2.id({2, 2, flat ? 0u : 2u})}),
            nested(f, three, box2(1, 4)),
            nested(f, three, box2(2, 2)),
            {three, {}},
            nested(f, {}, box2(m[0] - 2, 4)),
            {all1, all2},
            {all1, box2(3, 3)},
            {all1, box2(4, 4)},
            {{}, {}},
            nested(f, {g1.id({3, 0, 0})}, {g2.id({0, 5, 0}), g2.id({1, 5, 0}), g2.id({7, 1, 0})})};
}

struct Compared {
    std::size_t values = 0, differ = 0, bad = 0;   // bad: not finite
};
/* The populations of the interior cells of the tiles `ids`, by tile and cell and not by the place in memory. */
inline Compared tiles(Engine& a, Engine& b, const Flow& f, std::uint32_t l, const Ids& ids) {
    Compared r;
    const rf::TileGrid &ga = a.tile_grid(l), &gb = b.tile_grid(l);
    const std::size_t na = static_cast<std::size_t>(ga.stored_cells()), nb = static_cast<std::size_t>(gb.stored_cells());
    const std::uint32_t w = 2 * f.block;
    const std::vector<U3> cells = box_cells({w, w, f.dim() == 2 ? 1 : w});
    REQUIRE(ga.active() == ids.size());
    REQUIRE(gb.active() == ids.size());
    for (const std::string& s : sets_of(f)) {
        const std::vector<float> x = a.driver(l).incoming(s), y = b.driver(l).incoming(s);
        REQUIRE(x.size() / na == y.size() / nb);
        for (const std::uint32_t id : ids)
            for (U3 c : cells) {
                for (std::size_t d = 0; d < static_cast<std::size_t>(f.dim()); ++d) c[d] += 2;
                const std::size_t i = ga.stored(ga.slot_of(id), c), j = gb.stored(gb.slot_of(id), c);
                for (std::size_t k = 0; k < x.size() / na; ++k) {
                    ++r.values;
                    r.differ += std::memcmp(&x[k * na + i], &y[k * nb + j], 4) != 0;
                    r.bad += !std::isfinite(x[k * na + i]);
                }
            }
    }
    return r;
}

/* The eddy viscosity is part of the initial state, and setup() keeps it as it is: a second start gives it the 0 of a new engine. */
inline void no_viscosity(Engine& e, const Flow& f) {
    if (f.subgrid != "wale") return;
    e.upload_initial(0, "wale_nu_t", std::vector<std::byte>(4 * box_cells(f.root).size()));
    for (std::uint32_t l = 1; l <= e.tile_levels(); ++l) e.upload_tiles(l, "wale_nu_t", std::vector<std::byte>(4 * tile_cells(e.tile_grid(l)).size()));
}

/* The values of a field of the tiles that differ, wall cells left out: no kernel writes their moments. */
struct Beside {
    std::size_t differ = 0, walls = 0;
};
inline Beside beside_walls(Engine& a, std::uint32_t l, const rf::TileArray& p, const rf::TileArray& q) {
    const auto& kind = *a.built_model(l).registry.celltypes.find("kind");
    const rf::TileArray ct = a.read_tiles(l, "celltype");
    REQUIRE(ct.ids == p.ids);
    REQUIRE(p.bytes.size() == q.bytes.size());
    const std::size_t w = md::elem_bytes(ct.elem), cells = ct.bytes.size() / w, v = md::elem_bytes(p.elem), parts = p.bytes.size() / v / cells;
    REQUIRE(parts * v * cells == p.bytes.size());
    Beside r;
    for (std::size_t i = 0; i < cells; ++i) {
        std::uint32_t word = 0;
        std::memcpy(&word, ct.bytes.data() + i * w, w);
        if ((word & kind.mask()) == kind.code("wall")) {
            ++r.walls;
            continue;
        }
        for (std::size_t k = 0; k < parts; ++k) r.differ += std::memcmp(p.bytes.data() + (k * cells + i) * v, q.bytes.data() + (k * cells + i) * v, v) != 0;
    }
    return r;
}

inline void equal(Engine& a, Engine& b, const Flow& f, const Sets& now, const std::string& who) {
    CHECK(a.step() == b.step());
    for (const std::string& s : sets_of(f)) {
        const std::vector<float> x = a.driver(0).incoming(s), y = b.driver(0).incoming(s);
        std::size_t differ = 0, bad = 0;
        REQUIRE(x.size() == y.size());
        for (std::size_t i = 0; i < x.size(); ++i) differ += std::memcmp(&x[i], &y[i], 4) != 0, bad += !std::isfinite(x[i]);
        CHECK_MESSAGE(differ == 0u, who, ", root, ", s, ", of ", x.size());
        CHECK(bad == 0u);
    }
    for (std::uint32_t l = 1; l <= now.size(); ++l) {
        if (now[l - 1].empty()) continue;
        const Compared r = tiles(a, b, f, l, now[l - 1]);
        CHECK_MESSAGE(r.differ == 0u, who, ", level ", l, ", of ", r.values);
        CHECK(r.values > 0u);
        CHECK(r.bad == 0u);
        std::vector<std::string> names = {"rho", "u"};
        if (f.scalar) names.push_back("T");
        if (f.subgrid == "wale") names.push_back("wale_nu_t");
        for (const std::string& name : names) {
            const rf::TileArray p = a.read_tiles(l, name), q = b.read_tiles(l, name);
            CHECK(p.ids == q.ids);
            const Beside d = beside_walls(a, l, p, q);
            CHECK_MESSAGE(d.differ == 0u, who, ", level ", l, ", ", name, ", wall cells ", d.walls);
        }
    }
    CHECK_MESSAGE(a.read_field(0, "u").bytes == b.read_field(0, "u").bytes, who, ", root output");
}

}
