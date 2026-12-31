#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>

#include "level_rig.hpp"

using namespace adaptive_rig;

/* The restriction into a parent that is itself a level of tiles may leave out covered cells inside a run. The reference writes every covered cell and every ghost cell, and has to give the same bits on every
   level. Level 1 is irregular (a corner tile missing; in 2D also a hole), and level 2 holds every tile that nesting allows, so its tiles lie at the least distance from the edge of level 1, beside faces, edges
   and corners. That distance and the cells that the restriction of level 1 reads are found here cell by cell from the sets, not taken from the engine. No walls, health checks or consumers: each of them
   switches the full restriction on. */

namespace {

struct ReachCase {
    const char *lattice, *collision, *subgrid;
    std::uint32_t block;
    md::Elem storage = md::Elem::f32;
    std::uint32_t levels = 2;
    int gap = 1;           // blocks between a tile and the edge of its parent level; 1 is the least that nesting allows
    bool brief = false;    // fewer runs and comparisons
};

bool holds(const std::vector<std::uint32_t>& ids, std::uint32_t id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }
U3 moved(U3 v, const std::array<int, 3>& d, U3 n) {
    for (std::size_t a = 0; a < 3; ++a) v[a] = static_cast<std::uint32_t>((static_cast<int>(v[a]) + d[a] + 4 * static_cast<int>(n[a])) % static_cast<int>(n[a]));
    return v;
}

/* Every tile of `child` whose block stays `gap` blocks away from what the parent level does not hold. */
std::vector<std::uint32_t> children(const rf::TileGrid& parent, const std::vector<std::uint32_t>& on, const rf::TileGrid& child, int gap) {
    std::vector<std::uint32_t> v;
    const int gz = child.spec().dim == 3 ? gap : 0;
    for (std::uint32_t id = 0; id < child.candidate_count(); ++id) {
        bool in = true;
        for (int z = -gz; z <= gz && in; ++z)
            for (int y = -gap; y <= gap && in; ++y)
                for (int x = -gap; x <= gap && in; ++x) {
                    const U3 b = moved(child.index(id), {x, y, z}, child.candidates());
                    in = holds(on, parent.id({b[0] / 2, b[1] / 2, gz == 0 ? 0 : b[2] / 2}));
                }
        if (in) v.push_back(id);
    }
    for (std::size_t i = 0; i + 1 < v.size(); i += 3) std::swap(v[i], v[v.size() - 1 - i / 2]);
    return v;
}

/* 2D: 7 x 6 tiles without a corner and with a hole; 3D: 3^3 tiles without a corner and without the middle of an edge. Through the periodic end; `at`: the position in x. */
Sets irregular(const Flow& f, const ReachCase& k, std::uint32_t at) {
    const rf::TileGrid g(tile_spec(f, 1, 1));
    const bool flat = f.dim() == 2;
    std::vector<std::uint32_t> v;
    for (const U3& c : box_cells(flat ? U3{7, 6, 1} : U3{3, 3, 3})) {
        const bool out = flat ? (c == U3{0, 0, 0} || c == U3{3, 3, 0}) : (c == U3{2, 2, 2} || c == U3{0, 0, 1});
        if (!out) v.push_back(g.id(moved(c, {static_cast<int>(at), 2, flat ? 0 : 2}, g.candidates())));
    }
    Sets s{v};
    for (std::uint32_t l = 2; l <= k.levels; ++l) s.push_back(children(rf::TileGrid(tile_spec(f, l - 1, 1)), s.back(), rf::TileGrid(tile_spec(f, l, 1)), k.gap));
    return s;
}

/* For each cell of a periodic box: the distance (largest of the axes) to the nearest marked cell, up to `most`; most + 1 beyond it. */
std::vector<std::uint32_t> distance(const std::vector<bool>& from, U3 n, std::uint32_t most) {
    std::vector<bool> now = from;
    std::vector<std::uint32_t> d(from.size(), most + 1);
    for (std::size_t i = 0; i < d.size(); ++i)
        if (from[i]) d[i] = 0;
    for (std::uint32_t r = 1; r <= most; ++r) {
        std::size_t stride = 1;
        for (std::size_t a = 0; a < 3; ++a) {
            if (n[a] > 1) {
                const std::vector<bool> was = now;
                for (std::size_t i = 0; i < d.size(); ++i) {
                    const std::size_t x = i / stride % n[a], base = i - x * stride;
                    if (was[base + (x + 1) % n[a] * stride] || was[base + (x + n[a] - 1) % n[a] * stride]) now[i] = true;
                }
            }
            stride *= n[a];
        }
        for (std::size_t i = 0; i < d.size(); ++i)
            if (now[i] && d[i] > most) d[i] = r;
    }
    return d;
}

/* The cells of a level that no tile holds; a tile is `per` of them wide. */
std::vector<bool> outside(const rf::TileGrid& grid, const std::vector<std::uint32_t>& ids, U3 n, std::uint32_t per) {
    std::vector<bool> on(grid.candidate_count());
    for (const std::uint32_t id : ids) on[id] = true;
    std::vector<bool> v;
    for (const U3& c : box_cells(n)) v.push_back(!on[grid.id({c[0] / per, c[1] / per, grid.spec().dim == 2 ? 0 : c[2] / per})]);
    return v;
}

/* What the test stands on, for the level `l` (of cells) between its child tiles and its own parent. */
void check_geometry(const Flow& f, const ReachCase& k, const Sets& s, std::uint32_t l) {
    CAPTURE(l);
    const bool wale = std::string(k.subgrid) == "wale", flat = f.dim() == 2;
    const std::uint32_t B = f.block, shell = wale ? 3 : 2, least = static_cast<std::uint32_t>(k.gap) * B + 1;
    const rf::TileGrid mid(tile_spec(f, l, 1)), child(tile_spec(f, l + 1, 1));
    const std::vector<std::uint32_t>&on = s[l - 1], &fine = s[l];
    REQUIRE(!fine.empty());
    CHECK(rf::nesting_error(mid, on, child, fine).empty());
    if (k.gap == 1) {   // no candidate can lie nearer: the engine refuses each one that is not in the set
        bool refused = true;
        std::vector<bool> in(child.candidate_count());
        for (const std::uint32_t id : fine) in[id] = true;
        for (std::uint32_t id = 0; id < child.candidate_count(); ++id)
            if (!in[id]) refused = refused && !rf::nesting_error(mid, on, child, std::vector<std::uint32_t>{id}).empty();
        CHECK(refused);
    }
    std::array<std::size_t, 4> beside{};   // blocks whose nearest missing cell lies across a face, only across an edge (two axes), only across a corner (three)
    const int g = k.gap + 1, gz = flat ? 0 : g;
    const auto missing = [&](std::uint32_t id, const std::array<int, 3>& d) {
        const U3 b = moved(child.index(id), d, child.candidates());
        return !holds(on, mid.id({b[0] / 2, b[1] / 2, flat ? 0 : b[2] / 2}));
    };
    for (const std::uint32_t id : fine)
        for (int z = -gz; z <= gz; z += g)
            for (int y = -g; y <= g; y += g)
                for (int x = -g; x <= g; x += g) {
                    const std::size_t axes = static_cast<std::size_t>((x != 0) + (y != 0) + (z != 0));
                    if (axes == 0 || !missing(id, {x, y, z})) continue;
                    bool alone = true;
                    for (int part = 1; part < 7; ++part) {
                        const std::array<int, 3> d = {part & 1 ? x : 0, part & 2 ? y : 0, part & 4 ? z : 0};
                        if (d != std::array<int, 3>{0, 0, 0} && d != std::array<int, 3>{x, y, z}) alone = alone && !missing(id, d);
                    }
                    if (alone) ++beside[axes];
                }
    CHECK(beside[1] > 0u);
    CHECK(beside[2] > 0u);
    if (!flat) CHECK(beside[3] > 0u);

    const U3 n = mid.cells();
    U3 half = n;
    for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) half[a] /= 2;
    const std::vector<bool> no_level = outside(mid, on, n, 2 * B), open = outside(child, fine, n, B);
    const std::vector<std::uint32_t> edge = distance(no_level, n, 2 * B + 2), layer = distance(open, n, 8), up = distance(outside(mid, on, half, B), half, shell);
    std::uint32_t nearest = ~0u, reach = 0, deepest = 0;
    std::size_t stale = 0;
    for (std::size_t i = 0; i < edge.size(); ++i)
        if (!open[i]) nearest = std::min(nearest, edge[i]), stale += layer[i] > shell ? 1u : 0u;
    // The covered cells of the parent within `shell` cells of one that is not covered, and the cells that the cubic restriction reads for each.
    const std::vector<U3> parents = box_cells(half);
    for (std::size_t p = 0; p < parents.size(); ++p) {
        if (up[p] == 0 || up[p] > shell) continue;
        for (int z = flat ? 0 : -1; z <= (flat ? 0 : 2); ++z)
            for (int y = -1; y <= 2; ++y)
                for (int x = -1; x <= 2; ++x) {
                    const U3 c = moved({2 * parents[p][0], 2 * parents[p][1], flat ? 0 : 2 * parents[p][2]}, {x, y, z}, n);
                    const std::size_t i = c[0] + n[0] * (c[1] + static_cast<std::size_t>(n[1]) * c[2]);
                    reach = std::max(reach, edge[i]);
                    deepest = std::max(deepest, layer[i]);
                }
    }
    MESSAGE("level ", l, ": nearest covered cell ", nearest, ", the partial restriction reads up to cell ", reach, " from the edge and covered layer ", deepest, "; ", stale, " cells inside the shell of ", shell);
    CHECK(nearest == least);
    CHECK(stale > 0u);   // else both engines write the same cells
    CHECK(reach == 2 * shell + 1);
    // Populations are good in the whole shell, the eddy viscosity one layer less: it comes from the velocities of the neighbours one step before.
    const std::uint32_t good = wale ? shell - 1 : shell;
    if (wale && B < 8 && k.gap == 1) CHECK(deepest > good);   // the case that needs the full restriction
    else CHECK(deepest <= good);
}

std::size_t differing(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(a[i].size() == b[i].size());
        REQUIRE(!a[i].empty());
        for (std::size_t j = 0; j < a[i].size(); ++j) d += std::memcmp(&a[i][j], &b[i][j], 4) != 0 ? 1u : 0u;
    }
    return d;
}

/* tile_engine with a large WALE constant. With the usual one (0.5) the error of an old eddy viscosity is lost in the rounding of the populations, and the bits agree by luck. */
std::unique_ptr<rf::MultiLevelEngine> strong_wale_engine(const Flow& f, const std::vector<std::uint32_t>& capacity) {
    std::vector<rf::MultiLevelEngine::PatchSetup> s{level_setup(f, uniform_geometry(f, 0), options(f))};
    for (std::uint32_t l = 1; l <= capacity.size(); ++l) {
        const rf::TileSpec t = tile_spec(f, l, capacity[l - 1]);
        s.push_back(level_setup(f, rf::tile_level_geometry(t), options(f)));
        s.back().tiles = t;
    }
    if (f.subgrid == "wale")
        for (auto& p : s) p.model_cfg.params["wale_cw"] = md::ParamValue{{3.0}, false};
    auto e = std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(s));
    e->set_spoil_due(true);
    return e;
}

void reach(const ReachCase& k) {
    CAPTURE(std::string(k.lattice));
    CAPTURE(std::string(k.subgrid));
    CAPTURE(k.block);
    CAPTURE(k.levels);
    CAPTURE(k.gap);
    Flow f;
    f.lattice = k.lattice;
    f.collision = k.collision;
    f.subgrid = k.subgrid;
    f.storage = k.storage;
    f.block = k.block;
    const bool flat = f.dim() == 2, wale = f.subgrid == "wale";
    const std::uint32_t B = f.block;
    f.root = flat ? U3{9 * B, 8 * B, 1} : U3{4 * B, 4 * B, 4 * B};
    const Sets first = irregular(f, k, 2), second = irregular(f, k, 3);
    for (const Sets* s : {&first, &second})
        for (std::uint32_t l = 1; l < k.levels; ++l) check_geometry(f, k, *s, l);
    const std::vector<std::uint32_t> capacity = room(first);
    const auto a = strong_wale_engine(f, capacity), b = strong_wale_engine(f, capacity);
    b->set_full_coupling(true);
    const Initial init = waves(f);
    start(*a, f, first, init);
    start(*b, f, first, init);
    const Sets* now = &first;
    const auto go = [&](std::uint64_t n) {
        a->run(n);
        b->run(n);
    };
    const auto equal = [&](const char* when) {
        CAPTURE(std::string(when));
        {
            const std::vector<float> x = a->driver(0).incoming("f"), y = b->driver(0).incoming("f");
            CHECK_MESSAGE(differing({x}, {y}) == 0u, "root, populations");
        }
        for (std::uint32_t l = 1; l <= k.levels; ++l) CHECK_MESSAGE(differing(of_tiles(*a, l, f, (*now)[l - 1]), of_tiles(*b, l, f, (*now)[l - 1])) == 0u, "level ", l, ", populations");
        for (const std::string name : {"rho", "u", "wale_nu_t"}) {
            if (!wale && name == "wale_nu_t") continue;
            CHECK_MESSAGE(a->read_field(0, name, false).bytes == b->read_field(0, name, false).bytes, "root, ", name);
            for (std::uint32_t l = 1; l <= k.levels; ++l) CHECK_MESSAGE(a->read_tiles(l, name).bytes == b->read_tiles(l, name).bytes, "level ", l, ", ", name);
        }
    };
    const auto regrid = [&](const Sets& to) {
        const std::vector<rf::TileChange> c = a->set_tiles(to);
        (void)b->set_tiles(to);
        now = &to;
        REQUIRE(c.size() == k.levels);
        for (const rf::TileChange& level : c) {
            CHECK(!level.added.empty());
            CHECK(!level.removed.empty());
        }
    };
    if (k.brief) {
        go(6);
        equal("6 steps");
        regrid(second);
        go(3);
        go(4);
        equal("a regrid, 3 + 4 steps");
        return;
    }
    go(1);
    equal("1 step");
    go(2);
    equal("2 steps");
    go(3);
    equal("3 steps");
    go(8);
    equal("8 steps");
    go(7);
    go(1);
    go(4);
    go(5);
    equal("runs of 7, 1, 4 and 5 steps");
    regrid(second);
    equal("a regrid");
    go(1);
    equal("a regrid, 1 step");
    go(7);
    equal("a regrid, 1 + 7 steps");
    regrid(first);
    go(6);
    equal("back again, 6 steps");
    if (wale) {
        const rf::TileArray v = a->read_tiles(1, "wale_nu_t");
        float most = 0.0f;
        for (std::size_t i = 0; i < v.bytes.size() / 4; ++i) {
            float x = 0;
            std::memcpy(&x, v.bytes.data() + 4 * i, 4);
            most = std::max(most, x);
        }
        MESSAGE("largest eddy viscosity on level 1 at the end: ", most);
        CHECK(most > 0.0f);
    }
    // The two engines have to have something to disagree on: the flow moves and is finite.
    const rf::TileArray u = a->read_tiles(1, "u");
    bool finite = true, moves = false;
    for (std::size_t i = 0; i < u.bytes.size() / 4; ++i) {
        float v = 0;
        std::memcpy(&v, u.bytes.data() + 4 * i, 4);
        finite = finite && std::isfinite(v) && std::abs(v) < 0.3f;
        moves = moves || std::abs(v) > 0.005f;
    }
    CHECK(finite);
    CHECK(moves);
}

}

TEST_CASE("restriction inside a run: level 2 at the least distance from the edge of level 1 gives the bits of the full restriction, 2D") {
    for (const ReachCase& k : {ReachCase{"d2q9", "trt", "", 4}, ReachCase{"d2q9", "trt", "smagorinsky", 4, md::Elem::f16s}, ReachCase{"d2q9", "trt", "wale", 8}, ReachCase{"d2q9", "srt", "", 16},
                               ReachCase{"d2q9", "trt", "wale", 16}})
        reach(k);
}

TEST_CASE("restriction inside a run: block 4 with WALE, whose shell holds no good eddy viscosity in its last layer, 2D") { reach({"d2q9", "trt", "wale", 4}); }

TEST_CASE("restriction inside a run: control, block 4 with WALE and level 2 one block further inside, 2D") { reach({"d2q9", "trt", "wale", 4, md::Elem::f32, 2, 2}); }

TEST_CASE("restriction inside a run: three levels, each at the least distance, 2D") {
    for (const ReachCase& k : {ReachCase{"d2q9", "trt", "", 4, md::Elem::f32, 3}, ReachCase{"d2q9", "trt", "wale", 4, md::Elem::f32, 3}, ReachCase{"d2q9", "trt", "wale", 8, md::Elem::f32, 3}}) reach(k);
}

TEST_CASE("restriction inside a run: level 2 at the least distance from the edge of level 1 gives the bits of the full restriction, 3D") {
    for (const ReachCase& k : {ReachCase{"d3q19", "trt", "", 4}, ReachCase{"d3q19", "trt", "wale", 8, md::Elem::f32, 2, 1, true}}) reach(k);
}

TEST_CASE("restriction inside a run: block 4 with WALE, 3D") { reach({"d3q19", "trt", "wale", 4}); }
