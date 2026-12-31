#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "storage_rig.hpp"

using namespace adaptive_rig;

/* The hybrid collision (HRR) beside the edges of a level. The cells within two cells of an edge carry a mark in place of the first strain component, and there the collision takes the strain from the
   populations alone. The storage of the levels is set here, engine by engine. */

namespace {

constexpr float kMark = 1.0e30f;

/* The strain of the interior cells of the tiles, bit for bit. */
void same_strain(Engine& a, Engine& b, std::uint32_t levels, const std::string& who) {
    for (std::uint32_t l = 1; l <= levels; ++l) {
        if (a.tile_grid(l).active() == 0) continue;
        const rf::TileArray p = a.read_tiles(l, "reg_s"), q = b.read_tiles(l, "reg_s");
        CHECK(p.ids == q.ids);
        CHECK_MESSAGE(p.bytes == q.bytes, who, ", reg_s of level ", l);
    }
}

std::vector<float> values(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

/* The marked cells of every level against a count: the fluid cells of a level with a cell of the other kind (under a tile of the next level or not) within two cells, diagonals included, through the periodic
   ends. `stepped`: the level has made a step since the last change of the tiles; right after one, cells keep marks that they were copied or filled with, and none may be missing. */
void marks_match(Engine& e, const Flow& f, std::uint32_t levels, const Solid& solid, bool stepped) {
    std::size_t missing = 0, extra = 0, odd = 0, marked = 0;
    const bool flat = f.dim() == 2;
    for (std::uint32_t l = 0; l <= levels; ++l) {
        U3 n{1, 1, 1};
        for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) n[a] = f.root[a] << l;
        const auto under = [&](U3 c) { return l < levels && e.tile_grid(l + 1).locate({2 * c[0], 2 * c[1], flat ? 0 : 2 * c[2]}) != rf::kNoTile; };
        const auto check = [&](U3 c, const std::vector<float>& s, std::size_t at, std::size_t stride) {
            bool near = false;
            const bool own = under(c);
            if (l < levels)
                for (const U3& o : box_cells({5, 5, flat ? 1u : 5u})) near = near || under({(c[0] + o[0] + n[0] - 2) % n[0], (c[1] + o[1] + n[1] - 2) % n[1], flat ? 0 : (c[2] + o[2] + n[2] - 2) % n[2]}) != own;
            const bool want = near && !(solid && solid(l, c)), got = s[at] == kMark;
            missing += want && !got;
            extra += got && !want;
            marked += got;
            for (std::size_t k = 0; k < 6; ++k) odd += !(got && k == 0) && !(std::fabs(s[k * stride + at]) < 1.0e10f);
        };
        if (l == 0) {
            const std::vector<float> s = values(e.read_field(0, "reg_s").bytes);
            const std::size_t N = std::size_t{n[0]} * n[1] * n[2];
            for (const U3& c : box_cells(n)) check(c, s, c[0] + std::size_t{n[0]} * (c[1] + std::size_t{n[1]} * c[2]), N);
        } else if (e.tile_grid(l).active() != 0) {
            const rf::TileArray t = e.read_tiles(l, "reg_s");
            const std::vector<float> s = values(t.bytes);
            const std::vector<U3> in = box_cells(t.shape);
            const std::uint32_t w = 2 * f.block;
            for (std::size_t i = 0; i < t.ids.size(); ++i) {
                const U3 v = e.tile_grid(l).index(t.ids[i]);
                for (std::size_t k = 0; k < in.size(); ++k) check({v[0] * w + in[k][0], v[1] * w + in[k][1], flat ? 0 : v[2] * w + in[k][2]}, s, i * in.size() + k, t.ids.size() * in.size());
            }
        }
    }
    CAPTURE(marked);
    CHECK(missing == 0u);
    if (stepped) CHECK(extra == 0u);
    CHECK(odd == 0u);
}

/* The marked cells through changes of the tiles; and, for levels in slots, the ghost cells that the parent gives, both layers, before every step. */
void marks_through_regrids(const Flow& f, const std::vector<Sets>& sets, bool whole, const Solid& solid) {
    CAPTURE(f.lattice);
    const std::uint32_t levels = static_cast<std::uint32_t>(sets[0].size());
    const auto e = engine(f, std::vector<bool>(levels, whole));
    std::size_t ghosts = 0, unmarked = 0;
    if (!whole)
        e->set_before_step([&](std::size_t level) {
            if (level == 0 || e->tile_grid(level).active() == 0) return;
            const rf::TileGrid& g = e->tile_grid(level);
            const std::vector<U3> cells = tile_cells(g);
            const std::vector<float> s = values(e->driver(level).read_field("reg_s"));
            const std::size_t per = cells.size() / g.active();
            const std::vector<U3> in = box_cells(g.tile_shape());
            for (std::size_t i = 0; i < cells.size(); ++i) {
                if (g.locate(cells[i]) != rf::kNoTile || (solid && solid(static_cast<std::uint32_t>(level), cells[i]))) continue;
                ++ghosts;
                unmarked += s[g.stored(static_cast<std::uint32_t>(i / per), in[i % per])] != kMark;
            }
        });
    start(*e, f, sets[0], waves(f), solid);
    marks_match(*e, f, levels, solid, true);
    const std::uint64_t steps[] = {1, 2, 3};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        CAPTURE(i);
        if (i > 0) {
            e->set_tiles(sets[i]);
            marks_match(*e, f, levels, solid, false);
        }
        e->run(steps[i % 3]);
        marks_match(*e, f, levels, solid, true);
    }
    CHECK(unmarked == 0u);
    if (!whole) CHECK(ghosts > 0u);
}

void same_bits(const Flow& f, const std::vector<Sets>& sets) {
    CAPTURE(f.lattice);
    const std::vector<bool> slots(sets[0].size(), false), whole(sets[0].size(), true);
    const auto w = engine(f, whole), s = engine(f, slots), copied = engine(f, slots);
    copied->set_links(false);
    const std::pair<const char*, Engine*> others[] = {{"slots", s.get()}, {"slots, copied ghost cells", copied.get()}};
    for (Engine* e : {w.get(), s.get(), copied.get()}) start(*e, f, sets[0], waves(f));
    const std::uint64_t steps[] = {3, 7, 13, 1, 2};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        for (Engine* e : {w.get(), s.get(), copied.get()}) {
            if (i > 0) e->set_tiles(sets[i]);
            e->run(steps[i % 5]);
        }
        for (const auto& [who, e] : others) {
            const std::string what = std::string(who) + ", set " + std::to_string(i);
            equal(*w, *e, f, sets[i], what);
            same_strain(*w, *e, static_cast<std::uint32_t>(sets[i].size()), what);
        }
    }
}

}

TEST_CASE("hybrid collision: levels stored whole and in slots, with links and without, give the same bits through regrids") {
    const Flow two = flow("d2q9", "hrr");
    same_bits(two, two_levels(two));
    const Flow three = flow("d3q19", "hrr");
    same_bits(three, one_level(three));
}

TEST_CASE("hybrid collision: the marked cells are those within two cells of an edge, on two levels, beside walls and through regrids, in both storage forms") {
    if (whole_storage()) return;   // both are set here
    const Flow two = flow("d2q9", "hrr"), three = flow("d3q19", "hrr");
    for (const bool whole : {false, true}) {
        CAPTURE(whole);
        marks_through_regrids(two, two_levels(two), whole, {});
        marks_through_regrids(two, two_levels(two), whole, walls(two));
        marks_through_regrids(three, one_level(three), whole, {});
    }
}

namespace {

struct Marks {
    std::size_t missing = 0, extra = 0, marked = 0;
};

/* The marks in the interior of patch p (0: the root, periodic) against a count: for each child patch on its own the fluid cells with a cell of the other kind, in the box of that child or not, within two
   cells, diagonals included. A face that two patches share is an edge of both. */
Marks patch_marks(Engine& e, std::size_t p, int dim) {
    const rf::PatchGeometry& g = e.geometry(p);
    const std::vector<float> s = values(e.driver(p).read_field("reg_s"));
    Marks m;
    for (const U3& c : box_cells(g.interior)) {
        bool want = false;
        for (std::size_t k = 1; k < e.patch_count(); ++k) {
            const rf::PatchGeometry& ch = e.geometry(k);
            if (k == p || ch.parent != p) continue;
            const auto under = [&](U3 at) {
                bool in = true;
                for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) in = in && at[a] >= ch.lo[a] && at[a] < ch.hi[a];
                return in;
            };
            for (const U3& o : box_cells({5, 5, dim == 2 ? 1u : 5u})) {
                U3 at = c;
                for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) at[a] = p == 0 ? (c[a] + o[a] + g.interior[a] - 2) % g.interior[a] : c[a] + o[a] - 2;
                want = want || under(at) != under(c);
            }
        }
        const std::size_t at = (c[0] + g.pad_lo[0]) + std::size_t{g.shape[0]} * ((c[1] + g.pad_lo[1]) + std::size_t{g.shape[1]} * (c[2] + g.pad_lo[2]));
        const bool got = s[at] == kMark;
        m.missing += want && !got;
        m.extra += got && !want;
        m.marked += got;
    }
    return m;
}

std::vector<float> all_incoming(Engine& e) {
    std::vector<float> out;
    for (std::size_t p = 0; p < e.patch_count(); ++p) {
        const std::vector<float> f = e.driver(p).incoming("f");
        out.insert(out.end(), f.begin(), f.end());
    }
    return out;
}

}

TEST_CASE("hybrid collision: the marked cells beside fixed patches: one in 3D, a nested one, two that share a face") {
    if (whole_storage()) return;
    struct Case {
        const char *name, *lattice;
        U3 root;
        std::vector<rf::PatchDecl> decls;
    };
    const std::vector<Case> cases = {
        {"a box in 3D", "d3q19", {16, 14, 12}, {rf::PatchDecl{0, {4, 3, 3}, {11, 10, 8}}}},
        {"a nested patch", "d2q9", {32, 32, 1}, {rf::PatchDecl{0, {4, 4, 0}, {28, 28, 1}}, rf::PatchDecl{1, {6, 10, 0}, {30, 40, 1}}}},
        {"two patches that share a face", "d2q9", {32, 32, 1}, {rf::PatchDecl{0, {4, 8, 0}, {16, 24, 1}}, rf::PatchDecl{0, {16, 8, 0}, {28, 24, 1}}}},
    };
    for (const Case& c : cases) {
        CAPTURE(c.name);
        Flow f = flow(c.lattice, "hrr");
        f.root = c.root;
        const auto e = static_engine(f, c.decls, waves(f));
        for (const std::uint64_t n : {0u, 1u, 6u}) {
            CAPTURE(n);
            if (n > 0) e->run(n);
            std::size_t marked = 0;
            for (std::size_t p = 0; p < e->patch_count(); ++p) {
                CAPTURE(p);
                const Marks m = patch_marks(*e, p, f.dim());
                CHECK(m.missing == 0u);
                CHECK(m.extra == 0u);
                marked += m.marked;
            }
            CHECK(marked > 0u);
        }
        for (const float v : all_incoming(*e)) REQUIRE(std::fabs(v) < 1.0f);
    }
}

TEST_CASE("hybrid collision: the marked cells beside irregular sets of tiles, at periodic ends and others, against a count") {
    std::mt19937 draw(11);
    for (int trial = 0; trial < 60; ++trial) {
        CAPTURE(trial);
        rf::TileSpec t;
        t.dim = trial % 2 == 0 ? 2 : 3;
        t.level = 1;
        t.block = trial % 3 == 0 ? 6 : 4;
        t.root = {4 * t.block, 3 * t.block, t.dim == 3 ? 3 * t.block : 1};
        for (std::size_t a = 0; a < 3; ++a) t.periodic[a] = draw() % 3 == 0;
        t.capacity = 36;
        rf::TileGrid g(t);
        std::vector<std::uint32_t> ids;
        for (std::uint32_t i = 0; i < g.candidate_count(); ++i)
            if (draw() % 3 != 0) ids.push_back(i);
        g.assign(ids);
        const auto under = [&](U3 c) { return g.locate({2 * c[0], 2 * c[1], t.dim == 2 ? 0 : 2 * c[2]}) != rf::kNoTile; };
        std::set<U3> want, got;
        for (const U3& c : box_cells(t.root))
            for (const U3& o : box_cells({5, 5, t.dim == 2 ? 1u : 5u})) {
                U3 at = c;
                bool inside = true;
                for (std::size_t a = 0; a < static_cast<std::size_t>(t.dim); ++a) {
                    const int v = static_cast<int>(c[a] + o[a]) - 2, n = static_cast<int>(t.root[a]);
                    inside = inside && (t.periodic[a] || (v >= 0 && v < n));
                    at[a] = static_cast<std::uint32_t>((v + n) % n);
                }
                if (inside && under(at) != under(c)) want.insert(c);
            }
        const std::vector<std::uint32_t> list = rf::TileLists(t).edge_cells(g, nullptr);
        for (std::size_t i = 0; i < list.size(); i += 4) got.insert({list[i], list[i + 1], list[i + 2]});
        CHECK(got.size() * 4 == list.size());   // each once
        CHECK(got == want);
    }
}

namespace {

/* A linear shear between a wall at rest and a moving one: the exact flow has one strain, and a level of tiles in the middle has to keep it. */
constexpr std::uint32_t kN = 32;                      // root cells per axis
constexpr double kWallLo = 0.5, kWallHi = kN - 1.5;   // the wall surfaces in root coordinates: half a cell outside the rows 1 and kN - 2
constexpr double kSpeed = 0.05;

double shear_u(double y) { return y < kWallLo ? 0.0 : y > kWallHi ? kSpeed : kSpeed * (y - kWallLo) / (kWallHi - kWallLo); }
double shear_strain(std::uint32_t level) { return 0.5 * kSpeed / (kWallHi - kWallLo) / static_cast<double>(1u << level); }

Flow shear_flow() {
    Flow f;
    f.collision = "hrr";
    f.nu = 0.05;
    f.root = {kN, kN, 1};
    return f;
}
rf::MultiLevelEngine::PatchSetup shear_setup(const Flow& f, const rf::PatchGeometry& g) {
    rf::MultiLevelEngine::PatchSetup s = level_setup(f, g, options(f));
    s.model_cfg.modules.push_back("boundary.moving_wall");
    return s;
}

/* The cell types of a uniform grid of `level`: 2^level rows of wall cells at each end of y, the upper ones moving. */
std::vector<std::byte> shear_walls(const sm::BuiltModel& built, std::uint32_t level) {
    const auto& ct = built.registry.celltypes;
    const std::uint32_t fluid = ct.find("kind")->code("fluid"), wall = ct.find("kind")->code("wall"), beside = ct.find("wall_adjacent")->code("set");
    const std::uint32_t moving = ct.find("kind")->code("moving_wall"), near = beside | ct.find("moving_adjacent")->code("set");
    const std::uint32_t rows = 1u << level, n = kN << level;
    const std::size_t w = md::elem_bytes(ct.elem());
    std::vector<std::byte> out(std::size_t{n} * n * w);
    for (std::uint32_t y = 0; y < n; ++y)
        for (std::uint32_t x = 0; x < n; ++x) {
            const std::uint32_t v = y < rows ? wall : y >= n - rows ? moving : y == rows ? fluid | beside : y == n - rows - 1 ? fluid | near : fluid;
            std::memcpy(out.data() + (std::size_t{n} * y + x) * w, &v, w);
        }
    return out;
}

/* The velocity of cells of a level at the rows y. */
std::vector<float> shear_start(std::uint32_t level, const std::vector<U3>& cells) {
    std::vector<float> u(2 * cells.size(), 0.0f);
    for (std::size_t i = 0; i < cells.size(); ++i) u[i] = static_cast<float>(shear_u((cells[i][1] + 0.5) / (1u << level) - 0.5));
    return u;
}

struct TileErrors {
    double strain = 0.0, u = 0.0;
};
TileErrors tile_errors(rf::MultiLevelEngine& ml) {
    TileErrors e;
    const rf::TileGrid& g = ml.tile_grid(1);
    const rf::TileArray s = ml.read_tiles(1, "reg_s"), u = ml.read_tiles(1, "u");
    const std::vector<float> sv = values(s.bytes), uv = values(u.bytes);
    const std::size_t cells = s.shape[0] * s.shape[1], n = s.ids.size() * cells;
    for (std::size_t t = 0; t < s.ids.size(); ++t)
        for (std::size_t i = 0; i < cells; ++i) {
            const std::size_t at = t * cells + i;
            const std::uint32_t y = g.index(s.ids[t])[1] * 2 * g.spec().block + static_cast<std::uint32_t>(i / s.shape[0]);
            const double exact_u = shear_u(0.5 * y - 0.25);
            if (sv[at] != kMark) e.strain = std::max({e.strain, static_cast<double>(std::fabs(sv[at])), static_cast<double>(std::fabs(sv[n + at])), std::fabs(sv[3 * n + at] - shear_strain(1))});
            e.u = std::max({e.u, std::fabs(uv[at] - exact_u), std::fabs(static_cast<double>(uv[n + at]))});
        }
    const std::vector<float> root = values(ml.read_field(0, "u").bytes);
    for (std::uint32_t y = 1; y < kN - 1; ++y)
        for (std::uint32_t x = 0; x < kN; ++x)
            if (g.locate({2 * x, 2 * y, 0}) == rf::kNoTile) e.u = std::max(e.u, std::fabs(root[x + std::size_t{kN} * y] - shear_u(y)));
    return e;
}

}

TEST_CASE("hybrid collision: a level of tiles in a linear shear keeps the exact strain and velocity, through a regrid") {
    Flow f = shear_flow();
    f.block = 4;
    const std::vector<U3> fine_cells = box_cells({2 * kN, 2 * kN, 1}), root_cells = box_cells(f.root);
    double fine_strain = 0.0, fine_u = 0.0;   // the errors of the uniform fine grid
    {
        sm::BuiltModel built = sm::build_model(be::test_device(), modules(), shear_setup(f, uniform_geometry(f, 1)).model_cfg);
        sm::Schedule plan = sm::make_schedule(sm::program_graph(modules(), built.config), sm::ScheduleOptions{});
        sm::bind_kernels(plan, built.source);
        sm::Driver fine(be::test_device(), built, std::move(plan), options(f));
        fine.write_field("rho", raw(std::vector<float>(fine_cells.size(), 1.0f)));
        fine.write_field("u", raw(shear_start(1, fine_cells)));
        fine.write_field("celltype", shear_walls(built, 1));
        fine.setup();
        fine.run(600);
        const std::vector<float> s = values(fine.read_field("reg_s")), u = values(fine.read_field("u"));
        const std::size_t n = fine_cells.size();
        for (std::uint32_t y = 2; y < 2 * kN - 2; ++y) {
            fine_strain = std::max(fine_strain, std::fabs(s[3 * n + 2ull * kN * y] - shear_strain(1)));
            fine_u = std::max(fine_u, std::fabs(u[2ull * kN * y] - shear_u(0.5 * y - 0.25)));
        }
    }
    const double strain_bound = std::max(4.0 * fine_strain, 2.0e-6), u_bound = std::max(4.0 * fine_u, 2.0e-6);
    const rf::TileGrid candidates(tile_spec(f, 1, 1));
    const auto set = [&](std::uint32_t x0) { return Sets{box_tiles(candidates, {x0, 2, 0}, {x0 + 3, 5, 1})}; };
    const rf::TileSpec t = tile_spec(f, 1, candidates.candidate_count());
    std::vector<rf::MultiLevelEngine::PatchSetup> setups = {shear_setup(f, uniform_geometry(f, 0)), shear_setup(f, rf::tile_level_geometry(t))};
    setups[1].tiles = t;
    const auto ml = std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(setups));
    ml->assign_tiles(set(1));
    ml->upload_initial(0, "celltype", shear_walls(ml->built_model(0), 0));
    ml->upload_initial(0, "rho", raw(std::vector<float>(root_cells.size(), 1.0f)));
    ml->upload_initial(0, "u", raw(shear_start(0, root_cells)));
    const std::vector<U3> cells = tile_cells(ml->tile_grid(1));
    ml->upload_tiles(1, "rho", raw(std::vector<float>(cells.size(), 1.0f)));
    ml->upload_tiles(1, "u", raw(shear_start(1, cells)));
    ml->setup();
    ml->run(200);
    const TileErrors before = tile_errors(*ml);
    ml->set_tiles(set(2));   // a column of three tiles goes, a column of new ones is filled from the root
    const TileErrors filled = tile_errors(*ml);
    ml->run(100);
    const TileErrors after = tile_errors(*ml);
    MESSAGE("strain ", before.strain, " / ", filled.strain, " / ", after.strain, " (bound ", strain_bound, "); u ", before.u, " / ", filled.u, " / ", after.u, " (bound ", u_bound, ")");
    CHECK(before.strain <= strain_bound);   // the marked cells are left out: they hold no strain
    CHECK(filled.strain <= strain_bound);
    CHECK(after.strain <= strain_bound);
    CHECK(before.u <= u_bound);
    CHECK(filled.u <= u_bound);
    CHECK(after.u <= u_bound);
}
