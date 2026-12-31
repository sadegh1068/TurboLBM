#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "base/error.hpp"
#include "level_rig.hpp"

using namespace adaptive_rig;

namespace {
bool same_report(const sm::HealthReport& a, const sm::HealthReport& b, bool cells) {
    return a.step == b.step && a.invalid == b.invalid && a.fast == b.fast && a.max_speed == b.max_speed && (!cells || (a.first_invalid == b.first_invalid && a.first_fast == b.first_fast));
}
Initial shear(const Flow& f, double U) {
    return [f, U](std::uint32_t level, U3 c) {
        const double n = f.root[0] << level, x = 2.0 * std::numbers::pi * (c[0] + 0.5) / n, y = 2.0 * std::numbers::pi * (c[1] + 0.5) / n;
        Cell v;
        v.u[0] = static_cast<float>(std::sin(y) > 0 ? U : -U);
        v.u[1] = static_cast<float>(0.05 * U * std::sin(2 * x));
        return v;
    };
}
}

TEST_CASE("tile levels: a health check sees the cells of the flow only, at any interval and on demand, in a sheared flow of low viscosity") {
    Flow f = flow("d2q9", "trt", "");
    f.nu = 1e-4;
    f.root = {32, 32, 1};
    f.health = true;
    f.health_interval = 0;
    const Initial init = shear(f, 0.15);
    const Sets all = {all_tiles(rf::TileGrid(tile_spec(f, 1, 1)))}, part = two_ells(f);
    std::vector<double> speed{0.0};
    {
        Uniform u = uniform(f, 1, init);
        const auto a = tile_engine(f, room(all));
        start(*a, f, all, init);
        for (int t = 1; t <= 80; ++t) {   // later the uniform grid itself diverges
            a->run(1);
            u.drv->run(2);
            const sm::HealthReport x = a->driver(1).check_health(), y = u.drv->check_health();
            CHECK_MESSAGE(same_report(x, y, false), "step ", t, ": ", x.max_speed, " and ", y.max_speed);
            speed.push_back(y.max_speed);
        }
        CHECK(*std::max_element(speed.begin(), speed.end()) < 0.25);
    }
    for (const std::uint32_t every : {1u, 7u, 16u, 1000u}) {
        CAPTURE(every);
        for (const bool whole : {true, false}) {   // tiles over a part of the shear layer diverge, as a fixed patch over the same box does: there a smooth flow
            CAPTURE(whole);
            Flow g = f;
            g.health_interval = every;
            if (!whole) g.nu = 0.005;
            const Sets& s = whole ? all : part;
            const auto a = tile_engine(g, room(s)), b = tile_engine(g, room(s));
            b->set_full_coupling(true);
            for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
                start(*e, g, s, whole ? init : waves(g));
                CHECK_NOTHROW(e->run(80));
            }
            for (std::size_t l = 0; l <= s.size(); ++l) CHECK_MESSAGE(same_report(a->driver(l).check_health(), b->driver(l).check_health(), true), "level ", l);
        }
    }
    /* A limit just under a speed of the flow: the check inside the run finds it at the same step, with the same numbers. The root checks its covered cells after its own step, before the restriction, and passes
       the limit earlier than the tiles. Which level stops the run first when both have the limit depends on when the device returns the reports, so each level gets it in turn. */
    f.health_interval = 7;
    f.health_velocity = 0.9 * *std::max_element(speed.begin(), speed.end());
    for (const std::size_t level : {std::size_t{0}, std::size_t{1}}) {
        CAPTURE(level);
        f.limit_root = level == 0;
        std::vector<sm::HealthReport> found;
        for (const bool full : {false, true}) {
            const auto e = tile_engine(f, room(all));
            e->set_full_coupling(full);
            start(*e, f, all, init);
            CHECK_THROWS_AS(e->run(80), turbolbm::Error);
            REQUIRE(e->driver(level).health_failure().has_value());
            found.push_back(*e->driver(level).health_failure());
        }
        CHECK(same_report(found[0], found[1], true));
        CHECK(found[0].fast > 0u);
        CHECK(found[0].invalid == 0u);
    }
}

TEST_CASE("tile levels: a run that diverges stops at the step and with the report of the full scheme") {
    Flow f = flow("d2q9", "srt", "");
    f.nu = 1e-6;
    f.root = {32, 32, 1};
    f.health = true;
    const Sets s = two_ells(f);
    for (const std::uint32_t every : {1u, 16u}) {
        CAPTURE(every);
        f.health_interval = every;
        std::array<std::array<std::optional<sm::HealthReport>, 3>, 2> r;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto e = tile_engine(f, room(s));
            e->set_full_coupling(i == 1);
            start(*e, f, s, shear(f, 0.45));
            CHECK_THROWS_AS(e->run(3000), turbolbm::Error);
            for (std::size_t l = 0; l <= 2; ++l) r[i][l] = e->driver(l).health_failure();
        }
        /* Each level takes its report when the device has it, and the first failure ends the run. So a level can have a report in one run and none in the other. */
        int both = 0;
        for (std::size_t l = 0; l <= 2; ++l) {
            if (!r[0][l] || !r[1][l]) continue;
            ++both;
            CHECK_MESSAGE(same_report(*r[0][l], *r[1][l], true), "level ", l);
        }
        CHECK(both > 0);
    }
}

TEST_CASE("tile levels: a consumer of a parent level sees the full restriction inside a run") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    f.block = 8;
    const Sets s = {box_tiles(rf::TileGrid(tile_spec(f, 1, 1)), {0, 0, 0}, {4, 4, 1}), box_tiles(rf::TileGrid(tile_spec(f, 2, 1)), {1, 1, 0}, {7, 7, 1})};
    std::array<std::vector<std::vector<std::byte>>, 2> seen;
    for (std::size_t i = 0; i < 2; ++i) {
        const auto e = tile_engine(f, room(s));
        e->set_full_coupling(i == 1);
        start(*e, f, s, waves(f));
        for (const std::size_t l : {std::size_t{0}, std::size_t{1}}) {
            sm::Consumer c;
            c.name = "watch";
            c.fields = {"u"};
            c.start = 1;
            c.every = 3;
            c.on_sample = [&seen, &e, &f, i, l](sm::Driver& d, std::uint64_t) {
                std::vector<std::byte> v = d.read("u");
                if (l == 1 && !f.whole) {   // without the outer ghost layer
                    const std::size_t T = e->tile_grid(1).tile_shape()[0], n = v.size() / 4;
                    for (std::size_t k = 0; k < n; ++k)
                        if (const std::size_t x = k % T, y = (k / T) % T; x == 0 || x == T - 1 || y == 0 || y == T - 1) std::memset(v.data() + 4 * k, 0, 4);
                }
                seen[i].push_back(std::move(v));
            };
            (void)e->driver(l).add_consumer(std::move(c));
        }
        e->run(11);
    }
    CHECK(seen[0].size() >= 8u);
    CHECK(seen[0] == seen[1]);
}

TEST_CASE("tile levels: a health check in 3D leaves out the ghost layers on every axis") {
    Flow f = flow("d3q19", "trt", "");
    f.nu = 1e-3;
    f.root = {16, 16, 16};
    f.health = true;
    f.health_interval = 0;
    const Initial init = [&f](std::uint32_t level, U3 c) {
        const double n = f.root[0] << level, w = 2.0 * std::numbers::pi / n;
        Cell v;
        for (std::size_t a = 0; a < 3; ++a) v.u[a] = static_cast<float>((std::sin(w * (c[(a + 1) % 3] + 0.5)) > 0 ? 0.08 : -0.08) + 0.01 * std::sin(2 * w * (c[a] + 0.5)));
        return v;
    };
    const Sets all = {all_tiles(rf::TileGrid(tile_spec(f, 1, 1)))};
    {
        Uniform u = uniform(f, 1, init);
        const auto a = tile_engine(f, room(all));
        start(*a, f, all, init);
        for (int t = 1; t <= 30; ++t) {
            a->run(1);
            u.drv->run(2);
            const sm::HealthReport x = a->driver(1).check_health(), y = u.drv->check_health();
            CHECK_MESSAGE(same_report(x, y, false), "step ", t, ": ", x.max_speed, " and ", y.max_speed);
            CHECK(y.invalid == 0u);
        }
    }
    f.health_interval = 1;   // now with NaN in the ghost cells between linked tiles
    const auto e = tile_engine(f, room(all));
    const bool spoil = true;
    spoil_linked(*e, spoil);
    start(*e, f, all, init);
    CHECK_NOTHROW(e->run(6));
}

namespace {

/* Pairs of thin plates on both sides of a cell centre, around the middle `mid` of a root of equal sides: one pair makes the children of a row of root cells walls, the other those of a row of cells of level 1,
   while the cells between the plates are fluid. */
Solid thin_plates(const Flow& f, double mid) {
    return [mid, flat = f.dim() == 2, n = f.root[0]](std::uint32_t level, U3 c) {
        double x[3] = {0, 0, 0};
        for (std::size_t a = 0; a < 3; ++a) {
            x[a] = (c[a] + 0.5) / (1u << level) - mid;
            if (x[a] > n / 2.0) x[a] -= n;
        }
        const bool in = std::abs(x[0]) < 3.0 && (flat || std::abs(x[2]) < 3.0);
        const auto pair = [&](double y, double by) { return std::abs(std::abs(x[1] - y) - by) < 0.4 * by; };
        return in && (pair(-1.5, 0.25) || pair(1.25, 0.125));
    };
}

}

TEST_CASE("tile levels: covered fluid cells over wall cells only, far from the edge of a level, keep the bits of the full restriction") {
    /* No restriction writes a fluid cell whose children are all walls, so the cells around it have to be restricted. Level 2 lies over the rows of the root as well: their restriction reads cells of level 1 deep
       under it. The plates cross the edges between tiles; with `ends` they lie across the periodic ends, under one level that holds every tile. `mixed`: level 1 whole, level 2 in slots. */
    struct Case {
        const char *lattice, *subgrid;
        bool scalar;
        md::Elem storage;
        std::uint32_t block;
        bool ends = false, health = false, mixed = false;
    };
    std::vector<Case> cases = {{"d2q9", "", false, md::Elem::f32, 8},           {"d2q9", "smagorinsky", false, md::Elem::f16s, 8},  {"d2q9", "wale", false, md::Elem::f32, 8},
                          {"d2q9", "wale", false, md::Elem::f32, 4},       {"d2q9", "", true, md::Elem::f32, 4},               {"d2q9", "wale", false, md::Elem::f32, 8, false, true},
                          {"d2q9", "", false, md::Elem::f32, 8, true},     {"d2q9", "wale", false, md::Elem::f32, 16, true},   {"d3q19", "smagorinsky", false, md::Elem::f32, 4},
                          {"d3q19", "wale", false, md::Elem::f32, 8}};
    for (std::size_t i = 0, n = whole_storage() ? cases.size() : 0; i < n; ++i) {
        Case k = cases[i];
        k.mixed = true;
        if (!k.ends && !k.health && !(k.lattice == std::string("d3q19") && k.block == 4)) cases.push_back(k);
    }
    for (const Case& k : cases) {
        CAPTURE(std::string(k.lattice));
        CAPTURE(std::string(k.subgrid));
        CAPTURE(k.scalar);
        CAPTURE(k.block);
        CAPTURE(k.ends);
        CAPTURE(k.health);
        CAPTURE(k.mixed);
        Flow f = flow(k.lattice, "trt", k.subgrid, k.storage, k.scalar);
        f.block = k.block;
        f.slots_from = k.mixed ? 2 : 0;
        f.health = k.health;
        f.health_interval = 4;
        const bool flat = f.dim() == 2;
        const std::uint32_t n = flat ? 48 : 32, B = f.block, levels = k.ends ? 1 : 2;
        f.root = {n, n, flat ? 1 : n};
        const Solid solid = thin_plates(f, k.ends ? 0.0 : n / 2.0);
        const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
        const auto box = [&](const rf::TileGrid& g, U3 lo, U3 hi) { return box_tiles(g, {lo[0], lo[1], flat ? 0 : lo[2]}, {hi[0], hi[1], flat ? 1 : hi[2]}); };
        const std::uint32_t w1 = n / B, w2 = 2 * w1, lo = std::max(w2 / 4, 3u), h = w1 / 2, e = w1 - 1;
        std::vector<Sets> sets;
        if (k.ends) sets = {{box(g1, {0, 0, 0}, {w1, w1, w1})}};
        else sets = {{box(g1, {1, 1, 1}, {e, e, e}), box(g2, {lo, lo, lo}, {w2 - lo, w2 - lo, w2 - lo})},
                     {box(g1, {1, 1, 1}, {e, e, e}), box(g2, {lo, lo, lo}, {w2 / 2, w2 - lo, w2 - lo})},
                     {box(g1, {1, 1, 1}, {h, e, e}), {}}};
        const std::vector<std::uint32_t> most = room(sets[0]);
        if (k.health) std::rotate(sets.begin(), sets.begin() + 2, sets.end());   // starts without a tile on level 2
        for (std::uint32_t l = 0; l < levels; ++l) {
            std::size_t alone = 0;   // fluid cells of the level whose children are all walls
            for (const U3& c : box_cells(flat ? U3{n << l, n << l, 1} : U3{n << l, n << l, n << l})) {
                bool walls = !solid(l, c);
                for (std::uint32_t i = 0; i < (flat ? 4u : 8u) && walls; ++i) walls = solid(l + 1, {2 * c[0] + (i & 1), 2 * c[1] + (i >> 1 & 1), flat ? 0 : 2 * c[2] + (i >> 2)});
                alone += walls ? 1 : 0;
            }
            CHECK(alone > 0u);
        }
        const auto a = tile_engine(f, most), b = tile_engine(f, most);
        b->set_full_coupling(true);
        for (rf::MultiLevelEngine* m : {a.get(), b.get()}) start(*m, f, sets[0], waves(f), solid);
        const auto equal = [&](const Sets& now, const std::string& when) {
            CHECK_MESSAGE(roots(*a, *b, f, {0, 0, 0}).differ == 0u, when);
            for (std::uint32_t l = 1; l <= levels; ++l)
                if (!now[l - 1].empty()) CHECK_MESSAGE(same(of_tiles(*a, l, f, now[l - 1]), of_tiles(*b, l, f, now[l - 1])), when, ", level ", l);
        };
        const auto go = [&](std::uint64_t steps) {
            for (rf::MultiLevelEngine* m : {a.get(), b.get()}) m->run(steps);
        };
        go(1);
        equal(sets[0], "one step");
        go(9);
        equal(sets[0], "ten steps");
        for (std::size_t i = 1; i <= sets.size() && sets.size() > 1; ++i) {   // fewer tiles of level 2, then half of level 1 with cells of the plates that nothing covers any more, then all again
            const Sets& to = sets[i % sets.size()];
            for (rf::MultiLevelEngine* m : {a.get(), b.get()}) m->set_tiles(to);
            go(6);
            equal(to, "set " + std::to_string(i % sets.size()));
        }
    }
}

TEST_CASE("tile levels: cell types of the root that are written after the first run change the cells that the restriction keeps") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(std::string(subgrid));
        Flow f = flow("d2q9", "trt", subgrid);
        f.block = 8;
        f.root = {48, 48, 1};
        // `closed`: the root cells between the plates are walls like their children, so no cell has to be kept for them. `open`: they are fluid.
        const Solid open = thin_plates(f, 24.0), closed = [open](std::uint32_t level, U3 c) {
            bool walls = level == 0;
            for (std::uint32_t i = 0; i < 4 && walls; ++i) walls = open(1, {2 * c[0] + (i & 1), 2 * c[1] + (i >> 1), 0});
            return walls || open(level, c);
        };
        const rf::TileGrid g1(tile_spec(f, 1, 1));
        const Sets set = {box_tiles(g1, {1, 1, 0}, {5, 5, 1})};
        const auto a = tile_engine(f, room(set)), b = tile_engine(f, room(set));
        b->set_full_coupling(true);
        const auto equal = [&](const std::string& when) {
            CHECK_MESSAGE(roots(*a, *b, f, {0, 0, 0}).differ == 0u, when);
            CHECK_MESSAGE(same(of_tiles(*a, 1, f, set[0]), of_tiles(*b, 1, f, set[0])), when);
        };
        const auto root_types = [&](rf::MultiLevelEngine& m, const Solid& solid) { return solid_words(m.built_model(0), f, 0, box_cells(f.root), solid); };
        CHECK(root_types(*a, open) != root_types(*a, closed));
        for (rf::MultiLevelEngine* m : {a.get(), b.get()}) {
            start(*m, f, set, waves(f), closed);
            m->run(5);
            // A cell that becomes fluid has no populations of its own yet, so the flow starts again; the cell types of the tiles are not given a second time.
            m->upload_initial(0, "celltype", root_types(*m, open));
            for (std::uint32_t l = 0; l < 2; ++l) {
                const Fields v = sample(f, waves(f), l, l == 0 ? box_cells(f.root) : tile_cells(m->tile_grid(1)));
                for (const auto& [name, data] : {std::pair<const char*, const std::vector<float>*>{"rho", &v.rho}, {"u", &v.u}}) {
                    if (l == 0) m->upload_initial(0, name, raw(*data));
                    else m->upload_tiles(1, name, raw(*data));
                }
            }
            m->setup();
            m->run(12);
        }
        equal("opened, after a new start");
        for (rf::MultiLevelEngine* m : {a.get(), b.get()}) {
            m->run(4);
            m->upload_initial(0, "celltype", root_types(*m, closed));
            m->run(6);
        }
        equal("closed again");
    }
}

TEST_CASE("tile levels: a regrid that brings the first wall into the tiles gives the bits of a run with the full restriction from its start") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(std::string(subgrid));
        Flow f = flow("d2q9", "trt", subgrid);
        f.root = {32, 32, 1};
        const Solid solid = shapes(f);
        const rf::TileGrid g(tile_spec(f, 1, 1));
        const Sets away = {box_tiles(g, {0, 6, 0}, {4, 8, 1})}, over = {box_tiles(g, {0, 1, 0}, {5, 6, 1})};
        const auto a = tile_engine(f, {32}), b = tile_engine(f, {32});
        b->set_full_coupling(true);
        for (rf::MultiLevelEngine* e : {a.get(), b.get()}) start(*e, f, away, waves(f), solid);
        rf::TileGrid first(tile_spec(f, 1, 32));
        first.assign(away[0]);
        const std::vector<std::byte> words = solid_words(a->built_model(1), f, 1, tile_cells(first), solid), fluid = solid_words(a->built_model(1), f, 1, tile_cells(first), [](std::uint32_t, U3) { return false; });
        CHECK(words == fluid);   // no wall, and no cell beside one
        const auto equal = [&](const std::vector<std::uint32_t>& ids, const std::string& when) {
            CHECK_MESSAGE(roots(*a, *b, f, {0, 0, 0}).differ == 0u, when);
            CHECK_MESSAGE(same(of_tiles(*a, 1, f, ids), of_tiles(*b, 1, f, ids)), when);
        };
        for (rf::MultiLevelEngine* e : {a.get(), b.get()}) e->run(5);
        equal(away[0], "before the regrid");
        for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
            e->set_tiles(over);
            e->run(12);
        }
        equal(over[0], "beside the walls");
    }
}

/* The gradient of WALE is taken from the velocity beside a cell. A wall at rest at the face of a tile must not make it read a ghost cell that is not current. */
TEST_CASE("tile levels: with WALE, walls at rest at the face of a tile give the bits of the full scheme") {
    // The cells lie in tiles of the start, or (`later`) in tiles that a regrid switches on between two linked runs. `column`: of the interior of a tile.
    for (const bool later : {false, true})
        for (const std::uint32_t block : {4u, 8u})
            for (const std::uint32_t column : {1u, 3u}) {
                CAPTURE(later);
                CAPTURE(block);
                CAPTURE(column);
                Flow f = flow("d2q9", "trt", "wale");
                f.root = {8 * block, 8 * block, 1};
                f.block = block;
                // At a face between two tiles, and at the edge of the set, where the ghost cells come from the parent.
                const Solid cells = [=](std::uint32_t level, U3 c) { return level == 1 && (c[0] == 8 * block + column || c[0] == 12 * block - 1 - column) && c[1] >= 3 * block && c[1] < 5 * block + 1; };
                const rf::TileGrid g(tile_spec(f, 1, 1));
                const Sets all = {box_tiles(g, {1, 1, 0}, {6, 5, 1})}, first = later ? Sets{box_tiles(g, {1, 1, 0}, {3, 5, 1})} : all;
                const auto a = tile_engine(f, room(all)), moved = tile_engine(f, room(all)), full = tile_engine(f, room(all));
                full->set_full_coupling(true);
                for (rf::MultiLevelEngine* e : {a.get(), moved.get(), full.get()}) start(*e, f, e == moved.get() ? backwards(first) : first, waves(f), cells);
                const auto go = [&](std::uint64_t n, const Sets& now) {
                    a->run(n);
                    for (rf::MultiLevelEngine* e : {moved.get(), full.get()}) {
                        e->run(n);
                        const char* who = e == full.get() ? "full scheme" : "other slots";
                        CHECK_MESSAGE(roots(*a, *e, f, {0, 0, 0}).differ == 0u, who);
                        CHECK_MESSAGE(same(of_tiles(*a, 1, f, now[0]), of_tiles(*e, 1, f, now[0])), who);
                        CHECK_MESSAGE(a->read_tiles(1, "wale_nu_t").bytes == e->read_tiles(1, "wale_nu_t").bytes, who);
                    }
                };
                if (later) {
                    go(5, first);
                    for (rf::MultiLevelEngine* e : {a.get(), moved.get(), full.get()}) e->set_tiles(all);
                }
                go(1, all);
                go(6, all);
                go(4, all);
            }
}
