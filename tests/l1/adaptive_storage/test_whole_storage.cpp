/* A level that is stored whole gives the bits of the same tiles in slots: in every interior cell of the tiles in use and in every cell of the unrefined grid. walk() takes four engines with the same
   start through the same sets of tiles and the same number of steps:
     slots   all levels in slots, one run() between two sets: the reference
     whole   the storage under test
     full    the same with set_full_coupling(true): no covered cell rests, every restriction writes all cells
     split   the same with every run() split into short ones
   The storage is set per engine, so the program runs these tests with TURBOLBM_TEST_TILES=whole only. start() then lets the finest level change to the plain order at once where every tile is in use. */
#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <new>
#include <set>

#include "base/error.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "storage_rig.hpp"

using namespace adaptive_rig;

// The operator new of this program (all files of this folder): it fails where g_fail_at of storage_rig.hpp says.
void* operator new(std::size_t n) {
    if (++g_allocations == g_fail_at) {
        g_fail_at = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n > 0 ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

TEST_SUITE_BEGIN("whole storage" * doctest::skip(!whole_storage()));

namespace {

void split_run(Engine& e, std::uint64_t n) {
    const std::uint64_t part[] = {1, 2, 3, 7};
    for (std::size_t i = 0; n > 0; ++i) {
        const std::uint64_t k = std::min(n, part[i % 4]);
        e.run(k);
        n -= k;
    }
}

/* look: the engines are compared after every run, which reads, and so settles, all levels. Without it only at the end. */
void walk(const Flow& f, const std::vector<Sets>& sets, const Solid& solid, const std::vector<bool>& storage, bool look) {
    CAPTURE(f.lattice);
    CAPTURE(f.collision);
    CAPTURE(f.subgrid);
    CAPTURE(f.scalar);
    CAPTURE(f.block);
    CAPTURE(static_cast<bool>(solid));
    CAPTURE(look);
    const auto slots = engine(f, std::vector<bool>(storage.size(), false)), whole = engine(f, storage), full = engine(f, storage), split = engine(f, storage);
    full->set_full_coupling(true);
    const std::array<std::pair<const char*, Engine*>, 3> others = {{{"whole", whole.get()}, {"full scheme", full.get()}, {"split runs", split.get()}}};
    for (Engine* e : {slots.get(), whole.get(), full.get(), split.get()}) start(*e, f, sets[0], waves(f), solid);
    const std::vector<float> first = slots->driver(0).incoming("f");
    const std::uint64_t steps[] = {3, 7, 13, 1, 2};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        const std::uint64_t n = steps[i % 5];
        REQUIRE(sets[i].size() == storage.size());
        for (Engine* e : {slots.get(), whole.get(), full.get(), split.get()}) {
            if (i > 0) e->set_tiles(sets[i]);
            if (e == split.get()) split_run(*e, n);
            else e->run(n);
        }
        if (look || i + 1 == sets.size())
            for (const auto& [who, e] : others) equal(*slots, *e, f, sets[i], std::string(who) + ", set " + std::to_string(i) + ", " + std::to_string(n) + " steps");
    }
    CHECK(slots->driver(0).incoming("f") != first);
}

/* The cell types of all cells inside the tiles in use, against those of a uniform grid. */
void right_types(Engine& e, const Flow& f, const Solid& solid, const std::string& who) {
    for (std::uint32_t l = 1; l <= e.tile_levels(); ++l) {
        const rf::TileArray have = e.read_tiles(l, "celltype");
        std::vector<U3> cells;
        for (const std::uint32_t id : have.ids)
            for (U3 c : box_cells(have.shape)) {
                for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) c[a] += e.tile_grid(l).index(id)[a] * 2 * f.block;
                cells.push_back(c);
            }
        const std::vector<std::byte> want = solid_words(e.built_model(l), f, l, cells, solid);
        REQUIRE(want.size() == have.bytes.size());
        const std::size_t w = md::elem_bytes(have.elem);
        std::size_t differ = 0;
        for (std::size_t n = 0; n < cells.size(); ++n) differ += std::memcmp(want.data() + n * w, have.bytes.data() + n * w, w) != 0;
        CHECK_MESSAGE(differ == 0u, who, ", level ", l, ", cell types of ", cells.size());
    }
}

}

TEST_CASE("whole storage: the cell types stay those of a uniform grid after a regrid, and after a start without tiles") {
    // The caller makes the words of a tile from its box alone, so the outermost ghost layer does not know the walls outside. A level stored whole keeps this layer inside the next tile.
    for (const Flow& f : {flow("d2q9", "trt", "smagorinsky"), flow("d2q9", "trt", "wale", md::Elem::f16s), flow("d3q19", "srt", "wale")}) {
        CAPTURE(f.lattice);
        CAPTURE(f.subgrid);
        const Solid blocks = walls(f), solid = [&](std::uint32_t level, U3 c) {   // and posts of one root cell at the corners of a tile and in the middle of a face
            const U3 r = {c[0] >> level, c[1] >> level, f.dim() == 2 ? 0 : (c[2] >> level) % 8};
            return blocks(level, c) || r == U3{11, 3, 0} || r == U3{0, 0, 0} || r == U3{3, 13, 0};
        };
        const std::vector<Sets> s = two_levels(f);
        const std::array<std::size_t, 4> next = {5, 7, 8, 1};
        const auto go_on = [&](Engine& e, std::size_t i) {
            e.set_tiles(s[next[i]]);
            e.run(2);
        };
        const std::vector<bool> slots = {false, false}, whole = {true, true};
        for (const std::size_t first : {std::size_t{2}, std::size_t{9}}) {   // 9: no level has a tile at the start
            CAPTURE(first);
            const auto ref = engine(f, slots), other = engine(f, whole);
            for (Engine* e : {ref.get(), other.get()}) {
                start(*e, f, s[first], waves(f), solid, true);
                e->run(3);
            }
            for (std::size_t i = 0; i < next.size(); ++i) {
                const std::string at = ", set " + std::to_string(next[i]);
                go_on(*ref, i);
                go_on(*other, i);
                right_types(*ref, f, solid, "slots" + at);
                right_types(*other, f, solid, "whole" + at);
                equal(*ref, *other, f, s[next[i]], "whole" + at);
            }
        }
    }
}

TEST_CASE("whole storage: one level, sets that change, 2D") {
    walk(flow("d2q9", "srt"), one_level(flow("d2q9", "srt")), {}, {true}, true);
    walk(flow("d2q9", "srt"), one_level(flow("d2q9", "srt")), {}, {true}, false);
    const Flow t = flow("d2q9", "trt", "smagorinsky", md::Elem::f16s);
    walk(t, one_level(t), {}, {true}, true);
}

TEST_CASE("whole storage: one level, WALE and a scalar, 2D") {
    const Flow w = flow("d2q9", "trt", "wale"), g = flow("d2q9", "srt", "", md::Elem::f16c, true);
    walk(w, one_level(w), {}, {true}, true);
    walk(w, one_level(w), {}, {true}, false);
    walk(g, one_level(g), {}, {true}, true);
}

TEST_CASE("whole storage: one level, sets that change, 3D") {
    const Flow f = flow("d3q19", "trt", "", md::Elem::f16s), w = flow("d3q19", "srt", "wale");
    walk(f, one_level(f), {}, {true}, true);
    walk(w, one_level(w), {}, {true}, true);
}

TEST_CASE("whole storage: one level, a scalar and a block of 6 cells, 3D") {
    const Flow g = flow("d3q19", "srt", "", md::Elem::f32, true);
    walk(g, one_level(g), {}, {true}, true);
    Flow b = flow("d3q19", "trt", "smagorinsky");
    b.block = 6;   // 2 * 6 is no multiple of 8: other bricks
    b.root = {24, 24, 24};
    walk(b, one_level(b), {}, {true}, false);
}

TEST_CASE("whole storage: walls inside and at the edge of tiles, 2D") {
    for (const Flow& f : {flow("d2q9", "trt", "smagorinsky"), flow("d2q9", "trt", "wale", md::Elem::f16s), flow("d2q9", "srt", "", md::Elem::f32, true)}) {
        walk(f, one_level(f), walls(f), {true}, true);
        walk(f, two_levels(f), walls(f), {true, true}, false);
    }
}

TEST_CASE("whole storage: walls inside and at the edge of tiles, 3D") {
    for (const Flow& f : {flow("d3q19", "trt"), flow("d3q19", "srt", "wale")}) walk(f, one_level(f), walls(f), {true}, true);
}

TEST_CASE("whole storage: covered cells rest beside walls too") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.block = 8;   // one block of 4 x 4 tiles, each with walls in its middle: most of its covered cells lie further than 2 cells from the edge
    f.root = {96, 96, 1};
    const Solid posts = [](std::uint32_t level, U3 c) { return (c[0] >> level) % 8 / 2 == 1 && (c[1] >> level) % 8 / 2 == 1; };
    const Sets set = {box_tiles(grid(f, 1), {4, 4, 0}, {8, 8, 1})};
    const auto slots = engine(f, {false}), whole = engine(f, {true});
    for (Engine* e : {slots.get(), whole.get()}) {
        start(*e, f, set, waves(f), posts);
        e->run(9);
    }
    equal(*slots, *whole, f, set, "posts");
    CHECK(slots->resting_items(0) == 0u);
    CHECK(whole->resting_items(0) > 0u);
}

TEST_CASE("whole storage: two levels, also changes of the finer one alone, 2D") {
    for (const Flow& f : {flow("d2q9", "trt", "smagorinsky", md::Elem::f16s), flow("d2q9", "trt", "wale"), flow("d2q9", "srt", "", md::Elem::f32, true)}) {
        walk(f, two_levels(f), {}, {true, true}, true);
        walk(f, two_levels(f), {}, {true, true}, false);
    }
}

TEST_CASE("whole storage: two levels, also changes of the finer one alone, 3D") {
    const Flow f = flow("d3q19", "trt");
    walk(f, two_levels(f), {}, {true, true}, true);
}

TEST_CASE("whole storage: level 1 whole, level 2 in slots") {
    for (const Flow& f : {flow("d2q9", "trt", "smagorinsky"), flow("d2q9", "trt", "wale", md::Elem::f16s), flow("d2q9", "srt", "", md::Elem::f32, true)}) {
        walk(f, two_levels(f), {}, {true, false}, true);
        walk(f, two_levels(f), {}, {true, false}, false);
        walk(f, two_levels(f), walls(f), {true, false}, true);
    }
    const Flow d = flow("d3q19", "trt");
    walk(d, two_levels(d), {}, {true, false}, true);
    const Flow w = flow("d3q19", "srt", "wale");
    walk(w, two_levels(w), walls(w), {true, false}, true);
}

TEST_CASE("whole storage: a run in open chunks gives the bits of one run; the set and the state are refused while it is open") {
    struct Kind {
        const char* subgrid;
        bool wall;
        std::vector<bool> storage;
    };
    const Kind kinds[] = {{"smagorinsky", false, {true, true}}, {"wale", false, {true, true}}, {"smagorinsky", true, {true, true}}, {"smagorinsky", false, {true, false}}, {"smagorinsky", false, {false, false}}};
    for (const Kind& k : kinds) {
        CAPTURE(std::string(k.subgrid));
        CAPTURE(k.wall);
        CAPTURE(static_cast<bool>(k.storage[0]));
        CAPTURE(static_cast<bool>(k.storage[1]));
        const Flow f = flow("d2q9", "trt", k.subgrid);
        const Solid solid = k.wall ? walls(f) : Solid{};
        const std::vector<Sets> s = two_levels(f);
        const auto one = engine(f, {false, false}), open = engine(f, k.storage);
        for (Engine* e : {one.get(), open.get()}) start(*e, f, s[2], waves(f), solid);
        const std::pair<std::size_t, std::vector<std::uint64_t>> rounds[] = {{2, {1, 2, 3, 7}}, {6, {5, 1, 1, 2}}, {7, {9, 2}}, {8, {2, 2, 2, 2}}, {5, {1, 3}}};
        for (const auto& [set, chunks] : rounds) {
            std::uint64_t n = 0;
            for (Engine* e : {one.get(), open.get()})
                if (set != 2) e->set_tiles(s[set]);
            std::uint64_t left = 0;
            for (const std::uint64_t c : chunks) left += c;
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                const bool more = i + 1 < chunks.size();   // the last chunk has 2 steps or more, as run() asks for
                left -= chunks[i];
                open->run(chunks[i], left);
                n += chunks[i];
                if (!more) continue;
                CHECK_THROWS_AS(open->run(1), turbolbm::Error);   // one step alone may not follow, nor be announced
                CHECK_THROWS_AS(open->run(2, 1), turbolbm::Error);
                CHECK_THROWS_AS(open->set_tiles(s[0]), turbolbm::Error);
                CHECK_THROWS_AS((void)open->read_field(0, "u"), turbolbm::Error);
                CHECK_THROWS_AS((void)open->read_tiles(1, "u"), turbolbm::Error);
                CHECK_THROWS_AS((void)open->driver(0), turbolbm::Error);
                CHECK_THROWS_AS(open->set_parameter("omega", {1.2}), turbolbm::Error);
            }
            one->run(n);
            equal(*one, *open, f, s[set], "open chunks, set " + std::to_string(set));
        }
    }
}

TEST_CASE("whole storage: a consumer of a level sees the same cells inside a run") {
    // On the unrefined grid all cells, the covered ones included; on level 1 the cells of the tiles.
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(std::string(subgrid));
        const Flow f = flow("d2q9", "trt", subgrid);
        const Sets s = two_levels(f)[7];
        std::array<std::vector<std::vector<float>>, 2> seen;
        for (const std::size_t i : {std::size_t{0}, std::size_t{1}}) {
            const auto e = engine(f, {i == 1, i == 1});
            start(*e, f, s, waves(f));
            for (const std::size_t l : {std::size_t{0}, std::size_t{1}}) {
                sm::Consumer c;
                c.name = "watch";
                c.fields = {"u"};
                c.start = 1;
                c.every = 3;
                c.on_sample = [&seen, &e, &f, i, l](sm::Driver& d, std::uint64_t) {
                    const std::vector<std::byte> bytes = d.read("u");
                    std::vector<float> v(bytes.size() / 4), out;
                    std::memcpy(v.data(), bytes.data(), bytes.size());
                    if (l == 0) out = v;
                    else {
                        const rf::TileGrid& g = e->tile_grid(1);
                        const std::size_t n = static_cast<std::size_t>(g.stored_cells());
                        for (std::uint32_t id = 0; id < g.candidate_count(); ++id)
                            for (const U3& p : box_cells({2 * f.block, 2 * f.block, 1}))
                                for (std::size_t k = 0; g.slot_of(id) != rf::kNoTile && k < v.size() / n; ++k) out.push_back(v[k * n + g.stored(g.slot_of(id), {p[0] + 2, p[1] + 2, 0})]);
                    }
                    seen[i].push_back(std::move(out));
                };
                (void)e->driver(l).add_consumer(std::move(c));
            }
            e->run(11);
        }
        CHECK(seen[0].size() >= 8u);
        REQUIRE(seen[0].size() == seen[1].size());
        for (std::size_t k = 0; k < seen[0].size(); ++k) {
            REQUIRE(seen[0][k].size() == seen[1][k].size());
            CHECK_MESSAGE(std::memcmp(seen[0][k].data(), seen[1][k].data(), 4 * seen[0][k].size()) == 0, "sample ", k);
        }
    }
}

namespace {
/* Fast in the middle of the domain, where the tiles are deep, with a draw per cell. */
Initial jet(const Flow& f) {
    return [f, base = waves(f, {0, 0, 0}, 4e-3f)](std::uint32_t level, U3 c) {
        Cell v = base(level, c);
        const double n = f.root[0] << level, x = (c[0] + 0.5) / n - 0.5, y = (c[1] + 0.5) / n - 0.5;
        v.u[0] += static_cast<float>(0.08 * std::exp(-60.0 * (x * x + y * y)));
        return v;
    };
}
Flow health_flow(const char* subgrid, std::uint32_t interval) {
    Flow f = flow("d2q9", "trt", subgrid);
    f.block = 8;
    f.root = {64, 64, 1};
    f.nu = 1e-3;
    f.health = true;
    f.health_interval = interval;
    return f;
}
Sets middle(const Flow& f) { return {box_tiles(grid(f, 1), {1, 1, 0}, {7, 7, 1})}; }
}

TEST_CASE("whole storage: a health check inside a run gives the report of the full scheme, with WALE too") {
    // The covered cells of the checked step collide with the eddy viscosity that the step before has stored, so both restrictions before a check have to be full ones.
    for (const char* subgrid : {"wale", "smagorinsky"})
        for (const std::uint32_t every : {3u, 5u, 16u}) {
            CAPTURE(std::string(subgrid));
            CAPTURE(every);
            const Flow f = health_flow(subgrid, every);
            std::vector<sm::HealthReport> found;
            for (const int kind : {0, 1, 2}) {   // the full scheme, whole, slots
                const auto e = engine(f, {kind != 2}, 0.05);
                e->set_full_coupling(kind == 0);
                start(*e, f, middle(f), jet(f));
                CHECK_THROWS_AS(e->run(4 * every + 2), turbolbm::Error);
                REQUIRE(e->driver(0).health_failure().has_value());
                found.push_back(*e->driver(0).health_failure());
            }
            CHECK(found[0].fast > 20u);
            CHECK(found[0].invalid == 0u);
            for (const std::size_t i : {std::size_t{1}, std::size_t{2}}) {
                CAPTURE(i);
                CHECK(found[i].step == found[0].step);
                CHECK(found[i].invalid == found[0].invalid);
                CHECK(found[i].fast == found[0].fast);
                CHECK(found[i].max_speed == found[0].max_speed);
                CHECK(found[i].first_fast == found[0].first_fast);
            }
        }
}

TEST_CASE("whole storage: after a step that throws the unrefined grid can be read, and a second start gives the run of a new engine") {
    for (const char* subgrid : {"wale", "smagorinsky"})
        for (const std::uint32_t every : {5u, 9u, 16u}) {
            CAPTURE(std::string(subgrid));
            CAPTURE(every);
            const Flow f = health_flow(subgrid, every);
            const Sets s = middle(f);
            const auto broken = [&] {
                auto e = engine(f, {true}, 0.05);
                start(*e, f, s, jet(f));
                return e;
            };
            const auto a = broken();
            a->run(3);
            const auto fail = [&](Engine& e) { CHECK_THROWS_AS(e.run(4 * every + 2), turbolbm::Error); };
            fail(*a);
            {   // The moments that are read belong to the populations that are stored, in all cells. Relative to their size: on a slow device the report of the check comes late, and by then this flow has blown up.
                const std::vector<float> g = a->driver(0).incoming("f");
                const sm::HostArray h = a->read_field(0, "rho");
                std::vector<float> rho(h.bytes.size() / 4);
                std::memcpy(rho.data(), h.bytes.data(), h.bytes.size());
                REQUIRE(g.size() == 9 * rho.size());
                double worst = 0.0;
                for (std::size_t i = 0; i < rho.size(); ++i) {
                    double sum = 1.0, size = 1.0;
                    for (std::size_t k = 0; k < 9; ++k) {
                        sum += g[k * rho.size() + i];
                        size += std::abs(g[k * rho.size() + i]);
                    }
                    worst = std::max(worst, std::abs(sum - rho[i]) / size);
                }
                CHECK(worst < 1e-6);
            }
            const auto c = broken(), d = broken();
            fail(*c);
            const Initial init = jet(f);
            const Fields r = sample(f, init, 0, box_cells(f.root)), t = sample(f, init, 1, tile_cells(c->tile_grid(1)));
            c->upload_initial(0, "rho", raw(r.rho));
            c->upload_initial(0, "u", raw(r.u));
            c->upload_tiles(1, "rho", raw(t.rho));
            c->upload_tiles(1, "u", raw(t.u));
            no_viscosity(*c, f);
            c->setup();
            for (Engine* e : {c.get(), d.get()}) e->run(1);
            equal(*c, *d, f, s, "after setup()");
            if (std::string(subgrid) == "wale") CHECK(c->driver(0).read("wale_nu_t") == d->driver(0).read("wale_nu_t"));
        }
}

TEST_CASE("whole storage: a failed allocation while the lists of the walls are built is no reason for wrong numbers later") {
    // Each allocation of the first run() beside walls, and of a regrid that brings walls into the tiles, fails once in turn (a sample of them). The engine then refuses to go on, or it goes on with the
    // result of the full scheme.
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {48, 48, 1};
    const Solid solid = walls(f);
    const rf::TileGrid g = grid(f, 1);
    const Sets away = {box_tiles(g, {6, 6, 0}, {11, 11, 1})}, over = {box_tiles(g, {0, 0, 0}, {8, 8, 1})};
    for (const bool regrid : {false, true}) {
        CAPTURE(regrid);
        const auto ready = [&](bool full) {
            auto e = engine(f, {true});
            e->set_full_coupling(full);
            e->set_spoil_due(false);   // it takes memory when the steps of a run() are done
            start(*e, f, regrid ? away : over, waves(f), solid);
            if (regrid) e->run(3);
            return e;
        };
        const auto act = [&](Engine& e) {
            if (regrid) e.set_tiles(over);
            else e.run(1);
        };
        const auto full = ready(true);
        act(*full);
        full->run(12);
        std::uint64_t count = 0;
        {
            const auto e = ready(false);
            g_allocations = 0;
            act(*e);
            count = g_allocations;
            e->run(12);
            equal(*full, *e, f, over, "no failure");
        }
        CHECK(count > 0u);
        const std::uint64_t stride = std::max<std::uint64_t>(1, count / 40);
        std::size_t refused = 0, went_on = 0;
        for (std::uint64_t at = 1; at <= count; at += stride) {
            const auto e = ready(false);
            const std::uint64_t before = e->step();
            bool failed = false;
            g_allocations = 0;
            g_fail_at = at;
            try {
                act(*e);
            } catch (const std::exception&) {
                failed = true;
            }
            g_fail_at = 0;
            if (!failed) continue;
            try {
                if (regrid || e->step() == before) act(*e);
                e->run(12);
            } catch (const turbolbm::Error&) {
                ++refused;
                continue;
            }
            ++went_on;
            equal(*full, *e, f, over, "allocation " + std::to_string(at) + " of " + std::to_string(count));
        }
        MESSAGE("allocations: ", count, ", refused ", refused, ", went on ", went_on);
        CHECK(refused + went_on > 0u);
    }
}

TEST_CASE("whole storage: after a setup() that fails for lack of memory run() is refused until another one, which gives the run of a new engine") {
    const Flow f = flow("d2q9", "trt", "smagorinsky");
    const Sets s = two_levels(f)[2];
    for (const bool whole : {true, false}) {
        CAPTURE(whole);
        const auto fresh = engine(f, {whole, whole});
        start(*fresh, f, s, waves(f));
        std::uint64_t n = 0;
        {
            const auto e = engine(f, {whole, whole});
            start(*e, f, s, waves(f));
            g_allocations = 0;
            e->setup();
            n = g_allocations;
        }
        fresh->run(3);
        std::size_t failed = 0, again = 0;
        for (std::uint64_t at = 1; at <= n; at += std::max<std::uint64_t>(1, n / 40)) {
            CAPTURE(at);
            const auto e = engine(f, {whole, whole});
            start(*e, f, s, waves(f));
            const Fields r = sample(f, waves(f), 0, box_cells(f.root));
            e->upload_initial(0, "rho", raw(r.rho));
            bool threw = false;
            g_allocations = 0;
            g_fail_at = at;
            try {
                e->setup();
            } catch (const std::exception&) {
                threw = true;
            }
            g_fail_at = 0;
            if (!threw) continue;
            ++failed;
            CHECK_THROWS_AS(e->run(1), turbolbm::Error);
            CHECK_THROWS_AS(e->set_tiles(Sets{s[0], {}}), turbolbm::Error);
            try {
                start(*e, f, s, waves(f));
            } catch (const turbolbm::Error& x) {   // a launch of a driver has failed, which nothing repairs
                CHECK(std::string(x.what()).find("driver is unusable") != std::string::npos);
                continue;
            }
            ++again;
            e->run(3);
            equal(*fresh, *e, f, s, "after another setup()");
        }
        MESSAGE("allocations ", n, ", failed ", failed, ", started again ", again);
        CHECK(failed > 0u);
        CHECK(again > 0u);
    }
}

TEST_CASE("whole storage: after a failed check of level 1 while its cells rest, a second start gives the fields of a new engine before the next step") {
    for (const char* subgrid : {"smagorinsky", "wale"})
        for (const std::uint32_t every : {5u, 8u, 9u, 16u}) {
            CAPTURE(std::string(subgrid));
            CAPTURE(every);
            const Flow f = health_flow(subgrid, every);
            const Sets s = nested(f, {}, box_tiles(grid(f, 2), {4, 4, 0}, {12, 12, 1}));
            const std::vector<Check> checks = {{}, {every, 0.05}, {}};
            const auto make = [&] { return engine(f, {true, true}, 0.0, 0.0, checks); };
            const auto a = make();
            start(*a, f, s, jet(f));
            a->run(1);
            CHECK_THROWS_AS(a->run(50), turbolbm::Error);
            REQUIRE(a->driver(1).health_failure().has_value());
            // The levels can be read, but their cells below tiles may be of an earlier step. The state does not go on.
            CHECK_NOTHROW((void)a->read_field(0, "u"));
            for (const std::size_t l : {std::size_t{1}, std::size_t{2}}) CHECK_NOTHROW((void)a->read_tiles(l, "u"));
            CHECK_THROWS_AS(a->run(1), turbolbm::Error);
            CHECK_THROWS_AS(a->set_tiles(Sets{s[0], {}}), turbolbm::Error);
            no_viscosity(*a, f);
            start(*a, f, s, jet(f));
            const auto b = make();
            start(*b, f, s, jet(f));
            for (const std::size_t l : {std::size_t{1}, std::size_t{2}})
                for (const char* name : {"rho", "u"}) CHECK_MESSAGE(a->read_tiles(l, name).bytes == b->read_tiles(l, name).bytes, "level ", l, ", ", std::string(name));
            CHECK(a->read_field(0, "u").bytes == b->read_field(0, "u").bytes);
            for (Engine* e : {a.get(), b.get()}) e->run(1);
            equal(*a, *b, f, s, "one step after the second start");
        }
}

TEST_CASE("whole storage: an engine that has run without walls and starts again with them gives the run of a new engine") {
    const Flow f = flow("d2q9", "trt", "smagorinsky");
    const Solid solid = walls(f);
    const Sets s = {all_tiles(grid(f, 1))};
    const auto a = engine(f, {true}), b = engine(f, {true});
    start(*a, f, s, waves(f));
    a->run(1);
    for (Engine* e : {a.get(), b.get()}) start(*e, f, s, waves(f), solid);
    for (const char* name : {"rho", "u"}) CHECK_MESSAGE(a->read_tiles(1, name).bytes == b->read_tiles(1, name).bytes, std::string(name));
    for (Engine* e : {a.get(), b.get()}) e->run(4);
    equal(*a, *b, f, s, "after four steps");
}

namespace {

/* Puts NaN (16 bit: the largest number) into everything that belongs to a cell of a level stored whole beyond the ghost layers of its tiles, before every step: the populations that arrive there, the
   moments and the eddy viscosity. Rows of cells are stepped whole, so such cells make steps, and what they hold must reach nothing. In the first of two sub-steps the outer ghost layer gets it too. */
class Spoiler {
public:
    // from: the lowest layer that always gets it, 1 is the inner ghost layer
    Spoiler(Engine& e, const Flow& f, std::uint32_t from = 3) : e_(e), f_(f), from_(from) {
        e.set_before_step([this](std::size_t level) { spoil(level); });
    }
    std::size_t cells = 0;   // spoiled so far

private:
    void spoil(std::size_t level) {
        if (level == 0) return;
        const rf::TileGrid& g = e_.tile_grid(level);
        if (!g.spec().whole || g.active() == 0) return;
        sm::Driver& d = e_.driver(level);
        const U3 n = g.cells();
        const std::vector<std::uint8_t>& layer = layers(level, g);
        const std::uint32_t from = d.step() % 2 == 0 ? std::min(from_, 2u) : from_;
        const std::size_t N = static_cast<std::size_t>(g.stored_cells());
        for (const std::string& set : sets_of(f_)) {
            const md::SlotTables st = md::slot_tables(turbolbm::lattice(set == "f" ? f_.lattice : f_.dim() == 2 ? "d2q5" : "d3q7"));
            const turbolbm::Lattice& lat = turbolbm::lattice(set == "f" ? f_.lattice : f_.dim() == 2 ? "d2q5" : "d3q7");
            const auto& load = st.load[d.next_parity(set)];
            change(d, set, static_cast<std::size_t>(st.q) * N, [&](const auto& put) {
                for (const U3& c : box_cells(n)) {
                    if (layer[g.at(c)] < from) continue;
                    ++cells;
                    for (const md::SlotRef& s : load) {
                        U3 at = c;
                        for (std::size_t a = 0; a < 3; ++a) at[a] = static_cast<std::uint32_t>((static_cast<int>(c[a] + n[a]) + lat.c[static_cast<std::size_t>(s.dir)][a]) % static_cast<int>(n[a]));
                        put(static_cast<std::size_t>(s.slot) * N + g.at(at));
                    }
                }
            });
        }
        for (const char* name : {"rho", "u", "wale_nu_t"}) {
            const md::FieldSpec* s = e_.built_model(level).registry.fields.find(name);
            if (s == nullptr) continue;
            change(d, name, s->components * N, [&](const auto& put) {
                for (std::size_t i = 0; i < N; ++i)
                    for (std::size_t k = 0; layer[i] >= from && k < s->components; ++k) put(k * N + i);
            });
        }
    }
    template <class F>
    void change(sm::Driver& d, const std::string& name, std::size_t values, const F& f) {
        const std::size_t w = md::elem_bytes(e_.built_model(0).registry.fields.find(name)->elem);
        std::vector<std::byte> v(values * w);
        (void)d.queue().read(d.buffer(name), 0, v.size(), v.data()).wait();
        const std::uint32_t nan = 0x7fc00000u;
        const std::uint16_t large = 0x7bffu;
        f([&](std::size_t i) { std::memcpy(v.data() + i * w, w == 2 ? static_cast<const void*>(&large) : &nan, w); });
        (void)d.queue().write(d.buffer(name), 0, v.size(), v.data()).wait();
    }
    // Per stored cell its distance from the tiles in use, at most 3; 0: inside.
    const std::vector<std::uint8_t>& layers(std::size_t level, const rf::TileGrid& g) {
        auto& [ids, layer] = known_[level];
        if (ids == g.slots() && !layer.empty()) return layer;
        ids = g.slots();
        layer.assign(static_cast<std::size_t>(g.stored_cells()), std::uint8_t{3});
        const U3 n = g.cells();
        const std::uint32_t W = 2 * f_.block + 4;
        for (const std::uint32_t id : ids)
            for (const U3& p : box_cells({W, W, f_.dim() == 2 ? 1 : W})) {
                U3 c{0, 0, 0};
                std::uint32_t far = 0;
                for (std::size_t a = 0; a < static_cast<std::size_t>(f_.dim()); ++a) {
                    c[a] = (g.index(id)[a] * 2 * f_.block + n[a] + p[a] - 2) % n[a];
                    far = std::max(far, p[a] < 2 ? 2 - p[a] : p[a] >= W - 2 ? p[a] + 3 - W : 0);
                }
                std::uint8_t& l = layer[g.at(c)];
                l = std::min(l, static_cast<std::uint8_t>(far));
            }
        return layer;
    }
    Engine& e_;
    Flow f_;
    std::uint32_t from_;
    std::map<std::size_t, std::pair<Ids, std::vector<std::uint8_t>>> known_;
};

void spoiled(const Flow& f, const std::vector<Sets>& sets, const Solid& solid) {
    CAPTURE(f.lattice);
    CAPTURE(f.subgrid);
    CAPTURE(f.scalar);
    CAPTURE(f.block);
    CAPTURE(static_cast<bool>(solid));
    const std::vector<bool> storage(sets[0].size(), true);
    const auto slots = engine(f, std::vector<bool>(storage.size(), false)), whole = engine(f, storage);
    for (Engine* e : {slots.get(), whole.get()}) start(*e, f, sets[0], waves(f), solid);
    Spoiler s(*whole, f);
    const std::uint64_t steps[] = {3, 4, 1, 2};
    for (std::size_t i = 0; i < sets.size(); ++i) {
        for (Engine* e : {slots.get(), whole.get()}) {
            if (i > 0) e->set_tiles(sets[i]);
            e->run(steps[i % 4]);
        }
        equal(*slots, *whole, f, sets[i], "spoiled, set " + std::to_string(i));
    }
    CHECK(s.cells > 0u);
}

}

TEST_CASE("whole storage: nothing reads the cells beyond the ghost layers, which make steps where a row holds a ghost cell too") {
    const Flow flat[] = {flow("d2q9", "trt", "smagorinsky"), flow("d2q9", "trt", "wale", md::Elem::f16s), flow("d2q9", "srt", "", md::Elem::f32, true)};
    for (const Flow& f : flat) {
        spoiled(f, one_level(f), {});
        spoiled(f, two_levels(f), walls(f));
    }
    const Flow t = flow("d3q19", "trt"), w = flow("d3q19", "srt", "wale");
    spoiled(t, one_level(t), walls(t));
    spoiled(w, one_level(w), walls(w));
    // Fluid ghost cells over solid parents: the prolongation finds no parent for some of them and has to write them all the same.
    for (const Flow& f : {flat[0], flow("d2q9", "trt", "wale"), t}) spoiled(f, one_level(f), box_between_cells(f));
    // A health check in every step does not see them either: a NaN would stop the run.
    const Flow h = health_flow("smagorinsky", 1);
    const auto e = engine(h, {true});
    start(*e, h, middle(h), waves(h));
    Spoiler on(*e, h);
    CHECK_NOTHROW(e->run(9));
    CHECK(on.cells > 0u);
    // Control: the outer ghost layer in both sub-steps does reach the tiles.
    const Flow f = flat[0];
    const Sets one = one_level(f)[0];
    const auto a = engine(f, {true}), b = engine(f, {true});
    for (Engine* x : {a.get(), b.get()}) start(*x, f, one, waves(f));
    Spoiler s(*b, f, 2);
    for (Engine* x : {a.get(), b.get()}) x->run(2);
    CHECK(tiles(*a, *b, f, 1, one[0]).differ > 0u);
}

TEST_CASE("whole storage: a wall that arrives in the tiles acts from the next step on") {
    for (const char* subgrid : {"", "wale"})
        for (const bool by_types : {false, true}) {   // by a regrid over the walls, or by other cell types and a new set
            CAPTURE(std::string(subgrid));
            CAPTURE(by_types);
            Flow f = flow("d2q9", "trt", subgrid);
            f.root = {48, 48, 1};
            const Solid solid = walls(f), none = [](std::uint32_t, U3) { return false; };
            const rf::TileGrid g = grid(f, 1);
            const Sets away = {box_tiles(g, {6, 6, 0}, {11, 11, 1})}, over = {box_tiles(g, {0, 0, 0}, {8, 8, 1})};
            const auto words = [&](Engine& e, const Solid& which) {
                e.set_tile_cell_types([&e, &f, which](std::uint32_t level, std::uint32_t id, std::span<std::byte> out) {
                    rf::TileGrid one(tile_spec(f, level, 1));
                    one.assign(Ids{id});
                    const std::vector<std::byte> v = solid_words(e.built_model(level), f, level, tile_cells(one), which);
                    std::memcpy(out.data(), v.data(), out.size());
                });
            };
            const auto make = [&](bool with_walls, bool stored_whole, bool full = false) {
                auto e = engine(f, {stored_whole});
                e->set_full_coupling(full);
                start(*e, f, away, waves(f), by_types ? none : solid);
                if (!by_types && !with_walls) words(*e, none);   // the control: walls on the unrefined grid only
                e->run(5);
                if (by_types && with_walls) words(*e, solid);
                e->set_tiles(over);
                return e;
            };
            const auto a = make(true, true), slots = make(true, false), full = make(true, true, true), full_slots = make(true, false, true), control = make(false, true);
            const std::pair<const char*, Engine*> others[] = {{"slots", slots.get()}, {"full scheme", full.get()}, {"full scheme, slots", full_slots.get()}};
            const auto go = [&](std::uint64_t n, const std::string& when) {
                a->run(n);
                for (const auto& [who, e] : others) {
                    e->run(n);
                    equal(*e, *a, f, over, who + when);
                }
            };
            go(1, ", one step after the walls");
            control->run(1);
            // Fluid cells right beside a wall move differently from those of the control.
            const rf::TileArray u = a->read_tiles(1, "u"), v = control->read_tiles(1, "u");
            REQUIRE(u.bytes.size() == v.bytes.size());
            const std::size_t w = 2 * f.block, cells = w * w;
            std::size_t beside = 0, moved = 0;
            for (std::size_t t = 0; t < u.ids.size(); ++t)
                for (std::uint32_t c = 0; c < cells; ++c) {
                    const U3 at = g.index(u.ids[t]);
                    const std::uint32_t x = static_cast<std::uint32_t>(at[0] * w + c % w), y = static_cast<std::uint32_t>(at[1] * w + c / w);
                    if (solid(1, {x, y, 0}) || !(solid(1, {x + 1, y, 0}) || solid(1, {(x + 95) % 96, y, 0}) || solid(1, {x, y + 1, 0}) || solid(1, {x, (y + 95) % 96, 0}))) continue;
                    ++beside;
                    moved += std::memcmp(u.bytes.data() + 4 * (t * cells + c), v.bytes.data() + 4 * (t * cells + c), 4) != 0;
                }
            CHECK(beside > 50u);
            CHECK(moved > beside / 2);
            go(9, ", ten steps after the walls");
        }
}

TEST_SUITE_END();
