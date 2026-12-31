/* While every tile is in use nothing reads the finest level between two restrictions, and a long enough run steps it in the order of a uniform grid, the plain order. These tests compare such runs with
   runs that stay in bricks (set_plain_worth(kNever)), with uniform grids and with tiles in slots.
   The storage and the worth of a change are set per engine, so the program runs these tests with one value of TURBOLBM_TEST_TILES only. */
#include <ostream>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "storage_rig.hpp"

using namespace adaptive_rig;

TEST_SUITE_BEGIN("cell order in runs" * doctest::skip(whole_storage()));

namespace {

constexpr std::uint64_t kNever = ~std::uint64_t{0};

/* Sides that differ, so that axes that are taken for one another show up. */
Flow sized(const char* lattice, const char* collision, const char* subgrid, md::Elem storage, bool scalar, std::uint32_t block) {
    Flow f = flow(lattice, collision, subgrid, storage, scalar);
    f.block = block;
    const U3 tiles = f.dim() == 2 ? U3{4, 3, 1} : block < 8 ? U3{4, 3, 2} : block == 8 ? U3{3, 2, 1} : U3{2, 1, 1};
    for (std::size_t a = 0; a < 3; ++a) f.root[a] = a < static_cast<std::size_t>(f.dim()) ? tiles[a] * block : 1;
    return f;
}
Sets all_of(const Flow& f, std::uint32_t levels) {
    Sets s;
    for (std::uint32_t l = 1; l <= levels; ++l) s.push_back(all_tiles(grid(f, l)));
    return s;
}
std::vector<bool> whole(std::uint32_t levels) { return std::vector<bool>(levels, true); }

struct Pair {
    std::unique_ptr<Engine> plain, bricks;
};
/* start() may set the worth itself, so it is set after it. */
Pair pair(const Flow& f, const Sets& s, const Initial& init, const Solid& solid = {}, std::uint64_t worth = 1) {
    const std::uint32_t levels = static_cast<std::uint32_t>(s.size());
    Pair p{engine(f, whole(levels)), engine(f, whole(levels))};
    for (Engine* e : {p.plain.get(), p.bricks.get()}) {
        start(*e, f, s, init, solid);
        e->set_plain_worth(e == p.plain.get() ? worth : kNever);
    }
    return p;
}
void both(Pair& p, const std::function<void(Engine&)>& go) {
    go(*p.plain);
    go(*p.bricks);
}

/* The interior cells of the finest level against the uniform grid at the step of that level. */
void against_uniform(Engine& e, const Flow& f, std::uint32_t level, const Initial& init) {
    Uniform u = uniform(f, level, init);
    u.drv->run(e.patch_step(level));
    u.drv->finish();
    const Diff d = tiles_against_uniform(e, level, *u.drv, f);
    CHECK(d.cells > 0u);
    CHECK_MESSAGE(d.differ == 0u, "uniform grid, step ", e.patch_step(level));
}

struct Kind {
    const char *lattice, *collision, *subgrid;
    md::Elem storage;
    bool scalar;
    std::uint32_t block, levels;
};
void same_bits(const Kind& k) {
    const Flow f = sized(k.lattice, k.collision, k.subgrid, k.storage, k.scalar, k.block);
    CAPTURE(f.lattice);
    CAPTURE(f.collision);
    CAPTURE(f.subgrid);
    CAPTURE(k.scalar);
    CAPTURE(k.block);
    CAPTURE(k.levels);
    const Sets s = all_of(f, k.levels);
    Pair p = pair(f, s, waves(f));
    for (const std::uint64_t n : {9u, 1u, 4u}) {
        both(p, [n](Engine& e) { e.run(n); });
        equal(*p.bricks, *p.plain, f, s, "plain order, " + std::to_string(n) + " steps");
    }
    against_uniform(*p.plain, f, k.levels, waves(f));
    CHECK(p.bricks->order_changes() == 0u);
    if (f.subgrid == "wale" && k.block == 4 && k.levels > 1) CHECK(p.plain->order_changes() == 0u);   // every restriction is a full one there
    else CHECK(p.plain->order_changes() > 0u);
    CHECK(p.plain->order_changes() % 2 == 0u);   // there and back
}

constexpr md::Elem f32 = md::Elem::f32, f16s = md::Elem::f16s, f16c = md::Elem::f16c;

}

TEST_CASE("plain order: the bits of a run in bricks, 2D") {
    for (const Kind& k : {Kind{"d2q9", "trt", "smagorinsky", f32, false, 4, 1}, {"d2q9", "rr", "", f32, false, 8, 2}, {"d2q9", "trt", "", f16s, false, 16, 1},
            {"d2q9", "trt", "", f16c, false, 4, 2}}) same_bits(k);
}
TEST_CASE("plain order: the bits of a run in bricks, WALE and a scalar, 2D") {
    for (const Kind& k : {Kind{"d2q9", "trt", "wale", f32, false, 8, 1}, {"d2q9", "trt", "wale", f16s, false, 8, 2}, {"d2q9", "trt", "wale", f32, false, 4, 2},
            {"d2q9", "srt", "", f16s, true, 8, 2}, {"d2q9", "srt", "", f32, true, 4, 1}}) same_bits(k);
}
TEST_CASE("plain order: the bits of a run in bricks, one level, 3D") {
    for (const Kind& k : {Kind{"d3q19", "trt", "smagorinsky", f32, false, 4, 1}, {"d3q19", "trt", "", f16c, false, 6, 1}, {"d3q19", "rr", "", f32, false, 8, 1},
            {"d3q19", "srt", "", f16s, false, 16, 1}}) same_bits(k);
}
TEST_CASE("plain order: the bits of a run in bricks, WALE, a scalar and the cumulant collision, 3D") {
    for (const Kind& k : {Kind{"d3q19", "trt", "wale", f16s, false, 6, 1}, {"d3q19", "srt", "", f32, true, 8, 1}, {"d3q27", "cumulant", "wale", f32, false, 4, 1}}) same_bits(k);
}
TEST_CASE("plain order: the bits of a run in bricks, two levels, 3D") {
    for (const Kind& k : {Kind{"d3q19", "trt", "smagorinsky", f32, false, 4, 2}, {"d3q19", "trt", "wale", f32, false, 8, 2}}) same_bits(k);
}

namespace {
/* One fast spot away from the middle and from every symmetry. */
Initial spot(const Flow& f) {
    return [f, base = waves(f)](std::uint32_t level, U3 c) {
        Cell v = base(level, c);
        const double x = (c[0] + 0.5) / (f.root[0] << level) - 0.29, y = (c[1] + 0.5) / (f.root[1] << level) - 0.71;
        v.u[1] += static_cast<float>(0.1 * std::exp(-90.0 * (x * x + y * y)));
        return v;
    };
}
}

TEST_CASE("plain order: health checks inside a run, and a failure names the cell of the uniform grid") {
    for (const Kind& k : {Kind{"d2q9", "trt", "smagorinsky", f32, false, 8, 1}, {"d2q9", "trt", "wale", f32, false, 8, 2}, {"d3q19", "trt", "", f32, false, 6, 1}}) {
        CAPTURE(std::string(k.lattice));
        CAPTURE(k.levels);
        Flow f = sized(k.lattice, k.collision, k.subgrid, k.storage, k.scalar, k.block);
        f.health = true;
        f.health_interval = 7;
        const Sets s = all_of(f, k.levels);
        const Initial init = spot(f);
        Pair p = pair(f, s, init);
        both(p, [](Engine& e) { e.run(23); });
        equal(*p.bricks, *p.plain, f, s, "with checks that pass");
        CHECK(p.plain->order_changes() > 0u);
        // A limit just below the largest speed at the first check: one cell is too fast.
        const auto failure = [&](bool plain, double limit) {
            const auto e = engine(f, whole(k.levels), 0.0, limit);
            start(*e, f, s, init);
            e->set_plain_worth(plain ? 1 : kNever);
            CHECK_THROWS_AS(e->run(23), turbolbm::Error);
            CHECK((e->order_changes() > 0u) == plain);
            REQUIRE(e->driver(k.levels).health_failure().has_value());
            return *e->driver(k.levels).health_failure();
        };
        const double limit = failure(false, 0.02).max_speed * (1.0 - 1e-6);
        const sm::HealthReport a = failure(false, limit), b = failure(true, limit);
        Flow g = f;
        g.health_velocity = limit;
        Uniform u = uniform(g, k.levels, init);
        CHECK_THROWS_AS((u.drv->run(40), u.drv->finish()), turbolbm::Error);
        REQUIRE(u.drv->health_failure().has_value());
        const sm::HealthReport want = *u.drv->health_failure();
        REQUIRE(want.fast == 1u);
        for (const sm::HealthReport& r : {a, b}) {
            CHECK(r.step == 7u);
            CHECK(r.step == want.step);
            CHECK(r.fast == want.fast);
            CHECK(r.invalid == 0u);
            CHECK(r.max_speed == want.max_speed);
            CHECK(r.first_fast == want.first_fast);
        }
    }
}

TEST_CASE("plain order: with many bad cells a failed check names the one that it names in bricks") {
    for (const Kind& k : {Kind{"d2q9", "trt", "smagorinsky", f32, false, 8, 1}, {"d3q19", "trt", "", f32, false, 8, 1}, {"d3q19", "trt", "", f32, false, 6, 1}})
        for (const double limit : {0.03, 0.045, 0.06}) {
            CAPTURE(std::string(k.lattice));
            CAPTURE(k.block);
            CAPTURE(limit);
            Flow f = sized(k.lattice, k.collision, k.subgrid, k.storage, k.scalar, k.block);
            f.health = true;
            f.health_interval = 7;
            const Sets s = all_of(f, 1);
            std::vector<sm::HealthReport> r;
            for (const std::uint64_t worth : {kNever, std::uint64_t{1}}) {
                const auto e = engine(f, whole(1), 0.0, limit);
                start(*e, f, s, spot(f));
                e->set_plain_worth(worth);
                CHECK_THROWS_AS(e->run(23), turbolbm::Error);
                REQUIRE(e->driver(1).health_failure().has_value());
                r.push_back(*e->driver(1).health_failure());
            }
            CHECK(r[0].fast > 1u);
            CHECK(r[0].fast == r[1].fast);
            CHECK(r[0].max_speed == r[1].max_speed);
            CHECK(r[0].first_fast == r[1].first_fast);
        }
}

TEST_CASE("plain order: a failed allocation inside a run with a change of the order gives no wrong numbers") {
    // The run goes on (in bricks) with the right bits, or it throws; after that the fields are refused or those of the uniform grid at the step of the level.
    const Flow f = sized("d2q9", "trt", "smagorinsky", f32, false, 8);
    const Sets s = all_of(f, 1);
    const auto ready = [&](std::uint64_t worth) {
        auto e = engine(f, whole(1));
        start(*e, f, s, waves(f));
        e->set_spoil_due(false);
        e->set_plain_worth(worth);
        e->run(2, 100);   // open and in the order that `worth` gives, so that a sample falls on the way back too
        return e;
    };
    const auto good = ready(kNever);
    good->run(10);
    std::uint64_t count = 0;
    {
        const auto e = ready(1);
        g_allocations = 0;
        e->run(10);
        count = g_allocations;
        CHECK(e->order_changes() > 0u);
    }
    const auto first = [&] {   // from the start: the way there
        auto e = engine(f, whole(1));
        start(*e, f, s, waves(f));
        e->set_spoil_due(false);
        e->set_plain_worth(1);
        return e;
    };
    std::uint64_t there = 0;
    {
        const auto e = first();
        g_allocations = 0;
        e->run(12);
        there = g_allocations;
    }
    std::size_t threw = 0, went_on = 0, in_bricks = 0, refused = 0, again = 0;
    for (const bool from_start : {true, false}) {
        const std::uint64_t n = from_start ? there : count, stride = std::max<std::uint64_t>(1, n / 60);
        for (std::uint64_t at = 1; at <= n; at += stride) {
            const auto e = from_start ? first() : ready(1);
            bool failed = false, lost = true;
            const std::uint64_t before = e->step();
            g_allocations = 0;
            g_fail_at = at;
            try {
                e->run(from_start ? 12 : 10);
            } catch (const std::exception&) {
                failed = true;
            }
            const bool hit = g_fail_at == 0;
            g_fail_at = 0;
            if (!hit) continue;
            const std::string who = "allocation " + std::to_string(at) + " of " + std::to_string(n);
            if (!failed) {
                ++went_on;
                in_bricks += e->order_changes() == 0;
                equal(*good, *e, f, s, who);
                continue;
            }
            ++threw;
            try {
                e->run(1, 100);
                lost = false;
            } catch (const turbolbm::Error&) {
            }
            if (!lost) {   // it failed before the first step: nothing has happened
                REQUIRE_MESSAGE(e->step() == before + 1, who);
                e->run(12 - e->step());
                equal(*good, *e, f, s, who + ", run again");
                ++again;
                continue;
            }
            rf::TileArray rho;
            try {
                rho = e->read_tiles(1, "rho");
            } catch (const turbolbm::Error&) {
                ++refused;
                continue;
            }
            Uniform x = uniform(f, 1, waves(f));   // a scrambled field differs from it by far more than by one step
            x.drv->run(e->patch_step(1));
            x.drv->finish();
            const std::vector<std::byte> r = x.drv->read("rho");
            const std::size_t w = 2 * f.block;
            double worst = 0.0;
            for (std::size_t t = 0; t < rho.ids.size(); ++t) {
                const U3 b = e->tile_grid(1).index(rho.ids[t]);
                for (std::size_t c = 0; c < w * w; ++c) {
                    float p = 0, q = 0;
                    std::memcpy(&p, rho.bytes.data() + 4 * (t * w * w + c), 4);
                    std::memcpy(&q, r.data() + 4 * (b[0] * w + c % w + x.shape[0] * (b[1] * w + c / w)), 4);
                    worst = std::max(worst, static_cast<double>(std::abs(p - q)));
                }
            }
            CHECK_MESSAGE(worst < 5e-4, who, ": ", worst);
        }
    }
    MESSAGE("threw ", threw, " (reads refused ", refused, ", before the first step ", again, "), went on ", went_on, ", of these without a change of the order ", in_bricks);
    CHECK(threw + went_on > 0u);
}

TEST_CASE("plain order: a failed allocation on the way there, in run(), and on the way back, in a read after it: a lost state is refused, by a Driver kept from before too") {
    Flow f = sized("d2q9", "trt", "smagorinsky", f32, false, 8);
    f.spoil = false;   // the order changes for the read alone
    const Sets s = all_of(f, 1);
    const auto good = engine(f, whole(1));
    start(*good, f, s, waves(f));
    good->set_plain_worth(kNever);
    good->run(3);
    const std::vector<std::byte> rho = good->read_tiles(1, "rho").bytes;
    good->run(2);
    for (const bool back : {false, true}) {
        CAPTURE(back);
        const auto ready = [&] {
            auto e = engine(f, whole(1));
            start(*e, f, s, waves(f));
            e->set_plain_worth(1);
            sm::Driver* kept = &e->driver(1);
            if (back) e->run(3);
            REQUIRE(e->order_changes() == (back ? 1u : 0u));
            return std::pair{std::move(e), kept};
        };
        const auto go = [back](Engine& e) {
            if (back) (void)e.driver(1);
            else e.run(3);
        };
        std::uint64_t n = 0;
        {
            const auto [e, kept] = ready();
            g_allocations = 0;
            go(*e);
            n = g_allocations;
            CHECK(e->order_changes() == (back ? 2u : 1u));
        }
        std::size_t lost = 0, kept_whole = 0;
        for (std::uint64_t at = 1; at <= n; at += std::max<std::uint64_t>(1, n / 60)) {
            CAPTURE(at);
            const auto [e, kept] = ready();
            g_allocations = 0;
            g_fail_at = at;
            bool threw = false;
            try {
                go(*e);
            } catch (const std::exception&) {
                threw = true;
            }
            g_fail_at = 0;
            std::string refused;
            std::vector<std::byte> read;
            try {
                read = e->read_tiles(1, "rho").bytes;
            } catch (const turbolbm::Error& x) {
                refused = x.what();
            }
            if (refused.find("driver is unusable") != std::string::npos) continue;   // a launch of a driver has failed, which nothing repairs
            if (!refused.empty()) {
                CHECK(refused.find("is lost") != std::string::npos);
                ++lost;
                CHECK_THROWS_AS((void)kept->buffer("f"), turbolbm::Error);
                CHECK_THROWS_AS((void)e->driver(0), turbolbm::Error);
                CHECK_THROWS_AS(e->run(1), turbolbm::Error);
                continue;
            }
            ++kept_whole;
            if (!back && threw) continue;   // run() has failed with its levels at different steps, see the test before this one
            CHECK(read == rho);
            CHECK_NOTHROW((void)kept->buffer("f"));
            e->run(2);
            equal(*good, *e, f, s, "on after a failure");
        }
        MESSAGE("allocations ", n, ", state lost ", lost, ", not lost ", kept_whole);
        CHECK(lost > 0u);
        CHECK(kept_whole > 0u);
    }
}

TEST_CASE("plain order: between calls of run() it starts after so many steps without a read, and the reads that the caller has planned do not count") {
    // One level: two of its steps in every step of the unrefined grid. The change is worth 40 of them.
    struct Plan {
        const char* name;
        std::uint64_t read_every;      // 0: no read
        bool planned;                  // run() is told of it
        std::uint64_t changes, steps;  // expected: changes of the order after so many calls of one step
        const char* subgrid = "smagorinsky";
    };
    for (const Plan& k : {Plan{"no read, not long enough", 0, false, 0, 20}, {"no read", 0, false, 1, 21}, {"no read, and it stays", 0, false, 1, 90},
            {"reads too often", 10, false, 0, 90}, {"seldom enough", 30, false, 6, 90},
                          {"the last gap was twice as long: at once after the read", 45, false, 5, 91}, {"it was not", 39, false, 4, 98}, {"it was not, one step later", 39, false, 5, 99},
                          {"planned: not for the first ten steps before a read, but at once after it", 30, true, 4, 90}, {"planned too often", 15, true, 0, 90},
                                  {"WALE: every call ends in bricks", 0, false, 0, 60, "wale"}}) {
        CAPTURE(std::string(k.name));
        Flow f = sized("d2q9", "trt", k.subgrid, f32, false, 8);
        f.spoil = false;   // it changes the order as well
        const Sets s = all_of(f, 1);
        Pair p = pair(f, s, waves(f), {}, 40);
        for (std::uint64_t t = 0; t < k.steps; ++t) {
            both(p, [&](Engine& e) {
                if (k.planned) e.run(1, 0, k.read_every - t % k.read_every);
                else e.run(1);
            });
            if (k.read_every != 0 && (t + 1) % k.read_every == 0)
                for (const char* name : {"u", "rho"}) CHECK(p.plain->read_field(0, name).bytes == p.bricks->read_field(0, name).bytes);
        }
        CHECK(p.plain->order_changes() == k.changes);
        CHECK(p.bricks->order_changes() == 0u);
        equal(*p.bricks, *p.plain, f, s, k.name);
    }
}

TEST_CASE("plain order: a call that needs the finest level in bricks comes after one that has left it in the plain order") {
    for (const std::uint32_t levels : {1u, 2u}) {
        const Flow f = sized("d2q9", "trt", "smagorinsky", f32, false, 8);
        const Sets s = all_of(f, levels);
        Pair p = pair(f, s, waves(f));
        both(p, [](Engine& e) { e.run(5); });
        REQUIRE(p.plain->order_changes() % 2 == 1u);
        both(p, [](Engine& e) {
            e.set_full_coupling(true);
            e.run(3);
        });
        CHECK(p.plain->order_changes() % 2 == 0u);
        equal(*p.bricks, *p.plain, f, s, "full coupling after it");
    }
}

TEST_CASE("plain order: a run in open parts, which say how many steps follow") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(std::string(subgrid));
        const Flow f = sized("d2q9", "trt", subgrid, f32, false, 8);
        const Sets s = all_of(f, 1);
        for (const std::uint64_t worth : {std::uint64_t{1}, std::uint64_t{40}, std::uint64_t{100}}) {   // the 30 steps are 60 steps of the level, no part has more than 24
            CAPTURE(worth);
            Pair p = pair(f, s, waves(f), {}, worth);
            std::uint64_t left = 30;
            for (const std::uint64_t n : {3u, 12u, 1u, 9u, 5u}) {
                left -= n;
                p.plain->run(n, left);
                if (left == 0) break;
                CHECK_THROWS_AS(p.plain->set_tiles(Sets{{0}}), turbolbm::Error);
            }
            p.bricks->run(30);
            CHECK((p.plain->order_changes() > 0u) == (worth < 60));
            equal(*p.bricks, *p.plain, f, s, "open parts");
            // A caller that ends earlier than it said.
            p.plain->run(4, 100);
            p.plain->run(2);
            p.bricks->run(6);
            equal(*p.bricks, *p.plain, f, s, "ended early");
        }
    }
}

TEST_CASE("plain order: a read and a regrid after it") {
    for (const Kind& k : {Kind{"d2q9", "trt", "", f16c, false, 4, 2}, {"d2q9", "trt", "wale", f32, false, 8, 1}, {"d2q9", "srt", "", f32, true, 4, 1}, {"d3q19", "trt", "smagorinsky", f32, false, 4, 1}}) {
        CAPTURE(std::string(k.lattice));
        CAPTURE(std::string(k.subgrid));
        CAPTURE(k.scalar);
        const Flow f = sized(k.lattice, k.collision, k.subgrid, k.storage, k.scalar, k.block);
        const Sets s = all_of(f, k.levels);
        Sets part = s;
        part.back() = {part.back().front(), part.back().back()};
        Pair p = pair(f, s, waves(f));
        both(p, [](Engine& e) { e.run(8); });
        const auto slots = engine(f, std::vector<bool>(k.levels, false));
        start(*slots, f, s, waves(f));
        slots->run(8);
        equal(*p.bricks, *p.plain, f, s, "the first read");
        both(p, [&](Engine& e) {
            e.run(8);
            e.set_tiles(part);   // directly after the run
            e.run(3);
        });
        slots->run(8);
        slots->set_tiles(part);
        slots->run(3);
        CHECK(p.plain->order_changes() > 0u);
        equal(*p.bricks, *p.plain, f, part, "after a regrid");
        equal(*p.bricks, *slots, f, part, "in slots");
        const std::uint64_t before = p.plain->order_changes();
        both(p, [&](Engine& e) {
            e.set_tiles(s);
            e.run(9);
        });
        CHECK(p.plain->order_changes() > before);
        equal(*p.bricks, *p.plain, f, s, "all tiles again");
    }
}

TEST_CASE("plain order: an error inside a run in the plain order; the fields are read in place, and the engine can start again") {
    for (const char* subgrid : {"smagorinsky", "wale"}) {
        CAPTURE(std::string(subgrid));
        Flow f = sized("d2q9", "trt", subgrid, f32, false, 8);
        f.health = true;
        f.health_interval = 7;
        const Sets s = all_of(f, 1);
        const Initial init = spot(f);
        const auto e = engine(f, whole(1), 0.0, 0.02);
        start(*e, f, s, init);
        e->set_plain_worth(1);
        e->run(2);
        const std::uint64_t before = e->order_changes();
        CHECK_THROWS_AS(e->run(30), turbolbm::Error);
        CHECK(e->order_changes() > before);
        const rf::TileArray rho = e->read_tiles(1, "rho"), u = e->read_tiles(1, "u");
        {   // the fields of the uniform grid at the step of the level
            Uniform x = uniform(f, 1, init);
            x.drv->run(e->patch_step(1));
            x.drv->finish();
            const std::vector<std::byte> r = x.drv->read("rho"), v = x.drv->read("u");
            const std::size_t w = 2 * f.block, n = static_cast<std::size_t>(x.shape[0]) * x.shape[1], cells = w * w;
            std::size_t differ = 0;
            for (std::size_t t = 0; t < rho.ids.size(); ++t) {
                const U3 at = e->tile_grid(1).index(rho.ids[t]);
                for (std::size_t c = 0; c < cells; ++c) {
                    const std::size_t g = at[0] * w + c % w + x.shape[0] * (at[1] * w + c / w), i = t * cells + c;
                    differ += std::memcmp(rho.bytes.data() + 4 * i, r.data() + 4 * g, 4) != 0;
                    for (std::size_t a = 0; a < 2; ++a) differ += std::memcmp(u.bytes.data() + 4 * (a * rho.ids.size() * cells + i), v.data() + 4 * (a * n + g), 4) != 0;
                }
            }
            CHECK_MESSAGE(differ == 0u, "step ", e->patch_step(1));
        }
        CHECK_THROWS_AS(e->run(1), turbolbm::Error);
        const auto fresh = engine(f, whole(1), 0.0, 0.02);
        no_viscosity(*e, f);
        for (Engine* x : {e.get(), fresh.get()}) start(*x, f, s, init);
        e->set_plain_worth(1);
        fresh->set_plain_worth(kNever);
        for (Engine* x : {e.get(), fresh.get()}) x->run(3);   // before the check of step 7 of the level
        equal(*fresh, *e, f, s, "after the second start");
    }
}

namespace {
/* Walls in root cells. ends: the first and the last layer of the axes beyond x, a channel in 2D and a duct in 3D. body: a cylinder along z as each level sees it, across edges between tiles.
   kept: a root cell that is fluid and whose children are walls, as in a slot that only the unrefined grid resolves. */
struct Shape {
    bool ends = true, body = false, kept = false;
};
Solid solid_of(const Flow& f, const Shape& s) {
    return [s, n = f.root, flat = f.dim() == 2](std::uint32_t level, U3 c) {
        const std::uint32_t x = c[0] >> level, y = c[1] >> level, z = c[2] >> level;
        if (s.ends && (y == 0 || y + 1 == n[1] || (!flat && (z == 0 || z + 1 == n[2])))) return true;
        const double h = 1.0 / (1u << level), r = 0.2 * n[1], dx = (c[0] + 0.5) * h - 0.52 * n[0], dy = (c[1] + 0.5) * h - 0.47 * n[1];
        if (s.body && dx * dx + dy * dy < r * r) return true;
        return s.kept && level > 0 && x == 2 && y == 3 && (flat || z == 3);
    };
}
}

TEST_CASE("plain order: beside walls too, unless a covered cell of a parent has no fluid child") {
    struct Case {
        Kind k;
        Shape s;
    };
    const Kind trt{"d2q9", "trt", "smagorinsky", f32, false, 8, 1}, two{"d2q9", "rr", "", f32, false, 8, 2}, wale{"d2q9", "trt", "wale", f32, false, 8, 2},
            small{"d2q9", "rr", "wale", f32, false, 4, 1}, duct{"d3q19", "trt", "wale", f32, false, 8, 1},
        deep{"d3q19", "trt", "smagorinsky", f32, false, 4, 2}, scalar{"d2q9", "srt", "", f16s, true, 8, 2};
    for (const Case& t : {Case{trt, {true, false, false}}, {trt, {false, true, false}}, {trt, {true, true, true}}, {two, {true, true, false}}, {two, {false, true, true}},
            {wale, {true, true, false}}, {wale, {true, false, true}}, {small, {true, true, false}},
                          {duct, {true, true, false}}, {duct, {true, false, true}}, {deep, {true, true, false}}, {scalar, {true, true, false}}}) {
        const Kind& k = t.k;
        const Flow f = sized(k.lattice, k.collision, k.subgrid, k.storage, k.scalar, k.block);
        CAPTURE(f.lattice);
        CAPTURE(f.subgrid);
        CAPTURE(k.block);
        CAPTURE(k.levels);
        CAPTURE(t.s.ends);
        CAPTURE(t.s.body);
        CAPTURE(t.s.kept);
        const Sets s = all_of(f, k.levels);
        const Solid solid = solid_of(f, t.s);
        Pair p = pair(f, s, waves(f), solid);
        const auto full = engine(f, whole(k.levels)), slots = engine(f, std::vector<bool>(k.levels, false));
        full->set_full_coupling(true);
        for (Engine* e : {full.get(), slots.get()}) start(*e, f, s, waves(f), solid);
        for (const std::uint64_t n : {9u, 1u, 4u}) {
            for (Engine* e : {p.plain.get(), p.bricks.get(), full.get(), slots.get()}) e->run(n);
            equal(*p.bricks, *p.plain, f, s, "plain order, " + std::to_string(n) + " steps");
            equal(*full, *p.plain, f, s, "full coupling, " + std::to_string(n) + " steps");
            equal(*slots, *p.plain, f, s, "slots, " + std::to_string(n) + " steps");
        }
        Uniform u = uniform(f, k.levels, waves(f), solid);
        u.drv->run(p.plain->patch_step(k.levels));
        u.drv->finish();
        const Diff d = tiles_against_uniform(*p.plain, k.levels, *u.drv, f);
        CHECK(d.cells > 0u);
        CHECK(d.differ == 0u);
        CHECK((p.plain->order_changes() > 0u) == !t.s.kept);
    }
}

TEST_CASE("plain order: not with a tile missing or a consumer") {
    const Flow f = sized("d2q9", "trt", "smagorinsky", f32, false, 8);
    const Sets s = all_of(f, 1);
    const auto changes = [&](const Sets& now, const std::function<void(Engine&)>& more) {
        Pair p = pair(f, now, waves(f));
        both(p, [&](Engine& e) {
            if (more) more(e);
            e.run(12);
        });
        equal(*p.bricks, *p.plain, f, now, "order");
        return p.plain->order_changes();
    };
    CHECK(changes(s, {}) > 0u);
    CHECK(changes({Ids(s[0].begin() + 1, s[0].end())}, {}) == 0u);
    for (const std::size_t level : {std::size_t{0}, std::size_t{1}}) {
        CAPTURE(level);
        std::size_t seen = 0;
        CHECK(changes(s, [&seen, level](Engine& e) {
                  sm::Consumer c;
                  c.name = "watch";
                  c.fields = {"u"};
                  c.start = 1;
                  c.every = 3;
                  c.on_sample = [&seen](sm::Driver&, std::uint64_t) { ++seen; };
                  (void)e.driver(level).add_consumer(std::move(c));
              }) == 0u);
        CHECK(seen > 0u);
    }
}

TEST_SUITE_END();
