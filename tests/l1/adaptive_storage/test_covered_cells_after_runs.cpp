/* The last step of run() leaves covered cells with old values, and the first call from outside that needs them makes them valid. With every tile in use the finest level is in the plain order then, and the
   same call brings it back to bricks. The tests compare
     late   run() as it is; the covered cells that are due become NaN (set_spoil_due)
     full   an engine with set_full_coupling(true), whose covered cells are valid after every step
   The storage and the worth of a change of the order are set per engine, so the program runs these tests with one value of TURBOLBM_TEST_TILES only. */
#include <ostream>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "storage_rig.hpp"

using namespace adaptive_rig;

TEST_SUITE_BEGIN("covered cells after runs" * doctest::skip(whole_storage()));

namespace {

using Bytes = std::vector<std::byte>;

Bytes raw_of(const std::vector<float>& v) {
    Bytes b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
/* As a sensor on the device reads a field. */
Bytes field_bytes(sm::Driver& d, const char* name) {
    (void)d.bring_current(name);
    be::Buffer& b = d.buffer(name);
    Bytes to(static_cast<std::size_t>(b.size()));
    d.queue().read(b, 0, to.size(), to.data()).wait();
    return to;
}
Bytes populations(Engine& e) { return raw_of(e.driver(0).incoming("f")); }

struct Case {
    Flow f;
    std::vector<bool> storage;
    std::vector<Sets> sets;   // [0] at first, [1] what set_tiles changes to
    Solid solid;
    bool plain = false;       // every tile is in use at first, and the finest level stays in the plain order between calls
    std::size_t finest() const { return storage.size(); }
};
Case one(Flow f, bool whole, bool wall = false) {
    const std::vector<Sets> s = one_level(f);
    return {f, {whole}, {s[2], s[0]}, wall ? walls(f) : Solid{}};
}
Case two(Flow f, bool first, bool second) {
    const std::vector<Sets> s = two_levels(f);
    return {f, {first, second}, {s[2], s[1]}, {}};
}
Case all_used(Flow f, std::uint32_t levels, bool wall = false) {
    Case c = levels == 1 ? one(f, true, wall) : two(f, true, true);
    c.sets[0].clear();
    for (std::uint32_t l = 1; l <= levels; ++l) c.sets[0].push_back(all_tiles(grid(f, l)));
    c.plain = true;
    return c;
}
std::vector<Case> cases() {
    std::vector<Case> c = {all_used(flow("d2q9", "trt", "smagorinsky"), 1), all_used(flow("d2q9", "srt", "", md::Elem::f16s, true), 2), all_used(flow("d2q9", "trt"), 1, true),
            all_used(flow("d3q19", "trt", "", md::Elem::f16c), 1),
                           one(flow("d2q9", "trt", "smagorinsky"), true), one(flow("d2q9", "trt", "smagorinsky"), false), one(flow("d2q9", "srt", "", md::Elem::f16s, true), true),
                           one(flow("d3q19", "trt"), true), one(flow("d3q19", "trt", "", md::Elem::f16c), false), one(flow("d2q9", "trt"), true, true),
                           two(flow("d2q9", "trt", "smagorinsky"), true, true), two(flow("d2q9", "trt"), false, false), two(flow("d2q9", "srt", "", md::Elem::f32, true), true, false)};
    return c;
}

std::unique_ptr<Engine> after_calls(const Case& c, bool full, const std::vector<std::uint64_t>& calls = {1, 1, 2, 5}) {
    auto e = engine(c.f, c.storage);
    if (full) e->set_full_coupling(true);
    start(*e, c.f, c.sets[0], waves(c.f), c.solid);
    e->set_plain_worth(c.plain ? 1 : ~std::uint64_t{0});
    for (const std::uint64_t n : calls) e->run(n);
    return e;
}
/* The field f of the tiles as it is stored, in the form that upload_tiles takes. */
Bytes populations_of_tiles(Engine& e, std::size_t level) {
    const Bytes all = e.driver(level).read_field("f");
    const rf::TileGrid& g = e.tile_grid(level);
    const std::size_t w = md::elem_bytes(e.built_model(level).registry.fields.find("f")->elem), N = static_cast<std::size_t>(g.stored_cells());
    const std::vector<U3> cells = tile_cells(g);
    Bytes to;
    for (std::size_t k = 0; k < all.size() / (N * w); ++k)
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const std::size_t at = g.spec().whole ? g.at(cells[i]) : i;
            to.insert(to.end(), all.begin() + static_cast<std::ptrdiff_t>((k * N + at) * w), all.begin() + static_cast<std::ptrdiff_t>((k * N + at + 1) * w));
        }
    return to;
}
bool in_plain_order(const Engine& e) { return e.order_changes() % 2 != 0; }

/* A path from outside to the covered cells, and what comes back on it. look: false, the path changes the state, and what is compared is read afterwards. */
struct Path {
    const char* name;
    std::function<Bytes(Engine&, const Case&)> go;
    bool look = true;
};
std::vector<Path> paths(const Case& c) {
    std::vector<Path> p = {{"driver(0), populations", [](Engine& e, const Case&) { return populations(e); }},
            {"driver(0), buffer, queue and bring_current", [](Engine& e, const Case&) { return field_bytes(e.driver(0), "u"); }},
            {"driver(0), Driver::read", [](Engine& e, const Case&) { return e.driver(0).read("rho"); }},
            {"read_field(0)", [](Engine& e, const Case&) { return e.read_field(0, "u").bytes; }},
            {"set_parameter", [](Engine& e, const Case&) { e.set_parameter("omega", {1.2}); return Bytes{}; }, false},
            {"set_tiles", [](Engine& e, const Case& c) { e.set_tiles(c.sets[1]); return Bytes{}; }, false}};
    if (!c.plain) return p;   // the finest level is as it should be then
    p.push_back({"driver(finest), populations", [](Engine& e, const Case& c) { return raw_of(e.driver(c.finest()).incoming("f")); }});
    p.push_back({"driver(finest), buffer, queue and bring_current", [](Engine& e, const Case& c) { return field_bytes(e.driver(c.finest()), "u"); }});
    p.push_back({"read_field(finest)", [](Engine& e, const Case& c) { return e.read_field(c.finest(), "u").bytes; }});
    p.push_back({"read_tiles(finest)", [](Engine& e, const Case& c) { return e.read_tiles(c.finest(), "rho").bytes; }});
    p.push_back({"upload_tiles(finest)", [](Engine& e, const Case& c) {
                     e.upload_tiles(c.finest(), "f", populations_of_tiles(*after_calls(c, true, {2}), c.finest()));
                     return Bytes{};
                 }, false});
    return p;
}

/* Two calls without a read between them: after the second one cells are due, whatever has been read before. */
void leave_due(Engine& e) {
    e.run(1);
    e.run(1);
    REQUIRE(e.cells_due());
}

}

TEST_CASE("covered cells: every path from outside finds the covered cells valid, and inside the next run() they still hold old values") {
    std::size_t number = 0;
    for (const Case& c : cases()) {
        CAPTURE(number++);
        CAPTURE(c.f.lattice);
        CAPTURE(c.solid != nullptr);
        CAPTURE(c.plain);
        {   // Control: without a call from outside the cells are wrong. The callback comes before the first step of the next run().
            const auto control = after_calls(c, false), full = after_calls(c, true);
            Bytes seen;
            control->set_before_step([&](std::size_t level) {
                if (level == 0 && seen.empty()) seen = populations(*control);
            });
            control->run(1);
            REQUIRE(!seen.empty());
            CHECK(seen != populations(*full));
        }
        for (const Path& p : paths(c)) {
            CAPTURE(std::string(p.name));
            const auto late = after_calls(c, false), full = after_calls(c, true);
            REQUIRE(late->cells_due());
            REQUIRE(in_plain_order(*late) == c.plain);
            REQUIRE(!full->cells_due());
            const auto result = [&](Engine& e) {
                const Bytes b = p.go(e, c);
                return p.look ? b : populations(e);
            };
            const Bytes good = result(*full);
            CHECK(!good.empty());
            CHECK(result(*late) == good);
            CHECK(!late->cells_due());
            CHECK(!in_plain_order(*late));
            CHECK(p.go(*late, c) == p.go(*full, c));   // a second time: nothing is due
        }
    }
}

TEST_CASE("covered cells: the levels between are made valid too, and a run goes on with the right bits after each path") {
    for (const Case& c : cases()) {
        CAPTURE(c.f.lattice);
        CAPTURE(c.solid != nullptr);
        CAPTURE(c.plain);
        for (const Path& p : paths(c)) {
            CAPTURE(std::string(p.name));
            const auto late = after_calls(c, false), full = after_calls(c, true);
            for (Engine* e : {late.get(), full.get()}) {
                (void)p.go(*e, c);
                e->run(1);
                e->run(3);
            }
            CHECK(late->cells_due());
            CHECK(in_plain_order(*late) == (c.plain && std::string(p.name) != "set_tiles"));
            equal(*late, *full, c.f, std::string(p.name) == "set_tiles" ? c.sets[1] : c.sets[0], p.name);
        }
    }
}

TEST_CASE("covered cells: calls without a read between them give the bits of one long run") {
    std::vector<Case> all = cases();
    for (const bool whole : {true, false}) {   // WALE: nothing is due, the last two restrictions are full ones
        all.push_back(one(flow("d2q9", "trt", "wale"), whole));
        all.push_back(two(flow("d2q9", "trt", "wale"), whole, whole));
    }
    all.push_back(all_used(flow("d2q9", "trt", "wale"), 1));   // and the finest level is in bricks after every call
    for (const Case& c : all) {
        CAPTURE(c.f.lattice);
        CAPTURE(c.f.subgrid);
        const auto parts = after_calls(c, false, {1, 1, 1, 2, 0, 5, 1, 3}), whole = after_calls(c, false, {14});
        CHECK(parts->cells_due() == (c.f.subgrid != "wale"));
        CHECK(whole->cells_due() == (c.f.subgrid != "wale"));
        for (const Engine* e : {parts.get(), whole.get()}) CHECK(in_plain_order(*e) == (c.plain && c.f.subgrid != "wale"));
        equal(*parts, *whole, c.f, c.sets[0], "parts");
    }
}

TEST_CASE("covered cells: every tile of a level in use, a call of one step and longer ones after it without a read") {
    // The last step of a call exchanges nothing between such a level and its parent, so the next call meets ghost cells between tiles that no restriction has brought up to date.
    for (const char* lattice : {"d2q9", "d3q19"}) {
        const Flow f = flow(lattice, "trt", std::string(lattice) == "d2q9" ? "smagorinsky" : "");
        for (const bool whole : {false, true}) {
            const std::vector<Sets> s1 = one_level(f), s2 = two_levels(f);
            for (const Case& c : {Case{f, {whole}, {s1[4]}, {}}, Case{f, {whole, whole}, {s2[6]}, {}}, Case{f, {whole, whole}, {s2[7]}, {}}}) {   // [7]: all of level 1, a part of level 2
                CAPTURE(c.f.lattice);
                CAPTURE(whole);
                CAPTURE(c.storage.size());
                CAPTURE(c.sets[0].back().size());
                const auto late = after_calls(c, false, {1, 2, 5}), full = after_calls(c, true, {1, 2, 5});
                CHECK(late->cells_due());
                equal(*late, *full, c.f, c.sets[0], "all tiles");
            }
            for (const std::uint32_t levels : {1u, 2u}) {   // the same with the finest level in the plain order between the calls
                if (!whole) continue;
                const Case c = all_used(f, levels);
                const auto late = after_calls(c, false, {1, 2, 5}), full = after_calls(c, true, {1, 2, 5});
                CHECK(in_plain_order(*late));
                equal(*late, *full, c.f, c.sets[0], "all tiles, plain order");
            }
        }
    }
}

TEST_CASE("covered cells: a Driver and its buffers kept over a run are refused until the cells are valid") {
    const Case some = two(flow("d2q9", "trt", "smagorinsky"), true, true), all = all_used(flow("d2q9", "trt", "smagorinsky"), 2);
    for (const auto& [c, level] : {std::pair{some, std::size_t{0}}, {some, 1}, {some, 2}, {all, 0}, {all, 1}, {all, 2}}) {
        CAPTURE(c.plain);
        CAPTURE(level);
        const auto e = after_calls(c, false, {2});
        sm::Driver& kept = e->driver(level);
        CHECK_NOTHROW((void)kept.buffer("f"));
        leave_due(*e);
        if (level == c.finest() && !c.plain) {   // its cells are valid and in their places
            CHECK_NOTHROW((void)kept.incoming("f"));
            continue;
        }
        CHECK_THROWS_AS((void)kept.buffer("f"), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.queue(), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.kernel("stream_collide"), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.incoming("f"), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.read("u"), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.read_field("f"), turbolbm::Error);
        CHECK_THROWS_AS((void)kept.raw_state(), turbolbm::Error);
        CHECK_NOTHROW((void)kept.step());
        CHECK_NOTHROW((void)kept.finish());
        CHECK_NOTHROW((void)kept.next_parity("f"));
        CHECK(e->cells_due());
        (void)e->driver(0);
        CHECK_NOTHROW((void)kept.buffer("f"));
        CHECK_NOTHROW((void)kept.incoming("f"));
    }
}

TEST_CASE("covered cells: uploads and another start while cells are due") {
    for (const Case& c : {one(flow("d2q9", "trt", "smagorinsky"), true), two(flow("d2q9", "trt"), false, false), one(flow("d2q9", "trt"), true, true),
            all_used(flow("d2q9", "trt", "smagorinsky"), 1), all_used(flow("d2q9", "trt"), 2),
                          all_used(flow("d2q9", "trt"), 1, true)}) {
        CAPTURE(c.plain);
        const auto late = after_calls(c, false, {1, 2});
        REQUIRE(late->cells_due());
        leave_due(*late);
        const Fields r = sample(c.f, waves(c.f), 0, box_cells(c.f.root));
        late->upload_initial(0, "rho", raw(r.rho));
        CHECK(!late->cells_due());
        leave_due(*late);
        const Fields v = sample(c.f, waves(c.f), 1, tile_cells(late->tile_grid(1)));
        late->upload_tiles(1, "rho", raw(v.rho));
        CHECK(!late->cells_due());

        const auto fresh = engine(c.f, c.storage);
        start(*fresh, c.f, c.sets[0], waves(c.f), c.solid);
        leave_due(*late);
        start(*late, c.f, c.sets[0], waves(c.f), c.solid);   // assign_tiles, uploads and setup
        CHECK(!late->cells_due());
        for (Engine* e : {late.get(), fresh.get()}) e->run(3);
        const Bytes x = field_bytes(late->driver(0), "u"), y = field_bytes(fresh->driver(0), "u");
        CHECK(x == y);
    }
}

TEST_CASE("covered cells: an upload to the finest level comes after the restriction that is due") {
    for (const Case& c : {one(flow("d2q9", "trt", "smagorinsky"), true), one(flow("d3q19", "trt"), false)}) {
        CAPTURE(c.f.lattice);
        const auto late = after_calls(c, false), full = after_calls(c, true);
        const Bytes rest(populations_of_tiles(*full, 1).size());
        REQUIRE(late->cells_due());
        late->upload_tiles(1, "f", rest);
        full->upload_tiles(1, "f", rest);
        CHECK(!late->cells_due());
        CHECK(populations(*late) == populations(*full));
    }
}

namespace {

/* Runs whose finest level fails its health check at the end of step 4, which only the wait at the end of run() reports. */
struct Failing {
    Case c;
    bool plain = false;   // the finest level in the plain order: the way back to bricks waits, and reports the check
    std::unique_ptr<Engine> make(bool full) const {
        std::vector<Check> checks(c.storage.size() + 1, Check{0, 0.5});
        checks.back() = {4u << c.storage.size(), 1e-3};
        auto e = engine(c.f, c.storage, 0.0, 0.0, checks);
        e->set_full_coupling(full);
        start(*e, c.f, c.sets[0], waves(c.f), c.solid);
        e->set_plain_worth(plain ? 1 : ~std::uint64_t{0});
        return e;
    }
};
std::vector<Failing> failing() {
    Flow f = flow("d2q9", "trt", "smagorinsky"), g = flow("d3q19", "trt");
    f.health = g.health = true;
    Case every = one(f, true);
    every.sets[0] = {all_tiles(grid(f, 1))};
    return {{one(f, true)}, {one(f, false)}, {one(f, true, true)}, {two(f, true, true)}, {two(f, false, false)}, {one(g, true)}, {every, true}};
}
turbolbm::ErrorKind failure_of(Engine& e, std::uint64_t steps, std::uint64_t more = 0) {
    try {
        e.run(steps, more);
    } catch (const turbolbm::Error& x) {
        return x.kind();
    }
    FAIL("run() has not failed");
    return turbolbm::ErrorKind::Internal;
}

}

TEST_CASE("covered cells: after a health check that fails at the end of run() all levels can be read, the finest one at the last step, and the run does not go on") {
    // With several levels of tiles the cells below tiles of the next level may be of an earlier step after an error, so only the finest level is compared then.
    std::size_t number = 0;
    for (const Failing& r : failing())
        for (const auto& [before, last, more] : {std::array<std::uint64_t, 3>{3, 1, 0}, {0, 4, 0}, {0, 4, 3}}) {   // calls of one step, and the last call; with `more` it is a part of a long run
            CAPTURE(number++);
            const auto late = r.make(false), full = r.make(true);
            for (Engine* e : {late.get(), full.get()}) {
                for (std::uint64_t i = 0; i < before; ++i) e->run(1);
                CHECK(failure_of(*e, last, more) == turbolbm::ErrorKind::Numerical);
                CHECK_THROWS_AS(e->run(1), turbolbm::Error);
                CHECK_THROWS_AS(e->set_tiles(Sets(r.c.storage.size())), turbolbm::Error);
            }
            const std::size_t finest = r.c.storage.size();
            CHECK((late->order_changes() != 0) == r.plain);
            for (std::size_t l = 0; l <= finest; ++l) {
                CAPTURE(l);
                Bytes x, y;
                CHECK_NOTHROW(x = l == 0 ? late->read_field(0, "u").bytes : late->read_tiles(l, "u").bytes);
                CHECK_NOTHROW(y = l == 0 ? full->read_field(0, "u").bytes : full->read_tiles(l, "u").bytes);
                if (l == finest || finest == 1) CHECK(x == y);
            }
            if (finest == 1) CHECK(populations(*late) == populations(*full));
        }
}

TEST_CASE("covered cells: when the restriction after a failed run() fails too, the levels above the finest are not read until another start") {
    // Each allocation of that run() fails once in turn (a sample of them). The case under test: the health check is what run() reports, so all steps are done, and the failure hit what follows.
    for (const Failing& r : failing()) {
        const std::size_t finest = r.c.storage.size();
        CAPTURE(r.c.f.lattice);
        CAPTURE(finest);
        CAPTURE(static_cast<bool>(r.c.storage[0]));
        CAPTURE(r.plain);
        const auto full = r.make(true), fresh = r.make(false);
        CHECK(failure_of(*full, 4) == turbolbm::ErrorKind::Numerical);
        fresh->run(2);
        const Bytes last = populations(*full), second = populations(*fresh);
        const auto ready = [&] {
            auto e = r.make(false);
            e->set_spoil_due(false);   // it takes memory too
            sm::Driver* root = &e->driver(0);
            for (int i = 0; i < 3; ++i) e->run(1);
            return std::pair{std::move(e), root};
        };
        std::uint64_t n = 0;
        {
            const auto [e, root] = ready();
            g_allocations = 0;
            CHECK(failure_of(*e, 1) == turbolbm::ErrorKind::Numerical);
            n = g_allocations;
        }
        std::size_t old = 0, lost = 0, valid = 0, other = 0;
        for (std::uint64_t at = 1; at <= n; at += std::max<std::uint64_t>(1, n / 80)) {
            CAPTURE(at);
            const auto [e, root] = ready();
            bool check = false;
            g_allocations = 0;
            g_fail_at = at;
            try {
                e->run(1);
            } catch (const turbolbm::Error& x) {
                check = x.kind() == turbolbm::ErrorKind::Numerical;
            } catch (const std::exception&) {
            }
            g_fail_at = 0;
            if (!check) {
                ++other;
                CHECK_THROWS_AS(e->run(1), turbolbm::Error);
                continue;
            }
            std::string refused;
            try {
                (void)e->driver(0);
            } catch (const turbolbm::Error& x) {
                refused = x.what();
            }
            if (refused.empty()) {
                ++valid;
                if (finest == 1) CHECK(populations(*e) == last);
                continue;
            }
            CHECK_THROWS_AS((void)root->buffer("f"), turbolbm::Error);
            CHECK_THROWS_AS(e->run(1), turbolbm::Error);
            if (refused.find("hold old values") == std::string::npos) {
                ++lost;
                continue;
            }
            ++old;
            for (std::size_t l = 0; l < finest; ++l) {
                CAPTURE(l);
                CHECK_THROWS_AS((void)e->driver(l), turbolbm::Error);
                CHECK_THROWS_AS((void)e->read_field(l, "u"), turbolbm::Error);
            }
            CHECK(e->read_tiles(finest, "u").bytes == full->read_tiles(finest, "u").bytes);
            e->upload_initial(0, "rho", raw(sample(r.c.f, waves(r.c.f), 0, box_cells(r.c.f.root)).rho));   // allowed, but it is not yet a new state
            CHECK_THROWS_AS((void)e->driver(0), turbolbm::Error);
            CHECK_THROWS_AS((void)root->buffer("f"), turbolbm::Error);
            start(*e, r.c.f, r.c.sets[0], waves(r.c.f), r.c.solid);
            CHECK_NOTHROW((void)root->buffer("f"));
            e->run(2);
            CHECK(populations(*e) == second);
        }
        MESSAGE("allocations ", n, ": old values ", old, ", state lost ", lost, ", valid ", valid, ", another error ", other);
        CHECK(old > 0u);
    }
}

TEST_CASE("covered cells: static patches are read between a run() that announces more steps and the next one") {
    const Flow f = flow("d2q9", "trt", "smagorinsky");
    rf::PatchDecl d;
    d.lo = {8, 8, 0};
    d.hi = {16, 16, 1};
    const std::vector<rf::PatchDecl> box = {d};
    const auto parts = static_engine(f, box, waves(f)), whole = static_engine(f, box, waves(f));
    parts->run(2, 3);
    whole->run(2);
    for (const std::size_t p : {std::size_t{0}, std::size_t{1}}) CHECK(parts->read_field(p, "u").bytes == whole->read_field(p, "u").bytes);
    parts->run(3);
    whole->run(3);
    CHECK(populations(*parts) == populations(*whole));
}

TEST_CASE("covered cells: when it fails for lack of memory the cells stay due, and the next call makes them valid or the run goes on") {
    // Through driver(0), which restricts and reads nothing: a driver whose own pass for a derived field fails is not used again.
    for (const bool whole : {true, false}) {
        CAPTURE(whole);
        const Case c = two(flow("d2q9", "trt", "smagorinsky"), whole, whole);
        const auto good = after_calls(c, true, {1, 2, 1}), later = after_calls(c, true, {1, 2, 1, 3});
        const Bytes u = good->read_field(0, "u").bytes;
        const auto ready = [&] {
            auto e = after_calls(c, false, {1, 2});
            sm::Driver* root = &e->driver(0);
            e->run(1);   // so that `root` is a driver kept over a run()
            return std::pair{std::move(e), root};
        };
        std::uint64_t n = 0;
        {
            const auto [e, root] = ready();
            g_allocations = 0;
            (void)e->driver(0);
            n = g_allocations;
            CHECK(e->read_field(0, "u").bytes == u);
        }
        REQUIRE(n > 0u);
        std::size_t failed = 0, still_due = 0;
        const std::uint64_t stride = std::max<std::uint64_t>(1, n / 40) | 1;   // odd, so that both ways to go on are taken
        for (std::uint64_t at = 1; at <= n; at += stride) {
            CAPTURE(at);
            const auto [e, root] = ready();
            g_allocations = 0;
            g_fail_at = at;
            try {
                (void)e->driver(0);
            } catch (const std::exception&) {
                ++failed;
            }
            g_fail_at = 0;
            if (e->cells_due()) {
                ++still_due;
                CHECK_THROWS_AS((void)root->buffer("f"), turbolbm::Error);
            }
            if (at % 2 == 0) {
                CHECK(e->read_field(0, "u").bytes == u);
                CHECK(!e->cells_due());
            } else {
                e->run(3);
                equal(*e, *later, c.f, c.sets[0], "on after a failure");
            }
        }
        CHECK(failed > 0u);
        CHECK(still_due > 0u);
        MESSAGE("allocations ", n, ", failures ", failed, ", still due ", still_due);
    }
}

TEST_CASE("covered cells: nothing is due after a step whose restriction was a full one") {
    const Flow f = flow("d2q9", "trt", "smagorinsky");
    const Case c = one(f, true);
    {   // an observer of the unrefined grid
        const auto e = after_calls(c, false, {2});
        sm::Consumer look;
        look.every = 1;
        look.on_sample = [](sm::Driver&, std::uint64_t) {};
        const std::size_t id = e->driver(0).add_consumer(std::move(look));
        e->run(3);
        CHECK(!e->cells_due());
        e->driver(0).remove_consumer(id);
        leave_due(*e);
    }
    {   // a health check at step 4: it reads the cells that this step has left, so the restriction before the step is a full one
        const auto e = engine(f, {true}, 0.0, 0.0, {{4, 0.5}, {0, 0.5}});
        start(*e, f, c.sets[0], waves(f));
        e->run(3);
        CHECK(!e->cells_due());
        e->run(1);
        CHECK(e->cells_due());
    }
    {   // no tile in use: nothing to restrict
        const auto e = engine(f, {true});
        start(*e, f, {{}}, waves(f));
        e->run(3);
        (void)populations(*e);
        CHECK(!e->cells_due());
    }
}

TEST_CASE("covered cells: after two calls in a row that were read run() restricts in full itself, and no longer after a call without a read") {
    struct Call {
        std::uint64_t steps, more;
        bool early, read;   // expected: nothing is due after it; a read follows
    };
    const std::vector<Call> calls = {{1, 0, false, false}, {1, 0, false, false},                                                                   // start() counts as a read
                                     {1, 0, false, true}, {1, 0, false, true}, {1, 0, true, true}, {2, 0, true, true},                             // after every call
                                     {1, 0, true, false}, {1, 0, false, false}, {1, 0, false, true},                                               // no longer
                                     {1, 0, false, false}, {1, 0, false, true}, {1, 0, false, false}, {1, 0, false, true}, {1, 0, false, false},   // after every second call: never early
                                     {2, 3, false, false}, {3, 0, false, true}, {2, 3, false, false}, {3, 0, false, true}, {2, 3, false, false}, {3, 0, true, true}};   // the parts of a run count as one
    for (const std::uint32_t levels : {1u, 2u})
        for (const bool whole : {true, false}) {
            CAPTURE(levels);
            CAPTURE(whole);
            const Flow f = flow("d2q9", "trt", "smagorinsky");
            const Case c = levels == 1 ? one(f, whole) : two(f, whole, whole);
            const auto e = engine(f, c.storage), full = engine(f, c.storage);
            full->set_full_coupling(true);
            for (Engine* x : {e.get(), full.get()}) start(*x, f, c.sets[0], waves(f));
            std::size_t number = 0;
            for (const Call& k : calls) {
                CAPTURE(number++);
                e->run(k.steps, k.more);
                full->run(k.steps, k.more);
                CHECK(e->cells_due() == !k.early);
                if (!k.read) continue;
                CHECK(e->read_field(0, "u").bytes == full->read_field(0, "u").bytes);
                CHECK(!e->cells_due());
            }
            equal(*full, *e, f, c.sets[0], "after all calls");
        }
}

TEST_SUITE_END();
