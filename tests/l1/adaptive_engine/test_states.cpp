#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "level_rig.hpp"

/* The state of a run with tiles in a checkpoint: raw_states() and restore(). It has the same form for levels stored whole and in slots, so a run may go on in the other one. */

using namespace adaptive_rig;
using K = turbolbm::ErrorKind;

namespace {

template <class F>
K kind_of(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    }
    FAIL("no error");
    return K::Internal;
}

Sets slots_of(rf::MultiLevelEngine& ml) {
    Sets s;
    for (std::size_t l = 1; l <= ml.tile_levels(); ++l) s.push_back(ml.tile_grid(l).slots());
    return s;
}

void equal(rf::MultiLevelEngine& a, rf::MultiLevelEngine& b, const Flow& f, const std::string& when) {
    CAPTURE(when);
    CHECK(a.step() == b.step());
    CHECK(roots(a, b, f, {0, 0, 0}).differ == 0u);
    for (std::uint32_t l = 1; l <= a.tile_levels(); ++l) {
        CAPTURE(l);
        std::vector<std::uint32_t> ids = a.tile_grid(l).slots(), other = b.tile_grid(l).slots();
        std::sort(ids.begin(), ids.end());
        std::sort(other.begin(), other.end());
        REQUIRE(ids == other);
        if (!ids.empty()) CHECK(same(of_tiles(a, l, f, ids), of_tiles(b, l, f, ids)));
    }
}

/* A new engine with the state of another one, stored whole or in slots. */
std::unique_ptr<rf::MultiLevelEngine> restarted(rf::MultiLevelEngine& from, Flow f, bool whole, const std::vector<std::uint32_t>& capacity, const Solid& solid = {}) {
    f.whole = whole;
    auto ml = tile_engine(f, capacity);
    if (solid) give_walls(*ml, f, solid);
    ml->assign_tiles(slots_of(from));
    ml->restore(from.raw_states());
    return ml;
}

}

TEST_CASE("states of tile levels: a run goes on bit for bit through later changes of the tiles, in either form of storage") {
    const char* models[][3] = {{"d2q9", "srt", "wale"}, {"d2q9", "trt", "smagorinsky"}, {"d2q9", "hrr", ""}, {"d3q19", "rr", ""}};
    for (std::size_t i = 0; i < std::size(models); ++i)
        for (const bool walls : {false, true}) {
            const auto& m = models[i];
            Flow f = flow(m[0], m[1], m[2], i < 2 ? md::Elem::f16c : md::Elem::f32, i == 1, i == 3);
            const bool flat = f.dim() == 2;
            f.root = flat ? U3{32, 32, 1} : U3{16, 16, 16};
            if (!flat && !walls) continue;
            const Solid solid = walls ? shapes(f) : Solid{};
            const rf::TileGrid g1(tile_spec(f, 1, 1)), g2(tile_spec(f, 2, 1));
            const std::uint32_t top = flat ? 1 : 3;
            const Sets a = two_ells(f), b = {box_tiles(g1, {1, 0, 0}, {4, 4, top}), box_tiles(g2, {3, 2, flat ? 0u : 1u}, {6, 5, flat ? 1u : 3u})}, c = {box_tiles(g1, {0, 0, 0}, {2, 2, flat ? 1u : 2u}), {}};
            const std::vector<std::uint32_t> most = {static_cast<std::uint32_t>(std::max(a[0].size(), b[0].size())), static_cast<std::uint32_t>(std::max(a[1].size(), b[1].size()))};
            CAPTURE(m[1]);
            CAPTURE(walls);
            auto ml = tile_engine(f, most);
            start(*ml, f, a, waves(f), solid);
            ml->run(3);
            ml->set_tiles(b);
            ml->run(2);
            const std::vector<sm::RawState> state = ml->raw_states();
            const std::size_t used = ml->tile_grid(1).active() * ml->tile_grid(1).tile_cells();
            bool seen = false;
            for (const auto& [name, bytes] : state[1].fields)
                if (name == "f") seen = bytes.size() == used * md::elem_bytes(f.storage) * static_cast<std::size_t>(turbolbm::lattice(f.lattice).q);
            CHECK(seen);
            const auto slots = restarted(*ml, f, false, {most[0] + 3, most[1]}, solid);   // another capacity
            const auto whole = restarted(*ml, f, true, most, solid), back = restarted(*slots, f, f.whole, most, solid);
            for (rf::MultiLevelEngine* e : {slots.get(), whole.get(), back.get()}) equal(*ml, *e, f, "at once");
            const auto go = [&](const Sets* next, std::uint64_t n, const char* when) {
                for (rf::MultiLevelEngine* e : {ml.get(), slots.get(), whole.get(), back.get()}) {
                    if (next != nullptr) e->set_tiles(*next);
                    e->run(n);
                }
                equal(*ml, *slots, f, std::string(when) + ", slots");
                equal(*ml, *whole, f, std::string(when) + ", whole");
                equal(*ml, *back, f, std::string(when) + ", through slots");
            };
            go(nullptr, 1, "one step");
            go(nullptr, 6, "a long run");
            go(&c, 3, "fewer tiles");
            go(&a, 5, "more tiles");
        }
}

TEST_CASE("states of tile levels: taking a state changes nothing, and the walls of the tiles in use are known from it") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Solid solid = shapes(f);
    const Sets s = two_ells(f);
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) start(*e, f, s, waves(f), solid);
    for (int i = 0; i < 3; ++i) {
        a->run(2);
        const std::vector<sm::RawState> x = a->raw_states(), y = a->raw_states();
        for (std::size_t l = 0; l < x.size(); ++l) CHECK(x[l].fields == y[l].fields);
        b->run(2);
    }
    equal(*a, *b, f, "six steps");
    for (const bool whole : {false, true}) {
        const auto c = restarted(*a, f, whole, room(s));   // give_walls() is not called
        b->restore(a->raw_states());
        b->run(5);
        c->run(5);
        equal(*b, *c, f, whole ? "whole" : "slots");
    }
}

TEST_CASE("states of tile levels: a level without tiles, and a second state in an engine that has gone on") {
    Flow f = flow("d2q9", "srt", "wale");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f), empty = {s[0], {}}, none = {{}, {}};
    const auto a = tile_engine(f, room(s));
    start(*a, f, s, waves(f));
    a->run(3);
    const auto b = restarted(*a, f, !f.whole, room(s));
    b->set_tiles(none);
    b->run(3);
    for (const Sets* set : {&empty, &none, &s}) {
        a->set_tiles(*set);
        a->run(2);
        b->assign_tiles(slots_of(*a));
        b->restore(a->raw_states());
        a->run(4);
        b->run(4);
        equal(*a, *b, f, std::to_string((*set)[0].size()) + " and " + std::to_string((*set)[1].size()) + " tiles");
    }
}

TEST_CASE("states of tile levels: too few states leave the run as it was, and a state that one level refuses stops it until a whole state follows") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Solid solid = shapes(f);
    const Sets s = two_ells(f);
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    b->set_full_coupling(true);
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f), solid);
        e->run(4);
    }
    const std::vector<sm::RawState> good = a->raw_states();
    CHECK(kind_of([&] { a->restore(std::span(good).first(2)); }) == K::InvalidArgument);
    a->run(12);   // the walls in the tiles are still known
    b->run(12);
    equal(*a, *b, f, "too few states");
    for (const std::size_t l : {0, 1, 2}) {
        CAPTURE(l);
        std::vector<sm::RawState> bad = good;
        bad[l].fields[0].second.pop_back();
        CHECK(kind_of([&] { a->restore(bad); }) == K::InvalidArgument);
        CHECK(kind_of([&] { a->run(1); }) == K::Internal);
        CHECK(kind_of([&] { a->set_tiles(s); }) == K::Internal);
        CHECK(kind_of([&] { (void)a->raw_states(); }) == K::Internal);
        a->restore(good);
        a->run(12);
        equal(*a, *b, f, "restored after a refusal");
    }
}

TEST_CASE("states of tile levels: after an error inside run() a state cannot be taken, and restore() sets the run right") {
    Flow f = flow("d2q9", "trt", "smagorinsky");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    struct Stop : std::runtime_error {
        Stop() : std::runtime_error("stop") {}
    };
    bool armed = false;
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) start(*e, f, s, waves(f));
    sm::Consumer c;   // throws after the first of the two steps of level 1
    c.name = "stop";
    c.fields = {"u"};
    c.start = 1;
    c.every = 1;
    c.on_sample = [&armed](sm::Driver&, std::uint64_t t) {
        if (armed && t % 2 == 1) throw Stop{};
    };
    (void)a->driver(1).add_consumer(std::move(c));
    a->run(3);
    b->run(3);
    const std::vector<sm::RawState> state = a->raw_states();
    armed = true;
    CHECK_THROWS_AS(a->run(5), Stop);
    armed = false;
    CHECK(kind_of([&] { (void)a->raw_states(); }) == K::Internal);
    CHECK(kind_of([&] { a->run(1); }) == K::Internal);
    a->restore(state);
    a->run(6);
    b->run(6);
    equal(*a, *b, f, "after restore()");
}

TEST_CASE("states of tile levels: assigned tiles hold nothing until setup() or restore(), and a state needs the same number of tiles") {
    Flow f = flow("d2q9", "srt");
    f.root = {32, 32, 1};
    const Sets s = two_ells(f);
    const auto a = tile_engine(f, room(s)), b = tile_engine(f, room(s));
    CHECK(kind_of([&] { (void)a->raw_states(); }) == K::InvalidArgument);
    for (rf::MultiLevelEngine* e : {a.get(), b.get()}) {
        start(*e, f, s, waves(f));
        e->run(2);
    }
    const std::vector<sm::RawState> state = a->raw_states();
    const Sets slots = slots_of(*a);
    a->assign_tiles(Sets{{slots[0][0]}, {}});
    CHECK(kind_of([&] { a->run(1); }) == K::InvalidArgument);
    CHECK(kind_of([&] { (void)a->raw_states(); }) == K::InvalidArgument);
    CHECK(kind_of([&] { a->restore(state); }) == K::InvalidArgument);
    a->assign_tiles(slots);
    a->restore(state);
    a->run(3);
    b->run(3);
    equal(*a, *b, f, "assigned again");
}
