#include <ostream>

#include <doctest/doctest.h>

#include <numeric>
#include <vector>

#include "base/error.hpp"
#include "thermal_blocks_rig.hpp"

using namespace turbolbm_m44;

namespace {

Cuts cuts(std::vector<std::uint32_t> x, std::vector<std::uint32_t> y = {}) { return Cuts{std::move(x), std::move(y), {}}; }

std::uint64_t group_bytes(const sm::BlockGroup& g) {
    std::uint64_t s = 0;
    for (const sm::ExchangeCounters& c : g.counters()) s += c.bytes;
    return s;
}

std::uint64_t step_bytes(Pair& p) {
    const std::uint64_t before = group_bytes(*p.group);
    p.advance(1);
    return group_bytes(*p.group) - before;
}

void write_T(Pair& p, const std::vector<float>& T) {
    const std::vector<std::byte> bytes = turbolbm_m09b::bytes_of(T);
    p.ref->drv.write_field("T", bytes);
    p.group->write_field("T", bytes);
}

void expect_equal(Pair& p, const char* when) {
    const Diffs d = p.diff();
    INFO(when << ", t = " << p.t);
    CHECK(d.total() == 0);
}

}

TEST_CASE("a host write of a wall temperature triggers exactly one exchange of T on a split group; fluid writes and steps without a write trigger none") {
    const Geometry g = t1a_geometry();
    Pair p(g, cuts({}, {1}));
    p.start();
    const World& w = g.w;
    const std::size_t N = w.cells();
    const auto cell = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return turbolbm_m41::index_of(w.s, x, y, z); };
    std::vector<std::size_t> hot, fluid;
    for (std::size_t n = 0; n < N; ++n) {
        if (w.kind[n] == "wall" && w.tkind[n] == "fixed" && coords_of(w, n)[1] == 0) hot.push_back(n);
        if (w.kind[n] == "fluid") fluid.push_back(n);
    }
    REQUIRE(hot.size() == 16);
    REQUIRE(fluid.size() > 100);
    REQUIRE(w.kind[cell(1, 0, 1)] == "wall");

    const std::uint64_t n0 = field_exchanges(*p.group, "T");
    CHECK(n0 >= 1);

    const std::uint64_t b1 = step_bytes(p);
    const std::uint64_t b2 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0);
    CHECK(b1 == b2);
    const std::uint64_t base = b2;
    REQUIRE(base > 0);
    expect_equal(p, "after two steps without a write");

    std::vector<float> T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    for (const std::size_t n : hot) T[n] = 1.8f;
    write_T(p, T);
    const std::uint64_t b3 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    CHECK(b3 > base);
    expect_equal(p, "after the wall write and one step");
    const std::uint64_t b4 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    CHECK(b4 == base);
    p.advance(4);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    expect_equal(p, "five steps after the wall write");

    p.writing_step();
    p.writing_step();
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    expect_equal(p, "after two steps of the writing flavour");
    CHECK(step_bytes(p) == base);

    T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    write_T(p, T);
    const std::uint64_t b5 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0 + 2);
    CHECK(b5 > base);
    expect_equal(p, "after a whole-field write with unchanged values");
    CHECK(step_bytes(p) == base);

    T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    for (const std::size_t n : hot) T[n] = 1.6f;
    for (std::size_t i = 1; i < fluid.size(); i += 5) T[fluid[i]] -= 0.125f;
    write_T(p, T);
    const std::uint64_t b6 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0 + 3);
    CHECK(b6 > base);
    expect_equal(p, "after a write of wall and fluid values");
    CHECK(step_bytes(p) == base);
    CHECK(field_exchanges(*p.group, "T") == n0 + 3);

    T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    for (const std::size_t n : hot) T[n] = 1.4f;
    write_T(p, T);
    for (const std::size_t n : hot) T[n] = 1.3f;
    write_T(p, T);
    const std::uint64_t b7 = step_bytes(p);
    CHECK(field_exchanges(*p.group, "T") == n0 + 4);
    CHECK(b7 > base);
    CHECK(step_bytes(p) == base);
    CHECK(field_exchanges(*p.group, "T") == n0 + 4);
    expect_equal(p, "after two writes of the wall temperature and two steps");

    CHECK(b3 == b6);
    CHECK(b3 == b7);
    CHECK(b3 == b5);
}

TEST_CASE("a host write of the inlet temperature triggers one exchange of T, steps of the writing flavour none (inlet plane on the cut x{1})") {
    const Geometry g = t4_geometry(64);
    Pair p(g, cuts({1}));
    p.start();
    const World& w = g.w;
    std::vector<std::size_t> inlet, fluid;
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] == "equilibrium") inlet.push_back(n);
        if (w.kind[n] == "fluid") fluid.push_back(n);
    }
    REQUIRE(inlet.size() == 16);
    const std::uint64_t n0 = field_exchanges(*p.group, "T");
    CHECK(n0 >= 1);
    p.advance(2);
    CHECK(field_exchanges(*p.group, "T") == n0);
    std::vector<float> T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    p.writing_step();
    CHECK(field_exchanges(*p.group, "T") == n0);
    for (const std::size_t n : inlet) T[n] = 2.5f;
    write_T(p, T);
    p.advance(1);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    p.advance(3);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
    expect_equal(p, "after the inlet write");
}

TEST_CASE("a refused host write of T (wrong size) on a group marks nothing: no exchange of T at the next step") {
    const Geometry g = t1a_geometry();
    Pair p(g, cuts({}, {1}));
    p.start();
    const std::uint64_t n0 = field_exchanges(*p.group, "T");
    p.advance(2);
    CHECK(field_exchanges(*p.group, "T") == n0);
    const std::vector<float> small(7, 1.0f);
    bool refused = false;
    try {
        p.group->write_field("T", turbolbm_m09b::bytes_of(small));
    } catch (const turbolbm::Error&) {
        refused = true;
    }
    CHECK(refused);
    p.advance(1);
    CHECK(field_exchanges(*p.group, "T") == n0);
    std::vector<float> T = turbolbm_m09b::floats_of(p.group->read_field("T"));
    write_T(p, T);
    p.advance(1);
    CHECK(field_exchanges(*p.group, "T") == n0 + 1);
}
