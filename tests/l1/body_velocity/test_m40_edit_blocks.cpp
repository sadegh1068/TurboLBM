#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "api_bodies/bodies_front_rig.hpp"

namespace {

using namespace m311b;

struct Outcome {
    bool accepted = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::InvalidArgument;
    std::string what;
    bool unchanged = true;
};

Outcome probe(const Part& blocks, const std::string& field, std::size_t n) {
    const Scenario sc = bar_scenario();
    ol::Simulation sim = make_sim(sc, blocks);
    sim.finalize();
    sim.run(3);
    const ol::FieldArray base = sim.field_host(field);
    ol::FieldArray edited = base;
    float v;
    std::memcpy(&v, &edited.bytes[n * sizeof(float)], sizeof v);
    v += 0.0123f;
    std::memcpy(&edited.bytes[n * sizeof(float)], &v, sizeof v);
    Outcome o;
    try {
        sim.field_upload(field, base, edited);
        o.accepted = true;
    } catch (const turbolbm::Error& e) {
        o.kind = e.kind();
        o.what = e.what();
        o.unchanged = sim.field_host(field).bytes == base.bytes;
    }
    return o;
}

bool mentions(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}

TEST_CASE("edit refused on a group of 2 blocks: u at body cells of either block is refused, fluid u and body rho as on one block") {
    const Scenario sc = bar_scenario();
    const HandFront hf(sc);
    const m24::Case& c = hf.grid();
    const std::vector<std::uint64_t> list = body_cell_list(c, hf.mask());
    REQUIRE(list.size() >= 8);
    const auto x_of = [&](std::uint64_t n) { return coords_of(c, static_cast<std::size_t>(n))[0]; };
    std::size_t left = 0, right = 0;
    bool have_left = false, have_right = false;
    for (const std::uint64_t n : list) {
        if (x_of(n) < 24 && !have_left) { left = static_cast<std::size_t>(n); have_left = true; }
        if (x_of(n) >= 24 && !have_right) { right = static_cast<std::size_t>(n); have_right = true; }
    }
    REQUIRE(have_left);
    REQUIRE(have_right);
    const std::size_t fluid = c.index(6, 16, 0), fluid_right = c.index(40, 16, 0);
    REQUIRE(hf.mask()[fluid] == 0);
    REQUIRE(hf.mask()[fluid_right] == 0);

    SUBCASE("u at a body cell: refused naming its requirement code, on one block and in each block of two") {
        for (const Part& p : std::vector<Part>{{1, 1, 1}, {2, 1, 1}})
            for (const std::size_t n : {left, right}) {
                INFO("blocks " << p[0] << "x" << p[1] << "x" << p[2] << ", body cell " << n);
                const Outcome o = probe(p, "u", n);
                CHECK_FALSE(o.accepted);
                CHECK((o.kind == turbolbm::ErrorKind::InvalidArgument));
                CHECK_MESSAGE(mentions(o.what, "ARCH-35"), o.what);
                CHECK(o.unchanged);
            }
    }
    SUBCASE("u at a fluid cell: the same outcome and message as on one block, in each block") {
        const Outcome one_l = probe({1, 1, 1}, "u", fluid), one_r = probe({1, 1, 1}, "u", fluid_right);
        const Outcome two_l = probe({2, 1, 1}, "u", fluid), two_r = probe({2, 1, 1}, "u", fluid_right);
        CHECK_FALSE(one_l.accepted);
        CHECK(mentions(one_l.what, "ARCH-25"));
        CHECK(!mentions(one_l.what, "body_velocity"));
        CHECK(two_l.accepted == one_l.accepted);
        CHECK(two_l.what == one_l.what);
        CHECK(two_r.accepted == one_r.accepted);
        CHECK(two_r.what == one_r.what);
    }
    SUBCASE("rho at a body cell: the same outcome and message as on one block, in each block") {
        for (const std::size_t n : {left, right}) {
            INFO("body cell " << n);
            const Outcome one = probe({1, 1, 1}, "rho", n), two = probe({2, 1, 1}, "rho", n);
            CHECK(two.accepted == one.accepted);
            CHECK(two.what == one.what);
            CHECK(!mentions(two.what, "body_velocity"));
        }
    }
}
