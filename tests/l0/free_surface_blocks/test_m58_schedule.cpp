#include "../free_surface_conversion/m56_support.hpp"

using namespace turbolbm_m56l0;
using turbolbm_test_m12a::seq;

namespace {

md::ModelConfig split_with_moments() {
    md::ModelConfig c = fs_config({md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only});
    c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, 1};
    return c;
}

Built built(const sm::ScheduleOptions& opt = {}) { return build_schedule_of(split_with_moments(), opt); }

std::vector<std::string> exchanges(const Built& b) {
    std::vector<std::string> v;
    for (const std::string& s : seq(b.schedule.step_class("writing").passes))
        if (is_exchange(s)) v.push_back(s);
    return v;
}

sm::ScheduleOptions drop(std::vector<std::string> d) {
    sm::ScheduleOptions o;
    o.test_drop = std::move(d);
    return o;
}

}

TEST_CASE("split model with the moments-only flavour: three exchange points in the writing class, none in the on-demand sequence") {
    const Built b = built();
    const std::vector<std::string> e = exchanges(b);
    REQUIRE(e.size() == 3);
    CHECK(has(e[0], "mark"));
    CHECK_FALSE(has_word(e[0], "rho"));
    CHECK(has_word(e[1], "rho"));
    CHECK(has_word(e[1], "u"));
    CHECK(has(e[2], "f/ddf"));
    CHECK(has(e[2], "phase"));
    CHECK(has(e[2], "fill_level"));
    CHECK(has(e[2], "excess_mass"));
    int on_demand = 0;
    for (const std::string& s : seq(b.schedule.moments)) on_demand += is_exchange(s) ? 1 : 0;
    CHECK_MESSAGE(!b.schedule.moments.empty(), "the model with the moments-only flavour has no on-demand sequence");
    CHECK_MESSAGE(on_demand == 0, "the on-demand moments sequence has " << on_demand << " exchange records: a bring-up adds an exchange point (it must add none)");
}

TEST_CASE("the controls of the block cases: what each test_drop entry removes from E1, E2, E3") {
    {
        const std::vector<std::string> e = exchanges(built(drop({"f", "celltype:phase", "fill_level", "excess_mass"})));
        CHECK_MESSAGE(e.size() == 2, "E1 whole dropped: " << e.size() << " points left");
        for (const std::string& s : e) {
            CHECK_FALSE(has(s, "f/ddf"));
            CHECK_FALSE(has(s, "fill_level"));
            CHECK_FALSE(has(s, "excess_mass"));
        }
    }
    {
        const std::vector<std::string> e = exchanges(built(drop({"celltype:phase"})));
        REQUIRE(e.size() == 3);
        CHECK_FALSE(has(e[2], "phase"));
        CHECK(has(e[2], "f/ddf"));
        CHECK(has(e[2], "fill_level"));
        CHECK(has(e[2], "excess_mass"));
        CHECK(has(e[0], "mark"));
        CHECK(has(e[1], "mark"));
    }
    {
        const std::vector<std::string> e = exchanges(built(drop({"f"})));
        REQUIRE(e.size() == 3);
        CHECK_FALSE(has(e[2], "f/ddf"));
        CHECK(has(e[2], "phase"));
    }
    {
        const std::vector<std::string> e = exchanges(built(drop({"celltype:phase", "fill_level", "excess_mass"})));
        REQUIRE(e.size() == 3);
        CHECK(has(e[2], "f/ddf"));
        CHECK_FALSE(has(e[2], "phase"));
        CHECK_FALSE(has(e[2], "fill_level"));
        CHECK_FALSE(has(e[2], "excess_mass"));
    }
    for (const char* one : {"fill_level", "excess_mass"}) {
        const std::vector<std::string> e = exchanges(built(drop({one})));
        REQUIRE(e.size() == 3);
        CHECK_FALSE(has(e[2], one));
    }
    {
        const std::vector<std::string> e = exchanges(built(drop({"rho", "u"})));
        REQUIRE(e.size() == 3);
        CHECK_FALSE(has_word(e[1], "rho"));
        CHECK_FALSE(has_word(e[1], "u"));
        CHECK(has(e[1], "mark"));
    }
}

TEST_CASE("limit of test_drop: the entry celltype:mark removes E2 as a point (its only part) and the mark of E3; E2 alone cannot be dropped") {
    const std::vector<std::string> e = exchanges(built(drop({"celltype:mark"})));
    CHECK_MESSAGE(e.size() == 2, "after dropping celltype:mark the step has " << e.size() << " exchange points (E2 has no other part and disappears)");
    if (e.size() == 2) {
        CHECK_FALSE(has(e[0], "mark"));
        CHECK(has_word(e[0], "rho"));
        CHECK(has(e[1], "f/ddf"));
    }
}

TEST_CASE("test_drop: an entry that matches no exchange record is an error, also for a part that the field does not have") {
    CHECK_THROWS_AS(built(drop({"no_such_field"})), turbolbm::Error);
    CHECK_THROWS_AS(built(drop({"celltype:no_such_part"})), turbolbm::Error);
    CHECK_THROWS_AS(built(drop({"celltype:phase", "no_such_field"})), turbolbm::Error);
}
