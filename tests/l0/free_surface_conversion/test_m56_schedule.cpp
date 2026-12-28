#include <algorithm>

#include "m56_support.hpp"

using namespace turbolbm_m56l0;
using turbolbm_test_m12a::seq;

namespace {

std::vector<std::string> writing_sequence(const Built& b) { return seq(b.schedule.step_class("writing").passes); }

std::ptrdiff_t position_of_prefix(const std::vector<std::string>& v, const std::string& prefix, std::ptrdiff_t from = 0) {
    for (std::size_t i = static_cast<std::size_t>(from); i < v.size(); ++i)
        if (v[i].rfind(prefix, 0) == 0) return static_cast<std::ptrdiff_t>(i);
    return -1;
}

}

TEST_CASE("the module pins the writing flavour: the step classes have no lean class and the pass that pins it is named") {
    const Built b = build_schedule();
    CHECK_MESSAGE(!b.schedule.pins.empty(), "no pass pins the writing flavour (FS-38: rho and u are written on every step, the lean flavour is never used with this module)");
    for (const sm::StepClass& c : b.schedule.steps) CHECK_MESSAGE(c.name != "lean", "a lean step class exists although the module pins writing");
    const std::vector<std::string>& pins = b.schedule.pins;
    CHECK_MESSAGE(std::find(pins.begin(), pins.end(), "p3") != pins.end(), "p3 (it reads rho and u at neighbours) is not among the passes that pin the writing flavour: " << join(std::set<std::string>(pins.begin(), pins.end())));
    CHECK_MESSAGE(std::find(pins.begin(), pins.end(), "p0") == pins.end(), "p0 pins the writing flavour although it reads neither rho nor u");
    for (const std::string& p : pins) CHECK_MESSAGE((p == "p3" || p == "p4"), "pass " << p << " pins the writing flavour but is none of the passes that read rho or u (p3, p4)");
    CHECK(has(b.described, "writing pinned by: "));
}

TEST_CASE("two blocks: the writing class runs p0, the fused pass, E2, p2, E3, p3, p4, E1 with exactly three exchange points") {
    const Built b = build_schedule();
    const std::vector<std::string> v = writing_sequence(b);
    const std::ptrdiff_t i0 = position_of_prefix(v, "mp_free_surface_p0"), im = position_of_prefix(v, "fused_main_writing"), i2 = position_of_prefix(v, "mp_free_surface_p2"), i3 = position_of_prefix(v, "mp_free_surface_p3"),
                         i4 = position_of_prefix(v, "mp_free_surface_p4");
    REQUIRE(i0 >= 0);
    REQUIRE(im >= 0);
    REQUIRE(i2 >= 0);
    REQUIRE(i3 >= 0);
    REQUIRE(i4 >= 0);
    CHECK_MESSAGE(i0 + 1 == im, "no pass and no exchange between P0 and the fused pass (the write_in of P0 makes no exchange)");
    CHECK_MESSAGE((im < i2 && i2 < i3 && i3 < i4), "order p0, fused, p2, p3, p4 violated");
    CHECK_MESSAGE(i3 + 1 == i4, "P3' and P4' are separate passes without an exchange between them");
    CHECK(std::count_if(v.begin(), v.end(), is_exchange) == 3);
    REQUIRE(im + 2 == i2);
    CHECK(is_exchange(v[static_cast<std::size_t>(im + 1)]));
    REQUIRE(i2 + 2 == i3);
    CHECK(is_exchange(v[static_cast<std::size_t>(i2 + 1)]));
    CHECK(is_exchange(v.back()));
    CHECK(static_cast<std::ptrdiff_t>(v.size()) - 1 > i4);
}

TEST_CASE("the payloads: E2 = mark; E3 = mark, rho, u; E1 = population slots, phase, fill_level, excess_mass") {
    const Built b = build_schedule();
    const std::vector<std::string> v = writing_sequence(b);
    const std::ptrdiff_t im = position_of_prefix(v, "fused_main_writing"), i2 = position_of_prefix(v, "mp_free_surface_p2");
    REQUIRE(im >= 0);
    REQUIRE(i2 >= 0);
    const std::string e2 = v[static_cast<std::size_t>(im + 1)], e3 = v[static_cast<std::size_t>(i2 + 1)], e1 = v.back();
    INFO("E2 " << e2 << "  E3 " << e3 << "  E1 " << e1);
    CHECK(has(e2, "mark"));
    for (const char* no : {"rho", "fill_level", "excess_mass", "phase", "f/ddf"}) CHECK_MESSAGE(!has_word(e2, no), "E2 carries " << no);
    CHECK_FALSE(has_word(e2, "u"));
    CHECK(has(e3, "mark"));
    CHECK(has_word(e3, "rho"));
    CHECK(has_word(e3, "u"));
    for (const char* no : {"fill_level", "excess_mass", "phase", "f/ddf"}) CHECK_MESSAGE(!has_word(e3, no), "E3 carries " << no);
    CHECK(has(e1, "f/ddf"));
    CHECK(has(e1, "phase"));
    CHECK(has(e1, "fill_level"));
    CHECK(has(e1, "excess_mass"));
    CHECK_FALSE(has(e1, "mark"));
    CHECK_FALSE(has_word(e1, "rho"));
    CHECK_FALSE(has_word(e1, "u"));
}

TEST_CASE("one block: the schedule RECORDS the three exchange points at the same positions as on two blocks (the driver executes none); the pass records are bound to their kernels") {
    const Built b = build_schedule_of(one_block_config());
    const std::vector<std::string> v = writing_sequence(b);
    const std::vector<std::string> two = writing_sequence(build_schedule());
    CHECK_MESSAGE(std::count_if(v.begin(), v.end(), is_exchange) == 3, "records on one block: " << std::count_if(v.begin(), v.end(), is_exchange));
    std::vector<std::size_t> at1, at2;
    for (std::size_t i = 0; i < v.size(); ++i)
        if (is_exchange(v[i])) at1.push_back(i);
    for (std::size_t i = 0; i < two.size(); ++i)
        if (is_exchange(two[i])) at2.push_back(i);
    CHECK_MESSAGE(at1 == at2, "the positions of the exchange records differ between one block and two blocks");
    std::vector<std::string> passes;
    for (const std::string& s : v)
        if (s.rfind("mp_free_surface_", 0) == 0 || s.rfind("fused_main", 0) == 0) passes.push_back(s.rfind("fused_main", 0) == 0 ? "fused" : s.substr(std::string("mp_free_surface_").size()));
    CHECK_MESSAGE(passes == (std::vector<std::string>{"kappa", "p0", "fused", "p2", "p3", "p4"}), "passes: " << join(std::set<std::string>(passes.begin(), passes.end())));
    for (const sm::ScheduledPass& p : b.schedule.step_class("writing").passes) {
        if (p.name != "p2" && p.name != "p3" && p.name != "p4") continue;
        INFO("pass " << p.name);
        CHECK(p.kernel == "mp_free_surface_" + p.name);
        CHECK((p.role == sm::PassRole::pass));
        if (p.name == "p3") {
            CHECK(std::find(p.writes.begin(), p.writes.end(), "f:outgoing") != p.writes.end());
            bool has_f = false;
            for (const sm::ParityRef& r : p.parity) has_f = has_f || r.set == "f";
            CHECK(has_f);
        }
        if (p.name == "p4") CHECK(std::find(p.writes.begin(), p.writes.end(), "mass") != p.writes.end());
    }
}

TEST_CASE("describe() lists p0, p2, p3, p4 in the order inside the step class writing, with the exchanges between them") {
    const Built b = build_schedule();
    const std::size_t cls = b.described.find("step class writing");
    REQUIRE(cls != std::string::npos);
    const std::size_t next_cls = b.described.find("step class", cls + 10);
    const std::string s = b.described.substr(cls, next_cls == std::string::npos ? std::string::npos : next_cls - cls);
    const std::size_t p0 = s.find("  pass p0: kernel mp_free_surface_p0"), p2 = s.find("  pass p2: kernel mp_free_surface_p2"), p3 = s.find("  pass p3: kernel mp_free_surface_p3"),
                      p4 = s.find("  pass p4: kernel mp_free_surface_p4");
    REQUIRE(p0 != std::string::npos);
    REQUIRE(p2 != std::string::npos);
    REQUIRE(p3 != std::string::npos);
    REQUIRE(p4 != std::string::npos);
    const std::size_t fused = s.find("fused", p0);
    REQUIRE(fused != std::string::npos);
    CHECK_MESSAGE((p0 < fused && fused < p2 && p2 < p3 && p3 < p4), "describe() does not list the passes in the order p0, fused, p2, p3, p4");
    CHECK(count_of(s, "exchange:") == 3);
}

TEST_CASE("test_drop of real records: dropping rho from the exchanges leaves E3 without it (a negative control of the payload check); an entry that matches nothing is an error") {
    sm::ScheduleOptions opt;
    opt.test_drop = {"rho"};
    const Built dropped = build_schedule(opt);
    for (const std::string& s : writing_sequence(dropped))
        if (is_exchange(s)) CHECK_FALSE(has_word(s, "rho"));
    sm::ScheduleOptions bad;
    bad.test_drop = {"no_such_field"};
    CHECK_THROWS_AS(build_schedule(bad), turbolbm::Error);
}
