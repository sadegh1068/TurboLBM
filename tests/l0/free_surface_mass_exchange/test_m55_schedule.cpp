#include <algorithm>

#include "m55_support.hpp"

using namespace turbolbm_m55l0;
using turbolbm_test_m12a::seq;

namespace {

std::size_t count_exchanges(const std::vector<std::string>& v) {
    return static_cast<std::size_t>(std::count_if(v.begin(), v.end(), [](const std::string& s) { return s.rfind("X{", 0) == 0; }));
}

}

TEST_CASE("the writing class: p0, the fused pass with no pass and no exchange between them, and the three exchange points E2, E3, E1") {
    const Built b = build_schedule();
    const sm::StepClass* w = nullptr;
    for (const sm::StepClass& c : b.schedule.steps)
        if (c.name == "writing") w = &c;
    REQUIRE(w != nullptr);
    const std::vector<std::string> v = seq(w->passes);
    const std::ptrdiff_t ip = index_of(v, "mp_free_surface_p0"), im = index_of(v, "fused_main_writing");
    REQUIRE(ip >= 0);
    REQUIRE(im >= 0);
    CHECK_MESSAGE(ip + 1 == im, "no pass and no exchange between P0 and the fused pass: the write_in of P0 makes no exchange");
    CHECK_MESSAGE(count_exchanges(v) == 3, "exchange points per step: " << count_exchanges(v) << " (E2 after P1, E3 after P2', E1 at the end; the details are tests/l0/free_surface_conversion/test_m56_schedule.cpp)");
    CHECK(v.back().rfind("X{", 0) == 0);
    CHECK(has(v.back(), "f/ddf"));
    CHECK(index_of(v, v.back()) > im);
}

TEST_CASE("the passes of the lean class (when it exists) keep the order p0 before the fused pass; the pass records are bound to their kernels") {
    const Built b = build_schedule();
    for (const sm::StepClass& c : b.schedule.steps) {
        INFO("class " << c.name);
        const std::vector<std::string> v = seq(c.passes);
        const std::ptrdiff_t ip = index_of(v, "mp_free_surface_p0");
        REQUIRE(ip >= 0);
        std::ptrdiff_t im = -1;
        for (std::size_t i = 0; i < v.size(); ++i)
            if (v[i].rfind("fused_main", 0) == 0) im = static_cast<std::ptrdiff_t>(i);
        REQUIRE(im >= 0);
        CHECK(ip < im);
    }
    for (const sm::ScheduledPass& p : b.schedule.step_class("writing").passes)
        if (p.name == "p0") {
            CHECK(p.kernel == "mp_free_surface_p0");
            CHECK((p.role == sm::PassRole::pass));
            CHECK(std::find(p.writes.begin(), p.writes.end(), "mass") != p.writes.end());
            CHECK(std::find(p.writes.begin(), p.writes.end(), "f:incoming") != p.writes.end());
            bool has_f = false;
            for (const sm::ParityRef& r : p.parity) has_f = has_f || r.set == "f";
            CHECK(has_f);
        }
}

TEST_CASE("describe() lists p0 before the fused pass of the writing class and the three exchange points") {
    const Built b = build_schedule();
    const std::size_t cls = b.described.find("step class writing");
    REQUIRE(cls != std::string::npos);
    const std::size_t p0 = b.described.find("  pass p0: kernel mp_free_surface_p0", cls);
    REQUIRE(p0 != std::string::npos);
    const std::size_t fused = b.described.find("fused", p0);
    REQUIRE(fused != std::string::npos);
    const std::size_t next_cls = b.described.find("step class", cls + 10);
    const std::string section = b.described.substr(cls, next_cls == std::string::npos ? std::string::npos : next_cls - cls);
    CHECK(count_of(section, "exchange:") == 3);
    CHECK(has(section, "exchange: f"));
}

TEST_CASE("test_drop of a real record: the population payload is removed from the exchange of the step; an entry that matches nothing is an error") {
    sm::ScheduleOptions opt;
    opt.test_drop = {"f"};
    const Built dropped = build_schedule(opt);
    const std::vector<std::string> v = seq(dropped.schedule.step_class("writing").passes);
    for (const std::string& s : v) CHECK_FALSE(has(s, "f/ddf"));
    SUBCASE("an entry that matches no exchange record") {
        sm::ScheduleOptions bad;
        bad.test_drop = {"no_such_field"};
        CHECK_THROWS_AS(build_schedule(bad), turbolbm::Error);
    }
}
