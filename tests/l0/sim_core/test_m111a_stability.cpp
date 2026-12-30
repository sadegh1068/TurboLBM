#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/stability.hpp"

using turbolbm::sim::Warning;

namespace {

const std::string kSuggest = "; consider TRT or MRT with Lambda = 1/4";

struct Expected {
    std::string subject, text;
};

struct Case {
    float omega;
    double u_max;
    std::vector<Expected> expected;
};

void check_case(const Case& c) {
    INFO("omega " << c.omega << " (float), u_max " << c.u_max);
    const std::vector<Warning> got = turbolbm::sim::core29_warnings(c.omega, c.u_max);
    REQUIRE(got.size() == c.expected.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("record " << i);
        CHECK(got[i].requirement == "CORE-29");
        CHECK(got[i].subject == c.expected[i].subject);
        CHECK(got[i].text == c.expected[i].text);
    }
}

}

TEST_CASE("rules (a) to (d): texts, order and boundaries") {
    SUBCASE("(a) u_max > 0.4 with tau >= 0.55") {
        check_case({1.25f, 0.45, {{"(a)", "[CORE-29] u_max = 0.45 > 0.4 with tau = 0.8 >= 0.55: above the practical stability limit" + kSuggest}}});
        check_case({1.25f, 0.41, {{"(a)", "[CORE-29] u_max = 0.41 > 0.4 with tau = 0.8 >= 0.55: above the practical stability limit" + kSuggest}}});
        check_case({1.25f, static_cast<double>(0.45f), {{"(a)", "[CORE-29] u_max = 0.45 > 0.4 with tau = 0.8 >= 0.55: above the practical stability limit" + kSuggest}}});
    }
    SUBCASE("(b) tau < 0.55 and tau < 1/2 + u_max/8, then (c) when the grid Reynolds number is above 10") {
        check_case({static_cast<float>(1.0 / 0.5005), 0.2,
                    {{"(b)", "[CORE-29] tau = 0.5005 < 0.55 and below 1/2 + u_max/8 = 0.525 (u_max = 0.2)" + kSuggest},
                     {"(c)", "[CORE-29] grid Reynolds number u_max/nu = 1200.03 > 10 (u_max = 0.2, nu = 0.000166662)" + kSuggest}}});
        check_case({static_cast<float>(1.0 / 0.54), 0.38,
                    {{"(b)", "[CORE-29] tau = 0.54 < 0.55 and below 1/2 + u_max/8 = 0.5475 (u_max = 0.38)" + kSuggest},
                     {"(c)", "[CORE-29] grid Reynolds number u_max/nu = 28.5 > 10 (u_max = 0.38, nu = 0.0133333)" + kSuggest}}});
    }
    SUBCASE("(c) alone: tau above the (b) line, Re_g = 15") {
        check_case({static_cast<float>(1.0 / 0.51), 0.05, {{"(c)", "[CORE-29] grid Reynolds number u_max/nu = 15 > 10 (u_max = 0.05, nu = 0.00333333)" + kSuggest}}});
    }
    SUBCASE("(d) tau > 2, without the suggestion") {
        check_case({0.4f, 0.1, {{"(d)", "[CORE-29] tau = 2.5 > 2: accuracy degrades for large tau"}}});
    }
    SUBCASE("silent: rest, u_max 0.39 at tau 0.8, tau exactly 2, tau 0.6 at u_max 0.1") {
        check_case({1.0f, 0.0, {}});
        check_case({1.25f, 0.39, {}});
        check_case({0.5f, 0.0, {}});
        check_case({static_cast<float>(1.0 / 0.6), 0.1, {}});
        check_case({1.25f, 0.4, {}});
    }
    SUBCASE("two rules at once keep the order (a), (b), (c), (d)") {
        check_case({1.8f, 0.45,
                    {{"(a)", "[CORE-29] u_max = 0.45 > 0.4 with tau = 0.555556 >= 0.55: above the practical stability limit" + kSuggest},
                     {"(c)", "[CORE-29] grid Reynolds number u_max/nu = 24.3 > 10 (u_max = 0.45, nu = 0.0185185)" + kSuggest}}});
        check_case({0.4f, 0.45,
                    {{"(a)", "[CORE-29] u_max = 0.45 > 0.4 with tau = 2.5 >= 0.55: above the practical stability limit" + kSuggest},
                     {"(d)", "[CORE-29] tau = 2.5 > 2: accuracy degrades for large tau"}}});
    }
    SUBCASE("the float 0.4 is above 0.4 (the comparison is on the double)") {
        check_case({1.25f, static_cast<double>(0.4f), {{"(a)", "[CORE-29] u_max = 0.4 > 0.4 with tau = 0.8 >= 0.55: above the practical stability limit" + kSuggest}}});
    }
}

namespace {

turbolbm::model::ParamDecl decl_with_range(double lo, double hi, const char* requirement) {
    turbolbm::model::ParamDecl d;
    d.name = "gain";
    d.type = turbolbm::model::ParamType::f32;
    d.warn_range = std::array<double, 2>{lo, hi};
    d.warn_requirement = requirement;
    return d;
}

}

TEST_CASE("warn range: closed range, parameter text, table point text, subject and requirement") {
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const turbolbm::model::Module* smag = reg.find("subgrid.smagorinsky");
    REQUIRE(smag != nullptr);
    const turbolbm::model::ParamDecl* les = nullptr;
    for (const turbolbm::model::ParamDecl& p : smag->params)
        if (p.name == "les_cs") les = &p;
    REQUIRE(les != nullptr);
    REQUIRE(les->warn_range.has_value());

    SUBCASE("les_cs: 0.3, 0 and the default 0.1 are silent") {
        for (const double v : {0.3, 0.0, 0.1, 0.2999}) {
            INFO("value " << v);
            CHECK_FALSE(turbolbm::sim::warn_range_warning(*les, "subgrid.smagorinsky", v).has_value());
        }
    }
    SUBCASE("les_cs 0.35 warns with the text") {
        const std::optional<Warning> w = turbolbm::sim::warn_range_warning(*les, "subgrid.smagorinsky", 0.35);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "CORE-29");
        CHECK(w->subject == "subgrid.smagorinsky.les_cs");
        CHECK(w->text == "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 lies outside the recommended range [0, 0.3]");
    }
    SUBCASE("les_cs below the range: -0.1") {
        const std::optional<Warning> w = turbolbm::sim::warn_range_warning(*les, "subgrid.smagorinsky", -0.1);
        REQUIRE(w.has_value());
        CHECK(w->text == "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = -0.1 lies outside the recommended range [0, 0.3]");
    }
    SUBCASE("a table point at time 2.5 carries the time") {
        const std::optional<Warning> w = turbolbm::sim::warn_range_warning(*les, "subgrid.smagorinsky", 0.35, 2.5);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "CORE-29");
        CHECK(w->subject == "subgrid.smagorinsky.les_cs");
        CHECK(w->text == "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 at time 2.5 lies outside the recommended range [0, 0.3]");
        CHECK_FALSE(turbolbm::sim::warn_range_warning(*les, "subgrid.smagorinsky", 0.3, 2.5).has_value());
    }
    SUBCASE("a declaration made in code: bounds, requirement and %.6g of every number") {
        const turbolbm::model::ParamDecl d = decl_with_range(0.25, 4.0, "ARCH-29");
        CHECK_FALSE(turbolbm::sim::warn_range_warning(d, "test.mod", 0.25).has_value());
        CHECK_FALSE(turbolbm::sim::warn_range_warning(d, "test.mod", 4.0).has_value());
        const std::optional<Warning> w = turbolbm::sim::warn_range_warning(d, "test.mod", 4.5);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "ARCH-29");
        CHECK(w->subject == "test.mod.gain");
        CHECK(w->text == "[ARCH-29] parameter 'gain' of module 'test.mod' = 4.5 lies outside the recommended range [0.25, 4]");
        const std::optional<Warning> a = turbolbm::sim::warn_range_warning(d, "test.mod", 0.0625);
        REQUIRE(a.has_value());
        CHECK(a->text == "[ARCH-29] parameter 'gain' of module 'test.mod' = 0.0625 lies outside the recommended range [0.25, 4]");
        const std::optional<Warning> big = turbolbm::sim::warn_range_warning(decl_with_range(0.0, 1e-5, "CORE-29"), "m", 12345678.0);
        REQUIRE(big.has_value());
        CHECK(big->text == "[CORE-29] parameter 'gain' of module 'm' = 1.23457e+07 lies outside the recommended range [0, 1e-05]");
    }
    SUBCASE("a parameter without warn_range never warns") {
        turbolbm::model::ParamDecl d;
        d.name = "plain";
        CHECK_FALSE(turbolbm::sim::warn_range_warning(d, "test.mod", 1e9).has_value());
    }
}

TEST_CASE("run-time sum: 5e-6 warns, 1.01e-5, zero and (6e-6, 9e-6, 0) are silent") {
    SUBCASE("(5e-6, 0, 0) at step 3: the text, the subject and the requirement") {
        const std::optional<Warning> w = turbolbm::sim::core11_parameter_warning({5e-6f, 0.0f, 0.0f}, "body_force", 3);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "CORE-11");
        CHECK(w->subject == "body_force");
        CHECK(w->text == "[CORE-11] force parameters: 0 < |f| < 1e-5 from step 3 on (|f| = 5e-06, set by 'body_force')");
    }
    SUBCASE("the magnitude is of all three components: (3e-6, 4e-6, 0) has |f| = 5e-06") {
        const std::optional<Warning> w = turbolbm::sim::core11_parameter_warning({3e-6f, 4e-6f, 0.0f}, "g", 12);
        REQUIRE(w.has_value());
        CHECK(w->text == "[CORE-11] force parameters: 0 < |f| < 1e-5 from step 12 on (|f| = 5e-06, set by 'g')");
    }
    SUBCASE("1.01e-5, zero, (6e-6, 9e-6, 0) and a large force are silent") {
        CHECK_FALSE(turbolbm::sim::core11_parameter_warning({1.01e-5f, 0.0f, 0.0f}, "body_force", 0).has_value());
        CHECK_FALSE(turbolbm::sim::core11_parameter_warning({0.0f, 0.0f, 0.0f}, "body_force", 0).has_value());
        CHECK_FALSE(turbolbm::sim::core11_parameter_warning({6e-6f, 9e-6f, 0.0f}, "body_force", 0).has_value());
        CHECK_FALSE(turbolbm::sim::core11_parameter_warning({1e-3f, 0.0f, 0.0f}, "body_force", 0).has_value());
        CHECK_FALSE(turbolbm::sim::core11_parameter_warning({-1e-3f, 0.0f, 0.0f}, "body_force", 0).has_value());
    }
    SUBCASE("a negative component below the bound warns with the magnitude") {
        const std::optional<Warning> w = turbolbm::sim::core11_parameter_warning({0.0f, -2e-6f, 0.0f}, "body_force", 7);
        REQUIRE(w.has_value());
        CHECK(w->text == "[CORE-11] force parameters: 0 < |f| < 1e-5 from step 7 on (|f| = 2e-06, set by 'body_force')");
    }
}

TEST_CASE("CORE-29 TRT next to refined patches: text, both conditions and their limits") {
    using turbolbm::sim::refined_trt_warning;
    const double magic = 3.0 / 16.0;
    SUBCASE("both conditions: the whole text") {
        const std::optional<Warning> w = refined_trt_warning(magic, 0.004, 0.08);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "CORE-29");
        CHECK(w->subject == "refined patches");
        CHECK(w->text ==
              "[CORE-29] a run with refined patches and TRT (or the MRT preset trt) can blow up next to a patch at this viscosity: 1/2 + Lambda/(3 nu) = 16.125 (limit 7), u_max sqrt(Lambda)/(3 nu) = 2.88675 (limit 0.8), "
              "with nu = 0.004, Lambda = 0.1875, u_max = 0.08 at setup; use nu >= 0.181 U, U the largest velocity of the whole run, and nu >= 0.00962, or the regularised collision with sigma = 1");
    }
    SUBCASE("the limits named by the text, used as they stand, are silent") {
        CHECK_FALSE(refined_trt_warning(magic, 0.00962, 0.0).has_value());
        CHECK_FALSE(refined_trt_warning(magic, 0.181 * 0.15, 0.15).has_value());
        const std::optional<Warning> quarter = refined_trt_warning(0.25, 0.004, 0.08);   // 0.2083 U, 0.01282
        REQUIRE(quarter.has_value());
        CHECK(quarter->text.find("use nu >= 0.209 U, ") != std::string::npos);
        CHECK(quarter->text.find("and nu >= 0.0129, ") != std::string::npos);
    }
    SUBCASE("the first condition alone: from rest") {
        CHECK(refined_trt_warning(magic, 0.004, 0.0).has_value());
        CHECK(refined_trt_warning(magic, 0.0096, 0.0).has_value());         // limit Lambda/19.5 = 0.00961538
        CHECK_FALSE(refined_trt_warning(magic, 0.0097, 0.0).has_value());
        CHECK_FALSE(refined_trt_warning(4.875, 0.25, 0.0).has_value());     // the limit 7 exactly
    }
    SUBCASE("the second condition alone: nu 0.02 and 0.027 at u 0.15") {
        CHECK(refined_trt_warning(magic, 0.02, 0.15).has_value());
        CHECK(refined_trt_warning(magic, 0.027, 0.15).has_value());         // limit sqrt(Lambda)/2.4 U = 0.0270633
        CHECK_FALSE(refined_trt_warning(magic, 0.0271, 0.15).has_value());
    }
    SUBCASE("Lambda decides: nu 0.011 at u 0.05 is silent with 3/16 and warns with 1/4") {
        CHECK_FALSE(refined_trt_warning(magic, 0.011, 0.05).has_value());
        CHECK(refined_trt_warning(0.25, 0.011, 0.05).has_value());
        CHECK_FALSE(refined_trt_warning(1.0 / 12.0, 0.011, 0.05).has_value());
    }
    SUBCASE("the usual viscosities are silent") { CHECK_FALSE(refined_trt_warning(magic, 0.1, 0.04).has_value()); }
}
