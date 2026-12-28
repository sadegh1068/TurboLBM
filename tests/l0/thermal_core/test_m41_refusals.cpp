#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <variant>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const std::vector<std::string>& extra) {
    ModelConfig c = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", WallMode::one_step, extra, {Flavour::lean, Flavour::writing});
    c.modules.push_back("thermal.d3q7");
    c.storage["g"] = Elem::f32;
    c.derived_outputs = {"rho", "u", "T"};
    c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    return c;
}

std::string refusal(const ModelConfig& cfg) {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    try {
        (void)assemble(reg, cfg);
    } catch (const turbolbm::Error& e) {
        return e.what();
    }
    return "";
}

template <class S>
constexpr bool comparable_with_number = requires(const S s) { s == 1.0; } || requires(const S s) { 1.0 == s; };

}

TEST_CASE("a thermal set with body.moving assembles; a model without the thermal set or without the body assembles as before") {
    const std::string what = refusal(config({"boundary.moving_wall", "body.moving"}));
    CHECK(what.empty());
    CHECK(what.find("EXT-50") == std::string::npos);
    CHECK(refusal(config({"boundary.moving_wall"})).empty());
}

TEST_CASE("a thermal set on a block with a split axis is assembled; the two-array variant on a split axis is refused naming streaming.two_array") {
    ModelConfig c = config({});
    c.block = BlockGeometry{{4, 6, 4}, {true, false, false}, 1};
    const std::string what = refusal(c);
    INFO("message: " << what);
    CHECK(what.empty());
    ModelConfig two = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.two_array", WallMode::one_step, {}, {Flavour::lean, Flavour::writing});
    two.modules.push_back("thermal.d3q7");
    two.storage["g"] = Elem::f32;
    two.derived_outputs = {"rho", "u", "T"};
    two.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    two.params["tau_T"] = ParamValue{{0.8}, false};
    two.block = BlockGeometry{{4, 6, 4}, {true, false, false}, 1};
    const std::string w2 = refusal(two);
    INFO("two-array message: " << w2);
    CHECK(w2.find("two_array") != std::string::npos);
    CHECK(w2.find("not built yet") == std::string::npos);
}

TEST_CASE("F7 SetReference has no comparison with a number: an unresolved declaration is not a value") {
    CHECK_FALSE(comparable_with_number<SetReference>);
    SetReference ref = std::string("P.T_ref");
    CHECK(std::holds_alternative<std::string>(ref));
    ref = 1.0;
    CHECK(std::get<double>(ref) == 1.0);
}
