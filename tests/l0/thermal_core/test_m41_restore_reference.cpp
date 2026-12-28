#include <ostream>

#include <doctest/doctest.h>

#include <optional>
#include <string>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

using namespace turbolbm::model;
namespace ck = turbolbm::sim::ckpt;

namespace {

ModelConfig config(std::optional<double> T_ref) {
    ModelConfig c;
    c.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "thermal.d3q7", "output.fields"};
    c.storage["f"] = Elem::f32;
    c.storage["g"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{{8, 6, 6}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u", "T"};
    c.f16s = F16sVariant::software;
    c.params["omega"] = ParamValue{{1.5}, false};
    c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    c.params["beta"] = ParamValue{{0.01}, false};
    c.params["gravity"] = ParamValue{{0.0, 0.0, -1.0}, false};
    c.params["T0"] = ParamValue{{1.0}, false};
    if (T_ref) c.params["T_ref"] = ParamValue{{*T_ref}, false};
    return c;
}

template <class R>
std::string check(const ModelConfig& loaded, const ModelConfig& current, const R& reg) {
    try {
        if constexpr (requires { ck::check_same_config(loaded, current, reg); }) {
            ck::check_same_config(loaded, current, reg);
        } else {
            (void)reg;
            ck::check_same_config(loaded, current);
        }
    } catch (const turbolbm::Error& e) {
        return e.what();
    }
    return "";
}

}

TEST_CASE("restore compares the resolved T_ref: explicit against default") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::optional<double> none;

    SUBCASE("explicit 2.0 written, default 1.0 now: refused naming its requirement code") {
        const std::string what = check(config(2.0), config(none), reg);
        REQUIRE(!what.empty());
        CHECK(what.find("EXT-36") != std::string::npos);
    }
    SUBCASE("default written, explicit 2.0 now: refused naming its requirement code") {
        const std::string what = check(config(none), config(2.0), reg);
        REQUIRE(!what.empty());
        CHECK(what.find("EXT-36") != std::string::npos);
    }
    SUBCASE("explicit 1.0 written, default 1.0 now: equal resolved values, accepted") { CHECK(check(config(1.0), config(none), reg).empty()); }
    SUBCASE("default written, explicit 1.0 now: accepted") { CHECK(check(config(none), config(1.0), reg).empty()); }
    SUBCASE("both default, both explicit and equal: accepted") {
        CHECK(check(config(none), config(none), reg).empty());
        CHECK(check(config(2.0), config(2.0), reg).empty());
    }
    SUBCASE("both explicit and different: refused naming its requirement code") {
        const std::string what = check(config(2.0), config(3.0), reg);
        REQUIRE(!what.empty());
        CHECK(what.find("EXT-36") != std::string::npos);
    }
}
