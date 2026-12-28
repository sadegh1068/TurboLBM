#include <doctest/doctest.h>

#include <algorithm>
#include <string>

#include "m511_rig.hpp"

using namespace turbolbm_m511;

namespace {

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

}

TEST_CASE("a free surface with deterministic = false is refused at assembly: turbolbm::Error of kind Configuration naming the free surface, 'deterministic'") {
    const md::ModelConfig cfg = config_combo("d3q19", md::Elem::f32, {12, 12, 12}, turbolbm_m55::Par{}, false);
    REQUIRE_FALSE(cfg.deterministic);
    bool thrown = false;
    std::string what;
    try {
        turbolbm::sim::BuiltModel built = turbolbm::sim::build_model(turbolbm::backend::test_device(), turbolbm_m13b::modules(), cfg);
        static_cast<void>(built);
    } catch (const turbolbm::Error& e) {
        thrown = true;
        what = e.what();
        CHECK_MESSAGE(e.kind() == turbolbm::ErrorKind::Configuration, "the refusal has another kind than ErrorKind::Configuration: " << what);
    }
    REQUIRE_MESSAGE(thrown, "build_model accepted a free-surface configuration with deterministic = false: no refusal exists (FS-57)");
    CHECK_MESSAGE((has(what, "free surface") || has(what, "free_surface")), "the message does not name the free surface: " << what);
    CHECK_MESSAGE(has(what, "deterministic"), "the message does not contain the word 'deterministic': " << what);
    CHECK_MESSAGE(has(what, "FS-57"), "the message does not contain the requirement id FS-57: " << what);
}

TEST_CASE("control: the same free-surface configuration with deterministic = true assembles") {
    const md::ModelConfig cfg = config_combo("d3q19", md::Elem::f32, {12, 12, 12}, turbolbm_m55::Par{}, true);
    REQUIRE(cfg.deterministic);
    CHECK_NOTHROW(static_cast<void>(turbolbm::sim::build_model(turbolbm::backend::test_device(), turbolbm_m13b::modules(), cfg)));
}

TEST_CASE("control: a plain-flow configuration (no free surface) with deterministic = false still assembles") {
    const md::ModelConfig cfg = config_combo("d3q19", md::Elem::f32, {12, 12, 12}, turbolbm_m55::Par{}, false, false);
    REQUIRE_FALSE(cfg.deterministic);
    REQUIRE(std::find(cfg.modules.begin(), cfg.modules.end(), "free_surface") == cfg.modules.end());
    CHECK_NOTHROW(static_cast<void>(turbolbm::sim::build_model(turbolbm::backend::test_device(), turbolbm_m13b::modules(), cfg)));
}
