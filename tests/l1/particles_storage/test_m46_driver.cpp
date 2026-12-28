#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "l1_device.hpp"
#include "sim_core/m12b_rig.hpp"

namespace {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

md::ModelConfig particle_config() {
    md::ModelConfig c = turbolbm_m12b::config16();
    c.modules.push_back("particles");
    c.params["capacity"] = md::ParamValue{{2000.0}, false};
    return c;
}

}

TEST_CASE("driver refusal (F4): a Driver on a model with particles is refused at construction, naming its requirement code, unless allow_lagrangian is set") {
    be::fresh_cache_dir("m46_driver");
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = particle_config();
    sm::BuiltModel built = sm::build_model(be::test_device(), reg, cfg);
    {
        sm::DriverOptions options = turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic);
        REQUIRE_FALSE(options.allow_lagrangian);
        std::string text;
        turbolbm::ErrorKind kind{};
        try {
            sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), options);
        } catch (const turbolbm::Error& e) {
            text = e.what();
            kind = e.kind();
        }
        INFO(text);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(text.find("EXT-44") != std::string::npos);
    }
    {
        sm::DriverOptions options = turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic);
        options.allow_lagrangian = true;
        CHECK_NOTHROW(sm::Driver(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), options));
    }
}

TEST_CASE("driver refusal (F4) negative control: a model without particles constructs with the default options") {
    be::fresh_cache_dir("m46_driver_plain");
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = turbolbm_m12b::config16();
    sm::BuiltModel built = sm::build_model(be::test_device(), reg, cfg);
    CHECK_NOTHROW(sm::Driver(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic)));
}
