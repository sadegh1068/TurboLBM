#include <doctest/doctest.h>

#include "../l1_device.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"
#include "m61b_rig.hpp"

using namespace turbolbm_m61b;

TEST_CASE("the compiler refuses a write through a const GLOBAL simulation argument built by render::sim_arg") {
    M61B_NEED_RENDER();
#if M61B_HAVE_RENDER
    namespace rn = turbolbm::render;
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("m61b_const_write");
    const md::ModelConfig cfg = plain_config({8, 8, 8});
    const md::ModelRegistry mreg = md::build_registry(md::resolve(modules(), cfg), cfg);
    const md::FieldSpec* rho = mreg.fields.find("rho");
    REQUIRE(rho != nullptr);
    const turbolbm::model::KernelArg sim = rn::sim_arg(*rho);
    REQUIRE((sim.type == turbolbm::ArgType::buffer_const));
    const turbolbm::model::KernelArg own = rn::own_arg("rd_out", md::Elem::f32);
    REQUIRE((own.type == turbolbm::ArgType::buffer));

    const std::string prologue = std::string(be::portability_prologue()) + "\ntypedef float fld_rho_t;\n";
    const std::string sim_decl = "const GLOBAL fld_rho_t* restrict " + sim.name;
    const std::string own_decl = "GLOBAL float* restrict " + own.name;
    const std::string writable_decl = "GLOBAL fld_rho_t* restrict " + sim.name;

    {
        const std::string src = prologue + "KERNEL void rd_read(" + sim_decl + ", " + own_decl + ") { " + own.name + "[0] = " + sim.name + "[0]; }\n";
        const std::vector<be::KernelSignature> sig{{"rd_read", {{sim.name, sim.type}, {own.name, own.type}}}};
        CHECK_NOTHROW(dev.build(src, sig, be::BuildOptions{}));
    }
    {
        const std::string src = prologue + "KERNEL void rd_bad(" + sim_decl + ") { " + sim.name + "[0] = 1.0f; }\n";
        const std::vector<be::KernelSignature> sig{{"rd_bad", {{sim.name, sim.type}}}};
        CHECK_THROWS_AS(dev.build(src, sig, be::BuildOptions{}), turbolbm::backend::BuildError);
    }
    {
        const std::string src = prologue + "KERNEL void rd_ctl(" + writable_decl + ") { " + sim.name + "[0] = 1.0f; }\n";
        const std::vector<be::KernelSignature> sig{{"rd_ctl", {{sim.name, turbolbm::ArgType::buffer}}}};
        CHECK_NOTHROW(dev.build(src, sig, be::BuildOptions{}));
    }
#endif
}
