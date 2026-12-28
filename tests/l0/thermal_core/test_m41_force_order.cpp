#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <string>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(bool d3) {
    ModelConfig c;
    c.modules = {d3 ? "lattice.d3q19" : "lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "force.static", d3 ? "thermal.d3q7" : "thermal.d2q5", "output.fields"};
    c.storage["f"] = Elem::f32;
    c.storage["g"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{d3 ? std::array<std::uint32_t, 3>{8, 6, 6} : std::array<std::uint32_t, 3>{10, 8, 1}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u", "T"};
    c.f16s = F16sVariant::software;
    c.params["omega"] = ParamValue{{1.5}, false};
    c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    c.params["beta"] = ParamValue{{0.01}, false};
    c.params["gravity"] = ParamValue{{0.0, 0.0, -1.0}, false};
    c.params["T0"] = ParamValue{{1.0}, false};
    c.params["T_ref"] = ParamValue{{1.0}, false};
    return c;
}

std::string lean_kernel(const ProgramSource& ps) {
    for (const KernelInfo& k : ps.kernels) {
        if (k.role != KernelRole::fused || k.flavour != Flavour::lean) continue;
        const std::string head = "KERNEL void " + k.name + "(";
        const std::size_t a = ps.text.find(head);
        REQUIRE(a != std::string::npos);
        const std::size_t b = ps.text.find("KERNEL void ", a + head.size());
        return ps.text.substr(a, b == std::string::npos ? std::string::npos : b - a);
    }
    FAIL("no lean fused kernel");
    return "";
}

}

TEST_CASE("the buoyancy is accumulated after force_static, in registers, and writes no force field") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const std::string k = lean_kernel(assemble(reg, config(d3)));
        const std::size_t last_static = k.rfind("force_static");
        const std::size_t last_beta = k.rfind("beta");
        REQUIRE(last_static != std::string::npos);
        REQUIRE(last_beta != std::string::npos);
        CHECK(last_static < last_beta);
        for (const char* field : {"force_static", "force_spread"}) {
            std::size_t p = k.find(field);
            while (p != std::string::npos) {
                const std::size_t line_start = k.rfind('\n', p) == std::string::npos ? 0 : k.rfind('\n', p) + 1;
                const std::size_t line_end = k.find('\n', p);
                const std::string line = k.substr(line_start, line_end - line_start);
                const bool is_store = line.find("_st(") != std::string::npos || (line.find(std::string(field) + "[") != std::string::npos && line.find("] =") != std::string::npos);
                CHECK_MESSAGE(!is_store, "a store to " << field << ": " << line);
                p = k.find(field, line_end == std::string::npos ? k.size() : line_end);
            }
        }
    }
}
