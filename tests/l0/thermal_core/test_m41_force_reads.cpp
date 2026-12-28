#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "../assembler/m17b_support.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"

using namespace turbolbm::model;

namespace {

std::string manifest(const std::string& reads) {
    return "[module]\nname = \"test.force_peek\"\n\n[[fragment]]\nstage = \"force\"\nfile = \"peek.clh\"\nafter = [\"force.uniform\", \"thermal.d3q7\"]\nreads = [" + reads + "]\nwrites = [\"F\"]\n";
}

ModelConfig config() {
    ModelConfig c = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", WallMode::one_step, {"thermal.d3q7", "test.force_peek"}, {Flavour::lean, Flavour::writing});
    c.storage["g"] = Elem::f32;
    c.derived_outputs = {"rho", "u", "T"};
    c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    c.params["beta"] = ParamValue{{0.01}, false};
    c.params["gravity"] = ParamValue{{0.0, 0.0, -1.0}, false};
    return c;
}

std::string assemble_with_read(const std::string& local, const std::string& use) {
    const turbolbm_m17b::ParsedModule pm(manifest("\"" + local + "\""), {{"peek.clh", "F[0] = F[0] + 0.0f * " + use + ";\n"}});
    const ModuleRegistry reg = turbolbm_m17b::registry_with({&pm.module});
    try {
        (void)assemble(reg, config());
    } catch (const turbolbm::Error& e) {
        const std::string w = e.what();
        return w.empty() ? "?" : w;
    }
    return "";
}

}

TEST_CASE("a force fragment that reads the moment local g.T of the scalar set is accepted") {
    CHECK(assemble_with_read("g.T", "g.T").empty());
}

TEST_CASE("a force fragment that reads another local of the scalar set (g.pop, g.feq, g.omega) is refused at assembly naming it") {
    for (const char* local : {"g.pop", "g.feq", "g.omega"}) {
        INFO("local " << local);
        const std::string use = std::string(local) == "g.omega" ? std::string(local) : std::string(local) + "[0]";
        const std::string what = assemble_with_read(local, use);
        REQUIRE(!what.empty());
        CHECK(what.find(local) != std::string::npos);
    }
}
