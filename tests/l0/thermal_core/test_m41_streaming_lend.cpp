#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"

using namespace turbolbm::model;
namespace fs = std::filesystem;

namespace {

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct Mock {
    std::string toml;
    std::vector<std::pair<std::string, std::string>> files;
    explicit Mock(const std::string& lattice, bool hydro = false) {
        const fs::path dir = fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m4_1" / "scalar_c";
        toml = read_file(dir / "module.toml");
        const std::string from = "lattice   = \"d2q5\"";
        const std::size_t p = toml.find(from);
        REQUIRE(p != std::string::npos);
        toml.replace(p, from.size(), "lattice   = \"" + lattice + "\"");
        if (hydro) {
            const std::string prov = "provides = [\"scalar_c\"]";
            const std::size_t q = toml.find(prov);
            REQUIRE(q != std::string::npos);
            toml.replace(q, prov.size(), "provides = [\"scalar_c\", \"velocity:h\"]");
        }
        for (const char* f : {"scalar_guard.clh", "scalar_moments.clh", "scalar_equilibrium.clh", "scalar_write.clh", "scalar_rate.clh", "scalar_collide.clh"}) files.emplace_back(f, read_file(dir / f));
    }
};

ModelConfig config(const turbolbm_m17b::Lat& lat) {
    ModelConfig c = turbolbm_m17b::config(lat, "streaming.inplace", WallMode::one_step, {"test.scalar_c"}, {Flavour::lean, Flavour::writing});
    c.storage["h"] = Elem::f32;
    c.params["body_force"] = ParamValue{{0.0, 0.0, 0.0}, false};
    c.params["tau_C"] = ParamValue{{0.8}, false};
    return c;
}

}

TEST_CASE("a scalar set (d2q5) that no module streams is streamed by the lent streaming module") {
    const Mock m("d2q5");
    const turbolbm_m17b::ParsedModule pm(m.toml, m.files);
    const ModuleRegistry reg = turbolbm_m17b::registry_with({&pm.module});
    CHECK_NOTHROW((void)assemble(reg, config(turbolbm_m17b::kD2Q9)));
}

TEST_CASE("a set on a hydrodynamic lattice (d3q19) that is not hydrodynamic and that no module streams is streamed by the lent streaming module") {
    const Mock m("d3q19");
    const turbolbm_m17b::ParsedModule pm(m.toml, m.files);
    const ModuleRegistry reg = turbolbm_m17b::registry_with({&pm.module});
    CHECK_NOTHROW((void)assemble(reg, config(turbolbm_m17b::kD3Q19)));
}

TEST_CASE("a second hydrodynamic set (velocity:h provided) without a streaming provider is not streamed by the lent module, and the model is refused") {
    const Mock m("d3q19", true);
    const turbolbm_m17b::ParsedModule pm(m.toml, m.files);
    const ModuleRegistry reg = turbolbm_m17b::registry_with({&pm.module});
    const ModelConfig cfg = config(turbolbm_m17b::kD3Q19);
    const ActiveSet a = resolve(reg, cfg);
    CHECK_FALSE(a.provides("store:h"));
    CHECK(a.provides("store:f"));
    std::string what;
    try {
        (void)assemble(reg, cfg);
    } catch (const AssemblyError& e) {
        what = e.what();
    }
    CHECK(what.find("ARCH-8") != std::string::npos);
}
