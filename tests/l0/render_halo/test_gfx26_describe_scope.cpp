#include "m6_1a_iface.hpp"

#include <algorithm>
#include <regex>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/assembler/assembler.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"
#include "sim/scheduler/describe.hpp"
#include "sim/scheduler/graph.hpp"

namespace sm = turbolbm::sim;
using namespace turbolbm_m6_1a;
using turbolbm_m17b::config;
using turbolbm_m17b::kD3Q19;
using turbolbm_m17b::kThree;

namespace {

md::ModuleRegistry registry() {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    return reg;
}

md::ModelConfig six() {
    md::ModelConfig cfg = turbolbm_test_m12a::six_modules(md::WallMode::one_step);
    cfg.flavours = kThree;
    return cfg;
}
md::ModelConfig thermal_particles() {
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"thermal.d3q7", "particles"}, kThree);
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["capacity"] = md::ParamValue{{5000.0}, false};
    cfg.params["kernel"] = md::ParamValue{{2.0}, false};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{0.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    return cfg;
}

void set_block(md::ModelConfig& cfg, const md::ModuleRegistry& reg, bool split) {
    if (!split) {
        cfg.block = md::BlockGeometry{{16, 12, 8}, {false, false, false}, 0};
        return;
    }
    md::ModelConfig probe = cfg;
    probe.block = md::BlockGeometry{{16, 12, 8}, {false, false, false}, 0};
    std::uint32_t h = 1;
    const md::ModelRegistry probed = md::build_registry(md::resolve(reg, probe), probe);
    for (const md::FieldSpec& f : probed.fields.fields())
        if (f.halo != md::HaloMode::none) h = std::max(h, f.halo_width);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {true, true, true}, h};
}

struct Out {
    std::string text;
    md::ModelRegistry reg;
    md::ModelConfig cfg;
};

Out describe_of(md::ModelConfig cfg, bool split, bool request) {
    const md::ModuleRegistry mods = registry();
    if (request) REQUIRE_MESSAGE(request_halos(cfg, {{"celltype", 2, md::HaloShape::full}}), kNoHalos);
    set_block(cfg, mods, split);
    sm::Schedule s = sm::make_schedule(sm::program_graph(mods, cfg), sm::ScheduleOptions{{"rho", "u"}});
    sm::bind_kernels(s, md::assemble(mods, cfg));
    md::ModelRegistry mreg = md::build_registry(md::resolve(mods, cfg), cfg);
    std::string text = sm::describe(s, mreg, cfg);
    return Out{std::move(text), std::move(mreg), cfg};
}

std::string raised_line(const std::string& text, const std::string& field) {
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t e = text.find('\n', at);
        if (e == std::string::npos) e = text.size();
        const std::string line = text.substr(at, e - at);
        if (has(line, "raised by graphics") && has(line, field)) return line;
        at = e + 1;
    }
    return {};
}

}

TEST_CASE("describe (b): the payload A of the line is the payload at the declared width and shape of D3Q19 celltype") {
    const Out o = describe_of(six(), true, true);
    const Out base = describe_of(six(), true, false);
    const md::FieldSpec* declared = base.reg.fields.find("celltype");
    REQUIRE(declared != nullptr);
    CHECK(declared->halo_width == 1);
    CHECK((declared->halo_shape == md::HaloShape::faces_edges));

    const std::string line = raised_line(o.text, "celltype");
    REQUIRE_MESSAGE(!line.empty(), "no 'raised by graphics' line for celltype:\n" << o.text);
    const std::regex re("payload per exchange ([0-9]+) bytes at width 1, ([0-9]+) bytes at width 2");
    std::smatch m;
    REQUIRE_MESSAGE(std::regex_search(line, m, re), line);
    const unsigned long long a = std::stoull(m[1].str()), b = std::stoull(m[2].str());
    const unsigned long long want_a = md::payload_bytes(o.reg, o.cfg, "celltype", declared->halo_width, declared->halo_shape);
    const unsigned long long a_full = md::payload_bytes(o.reg, o.cfg, "celltype", 1, md::HaloShape::full);
    const unsigned long long want_b = md::payload_bytes(o.reg, o.cfg, "celltype", 2, md::HaloShape::full);
    CHECK(want_a < a_full);
    CHECK_MESSAGE(a == want_a, "A is " << a << ", the payload at the declared width and shape is " << want_a << " (width 1 shape full would be " << a_full << ")");
    CHECK(b == want_b);
}

TEST_CASE("describe (a): a field that is already width 2 full without the request gets no 'raised by graphics' line (thermal with particles)") {
    const Out base = describe_of(thermal_particles(), true, false);
    const md::FieldSpec* declared = base.reg.fields.find("celltype");
    REQUIRE(declared != nullptr);
    CHECK_MESSAGE((declared->halo_width == 2 && declared->halo_shape == md::HaloShape::full), "premise: the particle kernel raises celltype to width 2 full by itself, found width " << declared->halo_width);
    const Out o = describe_of(thermal_particles(), true, true);
    const std::string line = raised_line(o.text, "celltype");
    CHECK_MESSAGE(line.empty(), line);
}

TEST_CASE("describe (c): on one block (no split axis) the line is not printed") {
    const Out o = describe_of(six(), false, true);
    const std::string line = raised_line(o.text, "celltype");
    CHECK_MESSAGE(line.empty(), line);
    const Out s = describe_of(six(), true, true);
    CHECK(!raised_line(s.text, "celltype").empty());
}
