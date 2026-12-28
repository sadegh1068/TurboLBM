#include "m40_rig.hpp"

#include <algorithm>
#include <memory>

#include "../sim_scheduler/fixture_m12a.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m40::has;
using turbolbm_m40::ParsedModule;

#if defined(__clang__)
#pragma clang diagnostic ignored "-Winconsistent-missing-override"
#endif

namespace {

class TestGen final : public PassGenerator {
public:
    TestGen(std::string gen, std::string pass, bool launched) : gen_(std::move(gen)), pass_(std::move(pass)), launched_(launched) {}
    std::string_view name() const override { return gen_; }
    bool driver_launched() const { return launched_; }
    KernelInfo emit(Emitter& e, const ProgramPlan&, const std::string&) const override {
        e.section("m40.gen_cells", gen_);
        e.line("KERNEL void " + pass_ + "(void) {}");
        KernelInfo k;
        k.name = pass_;
        k.instance = pass_;
        k.role = KernelRole::pass;
        return k;
    }

private:
    std::string gen_, pass_;
    bool launched_;
};

const char* kToml = R"TOML(
[module]
name     = "m40.gen_cells"
requires = ["velocity:f"]

[[field]]
name       = "T"
element    = "f32"
kind       = "scalar"
halo       = "read"
halo_width = 1

[[uses]]
field = "T"
where = "faces"
by    = ["gen_read"]

[[pass]]
name      = "gen_write"
generator = "m40.t_write"
domain    = "cells"
writes    = ["T"]
phase     = ["step"]
after     = ["fused"]

[[pass]]
name      = "gen_read"
generator = "m40.t_read"
domain    = "cells"
reads     = ["T"]
phase     = ["step"]
after     = ["gen_write"]
)TOML";

ModelConfig two_blocks(const std::vector<std::string>& extra) {
    ModelConfig c = turbolbm_m17b::config(turbolbm_m17b::kD2Q9, "streaming.inplace", WallMode::one_step, extra, {Flavour::lean, Flavour::writing});
    c.block = BlockGeometry{{4, 6, 1}, {true, false, false}, 1};
    return c;
}

std::vector<std::string> names_of(const std::vector<sm::ScheduledPass>& v) { return turbolbm_test_m12a::seq(v); }

using turbolbm::test::index_of;

struct Built {
    sm::ProgramGraph graph;
    sm::Schedule schedule, prototype;
};

Built build(const ModuleRegistry& reg, const ModelConfig& cfg, const AssemblerHooks& h) {
    Built b;
    const ProgramAccess access = program_access(reg, cfg, h);
    b.graph = sm::program_graph(reg, cfg, access);
    b.schedule = sm::make_schedule(b.graph);
    const ProgramSource ps = assemble_with(reg, cfg, h);
    b.prototype = sm::prototype_schedule(ps, resolve(reg, cfg), cfg);
    return b;
}

AssemblerHooks hooks_with(const ModelConfig& cfg, const TestGen& w, const TestGen& r) {
    static std::unique_ptr<KernelFrontEnd> fe;
    fe = make_front_end(cfg);
    AssemblerHooks h = production_hooks(*fe);
    const auto base = h.passes;
    h.passes = [&w, &r, base](std::string_view n) -> const PassGenerator* {
        if (n == w.name()) return &w;
        if (n == r.name()) return &r;
        return base(n);
    };
    return h;
}

}

TEST_CASE("generated pass over cells that is not driver launched is scheduled, with its exchange") {
    const ParsedModule mod(kToml, {});
    const ModuleRegistry reg = turbolbm_m17b::registry_with({&mod.module});
    const ModelConfig cfg = two_blocks({"m40.gen_cells"});

    SUBCASE("driver_launched false: node, step-class pass, exchange of T between writer and reader, setup entry") {
        const TestGen w("m40.t_write", "gen_write", false), r("m40.t_read", "gen_read", false);
        const Built b = build(reg, cfg, hooks_with(cfg, w, r));
        const auto has_node = [&](const char* n) { return std::any_of(b.graph.passes.begin(), b.graph.passes.end(), [&](const sm::PassNode& p) { return p.name == n; }); };
        CHECK(has_node("gen_write"));
        CHECK(has_node("gen_read"));
        const std::vector<std::string> lean = names_of(b.schedule.step_class("lean").passes);
        const std::ptrdiff_t iw = index_of(lean, "gen_write"), ir = index_of(lean, "gen_read"), ix = index_of(lean, "X{T}");
        REQUIRE(iw >= 0);
        REQUIRE(ir >= 0);
        REQUIRE(ix >= 0);
        CHECK(iw < ix);
        CHECK(ix < ir);
        const auto in_setup = [&](const char* n) { return std::any_of(b.prototype.setup.begin(), b.prototype.setup.end(), [&](const sm::ScheduledPass& p) { return p.name == n; }); };
        CHECK(in_setup("gen_write"));
        CHECK(in_setup("gen_read"));
    }
    SUBCASE("negative control: the same passes of driver launched generators are in none of them") {
        const TestGen w("m40.t_write", "gen_write", true), r("m40.t_read", "gen_read", true);
        const Built b = build(reg, cfg, hooks_with(cfg, w, r));
        for (const sm::PassNode& p : b.graph.passes) CHECK((p.name != "gen_write" && p.name != "gen_read"));
        const std::vector<std::string> lean = names_of(b.schedule.step_class("lean").passes);
        CHECK(index_of(lean, "gen_write") < 0);
        CHECK(index_of(lean, "gen_read") < 0);
        CHECK(index_of(lean, "X{T}") < 0);
        for (const sm::ScheduledPass& p : b.prototype.setup) CHECK((p.name != "gen_write" && p.name != "gen_read"));
    }
}

TEST_CASE("body.velocity is driver launched: absent from the graph, the step classes and the setup of a body.moving model") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD2Q9, "streaming.inplace", WallMode::one_step, {"boundary.moving_wall", "body.moving"}, {Flavour::lean, Flavour::writing});
    const auto fe = make_front_end(cfg);
    const AssemblerHooks h = production_hooks(*fe);
    REQUIRE(static_cast<bool>(h.passes));
    const PassGenerator* g = h.passes("body.velocity");
    REQUIRE(g != nullptr);
    [](const auto* gg) {
        if constexpr (requires { gg->driver_launched(); }) {
            CHECK(gg->driver_launched());
        } else {
            FAIL("PassGenerator has no driver_launched()");
        }
    }(g);

    const ProgramAccess access = program_access(reg, cfg, h);
    REQUIRE(std::any_of(access.passes.begin(), access.passes.end(), [](const PassAccess& p) { return p.name == "body_velocity"; }));
    const sm::ProgramGraph graph = sm::program_graph(reg, cfg, access);
    for (const sm::PassNode& p : graph.passes) CHECK(p.name != "body_velocity");
    const sm::Schedule s = sm::make_schedule(graph);
    for (const char* cls : {"lean", "writing"})
        for (const std::string& n : names_of(s.step_class(cls).passes)) CHECK(n != "body_velocity");
    const sm::Schedule proto = sm::prototype_schedule(assemble_with(reg, cfg, h), resolve(reg, cfg), cfg);
    for (const sm::ScheduledPass& p : proto.setup) CHECK(p.name != "body_velocity");
}
