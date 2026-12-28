#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm::model;
namespace sm = turbolbm::sim;

namespace {

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

ModelConfig config(bool d3, WallMode wall, bool thermal) {
    ModelConfig c;
    c.modules = {d3 ? "lattice.d3q19" : "lattice.d2q9", "streaming.inplace", "boundary.wall", "boundary.moving_wall", "boundary.equilibrium", "collision.srt", "force.uniform"};
    if (thermal) c.modules.push_back(d3 ? "thermal.d3q7" : "thermal.d2q5");
    c.modules.push_back("output.fields");
    c.storage["f"] = Elem::f32;
    if (thermal) c.storage["g"] = Elem::f32;
    c.wall = wall;
    c.f16s = F16sVariant::software;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{d3 ? std::array<std::uint32_t, 3>{8, 6, 4} : std::array<std::uint32_t, 3>{8, 6, 1}, {false, false, false}, 0};
    c.derived_outputs = thermal ? std::vector<std::string>{"rho", "u", "T"} : std::vector<std::string>{"rho", "u"};
    c.params["omega"] = ParamValue{{1.5}, false};
    c.params["body_force"] = ParamValue{{0.0, 0.0, 0.0}, false};
    if (thermal) {
        c.params["tau_T"] = ParamValue{{0.8}, false};
        c.params["beta"] = ParamValue{{0.0}, false};
        c.params["gravity"] = ParamValue{{0.0, 0.0, 0.0}, false};
        c.params["T0"] = ParamValue{{1.0}, false};
        c.params["T_ref"] = ParamValue{{1.0}, false};
    }
    return c;
}

const FragmentDecl* find_fragment(const Module& m, const std::string& stem) {
    for (const FragmentDecl& f : m.fragments)
        if (f.id.find(stem) != std::string::npos) return &f;
    return nullptr;
}
std::size_t position(const Module& m, const FragmentDecl* f) { return static_cast<std::size_t>(f - m.fragments.data()); }

bool mentions(const std::vector<Access>& v, const std::string& name) {
    return std::any_of(v.begin(), v.end(), [&](const Access& a) { return a.text.find(name) != std::string::npos; });
}

bool exchanges(const std::vector<sm::ScheduledPass>& passes, const std::string& field) {
    for (const sm::ScheduledPass& p : passes)
        for (const sm::ExchangePart& e : p.exchange)
            if (e.field == field) return true;
    return false;
}

}

TEST_CASE("the thermal modules declare thermal_fixed and thermal_moving_adiabatic at stage incoming on set g; the moving adiabatic fragment runs after the others") {
    const ModuleRegistry reg = load();
    for (const char* name : {"thermal.d3q7", "thermal.d2q5"}) {
        INFO("module " << name);
        const Module* m = reg.find(name);
        REQUIRE(m != nullptr);
        const FragmentDecl* fixed = find_fragment(*m, "thermal_fixed");
        const FragmentDecl* moving = find_fragment(*m, "thermal_moving_adiabatic");
        REQUIRE(fixed != nullptr);
        REQUIRE(moving != nullptr);
        CHECK((fixed->stage == Stage::incoming));
        CHECK((moving->stage == Stage::incoming));
        CHECK(fixed->set == "g");
        CHECK(moving->set == "g");
        const bool after_fixed = std::find(moving->after.begin(), moving->after.end(), fixed->id) != moving->after.end();
        CHECK((after_fixed || position(*m, moving) > position(*m, fixed)));
        for (const FragmentDecl& f : m->fragments) {
            if (&f == moving || f.stage != Stage::incoming || f.set != "g") continue;
            const bool after_it = std::find(moving->after.begin(), moving->after.end(), f.id) != moving->after.end();
            CHECK((after_it || position(*m, moving) > position(*m, &f)));
            CHECK(std::find(f.after.begin(), f.after.end(), moving->id) == f.after.end());
        }
        CHECK(mentions(fixed->reads, "T"));
        CHECK(mentions(fixed->reads, "celltype"));
        CHECK(mentions(fixed->writes, "g.pop"));
        CHECK(mentions(moving->reads, "u"));
        CHECK(mentions(moving->reads, "celltype"));
        CHECK(mentions(moving->writes, "g.pop"));
        bool neighbour_use = false;
        for (const UseDecl& u : m->uses) {
            if (u.field != "T" || u.where == "own") continue;
            neighbour_use = true;
            CHECK_FALSE(u.classes.empty());
            CHECK(std::find(u.classes.begin(), u.classes.end(), "kind:fluid") == u.classes.end());
        }
        CHECK(neighbour_use);
    }
}

TEST_CASE("reflect = implicit with the thermal module is a configuration error naming its requirement code") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        std::string text;
        try {
            (void)assemble(reg, config(d3, WallMode::implicit, true));
        } catch (const std::exception& e) {
            text = e.what();
        }
        INFO("message: " << text);
        CHECK(text.find("EXT-37") != std::string::npos);
        CHECK_NOTHROW((void)assemble(reg, config(d3, WallMode::one_step, true)));
        CHECK_NOTHROW((void)assemble(reg, config(d3, WallMode::implicit, false)));
    }
}

TEST_CASE("the schedule exchanges T at finalisation and in no step class; a consumer of T at neighbours makes the writing class exchange it") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const ModelConfig cfg = config(d3, WallMode::one_step, true);
        const sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
        CHECK(exchanges(s.setup, "T"));
        for (const sm::StepClass& c : s.steps) {
            INFO("step class " << c.name);
            CHECK_FALSE(exchanges(c.passes, "T"));
        }
        CHECK_FALSE(exchanges(s.moments, "T"));
        const sm::Schedule h = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"T"}});
        bool any = false;
        for (const sm::StepClass& c : h.steps) any = any || exchanges(c.passes, "T");
        CHECK(any);
    }
}
