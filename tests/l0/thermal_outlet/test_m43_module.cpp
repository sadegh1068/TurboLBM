#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/modules/errors.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

ModelConfig config(bool d3, bool pressure, bool thermal_module, bool outlet) {
    ModelConfig c;
    c.modules = {d3 ? "lattice.d3q19" : "lattice.d2q9", "streaming.inplace", "boundary.wall", "boundary.equilibrium", "collision.srt", "force.uniform"};
    if (pressure) c.modules.push_back("boundary.pressure");
    if (thermal_module) c.modules.push_back(d3 ? "thermal.d3q7" : "thermal.d2q5");
    if (outlet) c.modules.push_back("thermal.outlet");
    c.modules.push_back("output.fields");
    c.storage["f"] = Elem::f32;
    if (thermal_module) c.storage["g"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.f16s = F16sVariant::software;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{d3 ? std::array<std::uint32_t, 3>{10, 6, 6} : std::array<std::uint32_t, 3>{10, 6, 1}, {false, false, false}, 0};
    c.derived_outputs = thermal_module ? std::vector<std::string>{"rho", "u", "T"} : std::vector<std::string>{"rho", "u"};
    c.params["omega"] = ParamValue{{1.5}, false};
    c.params["body_force"] = ParamValue{{0.0, 0.0, 0.0}, false};
    if (thermal_module) {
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
bool mentions(const std::vector<Access>& v, const std::string& name) {
    return std::any_of(v.begin(), v.end(), [&](const Access& a) { return a.text.find(name) != std::string::npos; });
}
bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

std::string assembly_error(const ModuleRegistry& reg, const ModelConfig& cfg) {
    try {
        (void)assemble(reg, cfg);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}

TEST_CASE("the module thermal.outlet: requirements, the field thermal_outlet_T, the use of outlet_u_prev") {
    const ModuleRegistry reg = load();
    const Module* m = reg.find("thermal.outlet");
    REQUIRE(m != nullptr);
    CHECK(has(m->requires_, "thermal"));
    CHECK(has(m->requires_, "boundary.pressure"));
    REQUIRE(m->fields.size() == 1);
    const FieldDecl& f = m->fields[0];
    CHECK(f.name == "thermal_outlet_T");
    CHECK((f.element == Elem::f32));
    CHECK((f.kind == FieldKind::sparse));
    CHECK(f.components == 1);
    CHECK((f.halo == HaloMode::none));
    CHECK((f.persistence == Persistence::checkpointed));
    CHECK(f.initial == "T");
    REQUIRE(f.entries.has_value());
    CHECK(f.entries->cls == "kind:fluid");
    CHECK(f.entries->near == "kind:pressure");
    CHECK_FALSE(f.entries->user);
    CHECK_FALSE(f.entries->stencil.empty());
    if (f.entries->stencil != "lattice(g)") MESSAGE("entries stencil is '" << f.entries->stencil << "', not lattice(g) (fallback: record a finding)");
    bool uses_u_prev = false;
    for (const UseDecl& u : m->uses)
        if (u.field == "outlet_u_prev") {
            uses_u_prev = true;
            CHECK(u.where == "own");
            CHECK(std::find(u.classes.begin(), u.classes.end(), "kind:fluid") != u.classes.end());
        }
    CHECK(uses_u_prev);
}

TEST_CASE("the fragments: outlet_incoming (all flavours, before the moving adiabatic fragment) and outlet_observe (lean and writing only)") {
    const ModuleRegistry reg = load();
    const Module* m = reg.find("thermal.outlet");
    REQUIRE(m != nullptr);
    const std::string fault_when = "test_fault:thermal_outlet_moments_write";
    std::size_t active_without_fault = 0;
    for (const FragmentDecl& f : m->fragments) active_without_fault += (f.when != fault_when) ? 1 : 0;
    CHECK(active_without_fault == 2);
    CHECK(m->fragments.size() <= 3);
    const FragmentDecl* in = find_fragment(*m, "outlet_incoming");
    const FragmentDecl* ob = nullptr;
    for (const FragmentDecl& f : m->fragments)
        if (f.id.find("outlet_observe") != std::string::npos && f.when != fault_when) ob = &f;
    REQUIRE(in != nullptr);
    REQUIRE(ob != nullptr);
    CHECK((in->stage == Stage::incoming));
    CHECK(in->set == "g");
    CHECK(in->flavours.all());
    bool before_moving = false;
    for (const std::string& b : in->before) before_moving = before_moving || b.find("thermal_moving_adiabatic") != std::string::npos;
    CHECK(before_moving);
    CHECK(mentions(in->reads, "thermal_outlet_T"));
    CHECK(mentions(in->reads, "outlet_u_prev"));
    CHECK(mentions(in->reads, "celltype"));
    CHECK(mentions(in->writes, "g.pop"));
    CHECK_FALSE(mentions(in->writes, "thermal_outlet_T"));

    CHECK((ob->stage == Stage::observe));
    CHECK(ob->set == "g");
    CHECK(ob->flavours.test(static_cast<std::size_t>(Flavour::lean)));
    CHECK(ob->flavours.test(static_cast<std::size_t>(Flavour::writing)));
    CHECK_FALSE(ob->flavours.test(static_cast<std::size_t>(Flavour::moments_only)));
    CHECK(mentions(ob->writes, "thermal_outlet_T"));
}

TEST_CASE("thermal.outlet requires thermal and boundary.pressure; with both the registry has thermal_outlet_T, without the module it has not") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const std::string no_pressure = assembly_error(reg, config(d3, false, true, true));
        INFO("without boundary.pressure: " << no_pressure);
        CHECK(no_pressure.find("thermal.outlet") != std::string::npos);
        CHECK(no_pressure.find("boundary.pressure") != std::string::npos);
        const std::string no_thermal = assembly_error(reg, config(d3, true, false, true));
        INFO("without the thermal module: " << no_thermal);
        CHECK(no_thermal.find("thermal.outlet") != std::string::npos);
        CHECK(no_thermal.find("thermal") != std::string::npos);
        const ModelConfig with = config(d3, true, true, true);
        CHECK(assembly_error(reg, with) == "");
        const ModelRegistry r = build_registry(resolve(reg, with), with);
        const FieldSpec* spec = r.fields.find("thermal_outlet_T");
        REQUIRE(spec != nullptr);
        CHECK((spec->kind == FieldKind::sparse));
        CHECK(spec->components == 1);
        CHECK(spec->module == "thermal.outlet");
        const ModelConfig without = config(d3, true, true, false);
        CHECK(assembly_error(reg, without) == "");
        CHECK(build_registry(resolve(reg, without), without).fields.find("thermal_outlet_T") == nullptr);
    }
}

TEST_CASE("test_faults: an unknown fault name is refused and named; the known ones are accepted") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        ModelConfig bad = config(d3, true, true, true);
        bad.test_faults = {"no_such_fault_xyzzy"};
        const std::string msg = assembly_error(reg, bad);
        INFO("message: " << msg);
        CHECK(msg.find("no_such_fault_xyzzy") != std::string::npos);
        CHECK_THROWS_AS((void)resolve(reg, bad), std::exception);
        for (const char* known : {"thermal_odd_wall_term", "thermal_plain_moving_adiabatic"}) {
            ModelConfig ok = config(d3, true, true, true);
            ok.test_faults = {known};
            CHECK(assembly_error(reg, ok) == "");
        }
        CHECK(assembly_error(reg, config(d3, true, true, true)) == "");
    }
}

TEST_CASE("the fault thermal_outlet_moments_write puts the observe fragment into moments-only and the assembler refuses it, naming thermal_outlet_T") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        ModelConfig with_moments = config(d3, true, true, true);
        with_moments.flavours = {Flavour::lean, Flavour::writing, Flavour::moments_only};
        CHECK(assembly_error(reg, with_moments) == "");
        ModelConfig faulty = with_moments;
        faulty.test_faults = {"thermal_outlet_moments_write"};
        const std::string msg = assembly_error(reg, faulty);
        INFO("message: " << msg);
        CHECK(msg.find("thermal_outlet_T") != std::string::npos);
        CHECK(msg.find("moments-only") != std::string::npos);
        ModelConfig no_moments = config(d3, true, true, true);
        no_moments.test_faults = {"thermal_outlet_moments_write"};
        CHECK(assembly_error(reg, no_moments) == "");
    }
}

TEST_CASE("test_faults: a fault named by a module that is not enabled is refused (E_UNKNOWN_NAME), and accepted when the module is enabled") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        ModelConfig without = config(d3, true, true, false);
        without.test_faults = {"thermal_outlet_moments_write"};
        bool thrown = false;
        std::string msg;
        bool right_code = false;
        try {
            (void)assemble(reg, without);
        } catch (const turbolbm::model::AssemblyError& e) {
            thrown = true;
            msg = e.what();
            right_code = e.code() == ErrorCode::E_UNKNOWN_NAME;
        } catch (const std::exception& e) {
            thrown = true;
            msg = e.what();
        }
        INFO("message: " << msg);
        CHECK(thrown);
        CHECK(right_code);
        CHECK(msg.find("thermal_outlet_moments_write") != std::string::npos);
        ModelConfig with = config(d3, true, true, true);
        with.test_faults = {"thermal_outlet_moments_write"};
        CHECK(assembly_error(reg, with) == "");
    }
}

TEST_CASE("outlet_observe_fault.clh is byte-identical to outlet_observe.clh") {
    const auto slurp = [](const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        REQUIRE(in.good());
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const std::filesystem::path dir = turbolbm_m08::modules_root() / "thermal" / "outlet";
    const std::string a = slurp(dir / "outlet_observe.clh"), b = slurp(dir / "outlet_observe_fault.clh");
    CHECK(!a.empty());
    CHECK(a == b);
}
