#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <variant>
#include <vector>

#include "../modules_core/modules_root.hpp"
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

const ParamDecl* param(const Module& m, const std::string& name) {
    for (const ParamDecl& p : m.params)
        if (p.name == name) return &p;
    return nullptr;
}

template <class S>
bool reference_is_param(const S& s, const std::string& name) {
    if constexpr (requires { std::get<std::string>(s.reference); }) {
        return std::holds_alternative<std::string>(s.reference) && std::get<std::string>(s.reference) == name;
    } else {
        (void)s;
        (void)name;
        return false;
    }
}

ModelConfig config(const char* hydro, const char* thermal_module, const char* streaming) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + hydro, streaming, "boundary.wall", "collision.srt", "force.uniform"};
    if (thermal_module != nullptr) c.modules.push_back(thermal_module);
    c.modules.push_back("output.fields");
    c.storage["f"] = Elem::f32;
    if (thermal_module != nullptr) c.storage["g"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    return c;
}

ModelRegistry registry_of(const ModuleRegistry& reg, const ModelConfig& cfg) { return build_registry(resolve(reg, cfg), cfg); }

}

TEST_CASE("the thermal modules declare the set g with its lattice, element and shifting reference") {
    const ModuleRegistry reg = load();
    struct Row { const char* module; const char* lattice; };
    for (const Row& row : {Row{"thermal.d3q7", "d3q7"}, Row{"thermal.d2q5", "d2q5"}}) {
        INFO("module " << row.module);
        const Module* m = reg.find(row.module);
        REQUIRE(m != nullptr);
        CHECK(std::find(m->provides.begin(), m->provides.end(), "thermal") != m->provides.end());
        CHECK(std::find(m->provides.begin(), m->provides.end(), "force:f") != m->provides.end());
        REQUIRE(m->sets.size() == 1);
        CHECK(m->sets[0].name == "g");
        CHECK(m->sets[0].lattice == row.lattice);
        CHECK((m->sets[0].elem == Elem::f32));
        CHECK(reference_is_param(m->sets[0], "P.T_ref"));
    }
}

TEST_CASE("the parameters: tau_T open range (0.5, inf) with its warn range, beta, gravity, T0, T_ref") {
    const ModuleRegistry reg = load();
    for (const char* name : {"thermal.d3q7", "thermal.d2q5"}) {
        INFO("module " << name);
        const Module* m = reg.find(name);
        REQUIRE(m != nullptr);
        const ParamDecl* tau = param(*m, "tau_T");
        REQUIRE(tau != nullptr);
        CHECK((tau->type == ParamType::f32));
        REQUIRE(tau->range.has_value());
        CHECK((*tau->range)[0] == 0.5);
        CHECK(((*tau->range)[1] == std::numeric_limits<double>::infinity() || (*tau->range)[1] >= 1e30));
        CHECK(tau->range_open);
        CHECK(range_violation(*tau, 0.5) != nullptr);
        CHECK(range_violation(*tau, 0.4) != nullptr);
        CHECK(range_violation(*tau, 0.500001) == nullptr);
        REQUIRE(tau->warn_range.has_value());
        CHECK((*tau->warn_range)[0] == doctest::Approx(0.51));
        CHECK((*tau->warn_range)[1] == doctest::Approx(2.0));
        CHECK(tau->warn_requirement == "EXT-18");
        const ParamDecl* beta = param(*m, "beta");
        REQUIRE(beta != nullptr);
        CHECK((beta->type == ParamType::f32));
        const ParamDecl* g = param(*m, "gravity");
        REQUIRE(g != nullptr);
        CHECK((g->type == ParamType::vec3));
        const ParamDecl* t0 = param(*m, "T0");
        REQUIRE(t0 != nullptr);
        CHECK((t0->type == ParamType::f32));
        REQUIRE(t0->def.size() == 1);
        CHECK(t0->def[0] == 1.0);
        const ParamDecl* tref = param(*m, "T_ref");
        REQUIRE(tref != nullptr);
        CHECK((tref->type == ParamType::f32));
        REQUIRE(tref->def.size() == 1);
        CHECK(tref->def[0] == 1.0);
    }
}

TEST_CASE("the thermal module requests exactly one cell-type group: thermal_kind, 2 bits, adiabatic, fixed, conjugate, unused") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        const ModelRegistry r = registry_of(reg, config(d3 ? "d3q19" : "d2q9", d3 ? "thermal.d3q7" : "thermal.d2q5", "streaming.inplace"));
        const BitGroup* tk = r.celltypes.find("thermal_kind");
        REQUIRE(tk != nullptr);
        CHECK(tk->width == 2);
        CHECK(tk->values == std::vector<std::string>{"adiabatic", "fixed", "conjugate", "unused"});
        CHECK(tk->code("adiabatic") == 0);
        CHECK(tk->module == (d3 ? "thermal.d3q7" : "thermal.d2q5"));
        std::size_t own = 0;
        for (const BitGroup& g : r.celltypes.groups()) own += g.module == tk->module ? 1u : 0u;
        CHECK(own == 1);
        CHECK(r.celltypes.find("wall_adjacent") != nullptr);
    }
}

TEST_CASE("the population field g (one buffer in place, two copies for the reference) and the field T") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const char* hydro = d3 ? "d3q19" : "d2q9";
        const char* module = d3 ? "thermal.d3q7" : "thermal.d2q5";
        const ModelRegistry inplace = registry_of(reg, config(hydro, module, "streaming.inplace"));
        const FieldSpec* g = inplace.fields.find("g");
        REQUIRE(g != nullptr);
        CHECK((g->kind == FieldKind::ddf));
        CHECK((g->elem == Elem::f32));
        CHECK(g->copies == 1);
        const ModelRegistry two = registry_of(reg, config(hydro, module, "streaming.two_array"));
        const FieldSpec* g2 = two.fields.find("g");
        REQUIRE(g2 != nullptr);
        CHECK(g2->copies == 2);
        const FieldSpec* T = inplace.fields.find("T");
        REQUIRE(T != nullptr);
        CHECK((T->kind == FieldKind::scalar));
        CHECK((T->elem == Elem::f32));
        CHECK((T->mirror == Mirror::mirrored));
        CHECK((T->halo == HaloMode::read));
        CHECK(inplace.fields.find("f") != nullptr);
    }
}

TEST_CASE("a model without the thermal module has no thermal set, field or cell-type group") {
    const ModuleRegistry reg = load();
    const ModelRegistry r = registry_of(reg, config("d3q19", nullptr, "streaming.inplace"));
    CHECK(r.fields.find("g") == nullptr);
    CHECK(r.fields.find("T") == nullptr);
    CHECK(r.celltypes.find("thermal_kind") == nullptr);
    CHECK(r.fields.find("f") != nullptr);
}
