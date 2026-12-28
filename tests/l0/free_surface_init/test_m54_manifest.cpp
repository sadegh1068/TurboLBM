#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

std::filesystem::path modules_root() { return std::filesystem::path(TURBOLBM_SOURCE_DIR) / "modules"; }

const ModuleRegistry& registry() {
    static ModuleRegistry reg = [] {
        ModuleRegistry r;
        r.load_tree(modules_root());
        return r;
    }();
    return reg;
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }
bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

const ParamDecl* param_of(const Module& m, const std::string& name) {
    for (const ParamDecl& p : m.params)
        if (p.name == name) return &p;
    return nullptr;
}
const FieldDecl* field_of(const Module& m, const std::string& name) {
    for (const FieldDecl& f : m.fields)
        if (f.name == name) return &f;
    return nullptr;
}
const BitGroupDecl* group_of(const Module& m, const std::string& name) {
    for (const BitGroupDecl& g : m.celltypes)
        if (g.name == name) return &g;
    return nullptr;
}

ModelConfig base_config(const char* lattice, bool free_surface, bool curvature = false) {
    ModelConfig cfg;
    cfg.modules = {std::string("lattice.") + lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    if (free_surface) cfg.modules.push_back("free_surface");
    if (curvature) cfg.modules.push_back("free_surface.curvature");
    cfg.storage["f"] = Elem::f32;
    cfg.flavours = {Flavour::lean, Flavour::writing};
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = ParamValue{{1.7}, false};
    return cfg;
}

ModelRegistry registry_of(const ModelConfig& cfg) { return build_registry(resolve(registry(), cfg), cfg); }

ProgramSource assemble(const ModelConfig& cfg) {
    const auto fe = make_front_end(cfg);
    AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    hooks.passes = [](std::string_view n) -> const PassGenerator* { return n == "free_surface.kappa" ? &fs_kappa_pass_generator() : nullptr; };
    hooks.front = fe.get();
    return assemble_with(registry(), cfg, hooks);
}

}

TEST_CASE("manifest: group phase (2 bits: none, F, I, G; G not updated, nothing wall-like) and group mark (2 bits: none, up, down, new)") {
    const Module* m = registry().find("free_surface");
    REQUIRE(m != nullptr);
    const BitGroupDecl* phase = group_of(*m, "phase");
    const BitGroupDecl* mark = group_of(*m, "mark");
    REQUIRE(phase != nullptr);
    REQUIRE(mark != nullptr);
    CHECK(m->celltypes.size() == 2);
    CHECK(phase->width == 2);
    CHECK(phase->values == std::vector<std::string>{"none", "F", "I", "G"});
    CHECK(phase->not_updated == std::vector<std::string>{"G"});
    CHECK(phase->wall_like.empty());
    CHECK_FALSE(phase->rule.has_value());
    CHECK(mark->width == 2);
    CHECK(mark->values == std::vector<std::string>{"none", "up", "down", "new"});
    CHECK(mark->not_updated.empty());
    CHECK(mark->wall_like.empty());
}

TEST_CASE("allocation: the allocator places phase and mark, 4 bits more than without the module, the field becomes u16, only gas is skipped") {
    for (const char* lattice : {"d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        const ModelRegistry plain = registry_of(base_config(lattice, false));
        const ModelRegistry fs = registry_of(base_config(lattice, true));
        const BitGroup* phase = fs.celltypes.find("phase");
        const BitGroup* mark = fs.celltypes.find("mark");
        REQUIRE(phase != nullptr);
        REQUIRE(mark != nullptr);
        CHECK(phase->width == 2);
        CHECK(mark->width == 2);
        CHECK(phase->module == "free_surface");
        CHECK(fs.celltypes.bits_used() == plain.celltypes.bits_used() + 4);
        CHECK(fs.celltypes.bits_used() > 8);
        CHECK(fs.celltypes.elem() == Elem::u16);
        std::uint32_t seen = 0;
        for (const BitGroup& g : fs.celltypes.groups()) {
            CHECK((seen & g.mask()) == 0u);
            seen |= g.mask();
        }
        CHECK(phase->code("none") == 0u);
        CHECK(phase->code("F") == (1u << phase->offset));
        CHECK(phase->code("I") == (2u << phase->offset));
        CHECK(phase->code("G") == (3u << phase->offset));
        CHECK(mark->code("new") == (3u << mark->offset));
        CHECK(fs.celltypes.find("kind") != nullptr);
        CHECK(fs.celltypes.find("wall_adjacent") != nullptr);
        REQUIRE(fs.kinds.size() == 1);
        const auto has_cond = [](const std::vector<CellCondition>& v, const char* g, const char* val) {
            return std::any_of(v.begin(), v.end(), [&](const CellCondition& c) { return c.group == g && c.value == val; });
        };
        CHECK(has_cond(fs.kinds[0].skipped, "phase", "G"));
        CHECK_FALSE(has_cond(fs.kinds[0].skipped, "phase", "F"));
        CHECK_FALSE(has_cond(fs.kinds[0].skipped, "phase", "I"));
        CHECK_FALSE(has_cond(fs.kinds[0].skipped, "mark", "up"));
        for (const CellCondition& c : fs.kinds[0].wall_like) {
            CHECK(c.group != "phase");
            CHECK(c.group != "mark");
        }
    }
}

TEST_CASE("registry: fill_level, mass and excess_mass are f32 scalar mirrored checkpointed fields with the halos of the table") {
    for (const char* lattice : {"d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        const ModelRegistry fs = registry_of(base_config(lattice, true));
        const FieldSpec* phi = fs.fields.find("fill_level");
        const FieldSpec* mass = fs.fields.find("mass");
        const FieldSpec* mex = fs.fields.find("excess_mass");
        REQUIRE(phi != nullptr);
        REQUIRE(mass != nullptr);
        REQUIRE(mex != nullptr);
        for (const FieldSpec* f : {phi, mass, mex}) {
            INFO("field " << f->name);
            CHECK(f->elem == Elem::f32);
            CHECK(f->kind == FieldKind::scalar);
            CHECK(f->components == 1);
            CHECK(f->mirror == Mirror::mirrored);
            CHECK(f->persistence == Persistence::checkpointed);
            CHECK(f->module == "free_surface");
        }
        CHECK(phi->halo == HaloMode::read);
        CHECK(phi->halo_width == 1);
        CHECK(phi->halo_shape == HaloShape::full);
        CHECK(mass->halo == HaloMode::none);
        CHECK(mex->halo == HaloMode::read);
        CHECK(mex->halo_width == 1);
        const HaloShape need = std::string(lattice) == "d3q19" ? HaloShape::faces_edges : HaloShape::full;
        CHECK(static_cast<int>(mex->halo_shape) >= static_cast<int>(need));
        const FieldSpec* rho = fs.fields.find("rho");
        const FieldSpec* u = fs.fields.find("u");
        REQUIRE(rho != nullptr);
        REQUIRE(u != nullptr);
        CHECK(rho->halo == HaloMode::read);
        CHECK(u->halo == HaloMode::read);
        CHECK(rho->halo_width == 1);
        CHECK(static_cast<int>(rho->halo_shape) >= static_cast<int>(need));
    }
    const ModelRegistry plain = registry_of(base_config("d3q19", false));
    CHECK(plain.fields.find("fill_level") == nullptr);
    CHECK(plain.fields.find("mass") == nullptr);
    CHECK(plain.fields.find("excess_mass") == nullptr);
}

TEST_CASE("manifest: parameters sigma, mark_epsilon and velocity_clamp with their types, defaults and ranges") {
    const Module* m = registry().find("free_surface");
    REQUIRE(m != nullptr);
    const ParamDecl* sigma = param_of(*m, "sigma");
    const ParamDecl* eps = param_of(*m, "mark_epsilon");
    const ParamDecl* clamp = param_of(*m, "velocity_clamp");
    REQUIRE(sigma != nullptr);
    REQUIRE(eps != nullptr);
    REQUIRE(clamp != nullptr);
    for (const ParamDecl* p : {sigma, eps, clamp}) {
        CHECK(p->type == ParamType::f32);
        CHECK(p->len == 1);
        REQUIRE(p->def.size() == 1);
        REQUIRE(p->range.has_value());
        CHECK_FALSE(p->range_open);
    }
    CHECK(sigma->def[0] == 0.0);
    CHECK((*sigma->range)[0] == 0.0);
    CHECK((*sigma->range)[1] == 0.16666);
    CHECK(eps->def[0] == 0.01);
    CHECK((*eps->range)[0] == 0.0);
    CHECK((*eps->range)[1] == 0.1);
    CHECK(static_cast<float>(clamp->def[0]) == 0.57735027f);
    CHECK((*clamp->range)[0] == 0.01);
    CHECK((*clamp->range)[1] == 1000.0);
    CHECK(range_violation(*sigma, 0.1667) != nullptr);
    CHECK(range_violation(*sigma, 1.0 / 6.0) != nullptr);
    CHECK(range_violation(*sigma, -1e-9) != nullptr);
    CHECK(range_violation(*sigma, 0.16666) == nullptr);
    CHECK(range_violation(*sigma, 0.0) == nullptr);
    CHECK(range_violation(*eps, 0.11) != nullptr);
    CHECK(range_violation(*clamp, 0.005) != nullptr);
    CHECK(range_violation(*clamp, 1001.0) != nullptr);
}

TEST_CASE("assembly: sigma = 0.1667 is refused naming module and parameter, 0.16666 and 0 assemble (folded or not)") {
    for (const bool fold : {false, true}) {
        INFO("fold " << fold);
        ModelConfig bad = base_config("d3q19", true);
        bad.params["sigma"] = ParamValue{{0.1667}, fold};
        try {
            static_cast<void>(assemble(bad));
            FAIL("sigma = 0.1667 was accepted");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_MANIFEST));
            CHECK(e.module() == "free_surface");
            CHECK(contains(e.what(), "sigma"));
        }
        for (const double s : {0.16666, 0.0}) {
            ModelConfig ok = base_config("d3q19", true);
            ok.params["sigma"] = ParamValue{{s}, fold};
            CHECK_NOTHROW(static_cast<void>(assemble(ok)));
        }
    }
}

TEST_CASE("conflicts: moving walls, moving bodies and the pressure boundary are refused with the free-surface module, each naming both modules") {
    const Module* m = registry().find("free_surface");
    REQUIRE(m != nullptr);
    for (const char* other : {"boundary.pressure", "body.moving", "boundary.moving_wall"}) {
        INFO("with " << other);
        CHECK(has(m->conflicts, other));
        ModelConfig cfg = base_config("d3q19", true);
        cfg.modules.push_back(other);
        if (std::string(other) == "body.moving") cfg.modules.insert(cfg.modules.end() - 1, "boundary.moving_wall");
        try {
            static_cast<void>(resolve(registry(), cfg));
            FAIL("the combination was accepted");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_CONFLICT));
            CHECK(contains(e.what(), "free_surface"));
            CHECK((contains(e.what(), other) || contains(e.what(), "boundary.moving_wall")));
        }
    }
    ModelConfig plain = base_config("d3q19", false);
    plain.modules.push_back("boundary.moving_wall");
    CHECK_NOTHROW(static_cast<void>(resolve(registry(), plain)));
    ModelConfig allowed = base_config("d3q19", true);
    allowed.modules.push_back("boundary.equilibrium");
    CHECK_NOTHROW(static_cast<void>(resolve(registry(), allowed)));
}

TEST_CASE("requires: the module needs in-place streaming and the wall mode one_step, the mode implicit is refused at assembly") {
    const Module* m = registry().find("free_surface");
    REQUIRE(m != nullptr);
    CHECK(has(m->requires_, "streaming.inplace"));
    CHECK(has(m->requires_, "one_step:f"));

    for (const char* lattice : {"d3q15", "d3q19", "d3q27"}) {
        ModelConfig ok = base_config(lattice, true);
        ok.wall = WallMode::one_step;
        CHECK_NOTHROW(static_cast<void>(resolve(registry(), ok)));
    }

    ModelConfig implicit = base_config("d3q19", true);
    implicit.wall = WallMode::implicit;
    try {
        static_cast<void>(resolve(registry(), implicit));
        FAIL("wall mode implicit was accepted");
    } catch (const AssemblyError& e) {
        const std::string what = e.what();
        CHECK(contains(what, "free_surface"));
        CHECK((contains(what, "one_step") || contains(what, "FS-37")));
    }
    ModelConfig two = base_config("d3q19", true);
    two.modules[1] = "streaming.two_array";
    CHECK_THROWS_AS(static_cast<void>(resolve(registry(), two)), AssemblyError);
}

TEST_CASE("curvature module: the optional module declares the transient field curvature (f32 scalar, scratch, halo none), allocated only when it is enabled") {
    const Module* c = registry().find("free_surface.curvature");
    REQUIRE(c != nullptr);
    const FieldDecl* f = field_of(*c, "curvature");
    REQUIRE(f != nullptr);
    CHECK(c->fields.size() == 1);
    CHECK(f->element == Elem::f32);
    CHECK(f->kind == FieldKind::scalar);
    CHECK(f->persistence == Persistence::scratch);
    CHECK(f->halo == HaloMode::none);
    CHECK(has(c->requires_, "free_surface"));

    const ModelRegistry without = registry_of(base_config("d3q19", true, false));
    CHECK(without.fields.find("curvature") == nullptr);
    const ModelRegistry with = registry_of(base_config("d3q19", true, true));
    const FieldSpec* spec = with.fields.find("curvature");
    REQUIRE(spec != nullptr);
    CHECK(spec->elem == Elem::f32);
    CHECK(spec->persistence == Persistence::scratch);
    CHECK(spec->halo == HaloMode::none);
    ModelConfig alone = base_config("d3q19", false, true);
    CHECK_THROWS_AS(static_cast<void>(resolve(registry(), alone)), AssemblyError);
}

TEST_CASE("assembly: the configuration with the module assembles and the fused kernels carry the phase test of a skipped cell") {
    for (const char* lattice : {"d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        const ProgramSource ps = assemble(base_config(lattice, true));
        std::vector<std::string> names;
        for (const KernelInfo& k : ps.kernels) names.push_back(k.name);
        CHECK(has(names, "fused_main_lean"));
        CHECK(has(names, "fused_main_writing"));
        CHECK(contains(ps.text, "CT_MASK_phase"));
    }
}
