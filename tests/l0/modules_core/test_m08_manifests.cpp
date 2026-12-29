#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "modules_root.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

std::filesystem::path modules_dir() { return turbolbm_m08::modules_root(); }

ModuleRegistry core_registry() {
    ModuleRegistry reg;
    reg.load_tree(modules_dir());
    return reg;
}

const std::vector<std::string> kAll = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};

std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::string> texts(const std::vector<Access>& v) {
    std::vector<std::string> out;
    for (const Access& a : v) out.push_back(a.text);
    return sorted(out);
}

struct ExpFrag {
    std::string id, stage_name;
    Stage stage;
    std::string set;
    std::optional<std::string> file, when;
    unsigned flavours;
    std::vector<std::string> reads, writes;
};

struct ExpPass {
    std::string name, domain;
    std::vector<std::string> reads, writes;
};

struct ExpModule {
    std::string name;
    std::vector<std::string> requires_, provides;
    std::optional<std::string> generator;
    std::vector<ExpFrag> fragments;
    std::vector<ExpPass> passes;
};

constexpr unsigned kDefaultFlavours = 0b111;
constexpr unsigned kWritingOnly = 0b110;

std::vector<ExpModule> expected_modules() {
    std::vector<ExpModule> m;
    m.push_back({"lattice.d3q19",
                 {},
                 {"moments:f", "velocity:f", "equilibrium:f"},
                 std::nullopt,
                 {{"lattice.d3q19/moments", "moments", Stage::moments, "f", "moments.clh", std::nullopt, kDefaultFlavours, {"f.pop"}, {"f.rho", "f.j"}},
                  {"lattice.d3q19/velocity", "velocity", Stage::velocity, "f", "velocity.clh", "force:f", kDefaultFlavours,
                   {"f.j", "f.rho", "F", "f.prescribed"}, {"f.u"}},
                  {"lattice.d3q19/velocity_noforce", "velocity", Stage::velocity, "f", "velocity_noforce.clh", "!force:f", kDefaultFlavours,
                   {"f.j", "f.rho", "f.prescribed"}, {"f.u"}},
                  {"lattice.d3q19/equilibrium", "equilibrium", Stage::equilibrium, "f", "equilibrium.clh", std::nullopt, kDefaultFlavours,
                   {"f.rho", "f.u"}, {"f.feq"}}},
                 {}});
    m.push_back({"collision.srt",
                 {"equilibrium:f", "velocity:f"},
                 {"collide:f"},
                 std::nullopt,
                 {{"collision.srt/srt_rate", "relaxation", Stage::relaxation, "f", "srt_rate.clh", std::nullopt, kDefaultFlavours, {"P.omega"}, {"f.omega"}},
                  {"collision.srt/srt_collide", "collide", Stage::collide, "f", "srt_collide.clh", "force:f", kDefaultFlavours,
                   {"f.pop", "f.feq", "f.u", "F", "f.omega"}, {"f.pop"}},
                  {"collision.srt/srt_collide_noforce", "collide", Stage::collide, "f", "srt_collide_noforce.clh", "!force:f", kDefaultFlavours,
                   {"f.pop", "f.feq", "f.omega"}, {"f.pop"}}},
                 {}});
    m.push_back({"force.uniform",
                 {},
                 {"force:f"},
                 std::nullopt,
                 {{"force.uniform/uniform_force", "force", Stage::force, "", "uniform_force.clh", std::nullopt, kDefaultFlavours, {"P.body_force"}, {"F"}}},
                 {}});
    m.push_back({"boundary.wall",
                 {},
                 {"guard:f"},
                 std::nullopt,
                 {{"boundary.wall/wall_guard", "guard", Stage::guard, "f", "wall_guard.clh", std::nullopt, kDefaultFlavours, {"celltype"}, {"f.update"}}},
                 {}});
    m.push_back({"streaming.inplace",
                 {},
                 {"load:f", "store:f"},
                 "streaming.inplace",
                 {{"streaming.inplace/load.f", "load", Stage::load, "f", std::nullopt, std::nullopt, kDefaultFlavours, {}, {"f.pop"}},
                  {"streaming.inplace/store.f", "store", Stage::store, "f", std::nullopt, std::nullopt, kDefaultFlavours, {"f.pop"}, {}}},
                 {{"wall_adjacent_tag", "cells", {"celltype"}, {"celltype:wall_adjacent"}},
                  {"prepare", "cells", {"celltype", "rho", "u"}, {"u"}},
                  {"init", "cells", {"celltype", "rho", "u"}, {"f"}}}});
    m.push_back({"output.fields",
                 {"velocity:f"},
                 {},
                 "field_write",
                 {{"output.fields/observe.f", "observe", Stage::observe, "f", std::nullopt, std::nullopt, kWritingOnly, {"f.rho", "f.u", "f.prescribed"}, {"rho", "u"}}},
                 {}});
    return m;
}

std::vector<std::string> norm_lines(const std::string& t) {
    std::vector<std::string> out;
    std::size_t b = 0;
    while (b <= t.size()) {
        std::size_t e = t.find('\n', b);
        if (e == std::string::npos) e = t.size();
        std::string l = t.substr(b, e - b);
        const auto first = l.find_first_not_of(" \t\r");
        if (first != std::string::npos) {
            const auto last = l.find_last_not_of(" \t\r");
            out.push_back(l.substr(first, last - first + 1));
        }
        b = e + 1;
    }
    return out;
}

const std::string& frag_text(const ModuleRegistry& reg, const char* module, const char* file) {
    const Module* m = reg.find(module);
    REQUIRE_MESSAGE(m != nullptr, "module " << module << " is not in modules/");
    const auto it = m->fragment_text.find(file);
    REQUIRE_MESSAGE(it != m->fragment_text.end(), module << ": no fragment text " << file);
    return it->second;
}

std::vector<std::string> ids(const std::vector<const FragmentDecl*>& v) {
    std::vector<std::string> out;
    for (const FragmentDecl* f : v) out.push_back(f->id);
    return out;
}

}

TEST_CASE("A1 manifests parse: the six core modules equal the tables") {
    ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(modules_dir()));
    std::vector<std::string> tree_modules = {"lattice.d3q19", "lattice.d2q9", "lattice.d3q15", "lattice.d3q27", "streaming.inplace", "streaming.two_array", "boundary.wall", "collision.srt", "force.uniform", "force.static", "output.fields", "collision.trt", "subgrid.smagorinsky", "subgrid.nu_t", "collision.mrt.d2q9", "collision.mrt.d3q15", "collision.mrt.d3q19"};
    for (const char* extra : {"boundary.equilibrium", "boundary.moving_wall", "boundary.wall_density_local"}) tree_modules.push_back(extra);
    tree_modules.push_back("observe.sums");
    tree_modules.push_back("boundary.pressure");
    tree_modules.push_back("observe.health");
    for (const char* extra : {"observe.force", "observe.body_ids"}) tree_modules.push_back(extra);
    tree_modules.push_back("body.moving");
    tree_modules.push_back("boundary.open");
    for (const char* extra : {"boundary.wet_face", "boundary.sponge", "boundary.interpolated"}) tree_modules.push_back(extra);
    tree_modules.push_back("boundary.wall_function");
    tree_modules.push_back("subgrid.wale");
    for (const char* extra : {"collision.rr", "collision.hrr"}) tree_modules.push_back(extra);
    tree_modules.push_back("collision.cumulant");
    tree_modules.push_back("collision.cumulant_d3q19");
    for (const char* extra : {"particles", "particles.two_way"}) tree_modules.push_back(extra);
    for (const char* extra : {"observe.reduce", "observe.probes"}) tree_modules.push_back(extra);
    for (const char* extra : {"free_surface", "free_surface.curvature"}) tree_modules.push_back(extra);
    for (const char* extra : {"thermal.d3q7", "thermal.d2q5", "thermal.outlet"}) tree_modules.push_back(extra);
    for (const char* extra : {"boundary.stg", "force.stg"}) tree_modules.push_back(extra);
    for (const char* extra : {"phasefield.d2q9", "phasefield.d3q19"}) tree_modules.push_back(extra);
    for (const char* extra : {"boundary.pf_equilibrium", "boundary.pf_outflow"}) tree_modules.push_back(extra);
    for (const char* extra : {"collision.srt_projected", "collision.trt_projected"}) tree_modules.push_back(extra);
    tree_modules.push_back("observe.force_wall");
    CHECK(reg.names() == sorted(tree_modules));

    for (const ExpModule& e : expected_modules()) {
        INFO("module " << e.name);
        const Module* m = reg.find(e.name);
        REQUIRE(m != nullptr);
        CHECK(m->name == e.name);
        CHECK(sorted(m->requires_) == sorted(e.requires_));
        CHECK(m->conflicts.empty());
        CHECK(sorted(m->provides) == sorted(e.provides));
        CHECK(m->generator == e.generator);
        CHECK(m->fields.empty());
        CHECK(m->uses.empty());
        CHECK(m->lagrangian.empty());
        CHECK(m->state.empty());

        REQUIRE(m->fragments.size() == e.fragments.size());
        for (const ExpFrag& ef : e.fragments) {
            INFO("fragment " << ef.id);
            const auto it = std::find_if(m->fragments.begin(), m->fragments.end(), [&](const FragmentDecl& f) { return f.id == ef.id; });
            REQUIRE(it != m->fragments.end());
            CHECK(it->stage == ef.stage);
            CHECK(it->set == ef.set);
            CHECK(it->file == ef.file);
            CHECK(it->when == ef.when);
            CHECK(it->flavours.to_ulong() == ef.flavours);
            CHECK(it->after.empty());
            CHECK(it->before.empty());
            CHECK(texts(it->reads) == sorted(ef.reads));
            CHECK(texts(it->writes) == sorted(ef.writes));
            if (ef.file) {
                const auto t = m->fragment_text.find(*ef.file);
                REQUIRE(t != m->fragment_text.end());
                CHECK_FALSE(norm_lines(t->second).empty());
            }
        }

        REQUIRE(m->passes.size() == e.passes.size());
        for (const ExpPass& ep : e.passes) {
            INFO("pass " << ep.name);
            const auto it = std::find_if(m->passes.begin(), m->passes.end(), [&](const PassDecl& p) { return p.name == ep.name; });
            REQUIRE(it != m->passes.end());
            CHECK(it->domain == ep.domain);
            CHECK_FALSE(it->file.has_value());
            CHECK(texts(it->reads) == sorted(ep.reads));
            CHECK(texts(it->writes) == sorted(ep.writes));
        }
    }

    SUBCASE("lattice.d3q19: population set f") {
        const Module* m = reg.find("lattice.d3q19");
        REQUIRE(m != nullptr);
        REQUIRE(m->sets.size() == 1);
        CHECK(m->sets[0].name == "f");
        CHECK(m->sets[0].lattice == "d3q19");
        CHECK(m->sets[0].elem == Elem::f32);
        CHECK(std::get<double>(m->sets[0].reference) == 1.0);
        CHECK(m->params.empty());
        CHECK(m->celltypes.empty());
    }
    SUBCASE("collision.srt: parameter omega as A.2, no default") {
        const Module* m = reg.find("collision.srt");
        REQUIRE(m != nullptr);
        REQUIRE(m->params.size() == 1);
        const ParamDecl& p = m->params[0];
        CHECK(p.name == "omega");
        CHECK(p.type == ParamType::f32);
        CHECK(p.len == 1);
        CHECK(p.def.empty());
        REQUIRE(p.range.has_value());
        CHECK((*p.range)[0] == 0.0);
        CHECK((*p.range)[1] == 2.0);
        CHECK(m->sets.empty());
        CHECK(m->celltypes.empty());
    }
    SUBCASE("force.uniform: parameter body_force, vec3, default zero") {
        const Module* m = reg.find("force.uniform");
        REQUIRE(m != nullptr);
        REQUIRE(m->params.size() == 1);
        const ParamDecl& p = m->params[0];
        CHECK(p.name == "body_force");
        CHECK(p.type == ParamType::vec3);
        CHECK(p.len == 3);
        CHECK(p.def == std::vector<double>{0.0, 0.0, 0.0});
        CHECK_FALSE(p.range.has_value());
    }
    SUBCASE("boundary.wall: bit group kind") {
        const Module* m = reg.find("boundary.wall");
        REQUIRE(m != nullptr);
        REQUIRE(m->celltypes.size() == 1);
        const BitGroupDecl& g = m->celltypes[0];
        CHECK(g.name == "kind");
        CHECK(g.width == 3);
        CHECK(g.values == std::vector<std::string>{"fluid", "wall", "moving_wall", "equilibrium", "pressure"});
        const std::vector<std::string> wl = {"wall", "moving_wall", "pressure"};
        CHECK(g.wall_like == wl);
        CHECK(g.not_updated == wl);
    }
    SUBCASE("streaming.inplace: bit group wall_adjacent") {
        const Module* m = reg.find("streaming.inplace");
        REQUIRE(m != nullptr);
        REQUIRE(m->celltypes.size() == 1);
        const BitGroupDecl& g = m->celltypes[0];
        CHECK(g.name == "wall_adjacent");
        CHECK(g.width == 1);
        CHECK(g.values == std::vector<std::string>{"clear", "set"});
        CHECK(g.wall_like.empty());
        CHECK(g.not_updated.empty());
    }
}

TEST_CASE("A3 core module fragment texts are exact") {
    const ModuleRegistry reg = core_registry();
    const auto check = [&](const char* module, const char* file, const std::vector<std::string>& want) {
        INFO(module << "/" << file);
        CHECK(norm_lines(frag_text(reg, module, file)) == want);
    };

    check("collision.srt", "srt_rate.clh", {"f.omega = P.omega;"});
    check("collision.srt", "srt_collide.clh",
          {"const float keep = 1.0f - 0.5f * f.omega;",
           "for (int k = 0; k < Q; k++) {",
           "const float cu = CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2];",
           "const float cF = CX[k] * F[0]   + CY[k] * F[1]   + CZ[k] * F[2];",
           "const float uF = f.u[0] * F[0]  + f.u[1] * F[1]  + f.u[2] * F[2];",
           "const float source = W[k] * (3.0f * (cF - uF) + 9.0f * cu * cF);",
           "f.pop[k] = f.pop[k] - f.omega * (f.pop[k] - f.feq[k]) + keep * source;",
           "}"});
    check("collision.srt", "srt_collide_noforce.clh",
          {"for (int k = 0; k < Q; k++) {",
           "f.pop[k] = f.pop[k] - f.omega * (f.pop[k] - f.feq[k]);",
           "}"});
    check("force.uniform", "uniform_force.clh",
          {"F[0] += P.body_force[0];", "F[1] += P.body_force[1];", "F[2] += P.body_force[2];"});
    check("boundary.wall", "wall_guard.clh", {"if (!f_is_updated(celltype)) f.update = false;"});
    check("lattice.d3q19", "moments.clh",
          {"float s = f.pop[0];",
           "for (int k = 1; k < Q; k++) s = s + f.pop[k];",
           "f.rho = s + 1.0f;",
           "f.j[0] = f.pop[1] - f.pop[2] + f.pop[7] - f.pop[8] + f.pop[9] - f.pop[10] + f.pop[13] - f.pop[14] + f.pop[15] - f.pop[16];",
           "f.j[1] = f.pop[3] - f.pop[4] + f.pop[7] - f.pop[8] + f.pop[11] - f.pop[12] + f.pop[14] - f.pop[13] + f.pop[17] - f.pop[18];",
           "f.j[2] = f.pop[5] - f.pop[6] + f.pop[9] - f.pop[10] + f.pop[11] - f.pop[12] + f.pop[16] - f.pop[15] + f.pop[18] - f.pop[17];"});
    check("lattice.d3q19", "velocity.clh",
          {"if (!f.prescribed) {",
           "f.u[0] = f.j[0] / f.rho + F[0] / (2.0f * f.rho);",
           "f.u[1] = f.j[1] / f.rho + F[1] / (2.0f * f.rho);",
           "f.u[2] = f.j[2] / f.rho + F[2] / (2.0f * f.rho);",
           "}"});
    check("lattice.d3q19", "velocity_noforce.clh",
          {"if (!f.prescribed) {",
           "f.u[0] = f.j[0] / f.rho;",
           "f.u[1] = f.j[1] / f.rho;",
           "f.u[2] = f.j[2] / f.rho;",
           "}"});
    check("lattice.d3q19", "equilibrium.clh",
          {"const float uu = f.u[0] * f.u[0] + f.u[1] * f.u[1] + f.u[2] * f.u[2];",
           "const float C = -3.0f * uu;",
           "const float D0 = f.rho - 1.0f;",
           "for (int k = 0; k < Q; k++) {",
           "const float B = 3.0f * (CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2]);",
           "const float A = W[k] * f.rho;",
           "f.feq[k] = A * (0.5f * (B * B + C) + B) + W[k] * D0;",
           "}"});
}

TEST_CASE("when selection: velocity and collide versions follow force:f") {
    const ModuleRegistry reg = core_registry();

    SUBCASE("all six modules: the force versions only") {
        const ActiveSet a = resolve(reg, kAll);
        CHECK(a.provides("force:f"));
        CHECK(ids(a.fragments(Stage::velocity)) == std::vector<std::string>{"lattice.d3q19/velocity"});
        CHECK(ids(a.fragments(Stage::collide)) == std::vector<std::string>{"collision.srt/srt_collide"});
        CHECK(ids(a.fragments(Stage::force)) == std::vector<std::string>{"force.uniform/uniform_force"});
        CHECK(ids(a.fragments(Stage::moments)) == std::vector<std::string>{"lattice.d3q19/moments"});
        CHECK(ids(a.fragments(Stage::guard)) == std::vector<std::string>{"boundary.wall/wall_guard"});
    }
    SUBCASE("without force.uniform: the _noforce pair only") {
        std::vector<std::string> en = kAll;
        en.erase(std::find(en.begin(), en.end(), "force.uniform"));
        const ActiveSet a = resolve(reg, en);
        CHECK_FALSE(a.provides("force:f"));
        CHECK(ids(a.fragments(Stage::velocity)) == std::vector<std::string>{"lattice.d3q19/velocity_noforce"});
        CHECK(ids(a.fragments(Stage::collide)) == std::vector<std::string>{"collision.srt/srt_collide_noforce"});
        CHECK(a.fragments(Stage::force).empty());
    }
    SUBCASE("collision.srt alone: E_REQUIRES") {
        const std::vector<std::string> en = {"collision.srt"};
        try {
            static_cast<void>(resolve(reg, en));
            FAIL("expected an AssemblyError");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_REQUIRES));
            CHECK(e.module() == "collision.srt");
        }
    }
    SUBCASE("output.fields without velocity:f: E_REQUIRES") {
        const std::vector<std::string> en = {"output.fields"};
        try {
            static_cast<void>(resolve(reg, en));
            FAIL("expected an AssemblyError");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_REQUIRES));
            CHECK(e.module() == "output.fields");
        }
    }
}

TEST_CASE("core registry: cell-type layout, predicates and fields of the six modules") {
    const ModuleRegistry reg = core_registry();
    ModelConfig cfg;
    cfg.modules = kAll;
    cfg.storage["f"] = Elem::f32;
    cfg.streaming["f"] = "streaming.inplace";
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    const ActiveSet active = resolve(reg, cfg.modules);
    const ModelRegistry mr = build_registry(active, cfg);

    const CelltypeLayout& ct = mr.celltypes;
    CHECK(ct.elem() == Elem::u8);
    CHECK(ct.bits_used() == 6);
    const BitGroup* kind = ct.find("kind");
    const BitGroup* user = ct.find("user");
    const BitGroup* tag = ct.find("wall_adjacent");
    REQUIRE(kind != nullptr);
    REQUIRE(user != nullptr);
    REQUIRE(tag != nullptr);
    CHECK(kind->mask() == 0x07u);
    CHECK(user->mask() == 0x18u);
    CHECK(tag->mask() == 0x20u);

    REQUIRE(mr.kinds.size() == 1);
    const SetKinds& sk = mr.kinds[0];
    CHECK(sk.set == "f");
    const auto word = [&](const char* value) { return kind->code(value); };
    for (const char* v : {"wall", "moving_wall", "pressure"}) {
        INFO("kind " << v);
        CHECK(is_wall_like(sk, ct, word(v)));
        CHECK_FALSE(is_updated(sk, ct, word(v)));
    }
    for (const char* v : {"fluid", "equilibrium"}) {
        INFO("kind " << v);
        CHECK_FALSE(is_wall_like(sk, ct, word(v)));
        CHECK(is_updated(sk, ct, word(v)));
    }
    CHECK(is_updated(sk, ct, word("fluid") | tag->mask() | user->mask()));
    CHECK(is_wall_like(sk, ct, word("wall") | tag->mask() | user->mask()));

    const std::vector<std::string> want = {"celltype", "f", "rho", "u"};
    std::vector<std::string> names;
    for (const FieldSpec& f : mr.fields.fields()) names.push_back(f.name);
    CHECK(names == want);
    REQUIRE(mr.fields.find("f") != nullptr);
    CHECK(mr.fields.find("f")->kind == FieldKind::ddf);
    CHECK(mr.fields.find("f")->components == 19);
    CHECK(mr.fields.find("f")->copies == 1);
    REQUIRE(mr.fields.find("rho") != nullptr);
    CHECK(mr.fields.find("rho")->components == 1);
    CHECK(mr.fields.find("rho")->elem == Elem::f32);
    REQUIRE(mr.fields.find("u") != nullptr);
    CHECK(mr.fields.find("u")->components == 3);
    CHECK(mr.fields.find("u")->elem == Elem::f32);
    REQUIRE(mr.fields.find("celltype") != nullptr);
    CHECK(mr.fields.find("celltype")->elem == Elem::u8);
}

namespace {

Module srt_with_default(const std::string& value, const std::filesystem::path& dir) {
    const ModuleRegistry reg = core_registry();
    const Module* shipped = reg.find("collision.srt");
    REQUIRE_MESSAGE(shipped != nullptr, "no collision.srt under " << modules_dir().string());
    const std::filesystem::path found = std::filesystem::path(shipped->manifest).parent_path();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::filesystem::copy(found, dir, std::filesystem::copy_options::recursive);
    std::ifstream in(dir / "module.toml", std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const std::size_t at = text.find("\nrange");
    REQUIRE(at != std::string::npos);
    text.insert(at + 1, "default = " + value + "\n");
    std::ofstream out(dir / "module.toml", std::ios::binary);
    out << text;
    out.close();
    return parse_manifest(dir / "module.toml");
}

}

TEST_CASE("collision.srt omega: open range (0, 2), key range_open = true") {
    const ModuleRegistry reg = core_registry();
    const Module* m = reg.find("collision.srt");
    REQUIRE(m != nullptr);
    const std::string manifest_text = [&] {
        std::ifstream in(m->manifest, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }();
    CHECK(manifest_text.find("range_open = true") != std::string::npos);
    REQUIRE(m->params.size() == 1);
    REQUIRE(m->params[0].range.has_value());
    CHECK((*m->params[0].range)[0] == 0.0);
    CHECK((*m->params[0].range)[1] == 2.0);

    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "turbolbm-m08-srt-range";
    for (const char* bad : {"2.0", "0.0", "2.5", "-0.1"}) {
        INFO("default omega = " << bad);
        try {
            static_cast<void>(srt_with_default(bad, scratch));
            FAIL("expected an AssemblyError");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_MANIFEST));
        }
    }
    for (const char* good : {"1.999", "0.001", "1.0"}) {
        INFO("default omega = " << good);
        const Module mod = srt_with_default(good, scratch);
        REQUIRE(mod.params.size() == 1);
        REQUIRE(mod.params[0].def.size() == 1);
    }
    std::error_code ec;
    std::filesystem::remove_all(scratch, ec);
}
