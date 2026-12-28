#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/gen_particles/capacity.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m17b;

namespace {

struct Attr {
    const char* type;
    std::uint32_t components;
};

const std::map<std::string, Attr>& expected_attributes() {
    static const std::map<std::string, Attr> m{{"index", {"i32", 3}}, {"offset", {"f32", 3}}, {"id", {"u64", 1}}, {"active", {"u8", 1}}, {"kind", {"u8", 1}},
                                               {"force", {"f32", 3}}, {"u_prev", {"f32", 3}}, {"u_prev_valid", {"u8", 1}}};
    return m;
}

constexpr std::uint64_t kBytesPerParticle = 59;

md::ModelConfig config_particles(const std::vector<std::string>& extra, double capacity = 5000.0) {
    md::ModelConfig c = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, extra);
    c.params["capacity"] = md::ParamValue{{capacity}, false};
    return c;
}

std::string stage5_of(const md::ProgramSource& ps) {
    const std::string k = kernel_text(ps, "fused_main_lean");
    const std::size_t a = k.find("/* 5 force */");
    const std::size_t b = k.find("/* 6 velocity */");
    if (a == std::string::npos || b == std::string::npos || b < a) return {};
    return k.substr(a, b - a);
}

template <class F>
std::string refusal(F&& f, turbolbm::ErrorKind* kind = nullptr) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        if (kind != nullptr) *kind = e.kind();
        return e.what();
    }
    return {};
}

}

TEST_CASE("default capacity: max(1024, ceil(1.5 N0 / blocks)) in integer arithmetic, and a declared capacity wins") {
    using turbolbm::model::lagrangian_capacity;
    CHECK(lagrangian_capacity(0, 0, 1) == 1024);
    CHECK(lagrangian_capacity(0, 100, 1) == 1024);
    CHECK(lagrangian_capacity(0, 682, 1) == 1024);
    CHECK(lagrangian_capacity(0, 683, 1) == 1025);
    CHECK(lagrangian_capacity(0, 1000, 1) == 1500);
    CHECK(lagrangian_capacity(0, 1001, 1) == 1502);
    CHECK(lagrangian_capacity(0, 1000000, 4) == 375000);
    CHECK(lagrangian_capacity(0, 1000001, 4) == 375001);
    CHECK(lagrangian_capacity(0, 3, 7) == 1024);
    CHECK(lagrangian_capacity(0, 4000000000ull, 1) == 6000000000ull);
    CHECK(lagrangian_capacity(77, 1000000, 1) == 77);
    CHECK(lagrangian_capacity(5000, 0, 3) == 5000);
}

TEST_CASE("modules/particles: one [[lagrangian]] set `particles` with the attributes, the ghost attributes id, position and force, and the parameters kernel, integrator and capacity") {
    const md::ModuleRegistry reg = registry_with();
    const md::Module* m = reg.find("particles");
    REQUIRE(m != nullptr);
    CHECK(m->requires_.empty());
    REQUIRE(m->lagrangian.size() == 1);
    const auto& set = m->lagrangian[0];
    CHECK(set.name == "particles");
    REQUIRE(set.attributes.size() == expected_attributes().size());
    for (const auto& a : set.attributes) {
        INFO("attribute " << a.name);
        const auto it = expected_attributes().find(a.name);
        REQUIRE(it != expected_attributes().end());
        CHECK(a.type == it->second.type);
        CHECK(a.components == it->second.components);
    }
    std::vector<std::string> ghosts = set.ghost_attributes;
    std::sort(ghosts.begin(), ghosts.end());
    CHECK(ghosts == std::vector<std::string>{"force", "id", "index", "offset"});
    CHECK(set.ghost_reach == 2);
    CHECK(has(set.capacity_param, "capacity"));
    CHECK(set.overflow == "stop");
    CHECK(set.persistence == md::Persistence::checkpointed);

    auto param = [&](const char* name) -> const md::ParamDecl* {
        for (const md::ParamDecl& p : m->params)
            if (p.name == name) return &p;
        return nullptr;
    };
    const md::ParamDecl* kernel = param("kernel");
    const md::ParamDecl* integrator = param("integrator");
    const md::ParamDecl* capacity = param("capacity");
    const md::ParamDecl* spreading = param("spreading");
    REQUIRE(spreading != nullptr);
    CHECK(spreading->type == md::ParamType::i32);
    REQUIRE(kernel != nullptr);
    REQUIRE(integrator != nullptr);
    REQUIRE(capacity != nullptr);
    CHECK(kernel->type == md::ParamType::i32);
    CHECK(integrator->type == md::ParamType::i32);
    CHECK(capacity->type == md::ParamType::i32);
    REQUIRE(kernel->range.has_value());
    CHECK((*kernel->range)[0] == 0.0);
    CHECK((*kernel->range)[1] == 3.0);
    REQUIRE(capacity->def.size() == 1);
    CHECK(capacity->def[0] == 0.0);
    CHECK(m->fields.empty());
    CHECK(m->provides.empty());
}

TEST_CASE("modules/particles/two_way: requires particles, provides force:f, field force_spread, stage-force fragment spread_force.clh after force.static") {
    const md::ModuleRegistry reg = registry_with();
    const md::Module* m = reg.find("particles.two_way");
    REQUIRE(m != nullptr);
    CHECK(m->requires_ == std::vector<std::string>{"particles"});
    CHECK(m->provides == std::vector<std::string>{"force:f"});
    REQUIRE(m->fields.size() == 1);
    const md::FieldDecl& f = m->fields[0];
    CHECK(f.name == "force_spread");
    CHECK(f.element == md::Elem::f32);
    CHECK(f.kind == md::FieldKind::vector);
    CHECK(f.components == 3u);
    CHECK(f.force);
    CHECK(f.persistence == md::Persistence::checkpointed);
    bool found = false;
    for (const md::FragmentDecl& fr : m->fragments) {
        if (!fr.file || *fr.file != "spread_force.clh") continue;
        found = true;
        CHECK(fr.stage == md::Stage::force);
        CHECK(std::find(fr.after.begin(), fr.after.end(), "force.static") != fr.after.end());
        bool reads_spread = false, writes_f = false;
        for (const md::Access& a : fr.reads) reads_spread = reads_spread || a.name == "force_spread";
        for (const md::Access& a : fr.writes) writes_f = writes_f || a.kind == md::Access::Kind::force;
        CHECK(reads_spread);
        CHECK(writes_f);
    }
    CHECK(found);
}

TEST_CASE("particles.two_way: stage 5 holds uniform, static and then the spread force, with force_spread read; without the module there is no force_spread") {
    const md::ModuleRegistry reg = registry_with();
    const md::ModelConfig cfg = config_particles({"force.static", "particles", "particles.two_way"});
    const md::ProgramSource ps = md::assemble(reg, cfg);
    const std::string st5 = stage5_of(ps);
    REQUIRE_FALSE(st5.empty());
    const std::size_t u = st5.find("/* force.uniform: uniform_force.clh */");
    const std::size_t s = st5.find("/* force.static: static_force.clh */");
    const std::size_t p = st5.find("/* particles.two_way: spread_force.clh */");
    REQUIRE(u != std::string::npos);
    REQUIRE(s != std::string::npos);
    REQUIRE(p != std::string::npos);
    CHECK(u < s);
    CHECK(s < p);
    CHECK(has(st5.substr(p), "force_spread"));
    const md::ModelConfig one_way = config_particles({"force.static", "particles"});
    const md::ModelRegistry mreg1 = md::build_registry(md::resolve(reg, one_way.modules), one_way);
    CHECK(mreg1.fields.find("force_spread") == nullptr);
    const md::ModelRegistry mreg2 = md::build_registry(md::resolve(reg, cfg.modules), cfg);
    const md::FieldSpec* fs = mreg2.fields.find("force_spread");
    REQUIRE(fs != nullptr);
    CHECK(fs->components == 3u);
    CHECK(fs->persistence == md::Persistence::checkpointed);
}

TEST_CASE("registry: FieldKind::lagrangian is accepted, one record per attribute array named <set>:<attribute>, not counted per cell") {
    md::FieldRegistry plain(md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0});
    const std::uint64_t per_cell_before = plain.bytes_per_cell();
    md::FieldSpec spec;
    spec.name = "pset:id";
    spec.elem = md::Elem::i64;
    spec.kind = md::FieldKind::lagrangian;
    spec.module = "m";
    CHECK_NOTHROW(plain.add(spec));
    REQUIRE(plain.find("pset:id") != nullptr);
    CHECK(plain.find("pset:id")->kind == md::FieldKind::lagrangian);
    CHECK(plain.bytes_per_cell() == per_cell_before);

    const md::ModuleRegistry reg = registry_with();
    const md::ModelConfig cfg = config_particles({"particles"}, 5000.0);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg.modules), cfg);
    for (const auto& [name, a] : expected_attributes()) {
        INFO("attribute " << name);
        const md::FieldSpec* f = mreg.fields.find("particles:" + name);
        REQUIRE(f != nullptr);
        CHECK(f->kind == md::FieldKind::lagrangian);
        CHECK(f->components == a.components);
        CHECK(f->module == "particles");
        CHECK(f->persistence == md::Persistence::checkpointed);
    }
    CHECK(md::elem_bytes(mreg.fields.find("particles:id")->elem) == 8u);
    CHECK(mreg.fields.find("particles") == nullptr);
}

TEST_CASE("memory report (F5): with particles at capacity N on C padded cells the report counts what the device holds; a model without particles is unchanged") {
    const md::ModuleRegistry reg = registry_with();
    const md::ModelConfig plain = config(kD3Q19, "streaming.inplace", md::WallMode::one_step);
    const md::ModelConfig with = config_particles({"particles"}, 5000.0);
    const md::ModelRegistry m0 = md::build_registry(md::resolve(reg, plain.modules), plain);
    const md::ModelRegistry m1 = md::build_registry(md::resolve(reg, with.modules), with);
    const md::MemoryReport r0 = m0.fields.report(m0.celltypes);
    const md::MemoryReport r1 = m1.fields.report(m1.celltypes);
    const std::uint64_t N = 5000, C = r1.cells_padded;
    REQUIRE(C == r0.cells_padded);
    CHECK(C == 8u * 6u * 4u);
    CHECK(r1.bytes == r0.bytes + 2 * kBytesPerParticle * N + 12 * N + 8 * C);
    CHECK(has(r1.text(), "particles:id"));
    CHECK(r0.bytes == 17856u);
}

TEST_CASE("capacity (F5): a declared capacity of 0 with no capacity given by the caller is refused naming its requirement code, there is no silent 1024") {
    const md::ModuleRegistry reg = registry_with();
    for (const bool explicit_zero : {false, true}) {
        md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"particles"});
        if (explicit_zero) cfg.params["capacity"] = md::ParamValue{{0.0}, false};
        INFO((explicit_zero ? "capacity = 0 configured" : "capacity not configured (module default 0)"));
        turbolbm::ErrorKind kind{};
        const std::string text = refusal([&] { (void)md::build_registry(md::resolve(reg, cfg.modules), cfg); }, &kind);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(has(text, "EXT-44"));
        CHECK(has(text, "capacity"));
    }
    const md::ModelConfig ok = config_particles({"particles"}, 1200.0);
    CHECK_NOTHROW(md::build_registry(md::resolve(reg, ok.modules), ok));
}

TEST_CASE("u64 (F9): a manifest [[field]] with element u64 is refused by the parser naming the module and the field; u64 exists for the particle id attribute only") {
    const std::string toml = R"(
[module]
name = "test.u64field"

[[field]]
name = "big_counter"
element = "u64"
kind = "scalar"
)";
    std::string text;
    try {
        ParsedModule m(toml, {});
    } catch (const turbolbm::Error& e) {
        text = e.what();
    }
    INFO(text);
    REQUIRE_FALSE(text.empty());
    CHECK(has(text, "test.u64field"));
    CHECK(has(text, "big_counter"));
    const std::string ok = R"(
[module]
name = "test.u32field"

[[field]]
name = "big_counter"
element = "u32"
kind = "scalar"
)";
    CHECK_NOTHROW(ParsedModule(ok, {}));
}

TEST_CASE("refusals at configuration: particles with body.moving name the requirement; the same models without the offending item, and the fast spreading mode, assemble") {
    const md::ModuleRegistry reg = registry_with();
    {
        const md::ModelConfig ok = config_particles({"particles"});
        CHECK_NOTHROW(md::assemble(reg, ok));
        const md::ModelConfig body = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"boundary.moving_wall", "body.moving"});
        CHECK_NOTHROW(md::assemble(reg, body));
    }
    for (const std::vector<std::string>& extra : {std::vector<std::string>{"boundary.moving_wall", "body.moving", "particles"}, std::vector<std::string>{"particles", "boundary.moving_wall", "body.moving"}}) {
        turbolbm::ErrorKind kind{};
        const std::string text = refusal([&] { md::assemble(reg, config_particles(extra)); }, &kind);
        INFO(text);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(has(text, "EXT-46"));
        CHECK(has(text, "body.moving"));
    }
    {
        md::ModelConfig det = config_particles({"particles", "particles.two_way"});
        det.params["spreading"] = md::ParamValue{{0.0}, false};
        CHECK_NOTHROW(md::assemble(reg, det));
        md::ModelConfig fast = config_particles({"particles", "particles.two_way"});
        fast.params["spreading"] = md::ParamValue{{1.0}, false};
        CHECK_NOTHROW(md::assemble(reg, fast));
    }
}

TEST_CASE("refusal at configuration: particles together with free_surface name its requirement code, in either listing order") {
    const md::ModuleRegistry reg = registry_with();
    REQUIRE(reg.find("free_surface") != nullptr);
    for (const std::vector<std::string>& extra : {std::vector<std::string>{"free_surface", "particles"}, std::vector<std::string>{"particles", "free_surface"}}) {
        turbolbm::ErrorKind kind{};
        const std::string text = refusal([&] { md::assemble(reg, config_particles(extra)); }, &kind);
        INFO(text);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(has(text, "EXT-46"));
        CHECK(has(text, "free_surface"));
    }
}
