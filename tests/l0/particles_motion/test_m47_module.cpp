#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/assembler/access.hpp"
#include "model/program/program.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m17b;
namespace sm = turbolbm::sim;

namespace {

using Off = std::array<std::int32_t, 3>;

md::ModelConfig config_particles(int kernel, int integrator, std::uint32_t halo = 0, double capacity = 5000.0) {
    md::ModelConfig c = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"particles"}, {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only});
    c.params["capacity"] = md::ParamValue{{capacity}, false};
    c.params["kernel"] = md::ParamValue{{static_cast<double>(kernel)}, false};
    c.params["integrator"] = md::ParamValue{{static_cast<double>(integrator)}, false};
    if (halo > 0) c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, halo};
    return c;
}

const md::PassAccess* find_pass(const md::ProgramAccess& a, const std::string& name) {
    for (const md::PassAccess& p : a.passes)
        if (p.name == name) return &p;
    return nullptr;
}

std::set<Off> non_zero(const md::Stencil& s) {
    std::set<Off> out;
    for (const Off& o : s.offsets)
        if (o[0] != 0 || o[1] != 0 || o[2] != 0) out.insert(o);
    return out;
}

std::set<Off> box(int lo, int hi) {
    std::set<Off> out;
    for (int x = lo; x <= hi; ++x)
        for (int y = lo; y <= hi; ++y)
            for (int z = lo; z <= hi; ++z)
                if (x != 0 || y != 0 || z != 0) out.insert(Off{x, y, z});
    return out;
}

}

TEST_CASE("manifest: module particles declares the pass particle_step with generator particles over particles(particles), reads u and celltype at box(-2,2); kernel defaults to phi2 and the integrator to Euler") {
    const md::ModuleRegistry reg = registry_with();
    const md::Module* m = reg.find("particles");
    REQUIRE(m != nullptr);
    const md::PassDecl* pass = nullptr;
    for (const md::PassDecl& p : m->passes)
        if (p.name == "particle_step") pass = &p;
    REQUIRE(pass != nullptr);
    REQUIRE(pass->generator.has_value());
    CHECK(*pass->generator == "particles");
    CHECK_FALSE(pass->file.has_value());
    CHECK(pass->domain == "particles(particles)");
    auto reads = [&](const std::string& n) { return std::any_of(pass->reads.begin(), pass->reads.end(), [&](const md::Access& a) { return a.name == n; }); };
    auto reads_celltype = std::any_of(pass->reads.begin(), pass->reads.end(), [](const md::Access& a) { return a.kind == md::Access::Kind::celltype; });
    CHECK(reads("u"));
    CHECK(reads_celltype);
    for (const char* field : {"u", "celltype"}) {
        bool found = false;
        for (const md::UseDecl& u : m->uses)
            if (u.field == field && u.where == "box") {
                found = true;
                CHECK(u.box == std::array<std::int32_t, 2>{-2, 2});
            }
        CHECK_MESSAGE(found, "no [[uses]] box for " << field);
    }
    const md::ParamDecl *kernel = nullptr, *integ = nullptr;
    for (const md::ParamDecl& p : m->params) {
        if (p.name == "kernel") kernel = &p;
        if (p.name == "integrator") integ = &p;
    }
    REQUIRE(kernel != nullptr);
    REQUIRE(integ != nullptr);
    REQUIRE(kernel->def.size() == 1);
    REQUIRE(integ->def.size() == 1);
    CHECK(kernel->def[0] == 0.0);
    CHECK(integ->def[0] == 0.0);
    REQUIRE(integ->range.has_value());
    CHECK((*integ->range)[0] == 0.0);
    CHECK((*integ->range)[1] == 1.0);
}

TEST_CASE("access record: the generator narrows the reads of u and celltype to box(0,1) for phi2 and box(-1,2) for phi3, phi4, phi4'; the pass is generated, not driver launched, and writes attributes only (one-way)") {
    const md::ModuleRegistry reg = registry_with();
    for (int kernel = 0; kernel < 4; ++kernel) {
        INFO("kernel parameter " << kernel);
        const md::ProgramAccess access = md::program_access(reg, config_particles(kernel, 0));
        const md::PassAccess* p = find_pass(access, "particle_step");
        REQUIRE(p != nullptr);
        CHECK(p->generator == "particles");
        CHECK_FALSE(p->fused);
        const std::set<Off> want = kernel == 0 ? box(0, 1) : box(-1, 2);
        bool u_read = false, celltype_read = false;
        for (const md::FieldUse& use : p->uses) {
            if (use.field == "u" && !use.write) {
                u_read = true;
                CHECK(non_zero(use.where) == want);
            }
            if (use.field == "celltype" && !use.write) {
                celltype_read = true;
                CHECK(non_zero(use.where) == want);
            }
            if (use.write) {
                INFO("written field " << use.field);
                CHECK(use.field.rfind("particles:", 0) == 0);
            }
        }
        CHECK(u_read);
        CHECK(celltype_read);
        std::set<std::string> written;
        for (const md::FieldUse& use : p->uses)
            if (use.write) written.insert(use.field);
        for (const char* a : {"index", "offset", "active", "u_prev", "u_prev_valid"}) CHECK_MESSAGE(written.count(std::string("particles:") + a) == 1, "attribute not written: " << a);
        CHECK(written.count("particles:id") == 0);
        CHECK(written.count("particles:kind") == 0);
    }
}

TEST_CASE("step 2 and 3: the particle pass pins the writing flavour, runs after the fused pass, and u is exchanged between them on a block with a halo") {
    const md::ModuleRegistry reg = registry_with();
    for (const int kernel : {0, 2}) {
        INFO("kernel parameter " << kernel);
        const md::ModelConfig cfg = config_particles(kernel, 0, kernel == 0 ? 1u : 2u);
        const md::ProgramAccess access = md::program_access(reg, cfg);
        const sm::ProgramGraph graph = sm::program_graph(reg, cfg, access);
        const sm::Schedule s = sm::make_schedule(graph);
        CHECK(std::find(s.pins.begin(), s.pins.end(), "particle_step") != s.pins.end());
        for (const sm::StepClass& c : s.steps) CHECK(c.name != "lean");
        const sm::StepClass& w = s.step_class("writing");
        const std::vector<std::string> names = turbolbm_test_m12a::seq(w.passes);
        const auto it_pass = std::find(names.begin(), names.end(), "particle_step");
        REQUIRE(it_pass != names.end());
        std::ptrdiff_t fused = -1;
        for (std::size_t i = 0; i < w.passes.size(); ++i)
            if (w.passes[i].role == sm::PassRole::fused) fused = static_cast<std::ptrdiff_t>(i);
        REQUIRE(fused >= 0);
        const std::ptrdiff_t ip = it_pass - names.begin();
        CHECK(fused < ip);
        bool u_exchanged = false;
        for (std::ptrdiff_t i = fused + 1; i < ip; ++i)
            if (w.passes[static_cast<std::size_t>(i)].role == sm::PassRole::exchange)
                for (const sm::ExchangePart& e : w.passes[static_cast<std::size_t>(i)].exchange) u_exchanged = u_exchanged || e.field == "u";
        CHECK(u_exchanged);
    }
}

TEST_CASE("program text: kernel particle_step is emitted, equal inputs give equal text, the kernel and the integrator parameters change it") {
    const md::ModuleRegistry reg = registry_with();
    const md::ProgramSource base = md::assemble(reg, config_particles(0, 0));
    const std::string k0 = kernel_text(base, "particle_step");
    REQUIRE_FALSE(k0.empty());
    CHECK(md::assemble(reg, config_particles(0, 0)).text == base.text);
    std::set<std::string> texts{base.text};
    for (int kernel = 1; kernel < 4; ++kernel) {
        const md::ProgramSource a = md::assemble(reg, config_particles(kernel, 0));
        REQUIRE_FALSE(kernel_text(a, "particle_step").empty());
        CHECK(texts.insert(a.text).second);
    }
    const std::string ab = kernel_text(md::assemble(reg, config_particles(0, 1)), "particle_step");
    REQUIRE_FALSE(ab.empty());
    CHECK(ab != k0);
    CHECK(has(k0, "index"));
    CHECK(has(k0, "offset"));
}

TEST_CASE("F2 assembly: a model whose capacity exceeds floor(2^24 / nodes) of its kernel (2097152 phi2, 621378 phi3, 262144 phi4 and phi4') is refused with a Configuration error naming the bound and the kernel; at the bound it assembles") {
    const md::ModuleRegistry reg = registry_with();
    struct Case { int kernel; double bound; const char* name; };
    const Case cases[] = {{0, 2097152.0, "phi2"}, {1, 621378.0, "phi3"}, {2, 262144.0, "phi4"}, {3, 262144.0, "phi4"}};
    for (const Case& c : cases) {
        INFO("kernel parameter " << c.kernel);
        CHECK_NOTHROW(md::assemble(reg, config_particles(c.kernel, 0, 0, c.bound)));
        turbolbm::ErrorKind kind{};
        std::string text;
        try {
            md::assemble(reg, config_particles(c.kernel, 0, 0, c.bound + 1.0));
        } catch (const turbolbm::Error& e) {
            kind = e.kind();
            text = e.what();
        }
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Configuration);
        CHECK(has(text, std::to_string(static_cast<long long>(c.bound))));
        CHECK(has(text, c.name));
    }
}
