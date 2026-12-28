#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>

#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

using namespace turbolbm::model;

namespace {

bool has(const std::vector<std::string>& v, const char* s) { return std::find(v.begin(), v.end(), s) != v.end(); }

ModuleRegistry tree() {
    ModuleRegistry r;
    r.load_tree(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "modules");
    return r;
}

}

TEST_CASE("manifests: collision.rr and collision.hrr provide the collision, take omega as SRT does, and HRR adds the closed sigma range") {
    const ModuleRegistry reg = tree();
    const Module* srt = reg.find("collision.srt");
    REQUIRE(srt != nullptr);
    for (const char* name : {"collision.rr", "collision.hrr"}) {
        INFO(name);
        const Module* m = reg.find(name);
        REQUIRE_MESSAGE(m != nullptr, "module " << std::string(name) << " is not in modules/ yet");
        CHECK(has(m->requires_, "equilibrium:f"));
        CHECK(has(m->requires_, "velocity:f"));
        CHECK(has(m->provides, "collide:f"));
        CHECK(has(m->provides, "reg:f"));
        CHECK(m->conflicts.empty());
        const ParamDecl* omega = nullptr;
        for (const ParamDecl& p : m->params)
            if (p.name == "omega") omega = &p;
        REQUIRE(omega != nullptr);
        const ParamDecl* so = nullptr;
        for (const ParamDecl& p : srt->params)
            if (p.name == "omega") so = &p;
        REQUIRE(so != nullptr);
        CHECK(omega->type == so->type);
        CHECK(omega->range == so->range);
        CHECK(omega->range_open == so->range_open);
        CHECK(omega->shear_rate == so->shear_rate);
        CHECK(omega->shear_rate);
    }
    const Module* rr = reg.find("collision.rr");
    const Module* hrr = reg.find("collision.hrr");
    REQUIRE(rr != nullptr);
    REQUIRE(hrr != nullptr);
    CHECK_FALSE(has(rr->provides, "reg_fd:f"));
    CHECK(has(hrr->provides, "reg_fd:f"));
    CHECK(rr->fields.empty());
    CHECK(rr->passes.empty());
    for (const ParamDecl& p : rr->params) CHECK(p.name != "reg_sigma");
    const ParamDecl* sg = nullptr;
    for (const ParamDecl& p : hrr->params)
        if (p.name == "reg_sigma") sg = &p;
    REQUIRE(sg != nullptr);
    CHECK(sg->type == ParamType::f32);
    CHECK(sg->def == std::vector<double>{0.9});
    REQUIRE(sg->range.has_value());
    CHECK((*sg->range)[0] == 0.0);
    CHECK((*sg->range)[1] == 1.0);
    CHECK_FALSE(sg->range_open);
    CHECK_FALSE(sg->shear_rate);
    CHECK_FALSE(sg->warn_range.has_value());
    CHECK_FALSE(has(rr->requires_, "collision.hrr"));
    CHECK_FALSE(has(hrr->requires_, "collision.rr"));
}

TEST_CASE("manifests: reg_s is a six-component f32 field, mirrored, checkpointed, without halo, owned by collision.hrr only") {
    const ModuleRegistry reg = tree();
    const Module* hrr = reg.find("collision.hrr");
    REQUIRE_MESSAGE(hrr != nullptr, "module collision.hrr is not in modules/ yet");
    const FieldDecl* f = nullptr;
    for (const FieldDecl& d : hrr->fields)
        if (d.name == "reg_s") f = &d;
    REQUIRE_MESSAGE(f != nullptr, "collision.hrr declares no field reg_s (a registry without vector(6) would declare six scalar fields; the registry has vector(n))");
    CHECK(f->element == Elem::f32);
    CHECK(f->kind == FieldKind::vector);
    CHECK(f->components == 6u);
    CHECK(f->mirror == Mirror::mirrored);
    CHECK(f->halo == HaloMode::none);
    CHECK(f->persistence == Persistence::checkpointed);
    CHECK(hrr->fields.size() == 1u);
    const Module* rr = reg.find("collision.rr");
    REQUIRE(rr != nullptr);
    for (const FieldDecl& d : rr->fields) CHECK(d.name != "reg_s");
}
