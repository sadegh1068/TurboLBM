#include "m6_1a_iface.hpp"

#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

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

md::ModelConfig fs_config(const std::vector<Req>& reqs) {
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, kThree);
    if (!reqs.empty()) REQUIRE_MESSAGE(request_halos(cfg, reqs), kNoHalos);
    return cfg;
}

md::ModelRegistry built(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) { return md::build_registry(md::resolve(reg, cfg), cfg); }

int shape_rank(md::HaloShape s) { return static_cast<int>(s); }

}

TEST_CASE("halo request: celltype and fill_level reach width 2, shape full; every other field is unchanged; without the request both are width 1") {
    const md::ModuleRegistry reg = registry();
    const md::ModelRegistry base = built(reg, fs_config({}));

    const md::FieldSpec* fl0 = base.fields.find("fill_level");
    const md::FieldSpec* ct0 = base.fields.find("celltype");
    REQUIRE(fl0 != nullptr);
    REQUIRE(ct0 != nullptr);
    CHECK(fl0->halo_width == 1);
    CHECK(ct0->halo_width == 1);
    CHECK(shape_rank(fl0->halo_shape) == shape_rank(md::HaloShape::full));

    const md::ModelRegistry got = built(reg, fs_config({{"fill_level", 2, md::HaloShape::full}, {"celltype", 2, md::HaloShape::full}}));
    const md::FieldSpec* fl = got.fields.find("fill_level");
    const md::FieldSpec* ct = got.fields.find("celltype");
    REQUIRE(fl != nullptr);
    REQUIRE(ct != nullptr);
    CHECK(fl->halo_width == 2);
    CHECK((fl->halo_shape == md::HaloShape::full));
    CHECK(ct->halo_width == 2);
    CHECK((ct->halo_shape == md::HaloShape::full));
    CHECK((fl->halo == fl0->halo));
    CHECK((ct->halo == ct0->halo));

    REQUIRE(base.fields.fields().size() == got.fields.fields().size());
    for (std::size_t i = 0; i < base.fields.fields().size(); ++i) {
        const md::FieldSpec& a = base.fields.fields()[i];
        const md::FieldSpec& b = got.fields.fields()[i];
        INFO("field " << a.name);
        CHECK(a.name == b.name);
        if (a.name == "fill_level" || a.name == "celltype") continue;
        CHECK((a.halo == b.halo));
        CHECK(a.halo_width == b.halo_width);
        CHECK((a.halo_shape == b.halo_shape));
    }
}

TEST_CASE("halo request: the larger of the declared and the requested value wins (width and shape)") {
    const md::ModuleRegistry reg = registry();
    const md::ModelRegistry base = built(reg, fs_config({}));
    const md::FieldSpec* ct0 = base.fields.find("celltype");
    REQUIRE(ct0 != nullptr);

    const md::ModelRegistry low = built(reg, fs_config({{"fill_level", 1, md::HaloShape::faces}}));
    CHECK(low.fields.find("fill_level")->halo_width == 1);
    CHECK((low.fields.find("fill_level")->halo_shape == md::HaloShape::full));

    const md::ModelRegistry w2 = built(reg, fs_config({{"celltype", 2, md::HaloShape::faces}}));
    CHECK(w2.fields.find("celltype")->halo_width == 2);
    CHECK(shape_rank(w2.fields.find("celltype")->halo_shape) == shape_rank(ct0->halo_shape));
}

TEST_CASE("halo request: an unknown field, a field with halo none and a derived field are refused naming its requirement code and the field") {
    const md::ModuleRegistry reg = registry();
    const md::ModelRegistry base = built(reg, fs_config({}));
    const md::FieldSpec* mass = base.fields.find("mass");
    const md::FieldSpec* rho = base.fields.find("rho");
    REQUIRE(mass != nullptr);
    REQUIRE(rho != nullptr);
    CHECK((mass->halo == md::HaloMode::none));
    CHECK((rho->persistence == md::Persistence::derived));

    for (const char* name : {"no_such_field", "mass", "rho"}) {
        INFO("request for " << name);
        const md::ModelConfig cfg = fs_config({{name, 2, md::HaloShape::full}});
        const Thrown t = catch_error([&] { (void)built(reg, cfg); });
        CHECK_MESSAGE(t.thrown, "the request was accepted");
        CHECK((t.kind == turbolbm::ErrorKind::Configuration));
        CHECK_MESSAGE(has(t.what, "GFX-26"), t.what);
        CHECK_MESSAGE(has(t.what, name), t.what);
    }
    CHECK_NOTHROW((void)built(reg, fs_config({{"fill_level", 2, md::HaloShape::full}})));
}
