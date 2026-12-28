#include "m6_1a_iface.hpp"

#include <string>

#include "../assembler/m17b_support.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m6_1a;

namespace {

Thrown build_with(const std::vector<Req>& reqs) {
    md::ModuleRegistry mods;
    mods.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, turbolbm_m17b::kThree);
    REQUIRE_MESSAGE(request_halos(cfg, reqs), kNoHalos);
    return catch_error([&] { (void)md::build_registry(md::resolve(mods, cfg), cfg); });
}

}

TEST_CASE("refusal of a request on a field whose halo mode is not read (population field f, mode ddf)") {
    CHECK_FALSE(build_with({{"fill_level", 2, md::HaloShape::full}}).thrown);
    const Thrown t = build_with({{"f", 2, md::HaloShape::full}});
    CHECK_MESSAGE(t.thrown, "a request on the population field f was accepted");
    CHECK((t.kind == turbolbm::ErrorKind::Configuration));
    CHECK_MESSAGE(has(t.what, "GFX-26"), t.what);
    CHECK_MESSAGE(has(t.what, "f"), t.what);
}

TEST_CASE("refusal of a request with a width above 2") {
    for (const std::uint32_t w : {3u, 4u}) {
        INFO("width " << w);
        const Thrown t = build_with({{"fill_level", w, md::HaloShape::full}});
        CHECK_MESSAGE(t.thrown, "a request of width " << w << " was accepted");
        CHECK((t.kind == turbolbm::ErrorKind::Configuration));
        CHECK_MESSAGE(has(t.what, "GFX-26"), t.what);
    }
}
