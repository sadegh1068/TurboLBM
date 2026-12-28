#include "m6_1a_iface.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m6_1a;

namespace {

struct Built {
    md::ModelConfig cfg;
    md::ModelRegistry reg;
};

Built build(bool request) {
    md::ModuleRegistry mods;
    mods.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, turbolbm_m17b::kThree);
    if (request) REQUIRE_MESSAGE(request_halos(cfg, {{"fill_level", 2, md::HaloShape::full}, {"celltype", 2, md::HaloShape::full}}), kNoHalos);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {true, true, true}, request ? 2u : 1u};
    return Built{cfg, md::build_registry(md::resolve(mods, cfg), cfg)};
}

long long entries(const Built& b, const std::string& field, const md::Offset& o) {
    const std::vector<std::string> names = {field};
    const md::MessageLayout m = md::message_layout(b.reg, b.cfg, names, o);
    for (const md::Section& s : m.sections)
        if (s.name == field) return static_cast<long long>(s.entries);
    return -1;
}

}

TEST_CASE("exchange plan: with the request the boxes of fill_level and celltype have width 2 on a face, an edge and a corner; without it width 1 (celltype without corner)") {
    const Built with = build(true);
    const Built without = build(false);
    const md::Offset face{1, 0, 0}, edge{1, 1, 0}, corner{1, 1, 1};

    for (const char* field : {"fill_level", "celltype"}) {
        INFO("field " << field);
        const long long comps = with.reg.fields.find(field)->components;
        CHECK(entries(with, field, face) == comps * 2 * 6 * 4);
        CHECK(entries(with, field, edge) == comps * 2 * 2 * 4);
        CHECK(entries(with, field, corner) == comps * 2 * 2 * 2);
    }
    CHECK(entries(without, "fill_level", face) == 1 * 6 * 4);
    CHECK(entries(without, "fill_level", edge) == 1 * 1 * 4);
    CHECK(entries(without, "fill_level", corner) == 1);
    CHECK((without.reg.fields.find("celltype")->halo_shape == md::HaloShape::faces_edges));
    CHECK(entries(without, "celltype", face) == without.reg.fields.find("celltype")->components * 6 * 4);
    CHECK(entries(without, "celltype", edge) == without.reg.fields.find("celltype")->components * 4);
    CHECK(entries(without, "celltype", corner) <= 0);
}
