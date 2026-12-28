#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;

namespace {

struct Inputs {
    ModuleRegistry modules;
    ModelConfig cfg;
};

ModelRegistry build(const std::vector<std::string>& lattices) {
    Inputs b;
    Module str;
    str.name = "streaming.inplace";
    BitGroupDecl wa;
    wa.name = "wall_adjacent";
    wa.width = 1;
    wa.values = {"clear", "set"};
    str.celltypes.push_back(wa);
    b.modules.add(std::move(str));

    Module bw;
    bw.name = "boundary.wall";
    BitGroupDecl kind;
    kind.name = "kind";
    kind.width = 3;
    kind.values = {"fluid", "wall"};
    kind.wall_like = kind.not_updated = {"wall"};
    bw.celltypes.push_back(kind);
    b.modules.add(std::move(bw));

    b.cfg.modules = {"streaming.inplace", "boundary.wall"};
    const char* names[] = {"f", "g", "h"};
    for (std::size_t i = 0; i < lattices.size(); ++i) {
        Module lat;
        lat.name = "lattice." + lattices[i];
        SetDecl s;
        s.name = names[i];
        s.lattice = lattices[i];
        s.elem = Elem::f32;
        lat.sets.push_back(s);
        b.modules.add(std::move(lat));
        b.cfg.modules.insert(b.cfg.modules.begin() + static_cast<std::ptrdiff_t>(i), "lattice." + lattices[i]);
        b.cfg.storage[names[i]] = Elem::f32;
        b.cfg.streaming[names[i]] = "streaming.inplace";
    }
    b.cfg.block = BlockGeometry{{8, 6, 4}, {true, false, false}, 1};
    return build_registry(resolve(b.modules, b.cfg.modules), b.cfg);
}

HaloShape celltype_shape(const std::vector<std::string>& lattices) {
    const ModelRegistry registry = build(lattices);
    const FieldSpec* ct = registry.fields.find("celltype");
    REQUIRE(ct != nullptr);
    CHECK((ct->halo == HaloMode::read));
    CHECK(ct->halo_width == 1);
    return ct->halo_shape;
}

}

TEST_CASE("celltype halo shape") {
    SUBCASE("D3Q19 alone: faces+edges") { CHECK((celltype_shape({"d3q19"}) == HaloShape::faces_edges)); }
    SUBCASE("D2Q9 alone: full") { CHECK((celltype_shape({"d2q9"}) == HaloShape::full)); }
    SUBCASE("D3Q19 with D3Q7: faces+edges (the union is the widest)") {
        CHECK((celltype_shape({"d3q19", "d3q7"}) == HaloShape::faces_edges));
        CHECK((celltype_shape({"d3q7", "d3q19"}) == HaloShape::faces_edges));
    }
    SUBCASE("the other lattices of the table") {
        CHECK((celltype_shape({"d2q5"}) == HaloShape::faces));
        CHECK((celltype_shape({"d3q7"}) == HaloShape::faces));
        CHECK((celltype_shape({"d3q15"}) == HaloShape::full));
        CHECK((celltype_shape({"d3q27"}) == HaloShape::full));
    }
    SUBCASE("a wider lattice anywhere in the model widens the union") {
        CHECK((celltype_shape({"d3q7", "d3q27"}) == HaloShape::full));
        CHECK((celltype_shape({"d3q19", "d3q15"}) == HaloShape::full));
    }
}
