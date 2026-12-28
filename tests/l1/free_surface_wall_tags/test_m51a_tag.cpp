#include <doctest/doctest.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "m51a_rig.hpp"

using namespace turbolbm_m51a_l1;

namespace {

const std::vector<std::array<int, 3>>& d3q19_directions() {
    static const std::vector<std::array<int, 3>> v = [] {
        const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
        std::vector<std::array<int, 3>> d;
        for (std::size_t k = 1; k < static_cast<std::size_t>(lat.q); ++k) d.push_back({static_cast<int>(lat.c[k][0]), static_cast<int>(lat.c[k][1]), static_cast<int>(lat.c[k][2])});
        return d;
    }();
    return v;
}

struct Case {
    std::vector<std::uint32_t> in;
    std::vector<std::uint8_t> wall_like, kind_updated, gas;
};

Case random_case(const TagRig& rig, bool with_phase, std::uint32_t seed) {
    const CelltypeLayout& L = rig.layout();
    const BitGroup& kind = *L.find("kind");
    const BitGroup& user = *L.find("user");
    const BitGroup* phase = L.find("phase");
    const BitGroup& tag = *L.find("wall_adjacent");
    REQUIRE((phase != nullptr) == with_phase);
    std::mt19937 g(seed);
    Case c;
    c.in.resize(kN);
    c.wall_like.assign(kN, 0);
    c.kind_updated.assign(kN, 0);
    c.gas.assign(kN, 0);
    const char* const kinds[] = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
    for (std::uint32_t n = 0; n < kN; ++n) {
        const std::uint32_t r = g() % 100u;
        const int k = r < 70 ? 0 : r < 76 ? 1 : r < 79 ? 2 : r < 89 ? 3 : r < 92 ? 4 : 0;
        std::uint32_t w = kind.code(kinds[k]) | (static_cast<std::uint32_t>(g() % 4u) << user.offset);
        if ((g() & 1u) != 0u) w |= tag.mask();
        if (phase != nullptr) {
            const char* const ph[] = {"none", "fluid", "interface", "gas"};
            const int p = static_cast<int>(g() % 4u);
            w |= phase->code(ph[p]);
            c.gas[n] = p == 3 ? 1 : 0;
        }
        c.in[n] = w;
        c.wall_like[n] = (k == 1 || k == 2 || k == 4) ? 1 : 0;
        c.kind_updated[n] = c.wall_like[n] != 0 ? 0 : 1;
    }
    return c;
}

bool wall_like_neighbour(const TagRig& rig, const Case& c, std::uint32_t n) {
    for (const auto& d : d3q19_directions())
        if (c.wall_like[rig.neighbour(n, d)] != 0) return true;
    return false;
}

}

TEST_CASE("without phase: the tag set is the present rule, an updated cell with a wall-like neighbour (both wall modes)") {
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        TagRig rig(false, wall);
        const BitGroup& tag = *rig.layout().find("wall_adjacent");
        std::uint32_t tagged = 0, untagged_updated = 0, wall_like_with_wall_neighbour = 0;
        for (const std::uint32_t seed : {1u, 2u, 3u}) {
            const Case c = random_case(rig, false, seed);
            const std::vector<std::uint32_t> out = rig.run_tag(c.in);
            for (std::uint32_t n = 0; n < kN; ++n) {
                const bool near = wall_like_neighbour(rig, c, n);
                const bool want = c.kind_updated[n] != 0 && near;
                INFO("cell " << n << " seed " << seed);
                CHECK(((out[n] & tag.mask()) != 0u) == want);
                CHECK((out[n] & ~tag.mask()) == (c.in[n] & ~tag.mask()));
                tagged += want ? 1u : 0u;
                untagged_updated += (c.kind_updated[n] != 0 && !near) ? 1u : 0u;
                wall_like_with_wall_neighbour += (c.kind_updated[n] == 0 && near) ? 1u : 0u;
            }
        }
        CHECK(tagged > 100u);
        CHECK(untagged_updated > 0u);
        CHECK(wall_like_with_wall_neighbour > 0u);
    }
}

TEST_CASE("gas cell tagged: with phase a gas cell next to a wall is tagged, one away from the walls is not, a wall cell is never tagged") {
    TagRig rig(true, WallMode::one_step);
    const CelltypeLayout& L = rig.layout();
    const BitGroup& kind = *L.find("kind");
    const BitGroup& phase = *L.find("phase");
    const BitGroup& tag = *L.find("wall_adjacent");

    const std::uint32_t fluid_f = kind.code("fluid") | phase.code("fluid");
    std::vector<std::uint32_t> in(kN, fluid_f);
    const std::uint32_t wall = kind.code("wall") | phase.code("none");
    const std::uint32_t w1 = TagRig::cell(3, 2, 1), w2 = TagRig::cell(3, 3, 1);
    const std::uint32_t gas_near = TagRig::cell(2, 2, 1), gas_far = TagRig::cell(7, 5, 3);
    in[w1] = wall;
    in[w2] = wall;
    in[gas_near] = kind.code("fluid") | phase.code("gas");
    in[gas_far] = kind.code("fluid") | phase.code("gas");
    const std::vector<std::uint32_t> out = rig.run_tag(in);
    CHECK((out[gas_near] & tag.mask()) != 0u);
    CHECK((out[gas_far] & tag.mask()) == 0u);
    CHECK((out[w1] & tag.mask()) == 0u);
    CHECK((out[w2] & tag.mask()) == 0u);
    CHECK((out[TagRig::cell(2, 3, 1)] & tag.mask()) != 0u);
    CHECK((out[TagRig::cell(0, 0, 0)] & tag.mask()) == 0u);
    for (std::uint32_t n = 0; n < kN; ++n) CHECK((out[n] & ~tag.mask()) == (in[n] & ~tag.mask()));
}

TEST_CASE("with phase: the tag is not wall-like and a wall-like neighbour, on random cells, and it differs from the old rule where a gas cell touches a wall") {
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        TagRig rig(true, wall);
        const BitGroup& tag = *rig.layout().find("wall_adjacent");
        std::uint32_t gas_near_wall = 0, gas_away = 0, walls_near_wall = 0, old_rule_differs = 0, tagged_by_both = 0;
        for (const std::uint32_t seed : {11u, 12u, 13u}) {
            const Case c = random_case(rig, true, seed);
            const std::vector<std::uint32_t> out = rig.run_tag(c.in);
            for (std::uint32_t n = 0; n < kN; ++n) {
                const bool near = wall_like_neighbour(rig, c, n);
                const bool want = c.wall_like[n] == 0 && near;
                const bool old_rule = c.kind_updated[n] != 0 && c.gas[n] == 0 && near;
                INFO("cell " << n << " seed " << seed);
                CHECK(((out[n] & tag.mask()) != 0u) == want);
                CHECK((out[n] & ~tag.mask()) == (c.in[n] & ~tag.mask()));
                gas_near_wall += (c.gas[n] != 0 && c.wall_like[n] == 0 && near) ? 1u : 0u;
                gas_away += (c.gas[n] != 0 && !near) ? 1u : 0u;
                walls_near_wall += (c.wall_like[n] != 0 && near) ? 1u : 0u;
                old_rule_differs += want != old_rule ? 1u : 0u;
                tagged_by_both += (c.kind_updated[n] != 0 && c.gas[n] == 0 && near) ? 1u : 0u;
            }
        }
        CHECK(gas_near_wall > 0u);
        CHECK(gas_away > 0u);
        CHECK(walls_near_wall > 0u);
        CHECK(old_rule_differs == gas_near_wall);
        CHECK(tagged_by_both > 0u);
    }
}
