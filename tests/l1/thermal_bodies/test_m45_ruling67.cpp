#include <doctest/doctest.h>

#include <string>

#include "bodies/bodies_world_rig.hpp"
#include "thermal_body_rig.hpp"

namespace {

using namespace turbolbm_m45;

Setup small_setup() {
    Setup s;
    s.d3 = false;
    s.box = {32, 24, 1};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    return s;
}

template <class F>
std::string what_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
bool has(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

}

TEST_CASE("lifted: a model with body.moving and a thermal population set builds, adiabatic and fixed-temperature body, D2Q5 and D3Q7") {
    for (const bool d3 : {false, true})
        for (const char* kind : {"adiabatic", "fixed"}) {
            Setup s = small_setup();
            s.d3 = d3;
            s.box = d3 ? U3{16, 16, 16} : U3{32, 24, 1};
            BodyDecl b;
            b.thermal_kind = kind;
            const std::string what = what_of([&] { Hand h(config_of(s, b)); });
            INFO((d3 ? "D3Q7 " : "D2Q5 ") << std::string(kind) << ": " << what);
            CHECK(what.empty());
            CHECK_FALSE(has(what, "until EXT-50"));
        }
}

TEST_CASE("amended: move_body takes words that change kind and thermal_kind; a covered cell takes the body's thermal_kind, an uncovered cell thermal_kind 0") {
    for (const char* kind : {"adiabatic", "fixed"}) {
        const Setup s = small_setup();
        BodyDecl b;
        b.thermal_kind = kind;
        b.T_w = 1.5;
        b.U = {0.0431, -0.0217, 0.0};
        World w = random_world(s, 4513, 1.3f, 0.2f);
        Hand h(config_of(s, b));
        Mover mv(w, h.built.registry.celltypes, b);
        const md::CelltypeLayout& layout = h.built.registry.celltypes;
        const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
        mv.stamp(w, old_m);
        mv.load(h.drv, w);
        h.drv.setup();
        h.drv.run(3, "lean");
        const Conv r = mv.convert(new_m);
        REQUIRE(r.cv.unc.size() >= 3);
        REQUIRE(r.cv.covered >= 3);
        INFO("body thermal_kind " << std::string(kind));

        CHECK_NOTHROW(h.drv.check_move_body(kBody, r.cv.cells, r.cv.words));
        const std::vector<std::byte> before = h.drv.read_field("celltype");
        CHECK(mv.move(h.drv, new_m));
        const std::vector<std::byte> after = h.drv.read_field("celltype");
        std::vector<std::uint8_t> converted(mv.N(), 0);
        for (const std::uint64_t n : r.cv.cells) converted[n] = 1;
        std::size_t bad = 0, changed_elsewhere = 0;
        const std::uint32_t k_moving = layout.find("kind")->code("moving_wall"), k_fluid = layout.find("kind")->code("fluid"), tk_body = layout.find("thermal_kind")->code(kind);
        for (std::size_t n = 0; n < mv.N(); ++n) {
            if (converted[n] != 0) {
                const bool covered = new_m[n] != 0;
                bad += group_code(layout, after, "kind", n) != (covered ? k_moving : k_fluid) ? 1u : 0u;
                bad += group_code(layout, after, "thermal_kind", n) != (covered ? tk_body : 0u) ? 1u : 0u;
            } else {
                changed_elsewhere += group_code(layout, after, "kind", n) != group_code(layout, before, "kind", n) ? 1u : 0u;
                changed_elsewhere += group_code(layout, after, "thermal_kind", n) != group_code(layout, before, "thermal_kind", n) ? 1u : 0u;
            }
        }
        CHECK(bad == 0);
        CHECK(changed_elsewhere == 0);
    }
}

TEST_CASE("amended: a conjugate-solid covered word and a word that changes another bit group are refused with an unchanged state (the control of the acceptance)") {
    const Setup s = small_setup();
    BodyDecl b;
    b.U = {0.0431, -0.0217, 0.0};
    World w = random_world(s, 4514, 1.3f, 0.2f);
    Hand h(config_of(s, b));
    Mover mv(w, h.built.registry.celltypes, b);
    const md::CelltypeLayout& layout = h.built.registry.celltypes;
    const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
    mv.stamp(w, old_m);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(3, "lean");
    const Conv r = mv.convert(new_m);
    REQUIRE(r.cv.covered >= 3);
    const sm::RawState before = h.drv.raw_state();
    CHECK_NOTHROW(h.drv.check_move_body(kBody, r.cv.cells, r.cv.words));

    {
        std::vector<std::uint32_t> words = r.cv.words;
        for (std::size_t j = 0; j < words.size(); ++j)
            if (new_m[r.cv.cells[j]] != 0) {
                words[j] = layout.find("kind")->code("moving_wall") | layout.find("thermal_kind")->code("conjugate");
                break;
            }
        const std::string what = what_of([&] { h.drv.check_move_body(kBody, r.cv.cells, words); });
        INFO("message: " << what);
        CHECK_FALSE(what.empty());
        CHECK((has(what, "05-Q16") || has(what, "conjugate")));
        const std::vector<float> rho(r.cv.cells.size(), 1.0f), Ta(r.cv.cells.size(), 1.0f);
        const std::string what_move = what_of([&] { move_thermal(h.drv, r.cv.cells, words, rho, Ta); });
        CHECK_FALSE(what_move.empty());
        CHECK(bd::state_diff(before, h.drv.raw_state()) == 0);
    }
    {
        const md::BitGroup* other = nullptr;
        for (const md::BitGroup& g : layout.groups()) {
            if (g.name == "kind" || g.name == "thermal_kind" || g.name.find("adjacent") != std::string::npos) continue;
            other = &g;
        }
        if (other == nullptr) {
            INFO("the layout has no group besides kind, thermal_kind and the tag bits: nothing to change");
        } else {
            std::vector<std::uint32_t> words = r.cv.words;
            for (std::size_t j = 0; j < words.size(); ++j)
                if (new_m[r.cv.cells[j]] != 0) {
                    words[j] |= (1u << other->offset);
                    break;
                }
            const std::string what = what_of([&] { h.drv.check_move_body(kBody, r.cv.cells, words); });
            INFO("group " << other->name << ", message: " << what);
            CHECK(has(what, "IO-6"));
            CHECK(bd::state_diff(before, h.drv.raw_state()) == 0);
        }
    }
}

TEST_CASE("amended,: an uncovered word with thermal_kind other than adiabatic, and a body-to-body change of thermal_kind alone, are refused naming with an unchanged state") {
    const Setup s = small_setup();
    BodyDecl b;
    b.U = {0.0431, -0.0217, 0.0};
    World w = random_world(s, 4515, 1.3f, 0.2f);
    Hand h(config_of(s, b));
    Mover mv(w, h.built.registry.celltypes, b);
    const md::CelltypeLayout& layout = h.built.registry.celltypes;
    const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
    mv.stamp(w, old_m);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(3, "lean");
    const Conv r = mv.convert(new_m);
    REQUIRE(r.cv.unc.size() >= 3);
    const sm::RawState before = h.drv.raw_state();
    CHECK_NOTHROW(h.drv.check_move_body(kBody, r.cv.cells, r.cv.words));
    {
        std::vector<std::uint32_t> words = r.cv.words;
        words[r.cv.unc[0]] = layout.find("kind")->code("fluid") | layout.find("thermal_kind")->code("fixed");
        const std::string what = what_of([&] { h.drv.check_move_body(kBody, r.cv.cells, words); });
        INFO("message: " << what);
        CHECK(has(what, "EXT-50"));
        CHECK(bd::state_diff(before, h.drv.raw_state()) == 0);
    }
    {
        const std::vector<std::uint64_t> edge = mv.body_cells(old_m);
        REQUIRE(!edge.empty());
        const std::vector<std::uint64_t> cells{edge.front()};
        const std::vector<std::uint32_t> words{layout.find("kind")->code("moving_wall") | layout.find("thermal_kind")->code("fixed")};
        const std::string what = what_of([&] { h.drv.check_move_body(kBody, cells, words); });
        INFO("message: " << what);
        CHECK(has(what, "EXT-50"));
        CHECK(bd::state_diff(before, h.drv.raw_state()) == 0);
    }
}

TEST_CASE("the form of move_body without T_a on a thermal model is refused naming its requirement code, with an unchanged state; the form with T_a works") {
    const Setup s = small_setup();
    BodyDecl b;
    b.U = {0.0431, -0.0217, 0.0};
    World w = random_world(s, 4516, 1.3f, 0.2f);
    Hand h(config_of(s, b));
    Mover mv(w, h.built.registry.celltypes, b);
    const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
    mv.stamp(w, old_m);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(3, "lean");
    const Conv r = mv.convert(new_m);
    REQUIRE(r.cv.unc.size() >= 3);
    const std::vector<std::uint64_t> need = bd::density_cells(r.cv);
    const std::vector<float> rho_a = bd::mean_densities(r.cv, need, h.drv.body_densities("f", need));
    const sm::RawState before = h.drv.raw_state();
    std::string what;
    try {
        h.drv.move_body(kBody, std::span<const std::uint64_t>(r.cv.cells), std::span<const std::uint32_t>(r.cv.words), std::span<const float>(rho_a));
    } catch (const turbolbm::Error& e) {
        what = e.what();
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
    }
    INFO("message: " << what);
    CHECK(has(what, "EXT-50"));
    CHECK(bd::state_diff(before, h.drv.raw_state()) == 0);
    CHECK(mv.move(h.drv, new_m));
}
