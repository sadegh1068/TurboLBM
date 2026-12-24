#include <ostream>

#include <doctest/doctest.h>

#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "jet_box.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

struct Outcome {
    bool thrown = false;
    std::string message;
};

Outcome build(const Box& b, const std::function<void(ol::Options&)>& tweak = {}) {
    Outcome r;
    try {
        ol::Options o = options_of(b);
        if (tweak) tweak(o);
        ol::Simulation sim(o);
        if (b.smagorinsky > 0.0) sim.add_subgrid("smagorinsky", b.smagorinsky);
        for (const auto& f : b.faces) sim.boundary(f.first, f.second);
        if (b.extra) b.extra(sim);
        sim.finalize();
    } catch (const std::exception& e) {
        r.thrown = true;
        r.message = e.what();
    }
    return r;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }
std::string triple(int i, int j, int k) { return "(" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")"; }

void check_open11(const Outcome& r, const char* what, const std::vector<std::string>& cells) {
    INFO(what);
    CHECK_MESSAGE(r.thrown, "accepted, OPEN-11 expected");
    if (!r.thrown) return;
    CHECK_MESSAGE(has(r.message, "OPEN-11"), "the message does not name OPEN-11: " << r.message);
    bool named = false;
    for (const std::string& c : cells) named = named || has(r.message, c);
    std::string want;
    for (const std::string& c : cells) want += c + " ";
    CHECK_MESSAGE(named, "the message names none of the coordinates " << want << ": " << r.message);
}

Box twin_box() {
    Box b;
    b.shape = {24, 16, 8};
    b.faces = twin_jet_faces(open_face(0.25, 24.0));
    return b;
}

ol::ShapeSpec cell_box(int i, int j, int k) { return box_shape({i - 0.5, j - 0.5, k - 0.5}, {i + 0.5, j + 0.5, k + 0.5}); }

}

TEST_CASE("a wall shape cell at layer 2 of the x+ face is refused naming its requirement code and the cell") {
    Box b = twin_box();
    b.extra = [](ol::Simulation& sim) { sim.geometry_add(cell_box(21, 8, 4), "wall"); };
    check_open11(build(b), "wall cell at (21, 8, 4)", {triple(21, 8, 4), triple(23, 8, 4)});
    Box layer1 = twin_box();
    layer1.extra = [](ol::Simulation& sim) { sim.geometry_add(cell_box(22, 8, 4), "wall"); };
    check_open11(build(layer1), "wall cell at layer 1, (22, 8, 4)", {triple(22, 8, 4), triple(23, 8, 4)});
}

TEST_CASE("a moving-wall cell next to an open cell is refused naming its requirement code and the cell") {
    Box b = twin_box();
    b.extra = [](ol::Simulation& sim) { sim.geometry_add(cell_box(22, 8, 4), "moving_wall", std::array<double, 3>{0.01, 0.0, 0.0}); };
    check_open11(build(b), "moving-wall cell at (22, 8, 4)", {triple(22, 8, 4), triple(23, 8, 4)});
}

TEST_CASE("an equilibrium cell next to layer 2 (the opposite equilibrium face of a box 4 cells wide) is refused, 5 cells wide is accepted") {
    const auto box = [](std::uint32_t nx) {
        Box b;
        b.shape = {nx, 16, 8};
        b.faces = {{"x-", cond("EquilibriumBoundary", {0.02, 0.0, 0.0}, 1.0)}, {"x+", open_face(0.25, 24.0)}};
        return b;
    };
    const Outcome four = build(box(4));
    CHECK_MESSAGE(four.thrown, "accepted, OPEN-11 expected for nx = 4");
    if (four.thrown) CHECK_MESSAGE(has(four.message, "OPEN-11"), "the message does not name OPEN-11: " << four.message);
    const Outcome five = build(box(5));
    CHECK_MESSAGE(!five.thrown, "nx = 5 refused: " << five.message);
}

TEST_CASE("two blocks are refused naming its requirement code (finalisation)") {
    const Outcome r = build(twin_box(), [](ol::Options& o) { o.blocks = {2, 1, 1}; });
    CHECK_MESSAGE(r.thrown, "accepted");
    if (r.thrown) CHECK_MESSAGE(has(r.message, "OPEN-12"), "the message does not name OPEN-12: " << r.message);
}

TEST_CASE("positive control: the plates and the inlet column of the jet-like box (test 9) are accepted") {
    for (const char* storage : {"f32", "f16s"}) {
        const Outcome r = build(jet_box(storage));
        CHECK_MESSAGE(!r.thrown, storage << ": refused: " << r.message);
    }
}

TEST_SUITE_END();
