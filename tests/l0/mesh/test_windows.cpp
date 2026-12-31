#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "mesh_test_util.hpp"
#include "sim/geometry/mesh/mesh_shape.hpp"
#include "sim/geometry/shapes.hpp"

using namespace turbolbm::sim::mesh;
using namespace turbolbm::sim::mesh::testutil;
namespace geo = turbolbm::sim::geo;

namespace {

struct Body {
    const char* name;
    Mesh mesh;
};

/* A closed sphere, one with faces on cell centres, and a sphere with holes. */
std::vector<Body> bodies() {
    Tris holes = icosphere({10.3, 9.1, 8.4}, 6.7, 2);
    for (std::size_t i = holes.size(); i-- > 0;)
        if (i % 9 == 4) holes.erase(holes.begin() + static_cast<std::ptrdiff_t>(i));
    return {{"sphere", to_mesh(icosphere({10.3, 9.1, 8.4}, 6.7, 2))}, {"box on cell centres", to_mesh(box_tris({4, 3, 5}, {15, 14, 12}))}, {"sphere with holes", to_mesh(holes)}};
}

struct Window {
    std::array<std::int64_t, 3> first;
    Shape3 n;
};

std::vector<Window> windows(const Shape3& grid) {
    std::mt19937 rng(7);
    std::vector<Window> w = {{{0, 0, 0}, grid}, {{-2, -3, -1}, {grid[0] + 5, grid[1] + 4, grid[2] + 3}}};
    for (int i = 0; i < 40; ++i) {
        Window x{};
        for (std::size_t a = 0; a < 3; ++a) {
            x.n[a] = 1 + static_cast<std::uint32_t>(rng() % 9);
            x.first[a] = static_cast<std::int64_t>(rng() % (grid[a] + 4)) - 4;
        }
        w.push_back(x);
    }
    return w;
}

/* The cells of the window that lie in the grid and differ from it. */
std::size_t differ(const Shape3& grid, const std::vector<std::uint8_t>& whole, const Window& w, const std::vector<std::uint8_t>& part, std::size_t& solid) {
    std::size_t bad = 0;
    for (std::uint32_t k = 0; k < w.n[2]; ++k)
        for (std::uint32_t j = 0; j < w.n[1]; ++j)
            for (std::uint32_t i = 0; i < w.n[0]; ++i) {
                const std::array<std::int64_t, 3> c = {w.first[0] + i, w.first[1] + j, w.first[2] + k};
                if (c[0] < 0 || c[1] < 0 || c[2] < 0 || c[0] >= grid[0] || c[1] >= grid[1] || c[2] >= grid[2]) continue;
                const std::uint8_t v = whole[cell_index(grid, static_cast<std::uint32_t>(c[0]), static_cast<std::uint32_t>(c[1]), static_cast<std::uint32_t>(c[2]))];
                bad += part[cell_index(w.n, i, j, k)] != v;
                solid += v;
            }
    return bad;
}

}

TEST_CASE("windows: voxelise gives a cell the value that it has in the whole grid, on every axis, with and without repair") {
    const Shape3 grid = {21, 19, 17};
    for (const Body& b : bodies())
        for (int axis = 0; axis < 3; ++axis)
            for (const bool repair : {false, true}) {
                CAPTURE(b.name);
                CAPTURE(axis);
                CAPTURE(repair);
                VoxelOptions o;
                o.axis = axis;
                o.repair = repair;
                VoxelReport rep;
                const std::vector<std::uint8_t> whole = voxelise(b.mesh, grid, o, &rep);
                CHECK((rep.odd_columns != 0) == (std::string(b.name) == "sphere with holes"));
                std::size_t solid = 0;
                for (const Window& w : windows(grid)) {
                    o.first = w.first;
                    const std::vector<std::uint8_t> part = voxelise(b.mesh, w.n, o);
                    CHECK(differ(grid, whole, w, part, solid) == 0u);
                }
                CHECK(solid > 1000u);
            }
}

TEST_CASE("windows: a mesh shape in a window of a grid has the cells and the ray axis of that grid") {
    const Shape3 grid = {21, 19, 17};
    const std::array<double, 3> origin = {-0.35, 0.2, 1.1};
    const double step = 0.5;
    for (const Body& b : bodies())
        for (const bool repair : {false, true}) {
            CAPTURE(b.name);
            CAPTURE(repair);
            Mesh m = b.mesh;   // in the units of the coarse grid
            for (auto& p : m.vertices)
                for (std::size_t a = 0; a < 3; ++a) p[a] = origin[a] + step * p[a];
            const geo::ShapePtr s = shape(m, repair, b.name);
            std::vector<geo::MeshNote> notes;
            const std::vector<std::uint8_t> whole = geo::rasterise_mapped(*s, grid, origin, {step, step, step}, std::nullopt, 1, &notes);
            REQUIRE(notes.size() == 1u);
            std::size_t solid = 0;
            for (const Window& w : windows(grid)) {
                std::array<double, 3> at{};
                for (std::size_t a = 0; a < 3; ++a) at[a] = origin[a] + step * static_cast<double>(w.first[a]);
                std::vector<geo::MeshNote> of_window;
                const std::vector<std::uint8_t> part = geo::rasterise_mapped(*s, w.n, at, {step, step, step}, std::nullopt, 1, &of_window, {}, geo::Frame::Whole{grid, origin, w.first});
                CHECK(differ(grid, whole, w, part, solid) == 0u);
                REQUIRE(of_window.size() == 1u);
                CHECK(of_window[0].axis == notes[0].axis);
            }
            CHECK(solid > 1000u);
        }
}
