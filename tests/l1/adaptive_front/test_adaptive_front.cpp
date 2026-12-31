#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../../common/test_devices.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace {

namespace tl = turbolbm;
namespace rf = turbolbm::sim::refine;
using V3 = std::array<double, 3>;
using U3 = std::array<std::uint32_t, 3>;

tl::Options options(U3 shape) {
    tl::Options o;
    o.shape = shape;
    o.lattice = shape[2] == 1 ? "D2Q9" : "D3Q19";
    o.collision.kind = "TRT";
    o.collision.viscosity = 0.02;
    o.devices = turbolbm_test::test_devices();
    return o;
}

/* An ASCII STL of a closed surface, its corners given in order. */
tl::ShapeSpec mesh(const std::string& name, const std::vector<V3>& p, const std::vector<std::array<int, 3>>& triangles) {
    const std::filesystem::path dir = std::filesystem::path("test-output") / "adaptive_front";
    std::filesystem::create_directories(dir);
    std::ofstream f(dir / (name + ".stl"));
    f.precision(17);
    f << "solid s\n";
    for (const auto& t : triangles) {
        f << "facet normal 0 0 0\nouter loop\n";
        for (const int i : t) f << "vertex " << p[static_cast<std::size_t>(i)][0] << " " << p[static_cast<std::size_t>(i)][1] << " " << p[static_cast<std::size_t>(i)][2] << "\n";
        f << "endloop\nendfacet\n";
    }
    f << "endsolid s\n";
    tl::ShapeSpec s;
    s.type = "Mesh";
    s.path = (std::filesystem::path("test-output") / "adaptive_front").generic_string() + "/" + name + ".stl";
    return s;
}
tl::ShapeSpec box_mesh(const std::string& name, V3 a, V3 b) {
    std::vector<V3> p;
    for (int i = 0; i < 8; ++i) p.push_back({(i & 1) != 0 ? b[0] : a[0], (i & 2) != 0 ? b[1] : a[1], (i & 4) != 0 ? b[2] : a[2]});
    return mesh(name, p, {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}});
}
tl::ShapeSpec octahedron(const std::string& name, V3 c, double r) {
    std::vector<V3> p;
    for (std::size_t a = 0; a < 3; ++a)
        for (const double s : {-r, r}) {
            V3 v = c;
            v[a] += s;
            p.push_back(v);
        }
    return mesh(name, p, {{1, 3, 5}, {3, 0, 5}, {0, 2, 5}, {2, 1, 5}, {3, 1, 4}, {0, 3, 4}, {2, 0, 4}, {1, 2, 4}});
}

struct Compared {
    std::size_t ghosts = 0, walls = 0, different = 0;
};
/* The kind of every ghost cell of every eligible block with walls against that of the interior cell it copies. */
template <class Impl>
Compared compare_ghosts(Impl& im, std::uint32_t level) {
    Compared out;
    const rf::TileGrid& g = im.ml_engine->tile_grid(level);
    const auto& walls = im.amr_state->walls[level - 1];
    const auto& layout = im.ml_engine->built_model(level).registry.celltypes;
    const auto* kind = layout.find("kind");
    const std::size_t w = turbolbm::model::elem_bytes(layout.elem());
    const std::vector<std::uint8_t>& ok = im.amr_state->plan.eligible[level - 1];
    const U3 T = g.tile_shape(), n = g.candidates();
    const std::int64_t G = rf::TileGrid::kGhost, W = 2 * g.spec().block;
    const auto wall = [&](const std::vector<std::byte>& v, std::size_t c) {
        std::uint32_t x = 0;
        std::memcpy(&x, v.data() + c * w, w);
        return (x & kind->mask()) != kind->code("fluid");
    };
    for (const auto& [id, words] : walls) {
        const U3 at = g.index(id);
        for (std::size_t c = 0; c < g.tile_cells(); ++c) {
            const U3 l = {static_cast<std::uint32_t>(c % T[0]), static_cast<std::uint32_t>(c / T[0] % T[1]), static_cast<std::uint32_t>(c / T[0] / T[1])};
            U3 owner{}, in{};
            for (std::size_t a = 0; a < static_cast<std::size_t>(g.spec().dim); ++a) {   // the grids of this test are periodic
                const std::int64_t ext = W * n[a], x = ((W * at[a] + l[a] - G) % ext + ext) % ext;
                owner[a] = static_cast<std::uint32_t>(x / W);
                in[a] = static_cast<std::uint32_t>(x % W + G);
            }
            const std::uint32_t o = g.id(owner);
            if (o == id || (!ok.empty() && ok[o] == 0)) continue;
            const auto it = walls.find(o);
            const bool mine = wall(words, c), theirs = it != walls.end() && wall(it->second, in[0] + T[0] * (in[1] + static_cast<std::size_t>(T[1]) * in[2]));
            ++out.ghosts;
            out.walls += theirs;
            out.different += mine != theirs;
        }
    }
    return out;
}

}

TEST_CASE("sim.amr: a ghost cell of a tile has the kind of the cell that it copies, for meshes with faces on cell centres") {
    struct Case {
        U3 shape;
        tl::ShapeSpec body;
    };
    const Case cases[] = {
        {{32, 32, 1}, box_mesh("flat", {10.25, 10.25, -1.0}, {20.25, 24.25, 1.0})},
        {{16, 16, 16}, box_mesh("box", {5.25, 5.25, 5.25}, {10.25, 12.25, 9.25})},
        {{16, 16, 16}, octahedron("octahedron", {8.25, 7.75, 8.25}, 5.0)},
        {{16, 16, 16}, octahedron("inexact", {8.1, 7.7, 8.3}, 4.6)},   // coordinates that are no binary fractions
        {{16, 16, 16}, box_mesh("periodic", {-0.5, 3.25, 3.25}, {4.25, 9.25, 12.25})},
    };
    for (const Case& c : cases) {
        CAPTURE(c.body.path);
        tl::Simulation sim(options(c.shape));
        sim.geometry_add(c.body, "wall");
        tl::Amr a;
        a.levels = 2;
        a.block = 4;
        a.buffer = 2;
        a.every = 0;
        sim.amr(a);
        sim.finalize();
        for (const std::uint32_t level : {1u, 2u}) {
            CAPTURE(level);
            const Compared r = compare_ghosts(tl::SimulationTestAccess::impl(sim), level);
            CHECK(r.ghosts > 100);
            CHECK(r.walls > 10);
            CHECK(r.different == 0);
        }
        sim.run(4);
    }
}

TEST_CASE("sim.amr: with little memory every level gets the same share of its candidates, the run says so and goes on") {
    tl::Simulation sim(options({64, 64, 1}));
    sim.init("u", "0.05*sin(2*pi*y/64), 0.05*sin(2*pi*x/64)", {}, false);
    tl::Amr a;
    a.levels = 2;
    a.block = 4;
    a.buffer = 2;
    a.refine = 1e-6;   // every block is wanted
    a.every = 2;
    sim.amr(a);
    auto& im = tl::SimulationTestAccess::impl(sim);
    im.amr_state->device_bytes = std::uint64_t{4} << 20;
    im.amr_state->slots_only = true;
    sim.finalize();
    const tl::AmrInfo info = sim.amr_info();
    REQUIRE(info.levels.size() == 2u);
    std::uint64_t bytes = 0;
    for (std::uint32_t l = 1; l <= 2; ++l) {
        const auto& v = info.levels[l - 1];
        CHECK(v.candidates == (l == 1 ? 256u : 1024u));
        CHECK(v.capacity >= 4u);
        CHECK(v.capacity < v.candidates);
        bytes += im.ml_engine->built_model(l).registry.fields.footprint_bytes();
    }
    const double s1 = static_cast<double>(info.levels[0].capacity) / 256.0, s2 = static_cast<double>(info.levels[1].capacity) / 1024.0;
    CHECK(std::abs(s1 - s2) < 1.0 / 256.0);
    CHECK(bytes <= std::uint64_t{2} << 20);   // half for a GPU; a CPU runtime gets a quarter
    const std::vector<std::string> warnings = sim.warnings();
    CHECK(std::count_if(warnings.begin(), warnings.end(), [](const std::string& w) { return w.find("max_tiles is chosen by the memory") != std::string::npos && w.find(" of 256") != std::string::npos; }) == 1);
    sim.run(6);
    CHECK(sim.amr_info().dropped > 0u);
}
