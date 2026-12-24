#include <algorithm>
#include <cmath>
#include <set>

#include "m7_1_rig.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/api/impl.hpp"
#include "sim/refine/multilevel.hpp"

using namespace turbolbm_m71;

namespace {

struct Circle {
    double x, y, r;
};

ol::ShapeSpec circle(const Circle& c) {
    ol::ShapeSpec s;
    s.type = "Cylinder";
    s.args["center"] = {c.x, c.y, 0};
    s.args["radius"] = {c.r};
    s.args["axis"] = {2};
    s.interpolated = true;
    return s;
}

bool inside(const Circle& c, double x, double y) { return std::hypot(x - c.x, y - c.y) - c.r <= 1e-6; }

double exact_q(const Circle& c, double x, double y, double dx, double dy) {
    const double ax = x - c.x, ay = y - c.y;
    const double A = dx * dx + dy * dy, B = 2.0 * (ax * dx + ay * dy), C = ax * ax + ay * ay - c.r * c.r;
    const double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return 1.0;
    const double l = (-B - std::sqrt(disc)) / (2.0 * A);
    return l > 1.0 ? 1.0 : l;
}

template <class F>
void refused_with(F declare, const char* req, const char* word) {
    try {
        declare();
        FAIL("no refusal, expected " << req);
    } catch (const turbolbm::Error& e) {
        INFO(std::string(e.what()));
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).find(req) != std::string::npos);
        CHECK(std::string(e.what()).find(word) != std::string::npos);
    }
}

}

TEST_CASE("q of every patch against the exact circle, entry cells") {
    const std::vector<Circle> circles = {{20.3, 15.85, 3.1}, {46.3, 20.7, 2.6}};
    ol::Simulation sim(opts({56, 40, 1}, "D2Q9", 0.05));
    for (const Circle& c : circles) sim.geometry_add(circle(c), "wall");
    const std::uint32_t p1 = sim.add_refinement({8, 6, 0}, {32, 26, 1});
    const std::uint32_t p2 = sim.add_refinement({8, 8, 0}, {40, 32, 1}, p1);
    sim.finalize();
    turbolbm::sim::refine::MultiLevelEngine& ml = *turbolbm::SimulationTestAccess::impl(sim).ml_engine;
    const turbolbm::Lattice& L = turbolbm::lattice("d2q9");
    REQUIRE(ml.patch_count() == 3u);
    std::uint64_t total = 0;
    for (std::size_t p : {std::size_t{0}, std::size_t{p1}, std::size_t{p2}}) {
        CAPTURE(p);
        const turbolbm::sim::refine::PatchGeometry& g = ml.geometry(p);
        turbolbm::sim::Driver& drv = ml.driver(p);
        const std::vector<std::uint64_t> cells = drv.user_list_cells("ibb_q");
        const turbolbm::sim::RawState st = drv.raw_state();
        const auto it = std::find_if(st.fields.begin(), st.fields.end(), [](const auto& f) { return f.first == "ibb_q"; });
        REQUIRE(it != st.fields.end());
        const std::size_t E = cells.size();
        REQUIRE(it->second.size() == E * 19 * sizeof(float));
        CHECK(E > 0u);
        total += E;
        const std::uint32_t nx = g.shape[0], ny = g.shape[1];
        const auto inside_any = [&](double x, double y) {
            for (const Circle& c : circles)
                if (inside(c, x, y)) return true;
            return false;
        };
        std::set<std::uint64_t> want;
        for (std::uint32_t j = 0; j < ny; ++j)
            for (std::uint32_t i = 0; i < nx; ++i) {
                const auto x0 = g.coord0(i, j, 0);
                if (inside_any(x0[0], x0[1])) continue;
                for (int k = 1; k < 9; ++k) {
                    const auto& c = L.c[static_cast<std::size_t>(k)];
                    const std::uint32_t mi = static_cast<std::uint32_t>((static_cast<std::int64_t>(i) + c[0] + nx) % nx), mj = static_cast<std::uint32_t>((static_cast<std::int64_t>(j) + c[1] + ny) % ny);
                    const auto y0 = g.coord0(mi, mj, 0);
                    if (inside_any(y0[0], y0[1])) want.insert(static_cast<std::uint64_t>(i) + static_cast<std::uint64_t>(nx) * j);
                }
            }
        CHECK(want == std::set<std::uint64_t>(cells.begin(), cells.end()));
        std::size_t links = 0, bad = 0;
        double worst = 0.0;
        for (std::size_t e = 0; e < E; ++e) {
            const std::uint32_t i = static_cast<std::uint32_t>(cells[e] % nx), j = static_cast<std::uint32_t>(cells[e] / nx);
            const auto x0 = g.coord0(i, j, 0);
            for (int k = 0; k < 19; ++k) {
                float q = 0.0f;
                std::memcpy(&q, it->second.data() + (static_cast<std::size_t>(k) * E + e) * sizeof(float), sizeof(float));
                double want_q = 0.5;
                if (k >= 1 && k < 9) {
                    const auto& c = L.c[static_cast<std::size_t>(k)];
                    const double ex = x0[0] + c[0] * g.dx, ey = x0[1] + c[1] * g.dx;
                    for (const Circle& cc : circles)
                        if (inside(cc, ex, ey)) want_q = exact_q(cc, x0[0], x0[1], c[0] * g.dx, c[1] * g.dx);
                }
                if (want_q != 0.5) ++links;
                const double d = std::fabs(static_cast<double>(q) - want_q);
                worst = std::max(worst, d);
                bad += d < 1e-6 ? 0 : 1;
            }
        }
        MESSAGE("patch " << p << " (level " << g.level << "): " << E << " entry cells, " << links << " interpolated links, largest |q - q_exact| " << worst);
        CHECK(bad == 0u);
        CHECK(links > 0u);
    }
    CHECK(turbolbm::SimulationTestAccess::impl(sim).ibb_entries == total);
    {
        const auto& per = turbolbm::SimulationTestAccess::impl(sim).ibb_patch_entries;
        REQUIRE(per.size() == 3u);
        CHECK(per[0][1] > 0u);
        CHECK(per[0][1] < per[0][0]);
        CHECK(per[1][1] == per[1][0]);
        CHECK(per[2][1] == 0u);
        const std::string d = sim.describe();
        CHECK(d.find("entry cells of ibb_q over all patches") != std::string::npos);
        CHECK(d.find("in covered cells, duplicates") != std::string::npos);
    }
    sim.run(4);
    CHECK(sim.time() == 4u);
}

TEST_CASE("refusals with mesh refinement") {
    const auto make = [](const Circle& c) {
        ol::Simulation s(opts({56, 40, 1}, "D2Q9", 0.05));
        s.geometry_add(circle(c), "wall");
        s.add_refinement({16, 8, 0}, {40, 32, 1});
        return s;
    };
    SUBCASE("a body crossing the interface") {
        refused_with([&] { make({17.0, 20.3, 3.0}).finalize(); }, "BND-16", "crossing a level interface");
    }
    SUBCASE("3 clear coarse cells outside the box (the root cells of the circle reach x = 12, the box starts at 16)") {
        refused_with([&] { make({10.0, 20.3, 2.2}).finalize(); }, "BND-16", "4 outside the box of patch 1");
    }
    SUBCASE("only the fine raster sees the body, 3 fine cells from the interface") {
        refused_with([&] { make({17.25, 20.25, 0.3}).finalize(); }, "BND-16", "coarse-fine interface of that patch");
    }
    SUBCASE("4 clear coarse cells outside the box: accepted") {
        ol::Simulation s = make({10.0, 20.3, 1.6});
        s.finalize();
        s.run(2);
        CHECK(s.time() == 2u);
    }
    SUBCASE("a body next to a non-periodic x- wall, the child box touching x+: accepted (the shell scan does not wrap a non-periodic axis)") {
        ol::Simulation s(opts({56, 40, 1}, "D2Q9", 0.05));
        s.boundary("x-", cond("Wall"));
        s.boundary("x+", cond("Wall"));
        s.geometry_add(circle({2.0, 7.0, 1.2}), "wall");
        s.add_refinement({24, 8, 0}, {56, 32, 1});
        s.finalize();
        s.run(2);
        CHECK(s.time() == 2u);
        CHECK(turbolbm::SimulationTestAccess::impl(s).ibb_entries > 0u);
    }
    SUBCASE("the sponge layer with mesh refinement") {
        refused_with(
            [] {
                ol::Options o = opts({56, 40, 1}, "D2Q9", 0.05);
                ol::Sponge sp;
                sp.faces = {"y+"};
                sp.thickness = 4;
                o.sponge = sp;
                ol::Simulation s(o);
                s.boundary("y-", cond("Wall"));
                s.boundary("y+", cond("Wall"));
                s.add_refinement({16, 8, 0}, {40, 32, 1});
                s.finalize();
            },
            "BND-16", "the sponge layer cannot be used with mesh refinement");
    }
}

TEST_CASE("D3Q19 interpolated sphere on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu())) {
    ol::Options o = opts({192, 64, 64}, "D3Q19", 0.04);
    o.devices = turbolbm_test::test_devices(true);
    ol::Simulation sim(o);
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args["center"] = {12.3, 11.6, 12.2};
    s.args["radius"] = {4.0};
    s.interpolated = true;
    sim.geometry_add(s, "wall");
    sim.run(30);
    CHECK(sim.time() == 30u);
    const std::vector<float> f = read_raw(sim, "f32").incoming;
    std::size_t nonzero = 0;
    for (const float v : f) nonzero += v != 0.0f ? 1 : 0;
    CHECK(nonzero == 0u);
}
