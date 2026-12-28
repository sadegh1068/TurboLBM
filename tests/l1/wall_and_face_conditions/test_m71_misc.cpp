#include <functional>

#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

std::vector<float> pops(ol::Simulation& sim) { return read_raw(sim, "f32").incoming; }

std::size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += bits(a[i]) != bits(b[i]) ? 1 : 0;
    return d;
}

ol::Simulation all_sim() {
    AllBox b;
    ol::Simulation sim(all_options(b));
    all_declare(sim, b);
    return sim;
}

template <class F>
void refused(F declare, const char* req) {
    try {
        declare();
        FAIL("no refusal, expected " << req);
    } catch (const turbolbm::Error& e) {
        INFO(std::string(e.what()));
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).find(req) != std::string::npos);
    }
}

}

TEST_CASE("test 6: determinism") {
    ol::Simulation a = all_sim(), b = all_sim();
    a.run(100);
    a.run(100);
    b.run(200);
    CHECK(ndiff(pops(a), pops(b)) == 0u);
}

TEST_CASE("test 6: checkpoint round trip") {
    const fs::path root = out() / "checkpoint";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    std::vector<float> ref;
    {
        AllBox b;
        ol::Simulation sim(all_options(b));
        all_declare(sim, b);
        sim.checkpoint(root, 1000000);
        sim.run(100);
        sim.write_checkpoint();
        sim.run(100);
        ref = pops(sim);
    }
    ol::Simulation r = ol::Simulation::restart(root);
    REQUIRE(r.time() == 100u);
    r.run(100);
    CHECK(ndiff(pops(r), ref) == 0u);
    const std::string d = r.describe();
    CHECK(d.find("boundary.wet_face: face x- RegularisedInlet") != std::string::npos);
    CHECK(d.find("boundary.sponge: faces y+ chi 1.2") != std::string::npos);
    CHECK(d.find("boundary.interpolated: ") != std::string::npos);
}

TEST_CASE("test 6: describe") {
    ol::Simulation sim = all_sim();
    const std::string d = sim.describe();
    MESSAGE(d);
    CHECK(d.find("boundary.wet_face: face x- RegularisedInlet velocity (0.03, 0, 0)") != std::string::npos);
    CHECK(d.find("boundary.wet_face: face x+ RegularisedOutlet density 1.002") != std::string::npos);
    CHECK(d.find("boundary.wet_face: face y- FreeSlip") != std::string::npos);
    CHECK(d.find("show the inputs") != std::string::npos);
    CHECK(d.find("boundary.sponge: faces y+ chi 1.2; thickness 4, offset 1") != std::string::npos);
    CHECK(d.find("target density 1 velocity (0.01, 0, 0)") != std::string::npos);
    const std::size_t at = d.find("boundary.interpolated: ");
    REQUIRE(at != std::string::npos);
    CHECK(std::stoul(d.substr(at + 23)) > 0u);
}

namespace {

ol::Options o2() { return opts({16, 12, 1}, "D2Q9", 0.05); }
ol::Options o3() { return opts({16, 12, 8}, "D3Q19", 0.05); }
void wet(ol::Simulation& s) {
    s.boundary("x-", inlet());
    s.boundary("x+", outlet());
}
ol::Sponge sponge(const char* face, double chi = 1.0) {
    ol::Sponge sp;
    sp.faces = {face};
    sp.thickness = 4;
    sp.strength = chi;
    return sp;
}
ol::ShapeSpec interp(ol::ShapeSpec s) {
    s.interpolated = true;
    return s;
}
ol::Motion still() {
    ol::Motion m;
    m.times = {0.0, 1000.0};
    m.position = {{8, 6, 0}, {8, 6, 0}};
    return m;
}
ol::Particles particles(const char* coupling) {
    ol::Particles p;
    p.coupling = coupling;
    p.capacity = 16;
    return p;
}

struct Row {
    const char* what;
    const char* req;
    std::function<ol::Options()> options;
    std::function<void(ol::Simulation&)> declare;
};

}

TEST_CASE("test 6: refusals") {
    const std::vector<Row> rows = {
        {"wet face with a wall opposite", "BND-8", o2, [](ol::Simulation& s) { s.boundary("x-", inlet()); s.boundary("x+", cond("Wall")); }},
        {"velocity face meets velocity or pressure face", "BND-8", o2, [](ol::Simulation& s) { wet(s); s.boundary("y-", outlet()); }},
        {"velocity face meets equilibrium face", "BND-8", o2, [](ol::Simulation& s) { wet(s); s.boundary("y-", cond("EquilibriumBoundary")); }},
        {"velocity face meets open face", "BND-8", o2, [](ol::Simulation& s) { wet(s); s.boundary("y-", cond("CharacteristicBoundary")); }},
        {"slip face meets slip face", "BND-8", o2, [](ol::Simulation& s) { s.boundary("x-", slip()); s.boundary("y-", slip()); s.boundary("x+", cond("PressureOutlet")); s.boundary("y+", cond("PressureOutlet")); }},
        {"slip face meets open face", "BND-8", o2, [](ol::Simulation& s) { s.boundary("x-", slip()); s.boundary("x+", cond("PressureOutlet")); s.boundary("y-", cond("CharacteristicBoundary")); }},
        {"fewer than 3 cells along the normal", "BND-8", [] { return opts({2, 12, 1}, "D2Q9", 0.05); }, wet},
        {"z face of a 2D lattice", "BND-8", o2, [](ol::Simulation& s) { s.boundary("z-", slip()); }},
        {"periodic opposite face", "BND-8", o2, [](ol::Simulation& s) { s.boundary("x-", inlet()); }},
        {"sponge strength at 4 / omega", "BND-11", [] { ol::Options o = opts({40, 40, 1}, "D2Q9", 0.05); o.sponge = sponge("x-", 4.0 * (3 * 0.05 + 0.5)); return o; }, [](ol::Simulation&) {}},
        {"sponge with TRT", "BND-11", [] { ol::Options o = o2(); o.collision.kind = "TRT"; o.sponge = sponge("y-"); return o; }, [](ol::Simulation&) {}},
        {"sponge with a force:f module", "BND-11", [] { ol::Options o = o2(); o.sponge = sponge("y-"); return o; }, [](ol::Simulation& s) { s.add_body_force({1e-6, 0, 0}); }},
        {"more than one block", "BND-16", [] { ol::Options o = o2(); o.blocks = {2, 1, 1}; return o; }, wet},
        {"mesh refinement", "BND-16", o3, [](ol::Simulation& s) { wet(s); s.add_refinement({4, 4, 2}, {8, 8, 6}); }},
        {"lattice D3Q15 with interpolated links", "BND-16", [] { return opts({16, 12, 8}, "D3Q15", 0.05); }, [](ol::Simulation& s) { s.geometry_add(interp(box({2, 2, 2}, {4, 4, 4})), "wall"); }},
        {"lattice D3Q27 with wet faces", "BND-16", [] { return opts({16, 12, 8}, "D3Q27", 0.05); }, wet},
        {"lattice D3Q27", "BND-16", [] { ol::Options o = opts({16, 12, 8}, "D3Q27", 0.05); o.sponge = sponge("y-"); return o; }, [](ol::Simulation&) {}},
        {"free surface", "BND-16", [] { ol::Options o = o2(); o.free_surface = ol::FreeSurface{}; return o; }, wet},
        {"phase field", "BND-16", [] { ol::Options o = o2(); o.phase_field = ol::PhaseField{}; return o; }, wet},
        {"thermal", "BND-16", [] { ol::Options o = o2(); ol::Thermal t; t.alpha = 0.1; o.thermal = t; return o; }, wet},
        {"implicit wall mode", "BND-16", [] { ol::Options o = o2(); o.wall_mode = "implicit"; return o; }, wet},
        {"force:f module with wet faces", "BND-16", o2, [](ol::Simulation& s) { wet(s); s.add_body_force({1e-6, 0, 0}); }},
        {"WALE with wet faces", "BND-16", o2, [](ol::Simulation& s) { wet(s); s.add_subgrid("wale", 0.5); }},
        {"HRR with wet faces", "BND-16", [] { ol::Options o = o2(); o.collision.kind = "HRR"; return o; }, wet},
        {"sponge with open face", "BND-16", [] { ol::Options o = o2(); o.sponge = sponge("y-"); return o; }, [](ol::Simulation& s) { s.boundary("x-", cond("Wall")); s.boundary("x+", cond("CharacteristicBoundary")); }},
        {"one-way particles with wet faces", "BND-16", [] { ol::Options o = o2(); o.particles = {particles("one_way")}; return o; }, wet},
        {"two-way particles with the sponge", "BND-16", [] { ol::Options o = o2(); o.sponge = sponge("y-"); o.particles = {particles("two_way")}; return o; }, [](ol::Simulation&) {}},
        {"moving bodies with interpolated links", "BND-16", o2, [](ol::Simulation& s) { s.geometry_add_moving(box({7, 5, -1}, {9, 7, 1}), still()); s.geometry_add(interp(box({2, 2, -1}, {4, 4, 1})), "wall"); }},
        {"moving bodies with wet faces", "BND-16", o2, [](ol::Simulation& s) { wet(s); s.geometry_add_moving(box({7, 5, -1}, {9, 7, 1}), still()); }},
        {"interpolated shape of kind moving_wall", "BND-16", o2, [](ol::Simulation& s) { s.geometry_add(interp(box({2, 2, -1}, {4, 4, 1})), "moving_wall", std::array<double, 3>{0.01, 0, 0}); }},
        {"interpolated wall cell next to a wet-face cell", "BND-16", o2, [](ol::Simulation& s) { wet(s); s.geometry_add(interp(box({-1, 4, -1}, {1, 6, 1})), "wall"); }},
        {"interpolated wall cell next to an equilibrium cell", "BND-16", o2, [](ol::Simulation& s) { s.boundary("x-", cond("EquilibriumBoundary")); s.boundary("x+", cond("Wall")); s.geometry_add(interp(box({-1, 4, -1}, {1, 6, 1})), "wall"); }},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.what));
        refused([&] {
            ol::Simulation sim(r.options());
            r.declare(sim);
            sim.finalize();
        }, r.req);
    }
}
