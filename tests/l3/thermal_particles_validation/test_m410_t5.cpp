#include <doctest/doctest.h>

#include <stdexcept>

#include "m4_10_gate.hpp"
#include "thermal_body_rig.hpp"

namespace {

using namespace turbolbm_m45;
using turbolbm_m09b::floats_of;

constexpr double kU = 0.05;

struct Geo {
    const char* name;
    bool d3;
    Slab slab;
};

Geo d2_slab() { return Geo{"D2Q5 slab 128 x 1", false, Slab{{128, 1, 1}, 20, {0, 0}, {0, 0}, 10.5, kU}}; }
Geo d2_block() { return Geo{"D2Q5 block 96 x 48", false, Slab{{96, 48, 1}, 16, {16, 32}, {0, 0}, 10.5, kU}}; }
Geo d3_slab() { return Geo{"D3Q7 slab 96 x 1 x 1", true, Slab{{96, 1, 1}, 20, {0, 0}, {0, 0}, 10.5, kU}}; }
Geo d3_cube() { return Geo{"D3Q7 cube 64 x 32 x 32", true, Slab{{64, 32, 32}, 12, {10, 22}, {10, 22}, 10.5, kU}}; }

struct Out {
    double dev = 0.0, drift = 0.0;
    std::vector<std::pair<std::uint64_t, double>> history;
    Stats stats;
};

Out run_t5(const Geo& g, const char* kind, bool heat, std::uint64_t steps) {
    Setup s;
    s.d3 = g.d3;
    s.box = g.slab.box;
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    s.streaming = turbolbm_g4::streaming();
    BodyDecl b;
    b.thermal_kind = kind;
    b.T_w = 1.3;
    b.U = {kU, 0.0, 0.0};
    World w(s, 1.3f);
    const std::size_t N = w.cells();
    for (std::size_t n = 0; n < N; ++n) w.u[n] = static_cast<float>(kU);
    const std::vector<std::uint8_t> m0 = g.slab.mask(0.0);
    if (heat)
        for (std::uint32_t z = 0; z < s.box[2]; ++z)
            for (std::uint32_t y = 0; y < s.box[1]; ++y)
                for (std::uint32_t x = 0; x < s.box[0]; ++x)
                    w.T[turbolbm_m41::index_of(s, x, y, z)] = static_cast<float>(1.0 + 0.1 * std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(x) / static_cast<double>(s.box[0])));
    const std::vector<float> T0 = w.T;
    Hand h(config_of(s, b, false, {}));
    Mover mv(w, h.built.registry.celltypes, b);
    mv.stamp(w, m0);
    mv.load(h.drv, w);
    h.drv.setup();
    double H0 = 0.0, scale = 0.0;
    for (std::size_t n = 0; n < N; ++n)
        if (m0[n] == 0) {
            H0 += static_cast<double>(T0[n]) - 1.0;
            scale += std::fabs(static_cast<double>(T0[n]) - 1.0);
        }
    Out o;
    for (std::uint64_t t = 1; t <= steps; ++t) {
        h.drv.run(1, "lean");
        mv.move(h.drv, g.slab.mask(static_cast<double>(t)), Rule::production);
        if (heat && t % 20 == 0 && t < steps) {
            const std::vector<float> Tt = floats_of(h.drv.read("T"));
            double H = 0.0;
            for (std::size_t n = 0; n < N; ++n)
                if (mv.mask[n] == 0) H += static_cast<double>(Tt[n]) - 1.0;
            o.history.emplace_back(t, (H - H0) / scale);
        }
    }
    REQUIRE(h.drv.step() == steps);
    const std::vector<float> T = floats_of(h.drv.read("T"));
    o.stats = mv.stats;
    if (!heat) {
        const double exact = static_cast<double>(1.3f);
        for (std::size_t n = 0; n < N; ++n)
            if (mv.mask[n] == 0) o.dev = std::max(o.dev, std::fabs(static_cast<double>(T[n]) - exact) / exact);
    } else {
        double H1 = 0.0;
        for (std::size_t n = 0; n < N; ++n)
            if (mv.mask[n] == 0) H1 += static_cast<double>(T[n]) - 1.0;
        o.drift = (H1 - H0) / scale;
        o.history.emplace_back(steps, o.drift);
    }
    return o;
}

void require_not_vacuous(const Out& o, std::uint64_t steps) {
    CHECK(o.stats.moves + 1 >= steps / 20);
    CHECK(o.stats.covered > 0);
    CHECK(o.stats.uncovered > 0);
}

double run_band_adiabatic(bool d3) {
    turbolbm_m42::World w = turbolbm_m42::band_world(d3, "adiabatic");
    w.s.streaming = turbolbm_g4::streaming();
    turbolbm_m42::Extras x;
    x.moving = true;
    turbolbm_m42::Sim sim(w.s, x);
    sim.load(w);
    sim.drv.setup();
    sim.drv.run(3000, "lean");
    return turbolbm_m42::max_rel_dev(w, sim.read_floats("T"), static_cast<double>(static_cast<float>(1.3)));
}

}

TEST_CASE("(b), (c) moving body at the gate size: fixed and adiabatic body in uniform fluid at 1.3 (four geometries, 400 steps) and the adiabatic band (3000 steps), max deviation") {
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv csv({"case", "geometry_index", "max_rel_dev", "re_voxelisations", "covered", "uncovered"});
    double worst = 0.0;
    const Geo geos[4] = {d2_slab(), d2_block(), d3_slab(), d3_cube()};
    for (int c = 0; c < 2; ++c)
        for (int gi = 0; gi < 4; ++gi) {
            const Out o = run_t5(geos[gi], c == 0 ? "fixed" : "adiabatic", false, 400);
            INFO(geos[gi].name << (c == 0 ? " fixed" : " adiabatic"));
            require_not_vacuous(o, 400);
            csv.row({c == 0 ? 1.0 : 2.0, static_cast<double>(gi), o.dev, static_cast<double>(o.stats.moves), static_cast<double>(o.stats.covered), static_cast<double>(o.stats.uncovered)});
            MESSAGE("T5 " << (c == 0 ? "(a) " : "(b) ") << geos[gi].name << ": max dev " << o.dev << ", " << o.stats.moves << " re-voxelisations");
            worst = std::max(worst, o.dev);
        }
    for (const bool d3 : {false, true}) {
        const double e = run_band_adiabatic(d3);
        csv.row({3.0, d3 ? 1.0 : 0.0, e, 0.0, 0.0, 0.0});
        MESSAGE("T5 (c) " << (d3 ? "D3Q7" : "D2Q5") << " band: max dev " << e);
        worst = std::max(worst, e);
    }
    csv.write(turbolbm_g4::case_dir("T5") / "t5_abc.csv");
    turbolbm_g4::judge("T5", "T5abc", worst, clock, "(a) 8 runs, (b) 8 runs, (c) 2 runs");
}

TEST_CASE("heat drift of an adiabatic body moving 40 cells through T_0 = 1 + 0.1 sin(2 pi x / N_x), 800 steps: D2Q5 slab, D2Q5 block, D3Q7 cube") {
    turbolbm_g4::Clock clock;
    struct Row {
        Geo geo;
        const char* key;
        double ref;
    };
    turbolbm_g4::Csv hist({"geometry_index", "step", "drift"});
    turbolbm_g4::Csv sum({"geometry_index", "drift", "reference", "re_voxelisations"});
    int gi = 0;
    for (const Row& row : {Row{d2_slab(), "T5d_slab", 1.29e-3}, Row{d2_block(), "T5d_block", 3.31e-4}, Row{d3_cube(), "T5d_cube", 9.0e-4}}) {
        const Out o = run_t5(row.geo, "adiabatic", true, 800);
        INFO(row.geo.name);
        require_not_vacuous(o, 800);
        CHECK(o.drift < 0.0);
        for (const auto& hp : o.history) hist.row({static_cast<double>(gi), static_cast<double>(hp.first), hp.second});
        sum.row({static_cast<double>(gi), o.drift, -row.ref, static_cast<double>(o.stats.moves)});
        turbolbm_g4::judge("T5d", row.key, std::fabs(o.drift), clock, std::string(row.geo.name) + ", drift " + std::to_string(o.drift));
        ++gi;
    }
    hist.write(turbolbm_g4::case_dir("T5") / "t5d_history.csv");
    sum.write(turbolbm_g4::case_dir("T5") / "t5d_drift.csv");
}
