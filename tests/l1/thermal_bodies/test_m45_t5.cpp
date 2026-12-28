#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>

#include "modules_core/m08_output.hpp"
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
    double dev = 0.0;
    double drift = 0.0;
    std::vector<std::pair<std::uint64_t, double>> history;
    Stats stats;
};

Out run_t5(const Geo& g, const char* kind, bool heat, std::uint64_t steps, Rule rule = Rule::production, const std::vector<std::string>& faults = {}) {
    Setup s;
    s.d3 = g.d3;
    s.box = g.slab.box;
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    BodyDecl b;
    b.thermal_kind = kind;
    b.T_w = 1.3;
    b.U = {kU, 0.0, 0.0};
    World w(s, 1.3f);
    const std::size_t N = w.cells();
    for (std::size_t n = 0; n < N; ++n) w.u[n] = static_cast<float>(kU);
    const std::vector<std::uint8_t> m0 = g.slab.mask(0.0);
    if (heat) {
        for (std::uint32_t z = 0; z < s.box[2]; ++z)
            for (std::uint32_t y = 0; y < s.box[1]; ++y)
                for (std::uint32_t x = 0; x < s.box[0]; ++x)
                    w.T[turbolbm_m41::index_of(s, x, y, z)] = static_cast<float>(1.0 + 0.1 * std::sin(2.0 * 3.14159265358979323846 * static_cast<double>(x) / static_cast<double>(s.box[0])));
    }
    const std::vector<float> T0 = w.T;
    Hand h(config_of(s, b, false, faults));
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
        mv.move(h.drv, g.slab.mask(static_cast<double>(t)), rule);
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
    REQUIRE(T.size() == N);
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

}

TEST_CASE("fixed-temperature body T_w = 1.3 in fluid at 1.3, 400 steps, max |T - T_w| / T_w <= 6.0e-7 on D2Q5 slab and block, D3Q7 slab and cube") {
    for (const Geo& g : {d2_slab(), d2_block(), d3_slab(), d3_cube()}) {
        const Out o = run_t5(g, "fixed", false, 400);
        INFO(g.name << ": max |T - T_w| / T_w = " << o.dev << ", " << o.stats.moves << " re-voxelisations, " << o.stats.covered << " covered and " << o.stats.uncovered << " uncovered cells");
        require_not_vacuous(o, 400);
        CHECK(o.dev <= 6.0e-7);
    }
}

TEST_CASE("adiabatic body in fluid at 1.3, 400 steps, max |T - 1.3| / 1.3 <= 6.0e-7 on all four geometries; control: plain bounce-back diverges") {
    for (const Geo& g : {d2_slab(), d2_block(), d3_slab(), d3_cube()}) {
        const Out o = run_t5(g, "adiabatic", false, 400);
        INFO(g.name << ": max |T - 1.3| / 1.3 = " << o.dev << ", " << o.stats.moves << " re-voxelisations, " << o.stats.covered << " covered and " << o.stats.uncovered << " uncovered cells");
        require_not_vacuous(o, 400);
        CHECK(o.dev <= 6.0e-7);
    }
    for (const Geo& g : {d2_slab(), d3_slab()}) {
        const Out o = run_t5(g, "adiabatic", false, 400, Rule::production, {"thermal_plain_moving_adiabatic"});
        INFO(g.name << " control (plain bounce-back): max |T - 1.3| / 1.3 = " << o.dev);
        CHECK(o.dev > 1.0e-3);
    }
}

TEST_CASE("heat drift of an adiabatic body moving 40 cells through T_0 = 1 + 0.1 sin(2 pi x / N_x), 800 steps, within the thresholds of the table (D2Q5 slab, D2Q5 block, D3Q7 cube); control: the rule of draft 4 gives its own, larger drift") {
    struct Row {
        Geo geo;
        double ref, threshold, draft4_ref;
    };
    const std::filesystem::path dir = turbolbm_m08::output_dir("m4_5");
    std::filesystem::create_directories(dir);
    std::ofstream csv(dir / "t5d_drift.csv"), ctl(dir / "t5d_control_draft4.csv"), hist(dir / "t5d_history.csv");
    csv << "geometry,rule,drift,reference,threshold\n";
    ctl << "geometry,drift_ext50,drift_draft4,draft4_reference\n";
    hist << "geometry,rule,step,drift\n";
    for (const Row& row : {Row{d2_slab(), 1.29e-3, 1.94e-3, 1.65e-3}, Row{d2_block(), 3.31e-4, 4.97e-4, 5.5e-4}, Row{d3_cube(), 9.0e-4, 1.35e-3, 1.08e-3}}) {
        const Out o = run_t5(row.geo, "adiabatic", true, 800);
        INFO(row.geo.name << ": drift " << o.drift << " (reference -" << row.ref << ", threshold " << row.threshold << "), " << o.stats.moves << " re-voxelisations");
        csv << row.geo.name << ",EXT-50," << o.drift << "," << -row.ref << "," << row.threshold << "\n";
        for (const auto& hp : o.history) hist << row.geo.name << ",EXT-50," << hp.first << "," << hp.second << "\n";
        require_not_vacuous(o, 800);
        CHECK(std::fabs(o.drift) <= row.threshold);
        CHECK(o.drift < 0.0);
        const Out old = run_t5(row.geo, "adiabatic", true, 800, Rule::draft4);
        INFO(row.geo.name << ": draft 4 " << old.drift << " (reference -" << row.draft4_ref << "), EXT-50 " << o.drift);
        ctl << row.geo.name << "," << o.drift << "," << old.drift << "," << -row.draft4_ref << "\n";
        for (const auto& hp : old.history) hist << row.geo.name << ",draft4," << hp.first << "," << hp.second << "\n";
        CHECK(std::fabs(old.drift + row.draft4_ref) <= 0.02 * row.draft4_ref);
        CHECK(std::fabs(o.drift) < std::fabs(old.drift));
    }
}
