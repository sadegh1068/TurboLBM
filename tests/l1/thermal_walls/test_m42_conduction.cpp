#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "modules_core/m08_output.hpp"
#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

namespace {

constexpr double kTh = 1.5, kTc = 0.5, kH = 32.0;

double T_exact(std::uint32_t y) { return kTh + (kTc - kTh) * (static_cast<double>(y) - 0.5) / kH; }

struct Case {
    bool d3;
    double tau_T;
    double threshold;
    double reference;
};
const Case kCases[6] = {{true, 0.6, 1.57e-3, 1.57e-4}, {true, 1.0, 3.25e-4, 3.25e-5}, {true, 1.5, 1.02e-4, 1.02e-5}, {false, 0.6, 1.02e-3, 1.02e-4}, {false, 1.0, 2.33e-4, 2.33e-5}, {false, 1.5, 7.33e-5, 7.33e-6}};

World conduction_world(const Case& c, bool exact_start) {
    Setup s;
    s.d3 = c.d3;
    s.box = {4, 34, c.d3 ? 4u : 1u};
    s.omega = 1.0 / 0.8;
    s.tau_T = c.tau_T;
    s.T0 = s.T_ref = 1.0;
    World w(s);
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < 34; ++y)
            for (std::uint32_t x = 0; x < 4; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                if (y == 0 || y == 33) {
                    w.kind[n] = "wall";
                    w.tkind[n] = "fixed";
                    w.T[n] = static_cast<float>(y == 0 ? kTh : kTc);
                } else {
                    const double pert = exact_start ? 0.0 : 0.1 * std::sin(std::numbers::pi * (static_cast<double>(y) - 0.5) / kH);
                    w.T[n] = static_cast<float>(T_exact(y) + pert);
                }
            }
    return w;
}

template <class Ex>
double rel_l2(const World& w, const std::vector<float>& T, Ex ex) {
    double num = 0.0, den = 0.0;
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] != "fluid") continue;
        const std::uint32_t y = static_cast<std::uint32_t>((n / w.s.box[0]) % w.s.box[1]);
        const double e = ex(y);
        num += (static_cast<double>(T[n]) - e) * (static_cast<double>(T[n]) - e);
        den += e * e;
    }
    return std::sqrt(num / den);
}

std::uint64_t steps_of(const Case& c) {
    const double cs2 = c.d3 ? 0.25 : 1.0 / 3.0;
    const double alpha = cs2 * (c.tau_T - 0.5);
    return static_cast<std::uint64_t>(std::ceil(16.0 * kH * kH / (std::numbers::pi * std::numbers::pi * alpha)));
}

}

TEST_CASE("1D conduction between two fixed-temperature walls: rel L2 against the linear profile, walls half-way, D3Q7 and D2Q5, three tau_T") {
    for (const Case& c : kCases) {
        INFO((c.d3 ? "D3Q7" : "D2Q5") << ", tau_T = " << c.tau_T);
        const World w = conduction_world(c, false);
        Sim sim(w.s);
        sim.load(w);
        sim.drv.setup();
        const std::uint64_t n = steps_of(c);
        sim.drv.run(n, "lean");
        const std::vector<float> T = sim.read_floats("T");
        const double err = rel_l2(w, T, T_exact);
        const double err_nodes = rel_l2(w, T, [](std::uint32_t y) { return kTh + (kTc - kTh) * static_cast<double>(y) / 33.0; });
        MESSAGE((c.d3 ? "D3Q7" : "D2Q5") << " tau_T " << c.tau_T << ", " << n << " steps: rel L2 " << err << " (threshold " << c.threshold << ", FP32 reference " << c.reference << "), walls-on-nodes model " << err_nodes);
        CHECK(err <= c.threshold);
        CHECK(err_nodes > 5e-3);
        for (std::size_t i = 0; i < w.cells(); ++i)
            if (w.kind[i] == "wall") CHECK(turbolbm_m09b::bits_of(T[i]) == turbolbm_m09b::bits_of(w.T[i]));
        turbolbm_m09b::Csv17 csv({"y", "T", "T_exact", "T_walls_on_nodes"});
        for (std::uint32_t y = 0; y < 34; ++y) {
            double sum = 0.0;
            std::size_t cnt = 0;
            for (std::size_t i = 0; i < w.cells(); ++i)
                if ((i / w.s.box[0]) % w.s.box[1] == y) {
                    sum += T[i];
                    ++cnt;
                }
            const double ex = y == 0 ? kTh : (y == 33 ? kTc : T_exact(y));
            csv.row({static_cast<double>(y), sum / static_cast<double>(cnt), ex, kTh + (kTc - kTh) * static_cast<double>(y) / 33.0});
        }
        const auto dir = turbolbm_m08::output_dir("m42_conduction");
        csv.write(dir / (std::string(c.d3 ? "d3q7" : "d2q5") + "_tau" + std::to_string(c.tau_T).substr(0, 3) + ".csv"));
    }
}

TEST_CASE("the exact linear profile is a fixed point of the anti-bounce-back (round-off level), tau_T independent") {
    for (const Case& c : kCases) {
        INFO((c.d3 ? "D3Q7" : "D2Q5") << ", tau_T = " << c.tau_T);
        const World w = conduction_world(c, true);
        Sim sim(w.s);
        sim.load(w);
        sim.drv.setup();
        sim.drv.run(2000, "lean");
        const double err = rel_l2(w, sim.read_floats("T"), T_exact);
        MESSAGE((c.d3 ? "D3Q7" : "D2Q5") << " tau_T " << c.tau_T << ": exact start, 2000 steps, rel L2 " << err << " (bound " << 3.0 * c.reference << ")");
        CHECK(err <= 3.0 * c.reference);
    }
}

TEST_CASE("negative control: an adiabatic wall in place of the fixed one does not conduct (the criterion sees the wall rule)") {
    const Case c = kCases[1];
    World w = conduction_world(c, true);
    for (std::size_t n = 0; n < w.cells(); ++n)
        if (w.kind[n] == "wall") w.tkind[n] = "adiabatic";
    Sim sim(w.s);
    sim.load(w);
    sim.drv.setup();
    sim.drv.run(steps_of(c), "lean");
    const double err = rel_l2(w, sim.read_floats("T"), T_exact);
    CHECK(err > 100.0 * c.threshold);
}
