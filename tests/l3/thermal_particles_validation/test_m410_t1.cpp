#include <ostream>

#include <doctest/doctest.h>

#include <numbers>
#include <stdexcept>

#include "m4_10_gate.hpp"
#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

namespace {

constexpr double kTh = 1.5, kTc = 0.5, kH = 32.0;

double T_exact(std::uint32_t y) { return kTh + (kTc - kTh) * (static_cast<double>(y) - 0.5) / kH; }

struct Case {
    bool d3;
    double tau_T;
    const char* key;
};
const Case kCases[6] = {{true, 0.6, "T1a_d3q7_tau0p6"}, {true, 1.0, "T1a_d3q7_tau1p0"}, {true, 1.5, "T1a_d3q7_tau1p5"}, {false, 0.6, "T1a_d2q5_tau0p6"}, {false, 1.0, "T1a_d2q5_tau1p0"}, {false, 1.5, "T1a_d2q5_tau1p5"}};

World conduction_world(const Case& c) {
    Setup s;
    s.d3 = c.d3;
    s.box = {4, 34, c.d3 ? 4u : 1u};
    s.omega = 1.0 / 0.8;
    s.tau_T = c.tau_T;
    s.T0 = s.T_ref = 1.0;
    s.streaming = turbolbm_g4::streaming();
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
                    w.T[n] = static_cast<float>(T_exact(y) + 0.1 * std::sin(std::numbers::pi * (static_cast<double>(y) - 0.5) / kH));
                }
            }
    return w;
}

double rel_l2(const World& w, const std::vector<float>& T) {
    double num = 0.0, den = 0.0;
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] != "fluid") continue;
        const std::uint32_t y = static_cast<std::uint32_t>((n / w.s.box[0]) % w.s.box[1]);
        const double e = T_exact(y);
        num += (static_cast<double>(T[n]) - e) * (static_cast<double>(T[n]) - e);
        den += e * e;
    }
    return std::sqrt(num / den);
}

}

TEST_CASE("1D conduction between fixed-temperature walls at the gate size: D3Q7 and D2Q5, tau_T 0.6, 1.0, 1.5, rel L2 of T against the thresholds of the table") {
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv summary({"d3", "tau_T", "steps", "rel_l2"});
    for (const Case& c : kCases) {
        INFO((c.d3 ? "D3Q7" : "D2Q5") << ", tau_T = " << c.tau_T);
        const World w = conduction_world(c);
        Sim sim(w.s);
        sim.load(w);
        sim.drv.setup();
        const double cs2 = c.d3 ? 0.25 : 1.0 / 3.0;
        const double alpha = cs2 * (c.tau_T - 0.5);
        const std::uint64_t n = static_cast<std::uint64_t>(std::ceil(16.0 * kH * kH / (std::numbers::pi * std::numbers::pi * alpha)));
        sim.drv.run(n, "lean");
        const std::vector<float> T = sim.read_floats("T");
        const double err = rel_l2(w, T);
        turbolbm_g4::Csv csv({"y", "T", "T_exact"});
        for (std::uint32_t y = 0; y < 34; ++y) {
            double sum = 0.0;
            std::size_t cnt = 0;
            for (std::size_t i = 0; i < w.cells(); ++i)
                if ((i / w.s.box[0]) % w.s.box[1] == y) {
                    sum += T[i];
                    ++cnt;
                }
            csv.row({static_cast<double>(y), sum / static_cast<double>(cnt), y == 0 ? kTh : (y == 33 ? kTc : T_exact(y))});
        }
        csv.write(turbolbm_g4::case_dir("T1") / (std::string("t1a_") + (c.d3 ? "d3q7" : "d2q5") + "_tau" + std::to_string(c.tau_T).substr(0, 3) + ".csv"));
        summary.row({c.d3 ? 3.0 : 2.0, c.tau_T, static_cast<double>(n), err});
        turbolbm_g4::judge("T1a", c.key, err, clock, std::to_string(n) + " steps");
    }
    summary.write(turbolbm_g4::case_dir("T1") / "t1_summary.csv");
}

TEST_CASE("moving fixed-temperature wall at the gate size: 32 x 32 band, 3000 steps, max |T - T_w| / T_w") {
    turbolbm_g4::Clock clock;
    double worst = 0.0;
    turbolbm_g4::Csv csv({"d3", "max_rel_dev"});
    for (const bool d3 : {true, false}) {
        World w = band_world(d3, "fixed");
        w.s.streaming = turbolbm_g4::streaming();
        Extras x;
        x.moving = true;
        Sim sim(w.s, x);
        sim.load(w);
        sim.drv.setup();
        sim.drv.run(3000, "lean");
        const double err = max_rel_dev(w, sim.read_floats("T"), static_cast<double>(static_cast<float>(1.3)));
        csv.row({d3 ? 3.0 : 2.0, err});
        MESSAGE("T1 (b) " << (d3 ? "D3Q7" : "D2Q5") << ": max |T - T_w| / T_w = " << err);
        if (d3) worst = err;
    }
    csv.write(turbolbm_g4::case_dir("T1") / "t1b.csv");
    turbolbm_g4::judge("T1b", "T1b", worst, clock, "3000 steps, D3Q7; D2Q5 in t1b.csv");
}
