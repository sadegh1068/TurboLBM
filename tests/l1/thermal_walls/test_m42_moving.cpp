#include <ostream>

#include <doctest/doctest.h>

#include <vector>

#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

namespace {

constexpr double kTw = 1.3, kThreshold = 6.0e-7;

double run_band(bool d3, const char* band_kind, const std::vector<std::string>& faults, double wall_T = kTw) {
    World w = band_world(d3, band_kind);
    for (std::size_t n = 0; n < w.cells(); ++n)
        if (w.kind[n] == "moving_wall") w.T[n] = static_cast<float>(wall_T);
    Extras x;
    x.moving = true;
    x.faults = faults;
    Sim sim(w.s, x);
    sim.load(w);
    sim.drv.setup();
    sim.drv.run(3000, "lean");
    return max_rel_dev(w, sim.read_floats("T"), static_cast<double>(static_cast<float>(kTw)));
}

}

TEST_CASE("a uniform temperature along a moving fixed-temperature band stays T_w: max |T - T_w| / T_w <= 6.0e-7 after 3000 steps") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const double err = run_band(d3, "fixed", {});
        MESSAGE((d3 ? "D3Q7" : "D2Q5") << " T1 (b): max |T - T_w| / T_w = " << err << " (threshold " << kThreshold << ")");
        CHECK(err <= kThreshold);
    }
}

TEST_CASE("negative controls: the odd term kept gives a large error; another wall temperature moves the fluid") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const double odd = run_band(d3, "fixed", {"thermal_odd_wall_term"});
        MESSAGE((d3 ? "D3Q7" : "D2Q5") << " T1 (b) with the odd term kept: " << odd << " (reference 4.9e-2)");
        CHECK(odd >= 1e-3);
        const double other = run_band(d3, "fixed", {}, 1.6);
        CHECK(other >= 1e-2);
    }
}

TEST_CASE("the moving adiabatic rule keeps a uniform temperature along a moving adiabatic band: max |T - 1.3| / 1.3 <= 6.0e-7 after 3000 steps") {
    for (const bool d3 : {false, true}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const double err = run_band(d3, "adiabatic", {});
        MESSAGE((d3 ? "D3Q7" : "D2Q5") << " T5 (c): max |T - 1.3| / 1.3 = " << err << " (threshold " << kThreshold << ")");
        CHECK(err <= kThreshold);
    }
}

TEST_CASE("negative controls: plain bounce-back at the moving adiabatic band gives a large error; a fixed band at another temperature moves the fluid") {
    for (const bool d3 : {false, true}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const double plain = run_band(d3, "adiabatic", {"thermal_plain_moving_adiabatic"});
        MESSAGE((d3 ? "D3Q7" : "D2Q5") << " T5 (c) with plain bounce-back: " << plain << " (reference 6.6e-2)");
        CHECK(plain >= 1e-3);
        const double other = run_band(d3, "fixed", {}, 1.6);
        CHECK(other >= 1e-2);
    }
}
