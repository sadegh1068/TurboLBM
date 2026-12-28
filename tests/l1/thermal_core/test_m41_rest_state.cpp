#include <ostream>

#include <doctest/doctest.h>

#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup rest_setup(bool d3, double T_ref) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{8, 6, 6} : std::array<std::uint32_t, 3>{10, 8, 1};
    s.T_ref = s.T0 = T_ref;
    s.beta = 0.02;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -0.5} : std::array<double, 3>{0.0, -0.5, 0.0};
    return s;
}

State rest_state(const Setup& s, float T_value) {
    State st(s, T_value);
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < s.box[1]; ++y)
            for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                const std::uint32_t a = s.d3 ? z : y, last = s.d3 ? s.box[2] - 1 : s.box[1] - 1;
                if (a == 0 || a == last) st.wall[index_of(s, x, y, z)] = 1;
            }
    return st;
}

}

TEST_CASE("thermal rest state: T = T_ref = T0, u = 0, 100 steps, every shifted population stays exactly zero") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const Setup s = rest_setup(d3, T_ref);
            Sim sim(s);
            sim.load(rest_state(s, static_cast<float>(T_ref)));
            sim.drv.setup();
            CHECK(nonzero_count(sim.drv.incoming("g")) == 0);
            sim.drv.run(100, "lean");
            CHECK(nonzero_count(sim.drv.incoming("g")) == 0);
            CHECK(nonzero_count(sim.drv.incoming("f")) == 0);
            const std::vector<float> T = sim.read_floats("T");
            const State st = rest_state(s, static_cast<float>(T_ref));
            std::size_t off = 0;
            for (std::size_t n = 0; n < st.cells(); ++n)
                if (!st.wall[n] && bits_of(T[n]) != bits_of(static_cast<float>(T_ref))) ++off;
            CHECK(off == 0);
        }
}

TEST_CASE("negative control: T = T_ref + 0.25 leaves non-zero shifted populations") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        Setup s = rest_setup(d3, 293.15);
        s.beta = 0.0;
        Sim sim(s);
        sim.load(rest_state(s, static_cast<float>(293.15 + 0.25)));
        sim.drv.setup();
        sim.drv.run(3, "lean");
        CHECK(nonzero_count(sim.drv.incoming("g")) > 0);
    }
}
