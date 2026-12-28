#include <ostream>

#include <doctest/doctest.h>

#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup pair_setup(bool d3, double T_ref, const char* streaming) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{10, 9, 8} : std::array<std::uint32_t, 3>{14, 11, 1};
    s.T_ref = s.T0 = T_ref;
    s.omega = 1.5;
    s.tau_T = 0.8;
    s.beta = 0.01;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -0.5} : std::array<double, 3>{0.0, -0.5, 0.0};
    s.body_force = d3 ? std::array<double, 3>{1e-5, -2e-5, 1.5e-5} : std::array<double, 3>{1e-5, -2e-5, 0.0};
    s.streaming = streaming;
    return s;
}

struct Diff {
    std::size_t f = 0, g = 0;
};
Diff incoming_diff(Sim& a, Sim& b) {
    Diff d;
    d.f = differing(a.drv.incoming("f"), b.drv.incoming("f"));
    d.g = differing(a.drv.incoming("g"), b.drv.incoming("g"));
    return d;
}

}

TEST_CASE("thermal production (in place) against the two-array reference: incoming views of f and g and the fields rho, u, T bit-identical over 60 steps") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const Setup sp = pair_setup(d3, T_ref, "streaming.inplace");
            const Setup sr = pair_setup(d3, T_ref, "streaming.two_array");
            const State st = random_state(sp, 20261119u, 0.12);
            Sim prod(sp), ref(sr);
            prod.load(st);
            ref.load(st);
            prod.drv.setup();
            ref.drv.setup();

            const std::uint64_t one = static_cast<std::uint64_t>(scalar_lattice(sp).q) * st.cells() * sizeof(float);
            CHECK(prod.drv.buffer("g").size() == one);
            CHECK(ref.drv.buffer("g").size() == 2 * one);

            {
                INFO("t = 0");
                const Diff d = incoming_diff(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
            }
            std::uint64_t t = 0;
            for (const std::uint64_t target : {1u, 2u, 3u, 60u}) {
                INFO("t = " << target);
                prod.drv.run(target - t, "lean");
                ref.drv.run(target - t, "lean");
                t = target;
                const Diff d = incoming_diff(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
            }
            CHECK(nonzero_count(prod.drv.incoming("g")) > 0);
            {
                INFO("writing step at t = 60");
                prod.drv.run(1, "writing");
                ref.drv.run(1, "writing");
                CHECK(differing(prod.read_floats("rho"), ref.read_floats("rho")) == 0);
                CHECK(differing(prod.read_floats("u"), ref.read_floats("u")) == 0);
                CHECK(differing(prod.read_floats("T"), ref.read_floats("T")) == 0);
                const Diff d = incoming_diff(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
            }
        }
}

TEST_CASE("negative control: a reference with another tau_T differs from the production side") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const Setup sp = pair_setup(d3, 1.0, "streaming.inplace");
        Setup sr = pair_setup(d3, 1.0, "streaming.two_array");
        sr.tau_T = 0.85;
        const State st = random_state(sp, 20261119u, 0.12);
        Sim prod(sp), ref(sr);
        prod.load(st);
        ref.load(st);
        prod.drv.setup();
        ref.drv.setup();
        prod.drv.run(60, "lean");
        ref.drv.run(60, "lean");
        const Diff d = incoming_diff(prod, ref);
        CHECK(d.g > 0);
        CHECK(d.f > 0);
    }
}
