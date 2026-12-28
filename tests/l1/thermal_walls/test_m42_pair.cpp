#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <random>
#include <vector>

#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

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

struct Counts {
    std::size_t adiabatic = 0, fixed = 0, moving_adiabatic = 0, moving_fixed = 0, equilibrium = 0, fluid = 0;
};

World random_world(const Setup& s, std::uint32_t seed, Counts& counts) {
    World w(s, static_cast<float>(s.T_ref));
    std::mt19937 g(seed);
    const auto U = [&g]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
    for (std::size_t n = 0; n < w.cells(); ++n) {
        const double pick = turbolbm_m09b::uniform(g);
        const double rho = 1.0 + 0.02 * U();
        std::array<double, 3> u{0.03 * U(), 0.03 * U(), 0.03 * U()};
        const double T = s.T_ref + 0.4 * U();
        const double Tw = s.T_ref + 0.35 * U();
        if (pick < 0.06) {
            w.kind[n] = "wall";
            ++counts.adiabatic;
        } else if (pick < 0.12) {
            w.kind[n] = "wall";
            w.tkind[n] = "fixed";
            w.T[n] = static_cast<float>(Tw);
            ++counts.fixed;
        } else if (pick < 0.18) {
            w.kind[n] = "moving_wall";
            w.set_u(n, u);
            ++counts.moving_adiabatic;
        } else if (pick < 0.24) {
            w.kind[n] = "moving_wall";
            w.tkind[n] = "fixed";
            w.T[n] = static_cast<float>(Tw);
            w.set_u(n, u);
            ++counts.moving_fixed;
        } else if (pick < 0.30) {
            w.kind[n] = "equilibrium";
            w.tkind[n] = "fixed";
            w.rho[n] = static_cast<float>(rho);
            w.T[n] = static_cast<float>(s.T_ref + 0.4 * std::fabs(U()) + 0.1);
            w.set_u(n, u);
            ++counts.equilibrium;
        } else {
            w.rho[n] = static_cast<float>(rho);
            w.T[n] = static_cast<float>(T);
            w.set_u(n, u);
            ++counts.fluid;
        }
    }
    return w;
}

Extras all_boundaries() {
    Extras x;
    x.moving = true;
    x.equilibrium = true;
    return x;
}

struct Diff {
    std::size_t f = 0, g = 0;
};
Diff incoming_diff(Sim& a, Sim& b) {
    return {turbolbm_m12b::differing(a.drv.incoming("f"), b.drv.incoming("f")), turbolbm_m12b::differing(a.drv.incoming("g"), b.drv.incoming("g"))};
}

}

TEST_CASE("thermal walls and inlet: production against the two-array reference, incoming views of f and g and rho, u, T bit-identical over 60 steps") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const Setup sp = pair_setup(d3, T_ref, "streaming.inplace");
            const Setup sr = pair_setup(d3, T_ref, "streaming.two_array");
            Counts c;
            const World w = random_world(sp, 20261120u, c);
            CHECK(c.adiabatic > 0);
            CHECK(c.fixed > 0);
            CHECK(c.moving_adiabatic > 0);
            CHECK(c.moving_fixed > 0);
            CHECK(c.equilibrium > 0);
            CHECK(c.fluid > 0);
            World wr = w;
            wr.s = sr;
            Sim prod(sp, all_boundaries()), ref(sr, all_boundaries());
            prod.load(w);
            ref.load(wr);
            prod.drv.setup();
            ref.drv.setup();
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
            CHECK(turbolbm_m41::nonzero_count(prod.drv.incoming("g")) > 0);
            {
                INFO("writing step at t = 60");
                prod.drv.run(1, "writing");
                ref.drv.run(1, "writing");
                CHECK(turbolbm_m12b::differing(prod.read_floats("rho"), ref.read_floats("rho")) == 0);
                CHECK(turbolbm_m12b::differing(prod.read_floats("u"), ref.read_floats("u")) == 0);
                CHECK(turbolbm_m12b::differing(prod.read_floats("T"), ref.read_floats("T")) == 0);
                const Diff d = incoming_diff(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
            }
        }
}

TEST_CASE("negative controls: another tau_T, another wall temperature or another moving-wall velocity in the reference makes the g view differ") {
    enum class Fault { tau_T, wall_T, wall_u };
    for (const bool d3 : {true, false})
        for (const Fault fault : {Fault::tau_T, Fault::wall_T, Fault::wall_u}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", fault " << (fault == Fault::tau_T ? "tau_T" : (fault == Fault::wall_T ? "fixed-wall T" : "moving adiabatic wall velocity")));
            const Setup sp = pair_setup(d3, 1.0, "streaming.inplace");
            Setup sr = pair_setup(d3, 1.0, "streaming.two_array");
            Counts c;
            const World w = random_world(sp, 20261120u, c);
            if (fault == Fault::tau_T) sr.tau_T = 0.85;
            World wr = w;
            wr.s = sr;
            for (std::size_t n = 0; n < wr.cells(); ++n) {
                if (fault == Fault::wall_T && wr.kind[n] == "wall" && wr.tkind[n] == "fixed") wr.T[n] += 0.05f;
                if (fault == Fault::wall_u && wr.kind[n] == "moving_wall" && wr.tkind[n] == "adiabatic")
                    for (int a = 0; a < wr.dim; ++a) wr.u[static_cast<std::size_t>(a) * wr.cells() + n] *= 1.5f;
            }
            Sim prod(sp, all_boundaries()), ref(sr, all_boundaries());
            prod.load(w);
            ref.load(wr);
            prod.drv.setup();
            ref.drv.setup();
            prod.drv.run(60, "lean");
            ref.drv.run(60, "lean");
            CHECK(incoming_diff(prod, ref).g > 0);
        }
}

TEST_CASE("the temperature of fixed-temperature wall cells and of prescribed-equilibrium cells is an input: the fused pass never writes it") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const Setup s = pair_setup(d3, 1.0, "streaming.inplace");
        Counts c;
        const World w = random_world(s, 20261121u, c);
        Sim sim(s, all_boundaries());
        sim.load(w);
        sim.drv.setup();
        sim.drv.run(20, "writing");
        const std::vector<float> T = sim.read_floats("T");
        std::size_t inputs = 0, changed_fluid = 0;
        for (std::size_t n = 0; n < w.cells(); ++n) {
            const bool input = w.tkind[n] == "fixed" && (w.kind[n] == "wall" || w.kind[n] == "moving_wall" || w.kind[n] == "equilibrium");
            if (input) {
                ++inputs;
                CHECK(turbolbm_m09b::bits_of(T[n]) == turbolbm_m09b::bits_of(w.T[n]));
            } else if (w.kind[n] == "fluid" && turbolbm_m09b::bits_of(T[n]) != turbolbm_m09b::bits_of(w.T[n])) {
                ++changed_fluid;
            }
        }
        CHECK(inputs > 0);
        CHECK(changed_fluid > 0);
    }
}
