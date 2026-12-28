#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <random>
#include <vector>

#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

namespace {

struct InletWorld {
    World w;
    std::vector<double> T_in;
    std::vector<std::array<double, 3>> u_in;
    explicit InletWorld(const Setup& s) : w(s, 1.0f), T_in(w.cells(), 0.0), u_in(w.cells()) {}
};

InletWorld inlet_world(bool d3, double T_ref) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{12, 5, 5} : std::array<std::uint32_t, 3>{12, 6, 1};
    s.omega = 1.5;
    s.tau_T = 0.8;
    s.T_ref = s.T0 = T_ref;
    InletWorld iw(s);
    World& w = iw.w;
    std::mt19937 g(20261120u);
    const auto U = [&g]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
    const double Tf = T_ref;
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < s.box[1]; ++y)
            for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                w.T[n] = static_cast<float>(Tf);
                w.set_u(n, {0.05, 0.0, 0.0});
                if (x == 0) {
                    w.kind[n] = "equilibrium";
                    iw.T_in[n] = T_ref + 0.2 + 0.8 * 0.5 * (U() + 1.0);
                    iw.u_in[n] = {0.05 + 0.02 * U(), 0.02 * U(), d3 ? 0.02 * U() : 0.0};
                    w.T[n] = static_cast<float>(iw.T_in[n]);
                    w.rho[n] = static_cast<float>(1.0 + 0.01 * U());
                    w.set_u(n, iw.u_in[n]);
                } else if (x == s.box[0] - 1) {
                    w.kind[n] = "wall";
                    w.set_u(n, {0.0, 0.0, 0.0});
                }
            }
    return iw;
}

double inlet_error(const InletWorld& iw, const std::vector<float>& g_in, int mode) {
    const Setup& s = iw.w.s;
    const turbolbm::Lattice& L = turbolbm_m41::scalar_lattice(s);
    const std::size_t N = iw.w.cells();
    double worst = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        if (iw.w.kind[n] != "equilibrium") continue;
        for (int k = 0; k < L.q; ++k) {
            const std::size_t dest = turbolbm_m41::shifted(s, n, L.c[static_cast<std::size_t>(k)], +1);
            if (iw.w.kind[dest] == "wall") continue;
            double T = mode == 1 ? s.T_ref : iw.T_in[n];
            std::array<double, 3> u = mode == 2 ? std::array<double, 3>{0.05, 0.0, 0.0} : iw.u_in[n];
            if (mode == 3) {
                T = static_cast<double>(iw.w.T[dest]);
                u = {0.0, 0.0, 0.0};
                for (int a = 0; a < iw.w.dim; ++a) u[static_cast<std::size_t>(a)] = static_cast<double>(iw.w.u[static_cast<std::size_t>(a) * N + dest]);
            }
            const double want = turbolbm_m41::geq_sh(L, k, T, s.T_ref, u);
            worst = std::max(worst, std::fabs(static_cast<double>(g_in[static_cast<std::size_t>(k) * N + dest]) - want) / (2e-6 * std::max(1.0, s.T_ref)));
        }
    }
    return worst;
}

}

TEST_CASE("the thermal inlet: the populations an equilibrium cell stores are g^{eq,sh}(T_in, u_in) of its own input temperature and velocity, at t = 0, 1, 3") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const InletWorld iw = inlet_world(d3, T_ref);
            Extras x;
            x.equilibrium = true;
            Sim sim(iw.w.s, x);
            sim.load(iw.w);
            sim.drv.setup();
            for (const std::uint64_t t : {0u, 1u, 3u}) {
                INFO("t = " << t);
                if (t > sim.drv.step()) sim.drv.run(t - sim.drv.step(), "lean");
                const std::vector<float> g_in = sim.drv.incoming("g");
                const double good = inlet_error(iw, g_in, t == 0 ? 3 : 0);
                MESSAGE("t = " << t << ": largest error in units of the tolerance " << good);
                CHECK(good <= 1.0);
                if (t == 0) CHECK(inlet_error(iw, g_in, 0) > 10.0);
                CHECK(inlet_error(iw, g_in, 1) > 10.0);
                CHECK(inlet_error(iw, g_in, 2) > 10.0);
            }
        }
}

TEST_CASE("setup gives every equilibrium cell thermal_kind fixed; other user values are refused naming the rule") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        Extras x;
        x.equilibrium = true;
        x.moving = true;
        {
            InletWorld iw = inlet_world(d3, 1.0);
            Sim sim(iw.w.s, x);
            sim.load(iw.w);
            sim.drv.setup();
            const std::vector<std::uint32_t> words = sim.group_words("thermal_kind");
            const std::uint32_t fixed = sim.code("thermal_kind", "fixed");
            std::size_t eq = 0;
            for (std::size_t n = 0; n < iw.w.cells(); ++n) {
                if (iw.w.kind[n] == "equilibrium") {
                    ++eq;
                    CHECK(words[n] == fixed);
                } else {
                    CHECK(words[n] == 0u);
                }
            }
            CHECK(eq > 0);
        }
        {
            InletWorld iw = inlet_world(d3, 1.0);
            for (std::size_t n = 0; n < iw.w.cells(); ++n)
                if (iw.w.kind[n] == "equilibrium") iw.w.tkind[n] = "fixed";
            Sim sim(iw.w.s, x);
            const std::string text = error_text([&] {
                sim.load(iw.w);
                sim.drv.setup();
            });
            CHECK(text == "");
        }
        {
            InletWorld iw = inlet_world(d3, 1.0);
            for (std::size_t n = 0; n < iw.w.cells(); ++n)
                if (iw.w.kind[n] == "equilibrium") {
                    iw.w.tkind[n] = "unused";
                    break;
                }
            Sim sim(iw.w.s, x);
            const std::string text = error_text([&] {
                sim.load(iw.w);
                sim.drv.setup();
            });
            INFO("message: " << text);
            CHECK(text != "");
            CHECK(contains(text, "only a fixed temperature"));
        }
        for (const char* wall_kind : {"wall", "moving_wall"}) {
            INFO("conjugate at a " << wall_kind);
            InletWorld iw = inlet_world(d3, 1.0);
            const std::size_t n = turbolbm_m41::index_of(iw.w.s, iw.w.s.box[0] - 1, 1, 0);
            iw.w.kind[n] = wall_kind;
            iw.w.tkind[n] = "conjugate";
            Sim sim(iw.w.s, x);
            const std::string text = error_text([&] {
                sim.load(iw.w);
                sim.drv.setup();
            });
            INFO("message: " << text);
            CHECK(text != "");
            CHECK(contains(text, "05-Q16"));
        }
    }
}
