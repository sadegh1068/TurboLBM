#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup ref_setup(bool d3, double T_ref) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{8, 6, 6} : std::array<std::uint32_t, 3>{10, 8, 1};
    s.T_ref = s.T0 = T_ref;
    s.omega = 1.5;
    s.tau_T = 0.8;
    s.beta = 0.01;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -1.0} : std::array<double, 3>{0.0, -1.0, 0.0};
    s.body_force = d3 ? std::array<double, 3>{1e-4, -2e-4, 1.5e-4} : std::array<double, 3>{1e-4, -2e-4, 0.0};
    return s;
}

struct Errors {
    double T = 0.0, u = 0.0, g_next = 0.0;
};

Errors compare(const Setup& s, const State& st, const std::vector<float>& f_in, const std::vector<float>& g_in, const std::vector<float>& T_dev, const std::vector<float>& u_dev,
               const std::vector<float>& g_next, double beta_factor, double cs2_override) {
    const turbolbm::Lattice& H = hydro_lattice(s);
    turbolbm::Lattice L = scalar_lattice(s);
    if (cs2_override > 0.0) L.cs2 = cs2_override;
    const std::size_t N = st.cells();
    Errors e;
    const double scale = std::max(1.0, s.T_ref);
    for (std::size_t n = 0; n < N; ++n) {
        double T = s.T_ref;
        for (int k = 0; k < L.q; ++k) T += g_in[static_cast<std::size_t>(k) * N + n];
        double rho = 1.0;
        std::array<double, 3> j{0.0, 0.0, 0.0};
        for (int k = 0; k < H.q; ++k) {
            const double fk = f_in[static_cast<std::size_t>(k) * N + n];
            rho += fk;
            for (std::size_t a = 0; a < 3; ++a) j[a] += H.c[static_cast<std::size_t>(k)][a] * fk;
        }
        std::array<double, 3> u{0.0, 0.0, 0.0};
        for (std::size_t a = 0; a < 3; ++a) {
            const double F = s.body_force[a] - beta_factor * s.beta * (T - s.T0) * s.gravity[a];
            u[a] = (j[a] + 0.5 * F) / rho;
        }
        e.T = std::max(e.T, std::fabs(static_cast<double>(T_dev[n]) - T) / (1e-6 * scale));
        for (int a = 0; a < st.dim; ++a) e.u = std::max(e.u, std::fabs(static_cast<double>(u_dev[static_cast<std::size_t>(a) * N + n]) - u[static_cast<std::size_t>(a)]) / 2e-6);
        for (int k = 0; k < L.q; ++k) {
            const double gk = g_in[static_cast<std::size_t>(k) * N + n];
            const double post = gk - (gk - geq_sh(L, k, T, s.T_ref, u)) / s.tau_T;
            const std::size_t dest = shifted(s, n, L.c[static_cast<std::size_t>(k)], +1);
            e.g_next = std::max(e.g_next, std::fabs(static_cast<double>(g_next[static_cast<std::size_t>(k) * N + dest]) - post) / (2e-6 * scale));
        }
    }
    return e;
}

}

TEST_CASE("the fused pass with two sets against the host reference: T, u and the next loaded g") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const Setup s = ref_setup(d3, T_ref);
            const State st = random_state(s, 20261122u, 0.0);
            Sim sim(s);
            sim.load(st);
            sim.drv.setup();
            for (const std::uint64_t t : {0u, 1u, 3u}) {
                INFO("t = " << t);
                if (t > sim.drv.step()) sim.drv.run(t - sim.drv.step(), "lean");
                const std::vector<float> f_in = sim.drv.incoming("f"), g_in = sim.drv.incoming("g");
                const std::vector<float> T_dev = sim.read_floats("T"), u_dev = sim.read_floats("u");
                sim.drv.run(1, "lean");
                const std::vector<float> g_next = sim.drv.incoming("g");
                const Errors good = compare(s, st, f_in, g_in, T_dev, u_dev, g_next, 1.0, 0.0);
                MESSAGE("t = " << t << ": errors in units of the tolerance, T " << good.T << ", u " << good.u << ", next g " << good.g_next);
                CHECK(good.T <= 1.0);
                CHECK(good.u <= 1.0);
                CHECK(good.g_next <= 1.0);
                const Errors wrong_force = compare(s, st, f_in, g_in, T_dev, u_dev, g_next, 1.2, 0.0);
                CHECK(wrong_force.u > 10.0);
                CHECK(wrong_force.g_next > 10.0);
                if (d3) {
                    const Errors wrong_cs2 = compare(s, st, f_in, g_in, T_dev, u_dev, g_next, 1.0, 1.0 / 3.0);
                    CHECK(wrong_cs2.g_next > 10.0);
                }
            }
        }
}
