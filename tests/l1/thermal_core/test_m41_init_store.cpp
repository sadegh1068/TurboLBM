#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup store_setup(bool d3) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{8, 7, 6} : std::array<std::uint32_t, 3>{12, 9, 1};
    s.T_ref = 0.8;
    s.T0 = 1.0;
    s.beta = 0.01;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -1.0} : std::array<double, 3>{0.0, -1.0, 0.0};
    s.body_force = d3 ? std::array<double, 3>{1e-3, -2e-4, 5e-4} : std::array<double, 3>{1e-3, -2e-4, 0.0};
    return s;
}

struct Expect {
    double worst = 0.0;
    std::size_t checked = 0;
};

Expect compare(const Setup& s, const State& st, const std::vector<float>& incoming, bool prepared_velocity) {
    const turbolbm::Lattice& L = scalar_lattice(s);
    const std::size_t N = st.cells();
    Expect e;
    for (std::size_t n = 0; n < N; ++n) {
        if (st.wall[n]) continue;
        std::array<double, 3> u{0.0, 0.0, 0.0};
        for (int a = 0; a < st.dim; ++a) u[static_cast<std::size_t>(a)] = st.u[static_cast<std::size_t>(a) * N + n];
        if (prepared_velocity) {
            for (std::size_t a = 0; a < 3; ++a) {
                const double f0 = s.body_force[a] - s.beta * (static_cast<double>(st.T[n]) - s.T0) * s.gravity[a];
                u[a] -= 0.5 * f0 / st.rho[n];
            }
        }
        for (int k = 0; k < L.q; ++k) {
            const std::size_t src = shifted(s, n, L.c[static_cast<std::size_t>(k)], -1);
            const int use = (k > 0 && st.wall[src]) ? L.opp[static_cast<std::size_t>(k)] : k;
            const double expected = geq_sh(L, use, st.T[n], s.T_ref, u);
            e.worst = std::max(e.worst, std::fabs(static_cast<double>(incoming[static_cast<std::size_t>(k) * N + n]) - expected));
            ++e.checked;
        }
    }
    return e;
}

}

TEST_CASE("the initial store of the thermal set: own equilibrium of the physical velocity, reflected at wall links, nothing at wall cells") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const Setup s = store_setup(d3);
        const State st = random_state(s, 20261119u, 0.12);
        REQUIRE(std::count(st.wall.begin(), st.wall.end(), std::uint8_t{1}) > 3);
        Sim sim(s);
        sim.load(st);
        sim.drv.setup();
        const std::vector<float> g = sim.drv.incoming("g");
        const std::size_t N = st.cells();
        REQUIRE(g.size() == static_cast<std::size_t>(scalar_lattice(s).q) * N);

        const Expect physical = compare(s, st, g, false);
        MESSAGE("largest difference to g_eq,sh(T0, u0): " << physical.worst << " over " << physical.checked << " loaded values");
        CHECK(physical.worst <= 2e-6);

        const Expect prepared = compare(s, st, g, true);
        MESSAGE("largest difference to g_eq,sh(T0, u0 - f0/2): " << prepared.worst);
        CHECK(prepared.worst > 1e-5);

        std::size_t wall_nonzero = 0;
        for (std::size_t n = 0; n < N; ++n)
            if (st.wall[n])
                for (int k = 0; k < scalar_lattice(s).q; ++k) wall_nonzero += bits_of(g[static_cast<std::size_t>(k) * N + n]) != 0u ? 1u : 0u;
        CHECK(wall_nonzero == 0);
    }
}

TEST_CASE("the moments read after setup() are the initial ones: T = T0 field to rounding, u = u0 at cells without a wall neighbour (no force)") {
    Setup s = store_setup(true);
    s.body_force = {0.0, 0.0, 0.0};
    s.beta = 0.0;
    const State st = random_state(s, 20261120u, 0.0);
    Sim sim(s);
    sim.load(st);
    sim.drv.setup();
    const std::vector<float> T = sim.read_floats("T");
    const std::vector<float> u = sim.read_floats("u");
    double dT = 0.0, du = 0.0;
    const std::size_t N = st.cells();
    for (std::size_t n = 0; n < N; ++n) {
        dT = std::max(dT, std::fabs(static_cast<double>(T[n]) - st.T[n]));
        for (std::size_t a = 0; a < 3; ++a) du = std::max(du, std::fabs(static_cast<double>(u[a * N + n]) - st.u[a * N + n]));
    }
    MESSAGE("largest |T - T0|: " << dT << ", largest |u - u0|: " << du);
    CHECK(dT <= 1e-6);
    CHECK(du <= 1e-8);
}
