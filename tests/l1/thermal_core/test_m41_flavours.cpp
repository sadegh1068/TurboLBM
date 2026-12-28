#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup flavour_setup(double beta) {
    Setup s;
    s.d3 = true;
    s.box = {10, 9, 8};
    s.T_ref = s.T0 = 293.15;
    s.omega = 1.5;
    s.tau_T = 0.7;
    s.beta = beta;
    s.gravity = {0.0, 0.0, -0.5};
    s.body_force = {1e-5, -2e-5, 1.5e-5};
    return s;
}

std::vector<std::size_t> clean_cells(const Setup& s, const State& st) {
    const turbolbm::Lattice& L = scalar_lattice(s);
    std::vector<std::size_t> v;
    for (std::size_t n = 0; n < st.cells(); ++n) {
        if (st.wall[n]) continue;
        bool clean = true;
        for (int k = 1; k < L.q && clean; ++k) clean = !st.wall[shifted(s, n, L.c[static_cast<std::size_t>(k)], -1)];
        if (clean) v.push_back(n);
    }
    return v;
}

}

TEST_CASE("flavour invariance with T: writing steps and reads between steps leave the populations of f and g bit-identical to a lean run") {
    const Setup s = flavour_setup(0.01);
    const State st = random_state(s, 20261121u, 0.10);

    Sim lean(s);
    lean.load(st);
    lean.drv.setup();
    lean.drv.run(12, "lean");

    Sim mixed(s);
    mixed.load(st);
    mixed.drv.setup();
    for (int t = 0; t < 12; ++t) {
        switch (t % 3) {
            case 0: mixed.drv.run(1, "writing"); break;
            case 1:
                (void)mixed.drv.read("T");
                (void)mixed.drv.read("u");
                (void)mixed.drv.read("rho");
                mixed.drv.run(1, "lean");
                break;
            default: mixed.drv.run(1, "lean"); break;
        }
    }
    CHECK(mixed.drv.step() == 12);
    CHECK(differing(lean.drv.incoming("g"), mixed.drv.incoming("g")) == 0);
    CHECK(differing(lean.drv.incoming("f"), mixed.drv.incoming("f")) == 0);
    CHECK(differing(lean.read_floats("T"), mixed.read_floats("T")) == 0);

    Sim broken(flavour_setup(0.0101));
    broken.load(st);
    broken.drv.setup();
    broken.drv.run(12, "lean");
    CHECK(differing(lean.drv.incoming("g"), broken.drv.incoming("g")) > 0);
    CHECK(differing(lean.drv.incoming("f"), broken.drv.incoming("f")) > 0);
}

TEST_CASE("T = (sum_k g_k) + T_ref, summed in index order with the reference added after the sum, bit for bit") {
    const Setup s = flavour_setup(0.01);
    const State st = random_state(s, 20261121u, 0.10);
    const std::vector<std::size_t> cells = clean_cells(s, st);
    REQUIRE(cells.size() > 200);
    Sim sim(s);
    sim.load(st);
    sim.drv.setup();
    const std::size_t N = st.cells();
    const int q = scalar_lattice(s).q;
    for (const std::uint64_t t : {0u, 1u, 5u}) {
        INFO("t = " << t);
        if (t > sim.drv.step()) sim.drv.run(t - sim.drv.step(), "lean");
        const std::vector<float> g = sim.drv.incoming("g");
        const std::vector<float> T = sim.read_floats("T");
        const float T_ref = static_cast<float>(s.T_ref);
        std::size_t off = 0, off_late = 0;
        for (const std::size_t n : cells) {
            float sum = 0.0f;
            for (int k = 0; k < q; ++k) sum += g[static_cast<std::size_t>(k) * N + n];
            const float expected = sum + T_ref;
            off += bits_of(T[n]) != bits_of(expected) ? 1u : 0u;
            float early = T_ref;
            for (int k = 0; k < q; ++k) early += g[static_cast<std::size_t>(k) * N + n];
            off_late += bits_of(early) != bits_of(expected) ? 1u : 0u;
        }
        CHECK(off == 0);
        CHECK(off_late > 0);
    }
}
