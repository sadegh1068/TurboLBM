#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "modules_core/m08_output.hpp"
#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup layer_setup(bool d3) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{8, 8, 16} : std::array<std::uint32_t, 3>{16, 16, 1};
    s.T_ref = s.T0 = 1.0;
    s.omega = 1.25;
    s.tau_T = 0.9;
    s.beta = 0.01;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -1.0} : std::array<double, 3>{0.0, -1.0, 0.0};
    s.force_module = true;
    return s;
}

State layer_state(const Setup& s) {
    State st(s, 1.0f);
    const std::uint32_t last = (s.d3 ? s.box[2] : s.box[1]) - 1;
    const double H = static_cast<double>(last);
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < s.box[1]; ++y)
            for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                const std::size_t n = index_of(s, x, y, z);
                const std::uint32_t a = s.d3 ? z : y;
                if (a == 0 || a == last) {
                    st.wall[n] = 1;
                    continue;
                }
                st.T[n] = static_cast<float>(1.5 - (static_cast<double>(a) - 0.5) / H);
            }
    return st;
}

std::vector<std::size_t> interior(const Setup& s, const State& st) {
    const turbolbm::Lattice& H = hydro_lattice(s);
    std::vector<std::size_t> v;
    for (std::size_t n = 0; n < st.cells(); ++n) {
        if (st.wall[n]) continue;
        bool clean = true;
        for (int k = 1; k < H.q && clean; ++k) clean = !st.wall[shifted(s, n, H.c[static_cast<std::size_t>(k)], -1)];
        if (clean) v.push_back(n);
    }
    return v;
}

}

TEST_CASE("time 0 with buoyancy: the velocity of time 0 is u0 = 0 to 1e-8 when the preparation reads the initial temperature field") {
    for (const bool d3 : {false, true}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const Setup s = layer_setup(d3);
        const State st = layer_state(s);
        const std::vector<std::size_t> cells = interior(s, st);
        REQUIRE(cells.size() > 100);
        const std::size_t N = st.cells();

        double half_f0_max = 0.0;
        const std::size_t ax = d3 ? 2 : 1;
        for (const std::size_t n : cells) half_f0_max = std::max(half_f0_max, 0.5 * std::fabs(s.beta * (static_cast<double>(st.T[n]) - s.T0) * s.gravity[ax]));
        MESSAGE("half the buoyancy, largest over the interior cells: " << half_f0_max << " (the deviation of an omitted buoyancy read)");
        CHECK(half_f0_max >= 1.9e-3);

        Sim sim(s);
        sim.load(st);
        sim.drv.setup();
        const std::vector<float> u = sim.read_floats("u");
        double worst = 0.0;
        turbolbm_m09b::Csv17 csv({"layer_coordinate", "T", "u_axis_time0", "half_f0_control"});
        for (const std::size_t n : cells) {
            for (int a = 0; a < st.dim; ++a) worst = std::max(worst, std::fabs(static_cast<double>(u[static_cast<std::size_t>(a) * N + n])));
            const std::size_t layer = d3 ? n / (static_cast<std::size_t>(s.box[0]) * s.box[1]) : n / s.box[0];
            csv.row({static_cast<double>(layer), st.T[n], u[ax * N + n], 0.5 * s.beta * (static_cast<double>(st.T[n]) - s.T0) * -s.gravity[ax]});
        }
        csv.write(turbolbm_m08::output_dir("m41_time0") / (d3 ? "profile_d3.csv" : "profile_d2.csv"));
        MESSAGE("largest |u| at time 0 over " << cells.size() << " cells: " << worst);
        CHECK(worst <= 1e-8);

        sim.drv.run(1, "writing");
        const std::vector<float> u0 = floats_of(sim.drv.read_field("u"));
        REQUIRE(sim.drv.valid_time("u").has_value());
        CHECK(*sim.drv.valid_time("u") == 0);
        double worst_w = 0.0;
        for (const std::size_t n : cells)
            for (int a = 0; a < st.dim; ++a) worst_w = std::max(worst_w, std::fabs(static_cast<double>(u0[static_cast<std::size_t>(a) * N + n])));
        CHECK(worst_w <= 1e-8);
    }
}
