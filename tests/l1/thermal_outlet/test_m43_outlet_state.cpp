#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <random>
#include <vector>

#include "thermal_outlet_rig.hpp"

using namespace turbolbm_m43;

namespace {

World perturbed_channel() {
    World w = channel_world(8, 0.05, 2.0);
    std::mt19937 g(20261122u);
    const auto U = [&g]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] != "fluid") continue;
        w.T[n] = static_cast<float>(1.0 + 0.3 * U());
        w.set_u(n, {0.05 + 0.01 * U(), 0.01 * U(), 0.01 * U()});
    }
    return w;
}

struct Snapshot {
    std::vector<float> f, g, T_out, u_out;
};
Snapshot snapshot(Sim& s) { return {s.drv.incoming("f"), s.drv.incoming("g"), s.payload("thermal_outlet_T"), s.payload("outlet_u_prev")}; }
std::size_t differing(const Snapshot& a, const Snapshot& b) {
    return turbolbm_m12b::differing(a.f, b.f) + turbolbm_m12b::differing(a.g, b.g) + turbolbm_m12b::differing(a.T_out, b.T_out) + turbolbm_m12b::differing(a.u_out, b.u_out);
}

Snapshot run_variant(const World& w, int variant, const std::vector<std::string>& faults = {}) {
    Extras x;
    x.faults = faults;
    Sim s(w.s, x);
    s.load(w);
    s.drv.setup();
    if (variant == 0) {
        s.drv.run(10, "lean");
        s.drv.run(10, "lean");
    } else if (variant == 1) {
        s.drv.run(20, "lean");
    } else {
        s.drv.run(10, "lean");
        (void)s.read_floats("T");
        s.drv.run(10, "lean");
    }
    return snapshot(s);
}

}

TEST_CASE("the thermal outlet state: run(n); run(n) equals run(2n), and a moments-only read in between changes nothing") {
    const World w = perturbed_channel();
    const Snapshot a = run_variant(w, 0), b = run_variant(w, 1), c = run_variant(w, 2);
    CHECK(!b.T_out.empty());
    CHECK(turbolbm_m41::nonzero_count(b.g) > 0);
    CHECK(differing(a, b) == 0);
    CHECK(differing(c, b) == 0);
}

TEST_CASE("control: a read of T (moments-only pass) leaves the outlet payload unchanged, one lean step changes it, so the comparison would see an advance") {
    const World w = perturbed_channel();
    Sim s(w.s);
    s.load(w);
    s.drv.setup();
    s.drv.run(10, "lean");
    const Snapshot before = snapshot(s);
    (void)s.read_floats("T");
    const Snapshot after_read = snapshot(s);
    CHECK(differing(after_read, before) == 0);
    s.drv.run(1, "lean");
    const Snapshot after_step = snapshot(s);
    CHECK(turbolbm_m12b::differing(after_step.T_out, before.T_out) > 0);
}

TEST_CASE("the payload of thermal_outlet_T is the temperature of the previous pass (time 0: the initial temperature)") {
    const World w = perturbed_channel();
    const std::vector<std::size_t> list = outlet_list(w, turbolbm_m41::scalar_lattice(w.s));
    REQUIRE(!list.empty());
    Sim sim(w.s);
    sim.load(w);
    sim.drv.setup();
    const double tol = 2e-6;
    {
        const std::vector<float> p = sim.payload("thermal_outlet_T");
        REQUIRE(p.size() == list.size());
        for (std::size_t e = 0; e < list.size(); ++e) CHECK(turbolbm_m09b::bits_of(p[e]) == turbolbm_m09b::bits_of(w.T[list[e]]));
    }
    std::vector<float> T_prev = sim.read_floats("T");
    for (std::uint64_t n = 1; n <= 5; ++n) {
        sim.drv.run(1, "lean");
        const std::vector<float> p = sim.payload("thermal_outlet_T");
        const std::vector<float> T_now = sim.read_floats("T");
        REQUIRE(p.size() == list.size());
        double to_prev = 0.0, to_now = 0.0;
        std::size_t bit_diff = 0;
        for (std::size_t e = 0; e < list.size(); ++e) {
            bit_diff += turbolbm_m09b::bits_of(p[e]) != turbolbm_m09b::bits_of(T_prev[list[e]]) ? 1 : 0;
            to_prev = std::max(to_prev, std::fabs(static_cast<double>(p[e]) - T_prev[list[e]]));
            to_now = std::max(to_now, std::fabs(static_cast<double>(p[e]) - T_now[list[e]]));
        }
        INFO("n = " << n << ": |payload - T(n-1)| " << to_prev << ", |payload - T(n)| " << to_now);
        CHECK(bit_diff == 0);
        CHECK(to_prev <= tol);
        CHECK(to_now > 10.0 * tol);
        T_prev = T_now;
    }
}

namespace {

struct ListRow {
    bool d3;
    std::array<std::uint32_t, 3> box, pressure_cell, eq_a, eq_b;
    std::uint32_t pressure_x;
};

}

TEST_CASE("the entries of thermal_outlet_T: the fluid cells with a pressure neighbour on the thermal stencil, ascending; prescribed cells next to the pressure plane are not listed") {
    const ListRow rows[2] = {{true, {10, 6, 6}, {3, 3, 3}, {8, 2, 2}, {8, 3, 3}, 9}, {false, {14, 8, 1}, {4, 4, 0}, {12, 2, 0}, {12, 5, 0}, 13}};
    for (const ListRow& r : rows) {
        INFO((r.d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        Setup s;
        s.d3 = r.d3;
        s.box = r.box;
        s.omega = 1.0 / 0.8;
        s.tau_T = 1.0;
        s.T0 = s.T_ref = 1.0;
        World w(s, 1.0f);
        std::array<std::size_t, 2> eq{};
        for (std::uint32_t z = 0; z < s.box[2]; ++z)
            for (std::uint32_t y = 0; y < s.box[1]; ++y)
                for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                    const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                    w.T[n] = 1.0f + static_cast<float>(n) / 4096.0f;
                    w.set_u(n, {0.04, 0.0, 0.0});
                    if (x == r.pressure_x) w.kind[n] = "pressure";
                }
        w.kind[turbolbm_m41::index_of(s, r.pressure_cell[0], r.pressure_cell[1], r.pressure_cell[2])] = "pressure";
        eq[0] = turbolbm_m41::index_of(s, r.eq_a[0], r.eq_a[1], r.eq_a[2]);
        eq[1] = turbolbm_m41::index_of(s, r.eq_b[0], r.eq_b[1], r.eq_b[2]);
        for (const std::size_t n : eq) {
            w.kind[n] = "equilibrium";
            w.T[n] = 1.7f + static_cast<float>(n) / 4096.0f;
            w.set_u(n, {0.03, 0.01, 0.0});
        }
        const std::vector<std::size_t> thermal = outlet_list(w, turbolbm_m41::scalar_lattice(s));
        const std::vector<std::size_t> hydro = outlet_list(w, turbolbm_m41::hydro_lattice(s));
        REQUIRE(!thermal.empty());
        CHECK(hydro.size() > thermal.size());
        for (const std::size_t n : eq) CHECK(std::find(thermal.begin(), thermal.end(), n) == thermal.end());

        Sim sim(s);
        sim.load(w);
        sim.drv.setup();
        const std::vector<float> payload = sim.payload("thermal_outlet_T");
        REQUIRE(payload.size() == thermal.size());
        for (std::size_t e = 0; e < thermal.size(); ++e) CHECK(turbolbm_m09b::bits_of(payload[e]) == turbolbm_m09b::bits_of(w.T[thermal[e]]));
        const std::vector<float> uprev = sim.payload("outlet_u_prev");
        CHECK(uprev.size() == 3 * hydro.size());

        sim.drv.run(5, "lean");
        const std::vector<float> g_in = sim.drv.incoming("g");
        const turbolbm::Lattice& L = turbolbm_m41::scalar_lattice(s);
        const std::size_t N = w.cells();
        double worst = 0.0;
        for (const std::size_t n : eq)
            for (int k = 0; k < L.q; ++k) {
                const std::size_t dest = turbolbm_m41::shifted(s, n, L.c[static_cast<std::size_t>(k)], +1);
                if (w.kind[dest] == "pressure") continue;
                const std::array<double, 3> u{0.03, 0.01, 0.0};
                const double want = turbolbm_m41::geq_sh(L, k, w.T[n], s.T_ref, u);
                worst = std::max(worst, std::fabs(static_cast<double>(g_in[static_cast<std::size_t>(k) * N + dest]) - want) / 2e-6);
            }
        CHECK(worst <= 1.0);
    }
}
