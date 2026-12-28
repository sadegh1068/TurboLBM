#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <random>
#include <vector>

#include "thermal_outlet_rig.hpp"

using namespace turbolbm_m43;

namespace {

Setup pair_setup(bool d3, double T_ref, const char* streaming) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{12, 6, 5} : std::array<std::uint32_t, 3>{14, 8, 1};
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
    std::size_t pressure = 0, wall = 0, eq = 0, eq_next_to_pressure = 0, fluid_next_to_pressure = 0;
};

World random_world(const Setup& s, std::uint32_t seed, Counts& c) {
    World w(s, static_cast<float>(s.T_ref));
    std::mt19937 g(seed);
    const auto U = [&g]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
    const std::uint32_t last = s.box[0] - 1;
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < s.box[1]; ++y)
            for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                const double pick = turbolbm_m09b::uniform(g);
                const double rho = 1.0 + 0.02 * U();
                const std::array<double, 3> u{0.03 * U(), 0.03 * U(), 0.03 * U()};
                const double T = s.T_ref + 0.4 * U();
                const double Tin = s.T_ref + 0.2 + 0.5 * (U() + 1.0) * 0.5;
                if (x == last) {
                    w.kind[n] = "pressure";
                    w.rho[n] = static_cast<float>(1.0 + 0.005 * U());
                    w.set_u(n, u);
                    ++c.pressure;
                } else if (x == 0 || (x > 0 && pick < 0.04)) {
                    w.kind[n] = "equilibrium";
                    w.rho[n] = static_cast<float>(rho);
                    w.T[n] = static_cast<float>(Tin);
                    w.set_u(n, u);
                    ++c.eq;
                    if (x == last - 1) ++c.eq_next_to_pressure;
                } else if (pick < 0.12) {
                    w.kind[n] = "wall";
                    ++c.wall;
                } else {
                    w.rho[n] = static_cast<float>(rho);
                    w.T[n] = static_cast<float>(T);
                    w.set_u(n, u);
                    if (x == last - 1) ++c.fluid_next_to_pressure;
                }
            }
    return w;
}

struct Diff {
    std::size_t f = 0, g = 0, payload = 0;
};
Diff compare(Sim& a, Sim& b) {
    return {turbolbm_m12b::differing(a.drv.incoming("f"), b.drv.incoming("f")), turbolbm_m12b::differing(a.drv.incoming("g"), b.drv.incoming("g")),
            turbolbm_m12b::differing(a.payload("thermal_outlet_T"), b.payload("thermal_outlet_T")) + turbolbm_m12b::differing(a.payload("outlet_u_prev"), b.payload("outlet_u_prev"))};
}

}

TEST_CASE("thermal outlet: production against the two-array reference, incoming views, outlet payloads and rho, u, T bit-identical over 60 steps") {
    for (const bool d3 : {true, false})
        for (const double T_ref : {1.0, 293.15}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", T_ref = " << T_ref);
            const Setup sp = pair_setup(d3, T_ref, "streaming.inplace");
            const Setup sr = pair_setup(d3, T_ref, "streaming.two_array");
            Counts c;
            const World w = random_world(sp, 20261122u, c);
            CHECK(c.pressure > 0);
            CHECK(c.wall > 0);
            CHECK(c.eq > 0);
            CHECK(c.fluid_next_to_pressure > 0);
            World wr = w;
            wr.s = sr;
            Sim prod(sp), ref(sr);
            prod.load(w);
            ref.load(wr);
            prod.drv.setup();
            ref.drv.setup();
            {
                INFO("t = 0");
                const Diff d = compare(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
                CHECK(d.payload == 0);
            }
            std::uint64_t t = 0;
            for (const std::uint64_t target : {1u, 2u, 3u, 60u}) {
                INFO("t = " << target);
                prod.drv.run(target - t, "lean");
                ref.drv.run(target - t, "lean");
                t = target;
                const Diff d = compare(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
                CHECK(d.payload == 0);
            }
            CHECK(turbolbm_m41::nonzero_count(prod.drv.incoming("g")) > 0);
            CHECK(!prod.payload("thermal_outlet_T").empty());
            {
                INFO("writing step at t = 60");
                prod.drv.run(1, "writing");
                ref.drv.run(1, "writing");
                CHECK(turbolbm_m12b::differing(prod.read_floats("rho"), ref.read_floats("rho")) == 0);
                CHECK(turbolbm_m12b::differing(prod.read_floats("u"), ref.read_floats("u")) == 0);
                CHECK(turbolbm_m12b::differing(prod.read_floats("T"), ref.read_floats("T")) == 0);
                const Diff d = compare(prod, ref);
                CHECK(d.f == 0);
                CHECK(d.g == 0);
                CHECK(d.payload == 0);
            }
        }
}

TEST_CASE("negative controls: another tau_T or another pressure-cell density in the reference makes the views differ") {
    for (const bool d3 : {true, false})
        for (const bool tau_fault : {true, false}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", fault " << (tau_fault ? "tau_T" : "rho_w"));
            const Setup sp = pair_setup(d3, 1.0, "streaming.inplace");
            Setup sr = pair_setup(d3, 1.0, "streaming.two_array");
            if (tau_fault) sr.tau_T = 0.85;
            Counts c;
            const World w = random_world(sp, 20261122u, c);
            World wr = w;
            wr.s = sr;
            if (!tau_fault)
                for (std::size_t n = 0; n < wr.cells(); ++n)
                    if (wr.kind[n] == "pressure") wr.rho[n] += 0.01f;
            Sim prod(sp), ref(sr);
            prod.load(w);
            ref.load(wr);
            prod.drv.setup();
            ref.drv.setup();
            prod.drv.run(60, "lean");
            ref.drv.run(60, "lean");
            const Diff d = compare(prod, ref);
            if (tau_fault) CHECK(d.g > 0);
            else CHECK(d.f > 0);
        }
}

TEST_CASE("a cell with an outlet link and a moving adiabatic wall link: production against the two-array reference, bit-identical") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        const auto build = [&](const char* streaming, double wall_scale, Setup& s_out) {
            Setup s = pair_setup(d3, 1.0, streaming);
            s_out = s;
            World w(s, 1.0f);
            std::mt19937 g(20261123u);
            const auto U = [&g]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
            const std::uint32_t last = s.box[0] - 1;
            const std::uint32_t ny = s.box[1], nz = s.box[2];
            for (std::uint32_t z = 0; z < nz; ++z)
                for (std::uint32_t y = 0; y < ny; ++y)
                    for (std::uint32_t x = 0; x < s.box[0]; ++x) {
                        const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                        const bool wall_plane = d3 ? (z == 0 || z == nz - 1) : (y == 0 || y == ny - 1);
                        const double a = U(), b = U(), c = U(), r = U();
                        if (x == last) {
                            w.kind[n] = "pressure";
                            w.rho[n] = 1.0f;
                            w.set_u(n, {0.03, 0.0, 0.0});
                        } else if (x == 0) {
                            w.kind[n] = "equilibrium";
                            w.T[n] = 1.6f;
                            w.set_u(n, {0.03, 0.0, 0.0});
                        } else if (wall_plane) {
                            w.kind[n] = "moving_wall";
                            w.set_u(n, {wall_scale * 0.04, 0.0, 0.0});
                        } else {
                            w.rho[n] = static_cast<float>(1.0 + 0.02 * r);
                            w.T[n] = static_cast<float>(1.0 + 0.4 * a);
                            w.set_u(n, {0.03 + 0.01 * b, 0.01 * c, d3 ? 0.01 * a : 0.0});
                        }
                    }
            return w;
        };
        Setup sp, sr, sr15;
        const World wp = build("streaming.inplace", 1.0, sp);
        const World wr = build("streaming.two_array", 1.0, sr);
        const World wr15 = build("streaming.two_array", 1.5, sr15);
        std::size_t both = 0;
        for (std::size_t n = 0; n < wp.cells(); ++n) {
            if (wp.kind[n] != "fluid") continue;
            bool pressure = false, moving = false;
            const turbolbm::Lattice& L = turbolbm_m41::scalar_lattice(sp);
            for (int k = 0; k < L.q; ++k) {
                const auto& c = L.c[static_cast<std::size_t>(k)];
                if (c[0] == 0 && c[1] == 0 && c[2] == 0) continue;
                const std::string& kd = wp.kind[turbolbm_m41::shifted(sp, n, c, +1)];
                pressure = pressure || kd == "pressure";
                moving = moving || kd == "moving_wall";
            }
            both += (pressure && moving) ? 1 : 0;
        }
        INFO("cells with both links: " << both);
        REQUIRE(both > 0);

        Extras x;
        x.moving = true;
        Sim prod(sp, x), ref(sr, x), ref15(sr15, x);
        prod.load(wp);
        ref.load(wr);
        ref15.load(wr15);
        prod.drv.setup();
        ref.drv.setup();
        ref15.drv.setup();
        {
            INFO("t = 0");
            const Diff d = compare(prod, ref);
            CHECK(d.f == 0);
            CHECK(d.g == 0);
            CHECK(d.payload == 0);
        }
        std::uint64_t t = 0;
        for (const std::uint64_t target : {1u, 2u, 3u, 60u}) {
            INFO("t = " << target);
            prod.drv.run(target - t, "lean");
            ref.drv.run(target - t, "lean");
            ref15.drv.run(target - t, "lean");
            t = target;
            const Diff d = compare(prod, ref);
            CHECK(d.f == 0);
            CHECK(d.g == 0);
            CHECK(d.payload == 0);
        }
        CHECK(turbolbm_m41::nonzero_count(prod.drv.incoming("g")) > 0);
        CHECK(compare(prod, ref15).g > 0);
        prod.drv.run(1, "writing");
        ref.drv.run(1, "writing");
        CHECK(turbolbm_m12b::differing(prod.read_floats("T"), ref.read_floats("T")) == 0);
        CHECK(turbolbm_m12b::differing(prod.read_floats("u"), ref.read_floats("u")) == 0);
    }
}
