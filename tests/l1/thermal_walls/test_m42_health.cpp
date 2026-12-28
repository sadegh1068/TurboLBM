#include <ostream>

#include <doctest/doctest.h>

#include <limits>
#include <optional>
#include <string>

#include "base/error.hpp"
#include "thermal_bc_rig.hpp"

using namespace turbolbm_m42;

namespace {

World corner_world(bool d3, double v, const char* tkind, double beta = 0.0) {
    Setup s;
    s.beta = beta;
    if (beta != 0.0) s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -1.0e-4} : std::array<double, 3>{0.0, -1.0e-4, 0.0};
    s.d3 = d3;
    s.box = {8, 8, d3 ? 8u : 1u};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    World w(s, 1.0f);
    std::vector<std::array<std::uint32_t, 3>> walls{{3, 4, 4}, {4, 3, 4}};
    if (d3) walls.push_back({4, 4, 3});
    else walls = {{3, 4, 0}, {4, 3, 0}};
    for (auto c : walls) {
        const std::size_t n = turbolbm_m41::index_of(s, c[0], c[1], c[2]);
        w.kind[n] = "moving_wall";
        w.tkind[n] = tkind;
        w.set_u(n, {v, v, v});
    }
    return w;
}

sm::DriverOptions health_options() {
    sm::DriverOptions o;
    o.health_interval = 1;
    o.health_velocity = std::numeric_limits<double>::infinity();
    return o;
}

Extras health_extras() {
    Extras x;
    x.moving = true;
    x.health = true;
    return x;
}

}

TEST_CASE("a moving adiabatic cell with a >= 1/2 stops the run and names the cell and the step") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7, a = 3 v = 0.6" : "D2Q9 + D2Q5, a = 2 v = 0.6"));
        const World w = corner_world(d3, d3 ? 0.2 : 0.3, "adiabatic");
        Sim sim(w.s, health_extras(), health_options());
        sim.load(w);
        sim.drv.setup();
        std::string text;
        turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
        try {
            sim.drv.run(3, "lean");
            sim.drv.finish();
        } catch (const turbolbm::Error& e) {
            text = e.what();
            kind = e.kind();
        }
        INFO("message: " << text);
        CHECK((kind == turbolbm::ErrorKind::Numerical));
        CHECK(contains(text, "ARCH-30"));
        CHECK(contains(text, d3 ? "(4, 4, 4)" : "(4, 4, 0)"));
        const std::optional<sm::HealthReport> rep = sim.drv.health_failure();
        REQUIRE(rep.has_value());
        const std::array<std::uint32_t, 3> cell = d3 ? std::array<std::uint32_t, 3>{4, 4, 4} : std::array<std::uint32_t, 3>{4, 4, 0};
        const bool named = (rep->first_invalid && *rep->first_invalid == cell) || (rep->first_fast && *rep->first_fast == cell);
        CHECK(named);
        CHECK(rep->step >= 1);
        CHECK(rep->step <= 3);
    }
}

TEST_CASE("negative controls: a = 0.45 and a fixed-temperature wall at a = 0.6 do not stop the run") {
    struct Row { double v3, v2; const char* kind; };
    for (const Row& row : {Row{0.15, 0.225, "adiabatic"}, Row{0.2, 0.3, "fixed"}})
        for (const bool d3 : {true, false}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", thermal_kind " << row.kind << ", v " << (d3 ? row.v3 : row.v2));
            const World w = corner_world(d3, d3 ? row.v3 : row.v2, row.kind);
            Sim sim(w.s, health_extras(), health_options());
            sim.load(w);
            sim.drv.setup();
            const std::string text = error_text([&] {
                sim.drv.run(40, "lean");
                sim.drv.finish();
            });
            INFO("message: " << text);
            CHECK(text == "");
            CHECK_FALSE(sim.drv.health_failure().has_value());
        }
}

TEST_CASE("a cell that is non-finite in the thermal set and in the flow set is counted once in the report") {
    struct Row { bool bad_T, bad_rho; std::uint32_t t_x; std::uint64_t invalid; std::uint32_t first_x; };
    for (const bool d3 : {true, false})
        for (const Row& row : {Row{true, false, 1, 1, 1}, Row{false, true, 1, 1, 1}, Row{true, true, 1, 1, 1}, Row{true, true, 2, 2, 2}}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", non-finite T " << row.bad_T << " at x = " << row.t_x << ", non-finite rho " << row.bad_rho << " at x = 1");
            World w = corner_world(d3, 0.0, "adiabatic");
            const std::size_t cell = turbolbm_m41::index_of(w.s, 1, 1, 0);
            const std::size_t t_cell = turbolbm_m41::index_of(w.s, row.t_x, 1, 0);
            const float nan = std::numeric_limits<float>::quiet_NaN();
            if (row.bad_T) w.T[t_cell] = nan;
            if (row.bad_rho) w.rho[cell] = nan;
            Sim sim(w.s, health_extras(), health_options());
            sim.load(w);
            sim.drv.setup();
            const sm::HealthReport rep = sim.drv.check_health();
            CHECK(rep.invalid == row.invalid);
            REQUIRE(rep.first_invalid.has_value());
            CHECK((*rep.first_invalid == std::array<std::uint32_t, 3>{row.first_x, 1, 0}));
            CHECK(rep.first_invalid_thermal == row.bad_T);
        }
}

TEST_CASE("a pure flow failure in a thermal program throws the flow message without a word about the thermal set") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        World w = corner_world(d3, 0.0, "adiabatic");
        w.set_u(turbolbm_m41::index_of(w.s, 1, 1, 0), {3.0, 0.0, 0.0});
        Sim sim(w.s, health_extras(), health_options());
        sim.load(w);
        sim.drv.setup();
        {
            const sm::HealthReport rep = sim.drv.check_health();
            CHECK(rep.invalid >= 1);
            CHECK_FALSE(rep.first_invalid_thermal);
        }
        const std::string text = error_text([&] {
            sim.drv.run(1, "lean");
            sim.drv.finish();
        });
        INFO("message: " << text);
        CHECK(contains(text, "cell(s) with a population out of range"));
        CHECK_FALSE(contains(text, "thermal"));
    }
}

TEST_CASE("the message of a non-finite thermal population is the ruled text and names the origin cell with health_interval = 1") {
    for (const bool d3 : {true, false})
        for (const double beta : {0.0, 1.0e-2}) {
            INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5") << ", beta " << beta);
            const World w = corner_world(d3, d3 ? 0.2 : 0.3, "adiabatic", beta);
            Sim sim(w.s, health_extras(), health_options());
            sim.load(w);
            sim.drv.setup();
            turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
            std::string text;
            try {
                sim.drv.run(3, "lean");
                sim.drv.finish();
            } catch (const turbolbm::Error& e) {
                text = e.what();
                kind = e.kind();
            }
            CHECK((kind == turbolbm::ErrorKind::Numerical));
            const std::string want = std::string("ARCH-30: numerical failure at step 1, block 0, cell ") + (d3 ? "(4, 4, 4)" : "(4, 4, 0)") +
                                     ": non-finite thermal population (EXT-21: moving adiabatic rule with a >= 1/2, or another non-finite value)";
            CHECK(text == want);
        }
}
