#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "base/error.hpp"
#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

Setup warn_setup(bool d3) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{6, 6, 6} : std::array<std::uint32_t, 3>{8, 8, 1};
    s.T_ref = s.T0 = 1.0;
    s.omega = 1.2;
    s.tau_T = 0.8;
    s.beta = 0.01;
    s.gravity = d3 ? std::array<double, 3>{0.0, 0.0, -1.0} : std::array<double, 3>{0.0, -1.0, 0.0};
    return s;
}

State quiet_state(const Setup& s, float u_peak, float dT_peak) {
    State st(s, static_cast<float>(s.T0));
    st.u[0] = u_peak;
    st.T[1] = static_cast<float>(s.T0) + dT_peak;
    return st;
}

std::vector<turbolbm::sim::Warning> with_requirement(const std::vector<turbolbm::sim::Warning>& all, const std::string& req) {
    std::vector<turbolbm::sim::Warning> v;
    for (const auto& w : all)
        if (w.requirement == req) v.push_back(w);
    return v;
}

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
    }
    return t;
}

}

TEST_CASE("tau_T <= 1/2 is rejected naming the parameter and the module") {
    for (const bool d3 : {true, false}) {
        const std::string module = d3 ? "thermal.d3q7" : "thermal.d2q5";
        INFO(module);
        for (const double bad : {0.5, 0.3, -1.0}) {
            INFO("tau_T = " << bad);
            Setup s = warn_setup(d3);
            s.tau_T = bad;
            const Thrown t = catch_error([&] {
                Sim sim(s);
                sim.load(quiet_state(s, 0.0f, 0.0f));
                sim.drv.setup();
            });
            REQUIRE(t.thrown);
            CHECK(t.what.find("tau_T") != std::string::npos);
        }
        Sim sim(warn_setup(d3));
        sim.load(quiet_state(warn_setup(d3), 0.0f, 0.0f));
        sim.drv.setup();
        const Thrown t = catch_error([&] { sim.drv.set_parameter("tau_T", {0.5}); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::Configuration));
        CHECK(t.what.find("tau_T") != std::string::npos);
        CHECK(t.what.find(module) != std::string::npos);
        CHECK_NOTHROW(sim.drv.set_parameter("tau_T", {0.6}));
    }
}

TEST_CASE("tau_T < 0.51 or > 2 warns, a value inside is silent") {
    for (const bool d3 : {true, false}) {
        const std::string subject = d3 ? "thermal.d3q7.tau_T" : "thermal.d2q5.tau_T";
        INFO(subject);
        for (const double tau : {0.505, 2.5, 0.8, 0.52, 2.0}) {
            INFO("tau_T = " << tau);
            Setup s = warn_setup(d3);
            s.tau_T = tau;
            Sim sim(s);
            sim.load(quiet_state(s, 0.0f, 0.0f));
            sim.drv.setup();
            const auto w = with_requirement(sim.drv.warning_records(), "EXT-18");
            const bool outside = tau < 0.51 || tau > 2.0;
            REQUIRE(w.size() == (outside ? 1u : 0u));
            if (outside) CHECK(w[0].subject == subject);
        }
        Sim sim(warn_setup(d3));
        sim.load(quiet_state(warn_setup(d3), 0.0f, 0.0f));
        sim.drv.setup();
        CHECK(with_requirement(sim.drv.warning_records(), "EXT-18").empty());
        sim.drv.set_parameter("tau_T", {0.505});
        const auto w = with_requirement(sim.drv.warning_records(), "EXT-18");
        REQUIRE(w.size() == 1);
        CHECK(w[0].subject == subject);
    }
}

TEST_CASE("the velocity rule max|u|^2 / c_sT^2 > 0.04 with the lattice constant of the thermal set") {
    struct Row { bool d3; float u; bool warns; };
    for (const Row& r : {Row{true, 0.08f, false}, Row{true, 0.108f, true}, Row{true, 0.12f, true}, Row{false, 0.108f, false}, Row{false, 0.11f, false}, Row{false, 0.12f, true}}) {
        INFO((r.d3 ? "D3Q7" : "D2Q5") << ", |u| = " << r.u);
        const Setup s = warn_setup(r.d3);
        Sim sim(s);
        sim.load(quiet_state(s, r.u, 0.0f));
        sim.drv.setup();
        const auto w = with_requirement(sim.drv.warning_records(), "EXT-22");
        REQUIRE(w.size() == (r.warns ? 1u : 0u));
        if (r.warns) CHECK(w[0].subject == "velocity");
    }
}

TEST_CASE("the Boussinesq rule beta max|T - T0| > 0.1, separate from the velocity rule; warnings are not repeated by a second setup()") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q7" : "D2Q5"));
        Setup s = warn_setup(d3);
        s.beta = 0.5;
        {
            Sim sim(s);
            sim.load(quiet_state(s, 0.0f, 0.3f));
            sim.drv.setup();
            const auto w = with_requirement(sim.drv.warning_records(), "EXT-22");
            REQUIRE(w.size() == 1);
            CHECK(w[0].subject == "boussinesq");
        }
        {
            Sim sim(s);
            sim.load(quiet_state(s, 0.12f, 0.3f));
            sim.drv.setup();
            CHECK(with_requirement(sim.drv.warning_records(), "EXT-22").size() == 2);
            sim.drv.setup();
            CHECK(with_requirement(sim.drv.warning_records(), "EXT-22").size() == 2);
        }
        {
            s.beta = 0.5;
            Sim sim(s);
            sim.load(quiet_state(s, 0.0f, 0.1f));
            sim.drv.setup();
            CHECK(with_requirement(sim.drv.warning_records(), "EXT-22").empty());
        }
    }
}
