#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "api_cases.hpp"
#include "api_rig.hpp"
#include "turbolbm/turbolbm.hpp"

namespace m410 {

namespace ol = turbolbm;
namespace api = turbolbm_api;
using V3 = std::array<double, 3>;

struct ThermalSpec {
    std::optional<double> alpha, tau;
    double beta = 0.0, T0 = 1.0;
    std::optional<double> T_ref;
    V3 gravity{};
    std::optional<std::string> storage;
};
struct ParticlesSpec {
    std::string name = "particles", kernel = "phi2", integrator = "euler", coupling = "two_way";
    std::uint32_t capacity = 0;
};

template <class O>
void put_thermal(O& o, const ThermalSpec& s) {
    if constexpr (requires { o.thermal; }) {
        using T = typename std::remove_cvref_t<decltype(o.thermal)>::value_type;
        T t;
        t.alpha = s.alpha;
        t.tau = s.tau;
        t.beta = s.beta;
        t.T0 = s.T0;
        t.T_ref = s.T_ref;
        t.gravity = s.gravity;
        t.storage = s.storage;
        o.thermal = t;
    } else {
        FAIL("Options::thermal (std::optional<turbolbm::Thermal>) is missing (interface F1/F3 of tests/l1/thermal_particles_api/front.hpp)");
    }
}
template <class O>
void put_particles(O& o, const ParticlesSpec& s) {
    if constexpr (requires { o.particles; }) {
        using P = typename std::remove_cvref_t<decltype(o.particles)>::value_type;
        P p;
        p.name = s.name;
        p.kernel = s.kernel;
        p.integrator = s.integrator;
        p.coupling = s.coupling;
        p.capacity = s.capacity;
        o.particles.push_back(p);
    } else {
        FAIL("Options::particles (std::vector<turbolbm::Particles>) is missing (interface F2/F3 of tests/l1/thermal_particles_api/front.hpp)");
    }
}
template <class C>
void put_temperature(C& c, std::optional<double> T) {
    if constexpr (requires { c.temperature; }) {
        c.temperature = T;
    } else {
        if (T) FAIL("FaceCondition::temperature is missing (interface F4 of tests/l1/thermal_particles_api/front.hpp)");
    }
}
template <class S>
ol::Body add_geometry(S& sim, const ol::ShapeSpec& shape, const std::string& kind, std::optional<V3> velocity, std::optional<double> temperature) {
    if constexpr (requires { sim.geometry_add(shape, kind, velocity, false, temperature); }) {
        return sim.geometry_add(shape, kind, velocity, false, temperature);
    } else {
        FAIL("Simulation::geometry_add(shape, kind, velocity, force_body, temperature) is missing (interface F5 of tests/l1/thermal_particles_api/front.hpp)");
        return {};
    }
}
template <class S>
ol::Body add_moving(S& sim, const ol::ShapeSpec& shape, const ol::Motion& m, std::optional<double> temperature) {
    if constexpr (requires { sim.geometry_add_moving(shape, m, false, temperature); }) {
        return sim.geometry_add_moving(shape, m, false, temperature);
    } else {
        FAIL("Simulation::geometry_add_moving(shape, motion, force_body, temperature) is missing (interface F5 of tests/l1/thermal_particles_api/front.hpp)");
        return {};
    }
}

struct Counters {
    std::array<std::uint64_t, 3> lost_count{};
    std::array<double, 3> lost_force{};
    std::uint64_t next_id = 0;
    bool operator==(const Counters&) const = default;
};

template <class R>
std::vector<V3> to_v3(const R& r) {
    std::vector<V3> v;
    for (std::size_t i = 0; i < r.size(); ++i) v.push_back({static_cast<double>(r[i][0]), static_cast<double>(r[i][1]), static_cast<double>(r[i][2])});
    return v;
}
template <class R>
std::vector<std::uint64_t> to_u64(const R& r) {
    std::vector<std::uint64_t> v;
    for (std::size_t i = 0; i < r.size(); ++i) v.push_back(static_cast<std::uint64_t>(r[i]));
    return v;
}

template <class S>
struct PHandle {
    S& sim;
    std::string name;
    PHandle(S& s, std::string n = "particles") : sim(s), name(std::move(n)) {}
    void add(const std::vector<V3>& pos, const std::string& kind = "tracer", const std::vector<V3>& force = {}, bool si = false) {
        if constexpr (requires { sim.particles(name).add(pos, kind, force, si); }) {
            sim.particles(name).add(pos, kind, force, si);
        } else {
            FAIL("Simulation::particles(name).add(positions, kind, force, si) is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
        }
    }
    void set_force(const std::vector<std::uint64_t>& ids, const std::vector<V3>& f) {
        if constexpr (requires { sim.particles(name).set_force(ids, f); }) {
            sim.particles(name).set_force(ids, f);
        } else {
            FAIL("ParticleHandle::set_force(ids, forces) is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
        }
    }
    std::vector<V3> positions() {
        if constexpr (requires { sim.particles(name).positions(); }) {
            return to_v3(sim.particles(name).positions());
        } else {
            FAIL("ParticleHandle::positions() is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
            return {};
        }
    }
    std::vector<std::uint64_t> ids() {
        if constexpr (requires { sim.particles(name).ids(); }) {
            return to_u64(sim.particles(name).ids());
        } else {
            FAIL("ParticleHandle::ids() is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
            return {};
        }
    }
    std::vector<std::uint64_t> active() {
        if constexpr (requires { sim.particles(name).active(); }) {
            return to_u64(sim.particles(name).active());
        } else {
            FAIL("ParticleHandle::active() is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
            return {};
        }
    }
    Counters counters() {
        if constexpr (requires { sim.particles(name).counters().lost_count; sim.particles(name).counters().lost_force; sim.particles(name).counters().next_id; }) {
            const auto c = sim.particles(name).counters();
            Counters r;
            for (int a = 0; a < 3; ++a) {
                r.lost_count[static_cast<std::size_t>(a)] = static_cast<std::uint64_t>(c.lost_count[static_cast<std::size_t>(a)]);
                r.lost_force[static_cast<std::size_t>(a)] = static_cast<double>(c.lost_force[static_cast<std::size_t>(a)]);
            }
            r.next_id = static_cast<std::uint64_t>(c.next_id);
            return r;
        } else {
            FAIL("ParticleHandle::counters() with lost_count, lost_force, next_id is missing (interface F6 of tests/l1/thermal_particles_api/front.hpp)");
            return {};
        }
    }
};

inline std::vector<std::string> module_set(ol::Simulation& sim) {
    const std::string d = sim.describe();
    const std::size_t at = d.find("model: ");
    REQUIRE_MESSAGE(at != std::string::npos, "describe() has no 'model:' line:\n" << d);
    std::size_t end = d.find(';', at);
    if (end == std::string::npos) end = d.find('\n', at);
    std::string list = d.substr(at + 7, end - at - 7);
    std::vector<std::string> v;
    std::size_t p = 0;
    while (p < list.size()) {
        std::size_t q = list.find(',', p);
        if (q == std::string::npos) q = list.size();
        std::string m = list.substr(p, q - p);
        while (!m.empty() && m.front() == ' ') m.erase(m.begin());
        if (!m.empty()) v.push_back(m);
        p = q + 1;
    }
    std::sort(v.begin(), v.end());
    return v;
}
inline bool has_module(const std::vector<std::string>& v, const std::string& m) { return std::find(v.begin(), v.end(), m) != v.end(); }

inline std::vector<float> floats_of(const ol::FieldArray& a) { return api::floats(a.bytes); }

template <class F>
api::Thrown refused(F&& f) {
    return api::catch_error(std::forward<F>(f));
}

}
