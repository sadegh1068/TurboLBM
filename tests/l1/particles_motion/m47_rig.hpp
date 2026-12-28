#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../../common/m47_oracle.hpp"
#include "l1_device.hpp"

namespace turbolbm::test::m47 {

using turbolbm::sim::lagrangian::ParticlePass;
using turbolbm::sim::lagrangian::ParticleRecord;
using turbolbm::sim::lagrangian::ParticleSet;
using turbolbm::sim::lagrangian::PassDomain;
using turbolbm::sim::lagrangian::kKindForceCarrying;
using turbolbm::sim::lagrangian::kKindTracer;
using turbolbm::sim::lagrangian::kLostForceScale;

inline turbolbm::backend::Device& device(const char* cache_name) {
    static const bool once = (turbolbm::backend::fresh_cache_dir(cache_name), true);
    (void)once;
    return turbolbm::backend::test_device();
}

inline ParticleRecord record_at(const std::array<double, 3>& xi, std::uint8_t kind = kKindTracer, const std::array<float, 3>& force = {0, 0, 0}) {
    ParticleRecord r{};
    for (int a = 0; a < 3; ++a) {
        r.index[a] = static_cast<std::int32_t>(std::floor(xi[a]));
        r.offset[a] = static_cast<float>(xi[a] - r.index[a]);
    }
    r.active = 1;
    r.kind = kind;
    r.force = force;
    return r;
}

inline ParticleRecord record_io(const std::array<int, 3>& i, const std::array<float, 3>& s, std::uint8_t kind = kKindTracer) {
    ParticleRecord r{};
    for (int a = 0; a < 3; ++a) {
        r.index[a] = i[a];
        r.offset[a] = s[a];
    }
    r.active = 1;
    r.kind = kind;
    return r;
}

inline std::array<double, 3> pos_of(const ParticleRecord& r) { return {r.index[0] + static_cast<double>(r.offset[0]), r.index[1] + static_cast<double>(r.offset[1]), r.index[2] + static_cast<double>(r.offset[2])}; }

inline std::array<double, 3> pos_of(const Tracer& t) { return {xi_of(t, 0), xi_of(t, 1), xi_of(t, 2)}; }

struct Rig {
    ParticleSet set;
    ParticlePass pass;
    Rig(turbolbm::backend::Device& dev, const CellField& f, InterpKernel k, Integrator integ, std::uint32_t capacity = 1024)
        : set(dev, capacity), pass(dev, set, PassDomain{{static_cast<std::uint32_t>(f.dom.L[0]), static_cast<std::uint32_t>(f.dom.L[1]), static_cast<std::uint32_t>(f.dom.L[2])}, {f.dom.periodic[0], f.dom.periodic[1], f.dom.periodic[2]}}, k, integ) {
        pass.set_fields(f.u, f.cls);
    }
    void run(int n) {
        for (int i = 0; i < n; ++i) pass.step();
    }
    ParticleRecord first() const { return set.read_slots().at(0); }
};

inline std::array<double, 3> lost_force(const turbolbm::sim::lagrangian::ParticleState& s) { return {s.lost_force[0].to_double(kLostForceScale), s.lost_force[1].to_double(kLostForceScale), s.lost_force[2].to_double(kLostForceScale)}; }

inline double norm3(const std::array<double, 3>& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

}
