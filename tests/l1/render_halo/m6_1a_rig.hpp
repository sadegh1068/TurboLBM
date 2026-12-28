#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "m6_1a_iface.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/api/engine.hpp"
#include "sim/core/driver.hpp"
#include "sim_core/m12b_rig.hpp"

namespace turbolbm_m6_1a_l1 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace sa = turbolbm::sim::api;
using turbolbm_m6_1a::catch_error;
using turbolbm_m6_1a::has;

inline constexpr std::uint32_t kN = 16;
inline constexpr std::size_t kCells = std::size_t{kN} * kN * kN;

inline const md::ModuleRegistry& modules() {
    static const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }();
    return reg;
}

inline md::ModelConfig plain_config() {
    md::ModelConfig cfg = turbolbm_m12b::config16();
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    return cfg;
}

inline turbolbm_m09b::State smooth_state() {
    turbolbm_m09b::State s(kCells);
    for (std::uint32_t z = 0; z < kN; ++z)
        for (std::uint32_t y = 0; y < kN; ++y)
            for (std::uint32_t x = 0; x < kN; ++x) {
                const std::size_t n = x + std::size_t{kN} * (y + std::size_t{kN} * z);
                s.rho[n] = static_cast<float>(1.0 + 0.02 * std::sin(0.7 * x + 0.3 * y + 0.5 * z));
                s.u[0 * kCells + n] = static_cast<float>(0.04 * std::sin(0.4 * x + 0.9 * y));
                s.u[1 * kCells + n] = static_cast<float>(0.03 * std::cos(0.5 * y + 0.7 * z));
                s.u[2 * kCells + n] = static_cast<float>(0.035 * std::sin(0.3 * x + 0.6 * z + 1.0));
            }
    return s;
}

struct DriverRig {
    turbolbm_m12b::Rig rig;
    explicit DriverRig(sm::ReadPolicy policy = sm::ReadPolicy::strict) : rig(modules(), plain_config(), turbolbm_m12b::Sched::computed, false, policy) {
        turbolbm_m09b::load_state(rig.drv, rig.built, smooth_state());
    }
    sm::Driver& drv() { return rig.drv; }
};

inline std::unique_ptr<sa::Engine> make_engine(const std::array<std::uint32_t, 3>& blocks, sm::ReadPolicy policy) {
    be::Device* devs[1] = {&be::test_device()};
    sm::DriverOptions o;
    o.read_policy = policy;
    std::unique_ptr<sa::Engine> eng = sa::make_engine(blocks, {true, true, true}, std::span<be::Device* const>(devs, 1), modules(), plain_config(), o);
    const turbolbm_m09b::State s = smooth_state();
    eng->upload_initial("rho", std::as_bytes(std::span<const float>(s.rho)));
    eng->upload_initial("u", std::as_bytes(std::span<const float>(s.u)));
    return eng;
}

inline std::size_t differing(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}

}
