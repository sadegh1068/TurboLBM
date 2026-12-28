#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "turbolbm/turbolbm.hpp"
#include "render/raster/composite.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm_gfx_live {

namespace ol = turbolbm;
namespace fs = std::filesystem;
namespace rd = turbolbm::render;
using Part = std::array<std::uint32_t, 3>;

inline bool have(const char* kind) {
    const bool cpu = std::string(kind) == "cpu";
    for (const turbolbm::backend::DeviceInfo& d : turbolbm::backend::enumerate())
        if (d.is_cpu == cpu) return true;
    return false;
}

inline fs::path out_dir() {
    const fs::path p = fs::current_path() / "test-output" / "gfx_live";
    fs::create_directories(p);
    return p;
}

inline ol::FaceCondition face(const char* kind) {
    ol::FaceCondition c;
    c.kind = kind;
    return c;
}

inline ol::Options options(const char* device, const Part& shape, const Part& blocks) {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = shape;
    o.lattice = "D3Q19";
    o.collision.kind = "SRT";
    o.collision.viscosity = 0.05;
    o.storage = "f32";
    o.devices = device;
    o.blocks = blocks;
    o.health = false;
    return o;
}

inline ol::Camera camera(const char* name, std::array<double, 3> p, std::array<double, 3> a, std::array<double, 3> up, double fov = 40.0) {
    ol::Camera c;
    c.name = name;
    c.position = p;
    c.look_at = a;
    c.up = up;
    c.fov = fov;
    return c;
}

using State = std::map<std::string, std::vector<std::byte>>;

inline State state_of(ol::Simulation& sim, const bool host = true) {
    auto& impl = ol::SimulationTestAccess::impl(sim);
    State s;
    const std::vector<turbolbm::sim::RawState> raw = impl.engine->raw_states();
    for (std::size_t b = 0; b < raw.size(); ++b) {
        for (const auto& [name, bytes] : raw[b].fields) {
            const turbolbm::model::FieldSpec* f = impl.engine->registry().find(name);
            if (f != nullptr && f->persistence == turbolbm::model::Persistence::derived) continue;
            s["block" + std::to_string(b) + " " + name] = bytes;
        }
        for (const auto& [set, p] : raw[b].parity) s["block" + std::to_string(b) + " parity " + set] = {static_cast<std::byte>(p)};
    }
    if (host)
        for (const char* n : {"rho", "u"}) s[std::string("host ") + n] = sim.field_host(n).bytes;
    return s;
}

inline void compare(const State& a, const State& b, const std::string& what) {
    REQUIRE(a.size() == b.size());
    for (const auto& [k, v] : a) {
        const auto it = b.find(k);
        REQUIRE_MESSAGE(it != b.end(), what << ": " << k << " missing");
        CHECK_MESSAGE(v == it->second, what << ": " << k << " differs");
    }
}

}
