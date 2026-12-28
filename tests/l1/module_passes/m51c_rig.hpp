#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "domain/partition.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/core/blocks.hpp"
#include "sim_core/m12b_rig.hpp"

#ifndef TURBOLBM_SOURCE_DIR
#error "TURBOLBM_SOURCE_DIR must be defined by the build"
#endif

namespace turbolbm_m51c_l1 {

namespace fs = std::filesystem;
namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

using U3 = std::array<std::uint32_t, 3>;

constexpr U3 kGlobal{12, 10, 8};
constexpr std::size_t kCells = 12u * 10u * 8u;

inline std::size_t cell_index(std::int64_t x, std::int64_t y, std::int64_t z, const U3& g = kGlobal) {
    const auto w = [](std::int64_t v, std::int64_t m) { return static_cast<std::size_t>(((v % m) + m) % m); };
    return w(x, g[0]) + static_cast<std::size_t>(g[0]) * (w(y, g[1]) + static_cast<std::size_t>(g[1]) * w(z, g[2]));
}

struct Mocks {
    std::vector<md::Module> modules;
    md::ModuleRegistry reg;
    explicit Mocks(const std::vector<std::string>& dirs) {
        reg.load_tree(turbolbm_m08::modules_root());
        modules.reserve(dirs.size());
        for (const std::string& d : dirs) modules.push_back(md::parse_manifest(fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "l1" / "module_passes" / "modules" / d / "module.toml"));
        for (const md::Module& m : modules) reg.add(m);
    }
};

inline md::ModelConfig core_config(const U3& owned, md::WallMode wall, const std::vector<std::string>& extra, double scale = 2.0) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"};
    for (const std::string& m : extra) cfg.modules.push_back(m);
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = wall;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{owned, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    for (const std::string& m : extra)
        if (m == "m51c.gather") cfg.params["scale"] = md::ParamValue{{scale}, false};
    return cfg;
}

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    Rig(const md::ModuleRegistry& reg, const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), reg, cfg)),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic)) {}
};

inline std::unique_ptr<sm::BlockGroup> make_group(const md::ModuleRegistry& reg, const md::ModelConfig& cfg, const std::vector<std::string>& drop = {}) {
    be::Device* devs[1] = {&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = cfg;
    bc.partition.global = kGlobal;
    bc.partition.cuts[0] = {6};
    bc.partition.periodic = {true, true, true};
    bc.partition.halo = 2;
    bc.partition.devices = 1;
    bc.schedule.test_drop = drop;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs, 1), reg, bc);
}

inline std::vector<std::byte> bytes_of_floats(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<float> floats_of_bytes(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}
inline std::vector<std::uint32_t> words_of(const std::vector<std::byte>& b, std::size_t width) {
    std::vector<std::uint32_t> w(b.size() / width, 0u);
    for (std::size_t i = 0; i < w.size(); ++i) std::memcpy(&w[i], &b[i * width], width);
    return w;
}
inline std::vector<std::byte> bytes_of_words(const std::vector<std::uint32_t>& w, std::size_t width) {
    std::vector<std::byte> b(w.size() * width);
    for (std::size_t i = 0; i < w.size(); ++i) std::memcpy(&b[i * width], &w[i], width);
    return b;
}

inline std::size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}

template <class Target>
void upload_state(Target& t, std::size_t cells, std::size_t ct_width, const std::vector<float>& rho, const std::vector<float>& u, const std::vector<std::uint32_t>* words = nullptr) {
    std::vector<std::uint32_t> w = words != nullptr ? *words : std::vector<std::uint32_t>(cells, 0u);
    t.write_field("celltype", bytes_of_words(w, ct_width));
    t.write_field("rho", bytes_of_floats(rho));
    t.write_field("u", bytes_of_floats(u));
}

inline std::vector<float> make_a() {
    std::vector<float> a(kCells);
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) a[cell_index(x, y, z)] = static_cast<float>((7 * x + 3 * y + 5 * z + (x * y) % 5) % 10);
    return a;
}

}
