#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "sim_core/m12b_rig.hpp"

#ifndef TURBOLBM_SOURCE_DIR
#error "TURBOLBM_SOURCE_DIR must be defined by the build"
#endif

namespace turbolbm_m51b_l1 {

namespace fs = std::filesystem;
namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline md::Module parse_mock() { return md::parse_manifest(fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "l1" / "celltype_groups" / "modules" / "m51b_mark" / "module.toml"); }

inline md::ModelConfig core_config(std::array<std::uint32_t, 3> owned, md::WallMode wall, const std::vector<std::string>& extra) {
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
    return cfg;
}

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    Rig(const md::ModuleRegistry& reg, const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), reg, cfg)),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic)) {}
};

inline std::vector<std::byte> bytes_of_floats(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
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

}
