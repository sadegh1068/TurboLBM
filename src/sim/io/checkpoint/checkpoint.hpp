#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model.hpp"
#include "model/registry/celltype.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::sim::ckpt {

struct BlockPlace {
    std::uint32_t index = 0;
    std::array<std::uint32_t, 3> owned{}, offset{};
    std::array<bool, 3> split{};
    std::uint32_t halo = 0;
};

struct PatchMeta {
    std::uint32_t index = 0, parent = 0, level = 0;
    std::array<std::uint32_t, 3> lo{}, hi{};
    std::array<std::uint32_t, 3> shape{};
    std::uint64_t step = 0;
    model::ModelConfig config;
    std::string celltype_table;
    std::vector<std::uint32_t> wall_tiles;   // a level of adaptive tiles: the blocks that can be refined and hold a wall cell, ascending
    std::vector<std::byte> wall_words;       // and the cell types of the stored cells of their tiles, one after the other
    std::uint64_t wall_count = 0;            // read(): the number of wall_tiles that checkpoint.toml states
};

struct Meta {
    std::string code_version;
    std::uint64_t step = 0;
    model::ModelConfig config;
    std::array<std::uint32_t, 3> shape{};
    std::vector<BlockPlace> partition;
    std::string celltype_table;
    std::string front_end_table;
    std::vector<PatchMeta> patches;
    bool adaptive = false;   // the patches are levels of adaptive tiles, each with the tiles in use stacked along the last axis
};

std::string celltype_to_toml(const model::CelltypeLayout&);

using WriteHook = std::function<void(std::string_view stage)>;

std::filesystem::path write(const std::filesystem::path& root, const Meta&, std::span<const RawState> states, const model::FieldRegistry& registry, std::uint32_t keep, const WriteHook& hook = {},
                            std::span<const RawState> patch_states = {}, std::span<const model::FieldRegistry* const> patch_registries = {});

void refuse_used_root(const std::filesystem::path& root);

struct Loaded {
    Meta meta;
    std::vector<RawState> states;
    std::vector<RawState> patch_states;
    std::filesystem::path dir;
};
Loaded read(const std::filesystem::path& path);

void check_same_storage(const model::ModelConfig& wanted, const Meta&);
void check_same_config(const model::ModelConfig& loaded, const model::ModelConfig& current);
void check_same_config(const model::ModelConfig& loaded, const model::ModelConfig& current, const model::ModuleRegistry& modules);
void check_same_celltype(const model::CelltypeLayout& current, const Meta&);

}
