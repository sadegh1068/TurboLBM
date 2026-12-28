#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::model {

struct BlockGeometry {
    std::array<uint32_t, 3> owned{};
    std::array<bool, 3> split{};
    uint32_t halo = 0;
    std::array<uint32_t, 3> pad() const;
    std::array<uint32_t, 3> padded() const;
    uint64_t cells_padded() const;
    bool index64() const;
    uint64_t index(uint32_t xp, uint32_t yp, uint32_t zp) const;
    uint64_t owned_index(uint32_t x, uint32_t y, uint32_t z) const;
    std::array<uint32_t, 3> coords(uint64_t n) const;
    uint64_t slot_address(uint64_t n, uint32_t k) const;
};

struct FusedInstance { std::string name; std::vector<std::string> sets; };
enum class LaunchShape : uint8_t { linear, grid3d };
enum class F16sVariant : uint8_t { hardware, software };
struct ParamValue { std::vector<double> v; bool fold = false; };

struct HaloRequest { std::string field; std::uint32_t width = 1; HaloShape shape = HaloShape::faces; };

struct EdgeBand {  // child patch in cells of this grid (ghost rows counted): box, and the sides that are interfaces (bits 0 to 2 low, 3 to 5 high end of x, y, z)
    std::array<uint32_t, 3> lo{}, hi{};
    uint8_t sides = 0;
    uint8_t wraps = 0;  // axes (bits 0 to 2) on which the index of this grid is periodic
};

struct ModelConfig {
    std::vector<std::string> modules;
    std::map<std::string, Elem> storage;
    std::map<std::string, std::string> streaming;
    WallMode wall = WallMode::one_step;
    std::vector<FusedInstance> instances;
    std::vector<Flavour> flavours;
    std::vector<std::string> derived_outputs;
    BlockGeometry block;
    LaunchShape shape = LaunchShape::linear;
    F16sVariant f16s = F16sVariant::hardware;
    bool stochastic_rounding = false;
    bool deterministic = true;
    std::uint8_t edge_axes = 0;  // refined patch: axes (bits 0 to 2) with rows of cells beyond its interface, where no gradient may wrap around; set from the patch geometry in every run and restart, so not stored in checkpoints
    std::vector<EdgeBand> edge_bands;  // child patches; the hybrid collision (HRR) leaves out its finite-difference strain within two rows of their interfaces; from the patch geometry like edge_axes
    std::map<std::string, ParamValue> params;
    std::vector<HaloRequest> component_halos;
    std::vector<std::string> test_faults;
};

}
