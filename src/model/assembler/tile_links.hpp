#pragma once

#include <cstdint>
#include <string>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kTileGhost = 2;
inline constexpr std::uint32_t kMaxTiles = 1u << 19;
inline constexpr std::uint32_t kNoLink = 0xffffffffu;

struct TileTable {
    std::uint32_t inner = 0, rim = 0, entries = 0;
};
TileTable tile_table(const BlockGeometry&);

void emit_tile_links(Emitter&, const BlockGeometry&);

std::string tile_neighbour(const BlockGeometry&, int dx, int dy, int dz);

void link_tiles(ProgramSource&);

}
