#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "model/assembler/emitter.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

inline bool has_bricks(const std::array<std::uint32_t, 3>& brick) { return brick[0] != 0; }

std::uint64_t brick_axis_index(const std::array<std::uint32_t, 3>& n, const std::array<std::uint32_t, 3>& brick, int a, std::uint32_t c);
std::array<std::uint32_t, 3> brick_coords(const std::array<std::uint32_t, 3>& n, const std::array<std::uint32_t, 3>& brick, std::uint64_t index);

std::string brick_index_text(const std::string& name, const std::array<std::uint32_t, 3>& n, const std::array<std::uint32_t, 3>& brick);

void emit_bricks(Emitter& e, const BlockGeometry& b);
std::string brick_neighbour(const BlockGeometry& b, int dx, int dy, int dz);

}
