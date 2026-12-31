#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "model/model.hpp"
#include "sim/geometry/faces.hpp"
#include "sim/refine/multilevel.hpp"

namespace turbolbm {

/* The kinds of the cells of one box of a level, from the declared shapes and faces. */

std::pair<std::array<double, 3>, std::array<double, 3>> frame0(const sim::refine::PatchGeometry& pg, int dim);   /* the centre of the first stored cell and the cell size, in cells of the unrefined grid */

/* The outer faces of the domain on the cells of `pg`. src: becomes -1 where a face decides; order: receives the number of the face. */
void apply_touching_faces(sim::geo::Grid& grid, const sim::refine::PatchGeometry& pg, const std::array<std::uint32_t, 3>& root_shape, const std::vector<sim::geo::FaceSpec>& specs, int dim, std::vector<std::int32_t>* src = nullptr,
                          std::vector<std::int32_t>* order = nullptr);

/* The cell types without the tags that depend on the neighbours. tfixed: 1 for a wall with a fixed temperature, empty without a scalar. */
std::vector<std::byte> pack_celltypes(const model::CelltypeLayout& layout, const sim::geo::Grid& grid, const std::vector<std::uint8_t>& tfixed);

}
