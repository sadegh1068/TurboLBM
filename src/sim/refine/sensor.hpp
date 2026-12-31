#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backend/backend.hpp"
#include "model/model.hpp"
#include "sim/refine/block_signal.hpp"

namespace turbolbm::sim::refine {

/* The size s of the vorticity or of the velocity gradient over ref, or of the gradient of a scalar over ref, from differences of the neighbour cells. A NaN counts as 0. The squares of the differences must be
   normal floats: a difference below about 1e-19 counts as 0, and one above about 1e19 is infinite. */
enum class SensorKind : std::uint8_t { vorticity, gradient, scalar };

/* The grid that the sensor reads: `tiles` equal boxes of `stored` cells, stacked along the last axis. The cells of a box from pad_lo to pad_lo + interior are its interior; the cells around them
   (0 or 2 layers per side) hold valid values one layer deep. The unrefined grid is one box without ghost layers. */
struct SensorSpec {
    SensorKind kind = SensorKind::vorticity;
    int dim = 3;
    std::array<std::uint32_t, 3> stored{1, 1, 1};
    std::array<std::uint32_t, 3> pad_lo{0, 0, 0};
    std::array<std::uint32_t, 3> interior{1, 1, 1};
    std::uint32_t tiles = 1;
    bool placed = false;                                 /* the boxes are parts of one grid of `stored` cells (TileSpec::whole), without ghost layers; evaluate() is told where they begin */
    std::array<std::uint32_t, 3> brick{};                /* with `placed`: TileGrid::brick(); 0: x fastest */
    std::array<bool, 3> periodic{false, false, false};   /* the axis wraps inside `stored`; otherwise there is no neighbour beyond the stored cells */
    std::uint32_t block = 16;                            /* cells per axis of a candidate block; divides `interior` on the first `dim` axes */
    std::uint32_t buffer = 4;                            /* cells, at most `block` */
    double ref = 1.0;
    model::Elem field_elem = model::Elem::f32;
    model::Elem celltype_elem = model::Elem::u8;
    std::uint32_t kind_mask = 0, kind_fluid = 0;         /* a cell is fluid when (word & kind_mask) == kind_fluid */
};

class BlockSensor {
public:
    BlockSensor(backend::Device& dev, const SensorSpec& spec);
    ~BlockSensor();
    BlockSensor(const BlockSensor&) = delete;
    BlockSensor& operator=(const BlockSensor&) = delete;

    std::uint32_t blocks_per_tile() const;
    /* The signals of the first `tiles` boxes; block (i, j, k) of box s has the index s nb + i + nx (j + ny k), with n = interior / block and nb = nx ny nz. `field`: the velocity or the scalar of the
       current step. `at`, with SensorSpec::placed: the first cell of each box. Waits for the result, which does not depend on the device. */
    std::vector<BlockSignal> evaluate(backend::Queue& q, backend::Buffer& field, backend::Buffer& celltype, std::uint32_t tiles, float hi, float lo, backend::Deps deps = {},
                                      std::span<const std::array<std::uint32_t, 4>> at = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
