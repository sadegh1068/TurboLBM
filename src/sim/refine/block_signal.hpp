#pragma once

#include <cstdint>

namespace turbolbm::sim::refine {

/* What the refinement sensor found in one candidate block. */
struct BlockSignal {
    float max = 0.0f;             /* the maximum of the sensor over the fluid cells of the block */
    /* Bit (dx + 1) + 3 (dy + 1) + 9 (dz + 1): a cell that reaches the upper threshold lies within the buffer of the side toward that neighbour; bit 13: in the block itself. 2D: dz = 0 only. */
    std::uint32_t reach_hi = 0;
    std::uint32_t reach_lo = 0;   /* the same for the lower threshold */
};

}
