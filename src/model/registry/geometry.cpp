#include <limits>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

namespace {

[[noreturn]] void bad(const std::string& what) { throw Error(ErrorKind::InvalidArgument, "BlockGeometry: " + what); }

std::uint64_t padded_axis(const BlockGeometry& g, int a) {
    if (g.halo > 2) bad("halo " + std::to_string(g.halo) + " is above 2 (DEV-15)");
    if (g.owned[a] == 0) bad("owned extent of axis " + std::to_string(a) + " is zero");
    const std::uint64_t pad = g.split[a] ? g.halo : 0;
    const std::uint64_t n = g.owned[a] + 2 * pad;
    if (n > std::numeric_limits<std::uint32_t>::max()) bad("padded extent of axis " + std::to_string(a) + " exceeds 32 bits");
    return n;
}

}

std::array<std::uint32_t, 3> BlockGeometry::pad() const {
    std::array<std::uint32_t, 3> p{};
    for (int a = 0; a < 3; ++a) p[a] = split[a] ? halo : 0;
    return p;
}

std::array<std::uint32_t, 3> BlockGeometry::padded() const {
    std::array<std::uint32_t, 3> n{};
    for (int a = 0; a < 3; ++a) n[a] = static_cast<std::uint32_t>(padded_axis(*this, a));
    return n;
}

std::uint64_t BlockGeometry::cells_padded() const {
    const std::array<std::uint32_t, 3> n = padded();
    const std::uint64_t xy = std::uint64_t(n[0]) * n[1];
    if (xy > std::numeric_limits<std::uint64_t>::max() / n[2]) bad("cell count does not fit in 64 bits");
    return xy * n[2];
}

bool BlockGeometry::index64() const { return cells_padded() >= (std::uint64_t(1) << 32); }

std::uint64_t BlockGeometry::index(std::uint32_t xp, std::uint32_t yp, std::uint32_t zp) const {
    const std::array<std::uint32_t, 3> n = padded();
    (void)cells_padded();
    if (xp >= n[0] || yp >= n[1] || zp >= n[2]) bad("padded coordinate outside the block");
    return axis_index(0, xp) + axis_index(1, yp) + axis_index(2, zp);
}

std::uint64_t BlockGeometry::axis_index(int a, std::uint32_t c) const {
    if (has_bricks(brick)) return brick_axis_index(owned, brick, a, c);
    std::uint64_t stride = 1;
    for (int b = 0; b < a; ++b) stride *= padded_axis(*this, b);
    return c * stride;
}

std::uint64_t BlockGeometry::owned_index(std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
    if (x >= owned[0] || y >= owned[1] || z >= owned[2]) bad("owned coordinate outside the block");
    const std::array<std::uint32_t, 3> p = pad();
    return index(x + p[0], y + p[1], z + p[2]);
}

std::array<std::uint32_t, 3> BlockGeometry::coords(std::uint64_t n) const {
    const std::array<std::uint32_t, 3> np = padded();
    if (n >= cells_padded()) bad("cell index outside the block");
    if (has_bricks(brick)) return brick_coords(owned, brick, n);
    const std::uint64_t plane = std::uint64_t(np[0]) * np[1];
    const std::uint64_t z = n / plane, r = n % plane;
    return {static_cast<std::uint32_t>(r % np[0]), static_cast<std::uint32_t>(r / np[0]), static_cast<std::uint32_t>(z)};
}

std::uint64_t BlockGeometry::slot_address(std::uint64_t n, std::uint32_t k) const {
    const std::uint64_t cells = cells_padded();
    if (n >= cells) bad("cell index outside the block");
    if (k != 0 && cells > (std::numeric_limits<std::uint64_t>::max() - n) / k) bad("slot address does not fit in 64 bits");
    return std::uint64_t(k) * cells + n;
}

}
