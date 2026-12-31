#include "model/gen_streaming/addressing.hpp"

#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model {

namespace {

[[noreturn]] void bad(const std::string& what) { throw Error(ErrorKind::InvalidArgument, "streaming addressing: " + what); }

void check_k(const Lattice& lat, int k) {
    if (k < 0 || k >= lat.q) bad("direction " + std::to_string(k) + " outside the lattice");
}

void check_args(const BlockGeometry& g, const Lattice& lat, std::uint64_t n, int k, unsigned parity) {
    check_block(lat, g);
    if (parity > 1) bad("parity must be 0 or 1, got " + std::to_string(parity));
    check_k(lat, k);
    if (n >= g.cells_padded()) bad("cell index " + std::to_string(n) + " is outside the padded block");
}

std::uint64_t cell_of(const BlockGeometry& g, const Lattice& lat, std::uint64_t n, int dir) {
    return dir == 0 ? n : neighbour_index(g, lat, n, dir);
}

}

std::uint64_t neighbour_index(const BlockGeometry& g, const Lattice& lat, std::uint64_t n, int k) {
    check_block(lat, g);
    check_k(lat, k);
    if (n >= g.cells_padded()) bad("cell index " + std::to_string(n) + " is outside the padded block");
    const auto xyz = g.coords(n);
    const auto dims = g.padded();
    std::uint64_t r[3];
    for (std::size_t a = 0; a < 3; ++a) {
        const std::uint64_t x = xyz[a], len = dims[a];
        const int c = lat.c[static_cast<std::size_t>(k)][a];
        if (c == 0) {
            r[a] = x;
        } else if (g.split[a]) {
            if ((c < 0 && x == 0) || (c > 0 && x + 1 >= len))
                bad("neighbour of cell " + std::to_string(n) + " along direction " + std::to_string(k) + " leaves the padded block");
            r[a] = c > 0 ? x + 1 : x - 1;
        } else {
            r[a] = c > 0 ? (x + 1 == len ? 0 : x + 1) : (x == 0 ? len - 1 : x - 1);
        }
    }
    return g.axis_index(0, static_cast<std::uint32_t>(r[0])) + g.axis_index(1, static_cast<std::uint32_t>(r[1])) + g.axis_index(2, static_cast<std::uint32_t>(r[2]));
}

std::uint64_t load_address(const BlockGeometry& g, const Lattice& lat, const SlotTables& t, std::uint64_t n, int k, unsigned parity) {
    check_args(g, lat, n, k, parity);
    const SlotRef r = t.load[parity][static_cast<std::size_t>(k)];
    return static_cast<std::uint64_t>(r.slot) * g.cells_padded() + cell_of(g, lat, n, r.dir);
}

std::uint64_t load_address(const BlockGeometry& g, const Lattice& lat, std::uint64_t n, int k, unsigned parity) {
    check_args(g, lat, n, k, parity);
    return load_address(g, lat, slot_tables(lat), n, k, parity);
}

std::uint64_t store_address(const BlockGeometry& g, const Lattice& lat, const SlotTables& t, WallMode mode, std::uint64_t n, int k,
                            unsigned parity, bool target_wall_like) {
    check_args(g, lat, n, k, parity);
    const SlotRef r = store_target(t, mode, parity, k, target_wall_like);
    return static_cast<std::uint64_t>(r.slot) * g.cells_padded() + cell_of(g, lat, n, r.dir);
}

std::uint64_t store_address(const BlockGeometry& g, const Lattice& lat, WallMode mode, std::uint64_t n, int k,
                            unsigned parity, bool target_wall_like) {
    check_args(g, lat, n, k, parity);
    return store_address(g, lat, slot_tables(lat), mode, n, k, parity, target_wall_like);
}

std::uint64_t outgoing_address(const BlockGeometry& g, const Lattice& lat, const SlotTables& t, WallMode mode, std::uint64_t n, int k,
                               unsigned parity, bool target_wall_like) {
    check_args(g, lat, n, k, parity);
    return store_address(g, lat, t, mode, n, k, 1u - parity, target_wall_like);
}

std::uint64_t outgoing_address(const BlockGeometry& g, const Lattice& lat, WallMode mode, std::uint64_t n, int k,
                               unsigned parity, bool target_wall_like) {
    check_args(g, lat, n, k, parity);
    return outgoing_address(g, lat, slot_tables(lat), mode, n, k, parity, target_wall_like);
}

SlotCopy refile_addresses(const BlockGeometry& g, std::uint64_t m, int k, unsigned parity, RefileChange change) {
    if (k <= 0 || k % 2 == 0) bad("refile needs an odd direction, got " + std::to_string(k));
    if (parity > 1) bad("parity must be 0 or 1, got " + std::to_string(parity));
    const std::uint64_t np = g.cells_padded();
    if (m >= np) bad("cell index " + std::to_string(m) + " is outside the padded block");
    const std::uint64_t a = static_cast<std::uint64_t>(s_p(k, parity)) * np + m;
    const std::uint64_t b = static_cast<std::uint64_t>(s_p(k + 1, parity)) * np + m;
    switch (change) {
        case RefileChange::plus_end_to_wall:
        case RefileChange::minus_end_from_wall: return {b, a};
        default: return {a, b};
    }
}

}
