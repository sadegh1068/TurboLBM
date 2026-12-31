#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace turbolbm::sim::refine {

inline constexpr std::uint32_t kNoTile = std::numeric_limits<std::uint32_t>::max();   /* no slot, no neighbour, no stored cell */

struct TileSpec {
    int dim = 3;
    std::uint32_t level = 1;                  /* at least 1 */
    std::uint32_t block = 16;                 /* parent cells per axis of a tile, even, at least 4 */
    std::array<std::uint32_t, 3> root{};      /* the shape of the unrefined grid, a multiple of `block` on the first `dim` axes */
    std::array<bool, 3> periodic{};
    std::uint32_t capacity = 1;               /* slots */
    bool whole = false;                       /* false: the tiles in use are stored one after the other; true: the whole level is stored as one grid */
};

struct TileMove {
    std::uint32_t id = 0, from = 0, to = 0;   /* slots */
};

/* The difference between two sets of active tiles. `slots` is the new content of the slots 0 .. slots.size() - 1. */
struct TileChange {
    std::vector<std::uint32_t> removed;       /* ids */
    std::vector<std::uint32_t> added;         /* ids, ascending */
    std::vector<TileMove> moved;              /* no `to` is a `from`, and no `to` holds a tile that stays */
    std::vector<std::uint32_t> slots;
    bool empty() const { return removed.empty() && added.empty(); }
};

/* One adaptive level: which tiles are in use and where their cells are stored. A tile covers `block` cells of the parent level per axis. It has 2 block interior cells and 2 ghost layers per side,
   T = 2 block + 4 stored cells per axis (2D: one cell in z). The index space of the level has root * 2^level cells per axis.
   Stored tile by tile, slot s holds the cells s T^dim .. (s + 1) T^dim - 1: the slots are stacked along the last axis.
   Stored whole, the level is its index space in bricks of brick() cells. A cell has its place there whichever tiles are in use, the ghost cells of a tile are the cells of its neighbours, and a slot
   is only the place of a tile in the lists. plan() gives them in ascending id, and assign() keeps the order that it is given. */
class TileGrid {
public:
    static constexpr std::uint32_t kGhost = 2;

    explicit TileGrid(const TileSpec& spec);   /* a configuration error for a spec that breaks the rules above */

    const TileSpec& spec() const { return spec_; }
    std::array<std::uint32_t, 3> candidates() const { return n_; }
    std::uint32_t candidate_count() const { return n_[0] * n_[1] * n_[2]; }
    std::array<std::uint32_t, 3> tile_shape() const { return t_; }           /* stored cells of one tile */
    std::array<std::uint32_t, 3> stored_shape() const;                       /* of all slots, or of the whole level */
    std::uint32_t tile_cells() const { return t_[0] * t_[1] * t_[2]; }
    std::uint64_t stored_cells() const;
    std::array<std::uint32_t, 3> cells() const { return cells_; }            /* the index space */
    std::array<std::uint32_t, 3> brick() const;                              /* 0 for a level that is not stored whole */
    /* Stored whole only: the stored cell of the cell c of the index space, whether a tile holds it or not. It is the sum of a part per axis. */
    std::uint32_t axis_part(std::size_t a, std::uint32_t c) const { return parts_[a][c]; }
    std::uint32_t at(std::array<std::uint32_t, 3> c) const { return parts_[0][c[0]] + parts_[1][c[1]] + parts_[2][c[2]]; }

    std::uint32_t id(std::array<std::uint32_t, 3> ijk) const { return ijk[0] + n_[0] * (ijk[1] + n_[1] * ijk[2]); }
    std::array<std::uint32_t, 3> index(std::uint32_t id) const { return {id % n_[0], (id / n_[0]) % n_[1], id / (n_[0] * n_[1])}; }
    /* The candidate beside `id` in direction d (entries -1, 0, 1), through a periodic end; kNoTile beyond any other end. A single candidate is its own periodic neighbour. */
    std::uint32_t neighbour(std::uint32_t id, std::array<int, 3> d) const;

    std::uint32_t active() const { return static_cast<std::uint32_t>(slots_.size()); }
    const std::vector<std::uint32_t>& slots() const { return slots_; }       /* slot -> id */
    std::uint32_t slot_of(std::uint32_t id) const { return slot_of_[id]; }   /* kNoTile: not in use */

    /* The place of the cell `local` (0 .. T - 1 per axis) of the tile in `slot`. Stored whole: kNoTile for a ghost cell beyond an end that is not periodic. */
    std::uint32_t stored(std::uint32_t slot, std::array<std::uint32_t, 3> local) const {
        return spec_.whole ? place(slots_[slot], local) : slot * tile_cells() + local[0] + t_[0] * (local[1] + t_[1] * local[2]);
    }
    std::vector<std::array<std::uint32_t, 4>> places() const;   /* stored whole: the first cell inside each tile in use, slot after slot, and 0; else none */
    std::uint32_t place(std::uint32_t id, std::array<std::uint32_t, 3> local) const;   /* stored whole: as stored(), for any tile, in use or not */
    /* The centre of cell `local` of tile `id` in cells of the unrefined grid, whose cell i has its centre at i. Ghost cells beyond a periodic end are not wrapped. */
    std::array<double, 3> coord0(std::uint32_t id, std::array<std::uint32_t, 3> local) const;
    /* The stored interior cell of the cell c of the index space; kNoTile where no tile in use holds it. */
    std::uint32_t locate(std::array<std::uint32_t, 3> c) const;

    /* The change to the set `ids`: removed tiles leave their slots, added ones take the lowest free slots in ascending id, and tiles beyond the new number of tiles move into the holes that are left.
       An error for an unknown or repeated id or more ids than slots. Changes nothing. */
    TileChange plan(std::span<const std::uint32_t> ids) const;
    /* Puts exactly these tiles into the slots 0, 1, ...; the same checks. */
    void assign(std::span<const std::uint32_t> slots);

private:
    void check(std::span<const std::uint32_t> ids) const;
    TileSpec spec_;
    std::array<std::uint32_t, 3> n_{1, 1, 1}, t_{1, 1, 1}, cells_{1, 1, 1};
    std::vector<std::uint32_t> slots_;
    std::vector<std::uint32_t> slot_of_;
    std::array<std::vector<std::uint32_t>, 3> parts_;   /* axis_part */
};

/* Nesting: the block of every tile of `child`, grown by 2 cells of the parent level, lies in tiles of `parent`. Returns an empty text, or what is missing. The grids give the geometry only. */
std::string nesting_error(const TileGrid& parent, std::span<const std::uint32_t> parent_ids, const TileGrid& child, std::span<const std::uint32_t> child_ids);

}
