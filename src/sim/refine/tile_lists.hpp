#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "model/assembler/cell_rows.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"
#include "sim/refine/tiles.hpp"

namespace turbolbm::sim::refine {

/* A work group of refine_c2f of a tile level: room for `parents` parent cells and for the `cells` snapshot cells of their stencils. A layer of 4 x 4 parent cells fills both. */
struct StencilGroup {
    std::uint32_t parents, cells;
    static constexpr StencilGroup of(int dim) { return dim == 3 ? StencilGroup{16, 108} : StencilGroup{16, 54}; }
    /* The fourth number of an entry of group_ghosts: the first cell of the stencil among those of the group, and the distance of its rows and of its layers. */
    static constexpr std::uint32_t pack(std::uint32_t corner, std::uint32_t row, std::uint32_t layer) { return corner | row << 8 | layer << 16 | 1u << 31; }
};

/* A work group of refine_f2c of a tile level restricts a block of `cells` covered cells, two thick along one axis and `side` long along the others, and reads the `box` of fine cells around it. */
struct RestrictionBlock {
    std::uint32_t cells, side, box;
    static constexpr std::uint32_t kWorkers = 4;   /* work items per covered cell, each for its directions */
    static constexpr RestrictionBlock of(int dim) { return dim == 3 ? RestrictionBlock{32, 4, 10 * 10 * 6} : RestrictionBlock{16, 8, 18 * 6}; }
    /* The blocks, thick along the last axis, that cover a tile of B^dim covered cells. */
    constexpr std::uint32_t per_tile(std::uint32_t B) const { return (B + side - 1) / side * (side == 4 ? (B + side - 1) / side : 1) * (B / 2); }
};

/* The lists of the tiles in use: CouplerTables over the ghost cells that no tile of the level holds. The fourth number of a cell of snap_cells is its place in the snapshot. `ghosts` has per parent cell its
   first child and its entry in parent_stencil: the ghost layers are one parent cell wide, so all 2^dim children are ghost cells. A cell of the parent is a stored cell (x, y, z) of its grid. */
struct TileTables : CouplerTables {
    std::vector<std::uint32_t> origins;         /* per slot the first parent cell under the tile, and the slot (stored whole: the id) */
    /* The covered cells that can reach a cell that is not covered before the next restriction, by RestrictionBlock: slot * B^dim + first cell of the block + thin axis * 2^30, and a bit per cell. */
    std::vector<std::uint32_t> shell;
    std::vector<std::uint32_t> shell_places;    /* per block of `shell` and cell its place in the snapshot; kNoTile: the cell is not restricted or no stencil reads it */
    /* The parent cells by work group of refine_c2f: per group StencilGroup::parents entries (first child, StencilGroup::pack; 0: none) and StencilGroup::cells places in the snapshot (-1: none). */
    std::vector<std::uint32_t> group_ghosts;
    std::vector<std::int32_t> group_cells;
    std::vector<std::uint32_t> edge;            /* TileLists::edge_cells, for a level with the hybrid collision (HRR) */
};

/* Linked tiles: the rows of cells along x that a step covers besides those of the interior cells, that is the rows with a ghost cell that no tile holds, those of the inner layer first. */
struct TileRim {
    std::uint32_t interior = 0, inner = 0;      /* the rows of interior cells, and the rows of the inner layer */
    std::vector<std::uint32_t> rows;
};

/* The covered cells away from the edge of a level that a restriction inside run() may not leave out, by candidate: a byte per cell of its block, x fastest. */
using KeptCells = std::map<std::uint32_t, std::vector<std::uint8_t>>;
/* A fluid cell over cells that are all no fluid is never restricted: it lives on what its neighbours stream into it. Kept are the cells within `reach` of one (1; 2 with the WALE model, which takes the velocity of
   the neighbours), and those that the restriction of a cell kept by the level `above` (null: the unrefined grid) reads, again with their neighbours. `walls`: the candidates with a cell that is no fluid.
   child_fluid(id, c): whether cell c (from 0, no ghost cells) of such a tile is fluid. parent_fluid(p): whether cell p of the parent level is. */
KeptCells kept_cells(const TileGrid& grid, std::span<const std::uint32_t> walls, const std::function<bool(std::uint32_t, std::array<std::uint32_t, 3>)>& child_fluid,
                     const std::function<bool(std::array<std::uint32_t, 3>)>& parent_fluid, const TileGrid* above, const KeptCells& kept_above, std::uint32_t reach);

/* The parent cells of a box that starts `before` cells below the block of tile `id`, as stored cells of the parent grid (null: the unrefined grid). */
class ParentBox {
public:
    ParentBox(const TileGrid& child, const TileGrid* parent, std::uint32_t id, int before);
    /* Writes a cell of the box to out[0..2]. False, and nothing is written: it lies outside a domain that is not periodic. An error where no tile of the parent holds it. */
    bool put(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t* out) const;

private:
    const TileGrid* parent_;
    std::array<bool, 3> periodic_;
    std::array<std::int64_t, 3> n_{}, from_{};
    std::array<std::uint32_t, 3> stored_{};
};

/* Builds the lists of a tile level from those of one tile, which depend only on the sides on which it has tiles and are made once: a regrid searches no cells. */
class TileLists {
public:
    /* `shell`: how many layers of covered parent cells a restriction inside run() has to write. */
    explicit TileLists(const TileSpec& spec, std::uint32_t shell = 2);
    /* parent null: the parent is the unrefined grid. The tiles have to be nested (nesting_error). `ungrouped` false: without `ghosts` and `parent_stencil`, which no kernel reads.
       `kept`: cells that the list `shell` takes too. */
    TileTables tables(const TileGrid& child, const TileGrid* parent, bool ungrouped = true, const KeptCells& kept = {}) const;

    /* Lists of one tile for the copies between tiles that are stored one after the other (CellCopier). A cell of a neighbour tile is given as cell + side * 2^27. */
    std::vector<std::uint32_t> sibling_cells() const;   /* the ghost cells: (cell, cell of the neighbour) */
    /* The populations of the inner ghost layer, by direction: those that arrive from the outer layer, or `all`. The first source is the tile that holds the cell; the second, for a ghost cell of the parent,
       the tile that holds the cell the population comes from. */
    std::vector<std::uint32_t> sibling_slots(const Lattice& lat, bool all) const;
    std::vector<std::uint32_t> link_slots(const Lattice& lat) const;   /* the populations that a cell loads from the memory of a ghost cell: with links that is the cell of the tile on that side */
    std::vector<std::uint32_t> edge_slots(const Lattice& lat) const;   /* with links: those of the inner ghost layer that arrive from a ghost cell on another side, which made no step if a tile holds it */

    /* The cells of the parent level that rest inside run(): those under a tile that no restriction there writes, neither within `shell` cells of the edge of the level nor kept. Nothing that is read depends
       on them. It points into the lists, until the next call of tables(), and into the kept cells. */
    class Resting {
    public:
        bool any() const { return !tiles_.empty(); }
        bool operator()(std::array<std::uint32_t, 3> c, std::uint32_t nx, std::uint32_t ny) const;   /* whether all of the nx x ny cells from c on rest; nx: 4 or 8 */

    private:
        friend class TileLists;
        enum class Part : std::uint8_t { none, some, all };
        Part tile(std::uint32_t id) const;                  /* how many of the cells under the block `id` rest */
        bool under(std::array<std::uint32_t, 3> t) const;   /* whether a tile in use lies in the tile t of the level above */
        struct Tile {
            bool in_use = false;
            const std::uint8_t *listed = nullptr, *kept = nullptr;   /* per cell of the block, not 0: it makes its steps; null: none */
        };
        std::uint32_t block_ = 1;
        std::array<std::uint32_t, 3> n_{};
        std::vector<Tile> tiles_;   /* per candidate */
    };
    Resting resting(const TileGrid& grid, const KeptCells& kept) const;
    /* A level stored whole: the rows of a step. First the tiles in use and the rows with a ghost cell of the inner layer, then the rows with ghost cells of the outer layer only.
       `rest`: of the level above this one; the rows in which every cell rests come before all others and are CellRows::skipped. */
    model::CellRows rows(const TileGrid& grid, const Resting& rest) const;
    model::CellRows rows(const TileGrid& grid) const { return rows(grid, Resting()); }
    /* The same for the unrefined grid as the parent of `grid`: all its cells, x fastest, in rows of `row` cells: 4 or 8, a divisor of the block size. */
    model::CellRows parent_rows(const TileGrid& grid, const Resting& rest, std::uint32_t row) const;

    /* edge_cells() of a tile level: the parent cells under tiles in use within two cells of one that lies under none, and the reverse, diagonals included, through periodic ends too; each once. */
    std::vector<std::uint32_t> edge_cells(const TileGrid& child, const TileGrid* parent) const;
    TileRim rim(const TileGrid& grid, const std::vector<std::uint32_t>& neighbours) const;
    std::vector<std::uint32_t> neighbours(const TileGrid& grid) const;                      /* per slot the slots beside it by side, 27 numbers; kNoTile where there is none. Empty for a level stored whole */
    std::vector<std::uint32_t> move_pairs(const TileGrid& grid, const TileMove& m) const;   /* (from, to) for the interior cells of the tile */

private:
    struct Side {
        std::array<int, 3> d{};
        std::vector<std::array<std::uint32_t, 3>> ghosts;   /* cells in the tile */
        std::vector<std::uint32_t> parents;                 /* cells of the box of (B + 4)^dim parent cells that starts two cells before the block */
        std::vector<std::array<std::uint32_t, 3>> first;    /* per entry of `parents` its first child, a cell in the tile */
        std::vector<std::uint32_t> source;                  /* per ghost cell the cell of the neighbour tile it stands for */
        std::vector<std::uint32_t> shell;                   /* covered cells of the block within shell_ cells of this side */
    };
    /* The lists of a tile by the state of its sides: a tile in use, none, outside the domain. */
    struct Pattern {
        std::vector<std::uint32_t> cells;                   /* snapshot cells, in the box of (B + 4)^dim. A covered cell has one place in the snapshot, with the tile over it */
        std::vector<std::uint32_t> foreign;                 /* the cells of the stencils under other tiles, in the same box */
        std::vector<std::int32_t> stencil;                  /* a place in `cells`; -1: outside the domain; -2 - i: cell i of `foreign` */
        std::vector<std::array<std::uint32_t, 3>> first;
        std::vector<std::uint8_t> listed;                   /* per covered cell: 1 within shell_ cells of the edge of the level */
        std::vector<std::uint32_t> shell, shell_places, group_ghosts;   /* as in TileTables, for slot 0 */
        std::vector<std::int32_t> group_cells;              /* as `stencil` */
    };
    struct GhostRows {
        std::vector<std::uint8_t> layer;                    /* per row of a block without a tile the lowest layer of its ghost cells, 0 or 1; 2: none */
        std::size_t inner = 0;                              /* rows with layer 0 */
    };
    using Sides = std::pair<std::uint32_t, std::uint32_t>;  /* a bit per side: those with a tile in use (and the tile itself), those with a free candidate */
    Sides sides(const TileGrid& grid, std::uint32_t id) const;
    const Pattern& pattern(std::uint32_t active, std::uint32_t absent) const;
    std::vector<std::uint32_t> blocks(std::vector<std::uint8_t> listed, std::uint32_t absent) const;       /* Pattern::shell from Pattern::listed */
    std::vector<std::uint32_t> places(const Pattern& p, const std::vector<std::uint32_t>& blocks) const;   /* the shell_places of these blocks */

    TileSpec spec_;
    std::uint32_t shell_;
    std::vector<Side> sides_;
    std::vector<std::int32_t> stencil_;                     /* the offsets of a stencil in the box of (B + 4)^dim */
    static constexpr std::size_t kPatterns = 1024;          /* the caches are emptied beyond so many entries: one of `patterns_` takes about 0.2 MB with blocks of 16 cells in 3D */
    mutable std::map<Sides, Pattern> patterns_;
    mutable std::map<Sides, std::vector<std::uint32_t>> edges_;   /* of edge_cells(): cells of the box of (B + 4)^dim */
    mutable std::map<std::uint32_t, GhostRows> ghost_rows_;       /* of rows(), by the sides on which such a block has a tile */
    mutable std::vector<std::uint8_t> layers_;
};

}
