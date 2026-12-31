#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "sim/refine/block_signal.hpp"

namespace turbolbm::sim::refine {

/* Which tiles are in use after an evaluation of the sensor. Levels 1 .. levels; the candidate blocks of level l divide the cells of level l - 1 into blocks of `block` cells per axis. Level 1 has
   root / block of them per axis, every further level twice as many on the first `dim` axes. A candidate (i, j, k) has the id i + nx (j + ny k) and covers the 2^dim candidates
   (2 i + a, 2 j + b, 2 k + c) of the next level. */
struct PlanSpec {
    int dim = 3;
    std::uint32_t block = 16;
    std::array<std::uint32_t, 3> root{};
    std::array<bool, 3> periodic{};
    std::uint32_t levels = 1;
    std::vector<std::uint32_t> capacity;               /* per level (index l - 1) */
    std::uint32_t dwell = 2;                           /* a tile in use that is not held is switched off at the dwell-th evaluation in a row */
    std::vector<std::vector<std::uint8_t>> eligible;   /* per level, one byte per candidate; empty: all */

    std::array<std::uint32_t, 3> candidates(std::uint32_t level) const;
};

/* The tiles of one level: id -> number of evaluations in a row in which the tile was not held. */
using ActiveTiles = std::map<std::uint32_t, std::uint32_t>;
inline constexpr std::uint32_t kFilled = 0xFFFFFFFFu;   /* in place of the number: fill_plan() added the tile and no evaluation has wanted it since */

struct LevelPlan {
    ActiveTiles tiles;
    std::uint32_t dropped = 0;   /* wanted candidates (by the sensor or by a child) that have no tile for lack of capacity, or whose parent tiles are missing for that reason */
    std::uint32_t blocked = 0;   /* candidates that the sensor wants and that are not eligible, or that need a parent tile that is not eligible */
    std::uint32_t filled = 0;    /* of `tiles`: those that nothing but fill_plan() asks for */
};

/* The evaluated candidates of one level with their signals, by ascending id. */
using Signals = std::vector<std::pair<std::uint32_t, BlockSignal>>;

/* The next set of tiles, one entry per level. `signals` holds per level the evaluated candidates, those under the tiles in use of the level below (level 1: all). A candidate without a signal can
   still be wanted or held through the bit of a neighbour. */
std::vector<LevelPlan> plan_regrid(const PlanSpec& spec, const std::vector<ActiveTiles>& active, const std::vector<Signals>& signals);

/* The set for a given choice of tiles: the choice plus the parents that nesting needs, minus what eligibility and capacity refuse. */
std::vector<LevelPlan> plan_forced(const PlanSpec& spec, const std::vector<std::set<std::uint32_t>>& wanted);

/* The candidates of a level that can have a tile: they are eligible, and so are all the tiles that they need down to level 1. */
std::uint64_t possible_tiles(const PlanSpec& spec, std::uint32_t level);

/* A block beside refined ones can cost less refined than the interface around it. The time of a root step is modelled as `tile` per tile in use, `face[axis]` per face between a tile in use and a
   block of the domain that is not in use, and `level` per level (its launches). With all possible tiles of all levels in use the sensor looks less often and a tile costs `settled`. When these are
   all blocks of the domain, only the finest level is stepped: the time is then `alone` per tile of that level (0: this never happens). The unit is free, the same for all levels. */
struct FillCost {
    double tile = 0.0;
    std::array<double, 3> face{};
    double settled = 0.0;
    double alone = 0.0;
    double level = 0.0;
};
/* All blocks of the domain are taken when that costs less than this times the other set: the model is good to about 3 %, while a run with everything refined takes the time of the uniform fine grid. */
inline constexpr double kFillMargin = 1.03;
/* In nanoseconds, measured on one GPU. `every`: steps of the unrefined grid between two evaluations, 0: none. */
FillCost fill_cost(int dim, std::uint32_t block, std::uint32_t level, std::uint64_t every);
/* Adds the tiles that make this time the smallest one that a set can have that holds the tiles of `plan`, is nested and has only eligible tiles (a minimum cut), or all possible tiles where that is
   cheaper. If a level would need more tiles than its capacity, added tiles count more on every level until all capacities are kept. `active`: the tiles in use now, which count 10 % less, so that a set does not change back and forth. An added tile
   has the count kFilled: plan_regrid() gives it no place unless its block is wanted. One entry in `costs` per level; levels beyond its size get no tiles of their own. */
void fill_plan(const PlanSpec& spec, std::vector<LevelPlan>& plan, const std::vector<ActiveTiles>& active, std::span<const FillCost> costs);

/* The memory of the levels. */
struct TileDemand {
    std::uint64_t candidates = 0;
    std::uint64_t cells = 0;     /* stored cells of a tile */
    std::uint64_t bytes = 0;     /* of all fields of a tile */
    std::uint64_t largest = 0;   /* the largest buffer per tile */
    std::uint64_t inside = 0;    /* cells without the ghost layers of a tile */
};
struct TileMemory {
    std::uint64_t root = 0;        /* bytes of the unrefined grid */
    std::uint64_t device = 0;      /* bytes of the device memory */
    std::uint64_t max_alloc = 0;   /* the largest buffer, 0: no limit */
    bool cpu = false;              /* a CPU runtime: its memory is that of the system */
};
std::uint64_t tile_budget(const TileMemory&);   /* half of the memory of a GPU, a quarter for a CPU runtime, minus the unrefined grid; not below 0 */
/* The default number of slots per level: every candidate of every level when the tiles fit into tile_budget(), else the same share of the candidates of each level, at least 4 (or all).
   No capacity needs a larger buffer than max_alloc or more than 2^32 - 2 stored cells. The caller checks whether the result fits the device. */
std::vector<std::uint32_t> default_capacity(std::span<const TileDemand> levels, const TileMemory&);
/* How the levels are stored, and their default capacities. All of them whole (TileSpec::whole) when they fit together into 85 % of the memory of a GPU or a quarter of that of a CPU runtime, the
   unrefined grid and an estimate for the couplers included. Else each level but the finest that takes at most half of what the coarser ones have left of tile_budget() is stored whole, and the others
   in slots, for which default_capacity() shares out the rest. Then further levels but the finest are stored whole, from the coarse end, as long as that fits into the same 85 % or quarter beside the
   tiles of the finer levels: `wanted` (one entry per level) or, when it is empty, the default capacities. This last step takes no tiles from a finer level. A level that is stored whole because it takes
   at most half does: it holds all its candidates, and the finer levels share what is left. */
struct TileStorage {
    std::vector<bool> whole;
    std::vector<std::uint32_t> capacity;
    std::uint64_t bytes = 0;     /* of the levels that are stored whole */
};
TileStorage tile_storage(std::span<const TileDemand> levels, const TileMemory&, std::span<const std::uint32_t> wanted = {}, bool slots_only = false);

/* What an error adds when the device ran out of memory: the ways to need less of it. Empty for every other error. */
std::string memory_advice(const std::string& error);

/* An estimate of the wall time of a run on tiles over that of a uniform grid of the finest cells: above 1 the uniform grid is the faster one. In updates of a cell of a uniform grid a level in slots
   costs per step of its own 1.15 (1 + 4 / block) per cell, and per step of its parent 15 per ghost cell that the parent fills (5 in 2D) and 2e4 for each of 7 launches. Stored whole, these are
   1.07 (1.15 in 2D), 20 (5 in 2D) and 2e4, and the covered cells of its parent cost nothing except in one layer of tiles along the edges; with every block in use and `alone` the ratio is 1.
   The numbers are fitted to D3Q19 and D2Q9 in f32 on one GPU. */
struct LevelLoad {
    std::uint64_t cells = 0;    /* of the tiles in use, without ghost cells */
    std::uint64_t ghosts = 0;   /* ghost cells with values from the parent level */
    bool whole = false;         /* the storage */
    bool alone = false;         /* every block of the domain is in use, and nothing but this level is stepped */
};
double relative_cost(int dim, std::uint32_t block, std::uint64_t root_cells, std::span<const LevelLoad> levels);

}
