#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "backend/backend.hpp"
#include "model/lattice/lattice.hpp"

namespace turbolbm::sim::refine {

/* The stored grid of a level and what one of its cells holds. */
struct CellCopySpec {
    const Lattice* lat = nullptr;
    const Lattice* lat_g = nullptr;         /* the second set of populations, if there is one */
    std::array<std::uint32_t, 3> shape{};
    std::size_t elem_f = 4;                 /* bytes of a stored population: 2 or 4 */
    std::size_t elem_g = 4;
    bool nut = false;                       /* one float of eddy viscosity */
    bool strain = false;                    /* six floats of the strain reg_s */
    std::uint32_t tile_cells = 0;           /* stored cells of a tile; 0: copy_pairs only */
};

struct CellFields {
    backend::Buffer* f = nullptr;
    std::uint32_t parity_f = 0;             /* of the next load: Driver::next_parity("f") */
    backend::Buffer* g = nullptr;
    std::uint32_t parity_g = 0;
    backend::Buffer* nut = nullptr;
    backend::Buffer* strain = nullptr;
};

/* Copies cells inside the grid of a level bit for bit. A copied cell gets, for every direction, the raw element that the next step loads for the source cell. The load places of different cells are
   different, so a copy between disjoint sets of cells needs no second buffer. The grid must be in plain order, and every load place is one of the same stack of cells: where a step follows the links
   of a tile, copy_slots must first have put the populations into the ghost cells. */
class CellCopier {
public:
    CellCopier(backend::Device& dev, const CellCopySpec& spec);
    ~CellCopier();
    CellCopier(const CellCopier&) = delete;
    CellCopier& operator=(const CellCopier&) = delete;

    /* `pairs`: count times (source, destination). No destination is a source and no destination appears twice. */
    [[nodiscard]] backend::Event copy_pairs(backend::Queue& q, backend::Buffer& pairs, std::size_t count, const CellFields& f, backend::Deps deps = {});

    /* The ghost cells of the first `tiles` tiles that stand for a cell of another tile. `cells` holds per ghost cell of a tile (cell in the tile, cell in the neighbour tile + side * 2^27) and
       `neighbours` 27 slots per tile, by side, kNoTile for none. */
    [[nodiscard]] backend::Event copy_siblings(backend::Queue& q, backend::Buffer& cells, std::size_t per_tile, backend::Buffer& neighbours, std::size_t tiles, const CellFields& f, backend::Deps deps = {});

    /* Single populations between tiles. `slots` holds per population of a tile (cell in the tile, direction, source, second source), a source as in `cells`; the second one is taken where the side of
       the first has no tile, 0xffffffff: none. `scalar`: the set g instead of f. `back`: from the cell in the tile to the source. No population may be written twice, or both read and written. */
    [[nodiscard]] backend::Event copy_slots(backend::Queue& q, bool scalar, backend::Buffer& slots, std::size_t per_tile, backend::Buffer& neighbours, std::size_t tiles, const CellFields& f, backend::Deps deps = {},
                                            bool back = false);

private:
    void check_fields(const CellFields& f) const;
    void check_tiles(const backend::Buffer& list, std::size_t entry, std::size_t per_tile, const backend::Buffer& neighbours, std::size_t tiles) const;
    void bind_fields(backend::Kernel& k, const CellFields& f) const;
    CellCopySpec spec_;
    std::unique_ptr<backend::Program> prog_;
};

}
