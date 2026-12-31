#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "model/gen_storage/storage_types.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::sim::refine {

class TileGrid;
struct TileTables;

enum class LesMode : std::uint8_t {
    none = 0,
    smagorinsky = 1,
    wale = 2,
};

struct CouplerSpec {
    const Lattice* lat = nullptr;
    model::Elem storage_c = model::Elem::f32;
    model::Elem storage_f = model::Elem::f32;
    model::Elem celltype_elem_c = model::Elem::u8;
    model::Elem celltype_elem_f = model::Elem::u8;
    std::uint32_t kind_mask_c = 0, kind_fluid_c = 0;
    std::uint32_t kind_mask_f = 0, kind_fluid_f = 0;
    model::F16sVariant f16s_variant = model::F16sVariant::hardware;
    bool stochastic_rounding = false;
    LesMode les_mode = LesMode::none;
    double les_cs = 0.0;

    std::array<std::uint32_t, 3> shape_c{};
    std::array<std::uint32_t, 3> shape_f{};
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
    std::array<std::uint32_t, 3> pad_lo{};
    std::array<std::uint32_t, 3> pad_hi{};
    std::array<bool, 3> periodic_c{true, true, true};

    double tau_c = 0.6;
    double tau_f = 0.7;
    bool trt = false;
    double trt_lambda = 0.0;
    bool cumulant = false;
    double tau2_c = 1.0;
    double tau2_f = 1.5;
    bool trace_shear_ratio = false;
    std::vector<double> mrt_neq_c2f, mrt_neq_f2c;
    std::array<double, 3> force_c{0.0, 0.0, 0.0};
    std::array<double, 3> force_f{0.0, 0.0, 0.0};

    const Lattice* lat_g = nullptr;
    model::Elem storage_g_c = model::Elem::f32;
    model::Elem storage_g_f = model::Elem::f32;
    double tauT_c = 1.0;
    double tauT_f = 1.0;
    double T_ref = 0.0;
    bool g_neq_unscaled = false;

    bool buoyancy = false;         // the force -beta (T - T0) g of the scalar beside the uniform one, with the gravity of each level
    double beta = 0.0, T0 = 1.0;
    std::array<double, 3> gravity_c{0.0, 0.0, 0.0}, gravity_f{0.0, 0.0, 0.0};

    bool moving_wall = false;
    model::Elem u_elem_c = model::Elem::f32;
    std::uint32_t kind_moving_wall_c = 0;
    std::uint32_t moving_adj_mask_c = 0, moving_adj_set_c = 0;

    bool strain = false;  // the hybrid collision (HRR), which reads the strain reg_s, on both grids

    std::uint32_t tiles = 0;       // not 0: the level consists of tiles over `tiles` cells of the parent per axis (TileGrid). lo and hi are not used, pad_lo and pad_hi are the 2 ghost layers of a tile, and shape_f is the shape of the memory
    bool parent_tiles = false;     // the parent consists of linked tiles
    bool whole = false;            // the level is stored as one grid of its whole domain, else as linked tiles
    std::array<std::uint32_t, 3> brick_c{}, brick_f{};   // the cells of a brick where the parent and the level are stored in bricks; 0: they are not
};

std::string generate_coupler_source(const CouplerSpec& sp, std::size_t snap_count);

struct CouplerTables {
    std::vector<std::uint32_t> ghosts;           // x, y, z of a ghost cell of the patch, and its cell of the parent grid
    std::vector<std::int32_t> parent_stencil;    // per such cell of the parent grid the 3^dim cells around it, as places in snap_cells; -1: outside the parent grid
    std::vector<std::uint32_t> snap_cells;       // x, y, z of a cell of the parent grid, 0
    std::size_t parent_count = 0;
};
CouplerTables build_coupler_tables(const CouplerSpec& sp);

/* The cells of the parent grid within two rows of the edge of the patch, on both sides, 4 numbers each (x, y, z, 0); a side without ghost cells is no edge.
   The stress that the finite-difference strain adds to the hybrid collision grows with the square of the cell size. With it on both sides of an edge the two grids would carry different stresses there, a false force. */
std::vector<std::uint32_t> edge_cells(const CouplerSpec& sp);

class RefinementCoupler {
public:
    RefinementCoupler(backend::Device& dev, CouplerSpec spec);
    ~RefinementCoupler();
    RefinementCoupler(const RefinementCoupler&) = delete;
    RefinementCoupler& operator=(const RefinementCoupler&) = delete;

    void set_forces(std::array<double, 3> force_c, std::array<double, 3> force_f);
    void set_buoyancy(double beta, double T0, std::array<double, 3> gravity_c, std::array<double, 3> gravity_f);   // of a coupler that was built with it
    void set_taus(double tau_c, double tau_f);
    void set_taus_T(double tauT_c, double tauT_f);
    void set_taus_bulk(double tau2_c, double tau2_f);
    void set_trt_lambda(double lambda);
    void set_les_cs(double les_cs);

    [[nodiscard]] backend::Event snap_coarse(
        backend::Queue& coarse_q,
        int slot,
        backend::Buffer& pop_c,
        backend::Buffer& ct_c,
        std::uint32_t parity_c,
        backend::Deps deps = {},
        backend::Buffer* nut_c = nullptr,
        backend::Buffer* g_c = nullptr,
        std::uint32_t parity_g_c = 0,
        backend::Buffer* u_c = nullptr);

    /* Tiles: what was slot 1 is slot 0 from now on. After the step of the parent and a restriction with shell_only, slot 0 is then current as long as the walls keep their velocity. */
    void swap_snapshots() { first_ = 1 - first_; }

    /* inner_only (tiles): only the ghost cells of the inner layer. */
    [[nodiscard]] backend::Event coarse_to_fine(
        backend::Queue& fine_q,
        float alpha,
        backend::Buffer& pop_f,
        backend::Buffer& ct_f,
        std::uint32_t parity_f,
        backend::Deps deps = {},
        backend::Buffer* g_f = nullptr,
        std::uint32_t parity_g_f = 0,
        backend::Buffer* nut_f = nullptr,
        backend::Buffer* reg_f = nullptr,
        bool inner_only = false);

    /* Marks the strain of edge_cells(); after every pass of the parent grid that writes it. */
    [[nodiscard]] backend::Event mark_edge(backend::Queue& coarse_q, backend::Buffer& ct_c, backend::Buffer& reg_c, backend::Deps deps = {});

    /* shell_only (tiles): only the cells of TileTables::shell, and these into slot 1 of the snapshot too. u_c (tiles): as in snap_coarse. */
    [[nodiscard]] backend::Event fine_to_coarse(
        backend::Queue& fine_q,
        backend::Buffer& pop_c,
        backend::Buffer& ct_c,
        std::uint32_t parity_c,
        backend::Buffer& pop_f,
        backend::Buffer& ct_f,
        std::uint32_t parity_f,
        backend::Deps deps = {},
        backend::Buffer* nut_f = nullptr,
        backend::Buffer* g_c = nullptr,
        std::uint32_t parity_g_c = 0,
        backend::Buffer* g_f = nullptr,
        std::uint32_t parity_g_f = 0,
        bool shell_only = false,
        backend::Buffer* u_c = nullptr);

    /* The tiles in use. Buffers that are too small are replaced by larger ones. Nothing may be pending on the coupler. */
    void set_tiles(backend::Queue& q, const TileTables& t);
    /* The tables of the tiles beside each tile, which the kernels of the two levels read; null for a level that does not consist of linked tiles. The buffers are not copied. */
    void set_links(backend::Buffer* parent, backend::Buffer* child) {
        links_c_ = parent;
        links_f_ = child;
    }
    /* The buffers of both levels and the parity of the next load of each set. The eddy viscosity with the WALE model, g with a scalar, u_c with moving walls in the parent, the strain with the hybrid collision (HRR). */
    struct FillFields {
        backend::Buffer *pop_c = nullptr, *ct_c = nullptr, *nut_c = nullptr, *g_c = nullptr, *u_c = nullptr, *reg_c = nullptr;
        backend::Buffer *pop_f = nullptr, *ct_f = nullptr, *nut_f = nullptr, *g_f = nullptr, *reg_f = nullptr;
        std::uint32_t parity_c = 0, parity_g_c = 0, parity_f = 0, parity_g_f = 0;
    };
    /* Fills the interior cells of the tiles `ids` from the parent. Overwrites slot 0 of the snapshot. Returns when the device has finished. */
    void fill_tiles(backend::Queue& q, const TileGrid& child, const TileGrid* parent, std::span<const std::uint32_t> ids, const FillFields& f);

    const CouplerSpec& spec() const { return spec_; }
    std::size_t ghost_cell_count() const { return ghost_count_; }
    std::size_t snap_cell_count() const { return snap_count_; }
    std::size_t edge_cell_count() const { return edge_count_; }
    std::size_t shell_block_count() const { return shell_count_; }   // tiles: 0: a restriction with shell_only writes nothing
    std::uint64_t device_bytes() const { return device_bytes_; }

private:
    static backend::Event launch_list(backend::Queue& q, backend::Kernel& k, std::size_t count, backend::Deps deps);
    static backend::Event launch_groups(backend::Queue& q, backend::Kernel& k, std::size_t groups, std::uint32_t items, backend::Deps deps);
    void check_level(bool linked, const backend::Buffer* links, const backend::Buffer* nut) const;
    void bind_snapshot(backend::Kernel& k, backend::Buffer& cells, std::size_t count, int slot, backend::Buffer& pop_c, backend::Buffer& ct_c, std::uint32_t parity_c, backend::Buffer* nut_c,
                       backend::Buffer* g_c, std::uint32_t parity_g_c, backend::Buffer* u_c);
    void bind_prolongation(backend::Kernel& k, backend::Buffer& cells, std::size_t count, float alpha, backend::Buffer& pop_f, backend::Buffer& ct_f, std::uint32_t parity_f, backend::Buffer* g_f,
                           std::uint32_t parity_g_f, backend::Buffer* nut_f);
    void build_program();
    void check_size(const char* name, std::uint64_t bytes) const;
    void grow_tiles(std::size_t snap, std::size_t groups, std::size_t slots, std::size_t shell, std::size_t edge);
    void fill_strain(backend::Queue& q, const std::vector<std::uint32_t>& tiles, const FillFields& f, backend::Deps deps);
    std::size_t place(int slot) const { return static_cast<std::size_t>((slot ^ first_) & 1); }

    backend::Device& dev_;
    CouplerSpec spec_;
    std::size_t snap_count_ = 0;
    std::size_t ghost_count_ = 0;
    std::size_t covered_count_ = 0;
    std::size_t edge_count_ = 0;
    std::uint64_t device_bytes_ = 0;

    std::unique_ptr<backend::Program> prog_;
    std::unique_ptr<backend::Buffer> snap_cells_buf_;
    std::unique_ptr<backend::Buffer> parent_stencil_buf_;
    std::unique_ptr<backend::Buffer> snap_buf_[2];
    std::unique_ptr<backend::Buffer> snap_valid_[2];
    std::unique_ptr<backend::Buffer> snap_nut_[2];
    std::unique_ptr<backend::Buffer> snap_g_[2];
    std::unique_ptr<backend::Buffer> ghost_buf_;
    std::unique_ptr<backend::Buffer> edge_buf_;

    /* tiles */
    std::size_t snap_slots_ = 0;    // the cells that a snapshot has room for
    std::size_t tile_count_ = 0;    // the slots in use
    std::size_t group_count_ = 0;   // the work groups of refine_c2f; ghost_buf_ holds TileTables::group_ghosts
    std::size_t shell_count_ = 0;   // the blocks of TileTables::shell
    std::size_t fill_tiles_ = 0;    // the tiles that fill_tiles takes at a time
    int first_ = 0;                 // the buffer that is slot 0
    backend::Buffer *links_c_ = nullptr, *links_f_ = nullptr;
    std::unique_ptr<backend::Buffer> group_cells_buf_, tile_origin_buf_, shell_buf_, shell_places_buf_;
    std::unique_ptr<backend::Buffer> fill_cells_buf_, fill_snap_cells_buf_, fill_strain_cells_buf_, fill_strain_stencil_buf_;
};

}
