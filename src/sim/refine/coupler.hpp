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

    bool moving_wall = false;
    model::Elem u_elem_c = model::Elem::f32;
    std::uint32_t kind_moving_wall_c = 0;
    std::uint32_t moving_adj_mask_c = 0, moving_adj_set_c = 0;

    bool strain = false;  // the hybrid collision (HRR), which reads the strain reg_s, on both grids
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
        backend::Buffer* reg_f = nullptr);

    /* Marks the strain of edge_cells(); after every pass of the parent grid that writes it. */
    [[nodiscard]] backend::Event mark_edge(backend::Queue& coarse_q, backend::Buffer& ct_c, backend::Buffer& reg_c, backend::Deps deps = {});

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
        std::uint32_t parity_g_f = 0);

    const CouplerSpec& spec() const { return spec_; }
    std::size_t ghost_cell_count() const { return ghost_count_; }
    std::size_t snap_cell_count() const { return snap_count_; }
    std::uint64_t device_bytes() const { return device_bytes_; }

private:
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
};

}
