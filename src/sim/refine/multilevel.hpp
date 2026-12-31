#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/fields.hpp"
#include "sim/refine/coupler.hpp"

namespace turbolbm::sim::refine {

struct PatchDecl {
    std::uint32_t parent = 0;
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
};

struct PatchGeometry {
    std::uint32_t index = 0;
    std::uint32_t parent = 0;
    std::uint32_t level = 0;
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
    std::array<std::uint32_t, 3> lo_padded{};
    std::array<std::uint32_t, 3> hi_padded{};
    std::array<std::uint32_t, 3> interior{};
    std::array<std::uint32_t, 3> pad_lo{};
    std::array<std::uint32_t, 3> pad_hi{};
    std::array<std::uint32_t, 3> shape{};
    std::array<bool, 3> periodic{true, true, true};
    std::array<bool, 6> touches_outer{false, false, false, false, false, false};
    std::array<double, 3> cell_lo_0{-0.5, -0.5, -0.5};
    double dx = 1.0;

    std::array<double, 3> coord0(std::uint32_t ix, std::uint32_t iy, std::uint32_t iz) const {
        return {
            cell_lo_0[0] + (static_cast<double>(static_cast<std::int64_t>(ix) - pad_lo[0]) + 0.5) * dx,
            cell_lo_0[1] + (static_cast<double>(static_cast<std::int64_t>(iy) - pad_lo[1]) + 0.5) * dx,
            cell_lo_0[2] + (static_cast<double>(static_cast<std::int64_t>(iz) - pad_lo[2]) + 0.5) * dx,
        };
    }
};

std::vector<PatchGeometry> build_patch_hierarchy(
    std::array<std::uint32_t, 3> root_shape,
    int dim,
    std::array<bool, 3> periodic,
    std::span<const PatchDecl> decls);

double level_bulk_rate(double root_omega_2, std::uint32_t level);

model::ModelConfig scale_model_config(
    const model::ModelConfig& root_cfg,
    const Lattice& lat,
    const PatchGeometry& geom,
    bool keep_open,
    double root_viscosity,
    const std::string& collision_kind,
    std::optional<double> mrt_magic,
    const std::string& mrt_preset,
    std::optional<double> mrt_bulk_visc);

class MultiLevelEngine {
public:
    struct PatchSetup {
        PatchGeometry geom;
        model::ModelConfig model_cfg;
        DriverOptions driver_opt;
        double tau = 0.6;
        std::array<double, 3> body_force{0.0, 0.0, 0.0};
    };

    MultiLevelEngine(
        backend::Device& dev,
        const model::ModuleRegistry& modules,
        std::vector<PatchSetup> patches);
    ~MultiLevelEngine();
    MultiLevelEngine(const MultiLevelEngine&) = delete;
    MultiLevelEngine& operator=(const MultiLevelEngine&) = delete;

    std::size_t patch_count() const { return patches_.size(); }
    const PatchGeometry& geometry(std::size_t patch) const;
    Driver& driver(std::size_t patch);
    const BuiltModel& built_model(std::size_t patch) const;

    void upload_initial(std::size_t patch, std::string_view field, std::span<const std::byte> data);

    void setup();

    std::vector<RawState> raw_states();
    void restore(std::span<const RawState> states);

    void run(std::uint64_t coarse_steps);

    void finish();
    void require_healthy();

    std::uint64_t step() const;
    std::uint64_t known_step() const;   // step(); after a failure the last step of the run that surely ended on every grid
    void check_usable() const;   // refuses after a failure on any grid
    std::uint64_t patch_step(std::size_t patch) const;
    bool started() const;

    HostArray read_field(std::size_t patch, std::string_view field, bool include_ghost = false);

    void set_parameter(std::string_view name, std::vector<double> value);

    std::vector<Warning> warnings() const;

    std::string describe() const;

private:
    struct PatchNode {
        PatchGeometry geom;
        double tau = 0.6;
        double tau_T = 0.0;
        double tau2 = 0.0;
        bool has_g = false;
        std::array<double, 3> body_force{0.0, 0.0, 0.0};
        std::unique_ptr<BuiltModel> built;
        std::unique_ptr<Driver> drv;
        std::unique_ptr<FieldAccess> access;
        std::unique_ptr<RefinementCoupler> coupler;
        std::vector<std::size_t> children;
        backend::Event last_f2c;
    };

    static CouplerSpec coupler_spec(const PatchNode& par, const PatchNode& node);   // between the grid `par` and its patch `node`
    void check_memory(backend::Device& dev) const;

    // One step of a grid: snapshot, step, snapshot, then twice fill_ghosts and a step of every patch in it, and restrict_child.
    void advance_one(std::size_t idx);
    std::vector<backend::Event> snapshot(PatchNode& par, int slot, backend::Deps deps);   // one event per patch in `par`
    void fill_ghosts(PatchNode& ch, float alpha, backend::Deps deps);                     // alpha: the time between the two snapshots
    void restrict_child(PatchNode& par, PatchNode& ch, backend::Deps deps);
    void mark_edges(PatchNode& par);
    template <class Start>
    void patches_first(const Start& start);
    void collect_child_f2c_events(std::size_t idx, std::vector<backend::Event>& out) const;

    std::vector<PatchNode> patches_;
    bool started_ = false;
};

}
