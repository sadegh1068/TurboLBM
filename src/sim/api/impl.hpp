#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/engine.hpp"
#include "sim/api/image_decls.hpp"
#include "sim/core/gpu_stats.hpp"
#include "sim/geometry/faces.hpp"
#include "sim/geometry/posed.hpp"
#include "sim/geometry/shapes.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/output/particles.hpp"
#include "sim/io/output/series.hpp"
#include "sim/lagrangian/particle_set.hpp"
#include "sim/refine/multilevel.hpp"
#include "sim/refine/regrid_plan.hpp"
#include "sim/refine/sensor.hpp"
#include "sim/units/units.hpp"

namespace turbolbm::sim::run {
struct Manifest;
}

namespace turbolbm {

struct Simulation::Impl {
    using Path = std::filesystem::path;
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

    struct GeomDecl {
        ShapeSpec shape;
        std::string kind;
        std::optional<std::array<double, 3>> velocity;
        std::uint32_t force_user = 0;
        std::optional<std::size_t> motion;
        std::optional<double> temperature;
        turbolbm::sim::geo::ShapePtr built;
    };
    struct InitDecl {
        std::string field, expression;
        std::map<std::string, double> constants;
        bool si = false;
    };
    struct Op {
        bool geometry = true;
        std::size_t index = 0;
        bool fill = false;
    };
    struct FillDecl {
        ShapeSpec shape;
    };
    struct FaceDecl {
        std::string face;
        FaceCondition cond;
        turbolbm::sim::geo::FaceSpec spec;
    };
    struct BodyInfo {
        std::uint32_t user = 0;
        std::array<double, 3> R{};
        std::uint32_t slot = 0;
        bool force = false;
        bool is_force() const { return user != 0 || (slot != 0 && force); }
    };
    struct MovingBody {
        std::uint32_t body = 0;
        std::uint32_t slot = 0;
        ShapeSpec shape;
        Motion motion;
        bool force = false;
        double scale = 1.0;
        turbolbm::sim::geo::ShapePtr declared;
        double r_max = 0.0;
        std::array<double, 3> Xv{};
        double thv = 0.0;
        std::uint64_t tv = 0;
        std::array<double, 3> ctr{};
        std::vector<std::uint64_t> cells;
        std::vector<std::array<double, 3>> cX;
        std::vector<double> cth;
        std::optional<double> temperature;
    };
    struct DiagDecl {
        std::string name;
        std::uint32_t body = 0;
        std::uint64_t every = 1, start = 0;
        std::uint32_t flush = 1000;
        std::size_t series = npos;
        std::size_t patch = 0;  // refined run: the grid that holds the body and records the series
        std::vector<std::array<double, 7>> rows;
    };
    struct OutputDecl {
        Path path;
        std::vector<std::string> fields;
        std::uint64_t every = 1;
        std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box;
        std::uint32_t stride = 1;
        std::vector<std::string> formats;
        bool all_levels = false;   // every level of a refined run in one file
        std::string series;
        std::unique_ptr<turbolbm::sim::out::FieldOutput> writer;
    };
    struct ParticleOutDecl {
        Path path;
        std::string set;
        std::vector<std::string> attributes;
        std::uint64_t every = 1;
        std::uint32_t flush = 1000;
        std::vector<std::string> formats;
        std::string series;
        turbolbm::sim::lagrangian::SampleSpec spec;
        std::size_t sampler = npos;
        std::unique_ptr<turbolbm::sim::out::ParticleOutput> writer;
    };
    struct PendingParticles {
        std::string set, kind;
        std::vector<std::array<double, 3>> positions, force;
        bool si = false;
    };
    struct CheckpointDecl {
        Path path;
        std::uint64_t every = 0;
        std::uint32_t keep = 2;
    };

    struct Needs {
        bool moving = false, pressure = false, equilibrium = false, open = false;
        bool wet = false, ibb = false, wall_function = false;
        bool outflow = false;
        int outflow_face = -1, outflow_faces = 0;
    };
    Needs needs() const;
    bool thermal_on() const { return opt.thermal.has_value(); }
    std::vector<std::string> test_faults;
    bool pf_on() const { return opt.phase_field.has_value(); }
    void check_cum_declarations() const;
    void check_reg_declarations() const;
    void check_wale_declarations() const;
    void check_open_declarations() const;
    void add_open_model(turbolbm::model::ModelConfig&) const;
    std::string open_describe() const;
    void check_bnd_declarations() const;
    void add_bnd_model(turbolbm::model::ModelConfig&) const;
    void check_bnd_model(const turbolbm::model::ModelConfig&, const turbolbm::model::ModuleRegistry&) const;
    void check_ibb_cells(const turbolbm::sim::geo::Grid&, const std::vector<std::int32_t>& src, const std::string& where = "") const;
    std::uint64_t ibb_list(const turbolbm::sim::geo::Grid&, const std::vector<std::int32_t>& src, turbolbm::sim::api::Engine&) const;
    struct IbbRows {
        std::vector<std::uint64_t> cells;
        std::vector<std::array<float, 27>> rows;
    };
    IbbRows ibb_rows(const turbolbm::sim::geo::Grid&, const std::vector<std::int32_t>& src, const std::array<double, 3>& origin, const std::array<double, 3>& step) const;
    static std::vector<std::byte> ibb_payload(const IbbRows&, std::uint32_t components);
    struct WmRows {
        std::vector<std::uint64_t> cells;
        std::vector<std::array<float, 9>> rows;
        std::vector<double> half_gap;
        std::vector<std::uint64_t> layer_cells;
        std::vector<std::array<float, 4>> layer;
        std::uint64_t candidates = 0, left_out = 0, shortened = 0;
        double edge = 1.0e9;                       /* smallest distance from a wall to the edge of the patch, along the normal, and its cell */
        std::uint64_t edge_cell = 0;
    };
    void check_wall_function() const;
    bool wall_function_on() const;
    static bool wall_function_sigma_ok(const std::vector<double>& sigma);
    WmRows wm_rows(const turbolbm::sim::geo::Grid&, const std::vector<std::int32_t>& src, const std::array<double, 3>& origin, const std::array<double, 3>& step, const std::array<bool, 3>& wrap, const std::vector<std::array<double, 6>>& covered = {}, const std::array<double, 6>* patch_box = nullptr) const;
    static std::vector<std::byte> wm_payload(const WmRows&);
    static std::vector<std::byte> wm_layer_payload(const WmRows&);
    void wm_note(std::size_t patch, const WmRows&);
    WallFunctionData wall_function_data(std::size_t patch);
    std::string wm_text;
    std::string bnd_describe() const;
    std::uint64_t ibb_entries = 0;
    std::vector<std::array<std::uint64_t, 2>> ibb_patch_entries;

    Options opt;
    const turbolbm::Lattice* lat = nullptr;
    int dim = 3;
    std::optional<turbolbm::sim::Units> units;
    std::vector<GeomDecl> geoms;
    std::vector<ShapeSpec> restored_smooth;
    std::vector<InitDecl> inits;
    std::vector<Op> ops;
    std::vector<FillDecl> fills;
    std::vector<FaceDecl> faces;
    std::optional<std::array<double, 3>> body_force;
    std::optional<double> subgrid_cs;
    std::string subgrid_model;
    std::optional<SyntheticTurbulence> stg_force;
    std::optional<SyntheticTurbulence> stg_velocity;
    std::vector<BodyInfo> bodies;
    std::uint32_t n_force = 0;
    std::vector<DiagDecl> diags;
    std::vector<OutputDecl> outs;
    std::vector<ParticleOutDecl> pouts;
    std::vector<turbolbm::Images> images;
    std::optional<turbolbm::Window> window;
    std::vector<PendingParticles> pending_particles;
    std::optional<CheckpointDecl> ckpt;
    std::vector<std::pair<std::string, std::vector<double>>> params;
    std::vector<MovingBody> moving;
    bool jump_warned = false;
    std::uint64_t empty_base = 0;
    std::uint64_t empty_logged = 0;
    std::uint64_t body_moves = 0;
    double body_move_seconds = 0.0;
    std::uint64_t chunk_t0 = 0;

    bool finalized = false;
    bool stopped_flag = false;
    StopReason stop_why = StopReason::none;
    std::string status = "running";
    std::string started_utc, ended_utc, message;
    std::uint64_t last_written_ckpt = 0;
    std::optional<std::uint64_t> checked_step;
    bool has_ckpt = false;
    std::string script_sha;
    std::optional<std::pair<std::string, std::string>> script_record_only;
    Path modules_path;
    std::shared_ptr<turbolbm::backend::Device> device;
    std::unique_ptr<turbolbm::sim::api::Engine> engine;
    std::vector<turbolbm::sim::refine::PatchDecl> refinements;
    std::vector<turbolbm::sim::refine::PatchGeometry> refine_geoms;
    std::map<std::uint32_t, std::size_t> force_patches;
    struct AmrState {   /* adaptive refinement; vectors by level have the index level - 1 */
        Amr opt;                                                              // with coarsen and every filled in
        turbolbm::sim::refine::SensorKind kind{};
        turbolbm::sim::refine::PlanSpec plan;
        std::vector<turbolbm::sim::refine::TileSpec> specs;
        std::vector<turbolbm::sim::refine::ActiveTiles> tiles;
        std::uint64_t possible = 0;                                           // the blocks of the finest level that can have a tile
        std::vector<std::map<std::uint32_t, std::vector<std::byte>>> walls;   // the cell types of the stored cells of every possible tile that holds a wall
        bool kept_cells = false;                                              // a fluid cell under a possible tile has wall cells only as children: its level is stepped with every block in use too
        std::vector<std::unique_ptr<turbolbm::sim::refine::BlockSensor>> sensors;                // by the level that they read
        std::uint64_t last_step = 0;                                          // of the last regrid
        AmrInfo count;                                                        // the counters and times only
        bool warned = false, cost_warned = false;
        std::vector<std::pair<bool, std::uint32_t>> stored;                   // after a restart: whether the checkpoint had the level stored whole, and its room for tiles
        std::optional<std::uint64_t> device_bytes;                            // for tests: in place of the memory of the device
        bool slots_only = false;                                              // for tests: no level is stored whole
    };
    std::optional<AmrState> amr_state;
    std::unique_ptr<turbolbm::sim::refine::MultiLevelEngine> ml_engine;
    std::unique_ptr<turbolbm::sim::GpuFieldOps> gpu_ops;
    std::vector<turbolbm::sim::SpanwiseStatsBuffer> spanwise_stats;
    std::vector<std::unique_ptr<turbolbm::sim::api::ImageRuntime>> image_rt;
    std::unique_ptr<turbolbm::sim::api::WindowRuntime> window_rt;
    bool restore_halo_only = false;
    std::vector<turbolbm::sim::Warning> own_warnings;
    std::map<std::string, std::uint64_t> read_at;

    explicit Impl(Options);

    void require_open(const char* call) const;
    void add_body_force(std::array<double, 3>);
    void add_subgrid(std::string model, double constant);
    void add_synthetic_turbulence(const SyntheticTurbulence&);
    Body geometry_add(const ShapeSpec&, std::string kind, std::optional<std::array<double, 3>> velocity, bool force_body, std::optional<double> temperature);
    Body geometry_add_moving(const ShapeSpec&, const Motion&, bool force_body, std::optional<double> temperature);
    void boundary(std::string face, const FaceCondition&);
    void init(std::string field, std::string expression, std::map<std::string, double> constants, bool si);
    void diagnostic_force(std::string name, Body, std::uint64_t every, std::uint32_t flush, std::uint64_t start);
    std::vector<std::array<double, 7>> diagnostic_values(const std::string& name);
    Simulation::ForceValue forces(Body);
    void output_fields(std::string path, std::vector<std::string> fields, std::uint64_t every, std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box, std::uint32_t stride, std::vector<std::string> formats, const std::string& levels);
    void write_levels(OutputDecl& o, std::uint64_t t);
    void checkpoint(std::filesystem::path path, std::uint64_t every, std::uint32_t keep);
    void output_images(const Images&);
    void live_window(const Window&);
    bool show();
    bool show_headless = false;
    std::vector<turbolbm::Images> image_views() const;
    void set_parameter(std::string name, std::vector<double> value);
    std::vector<std::string> field_names();
    FieldArray field_host(const std::string& name);
    void field_upload(const std::string& name, const FieldArray& base, const FieldArray& edited);
    std::string describe();
    std::vector<std::string> warnings();
    std::uint64_t time() const { return ml_engine ? ml_engine->step() : (engine ? engine->step() : 0); }
    std::uint64_t known_time() const { return ml_engine ? ml_engine->known_step() : (engine ? engine->known_step() : 0); }   // for the run record: time() refuses after a failure

    std::uint32_t add_refinement(std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t parent);
    bool refined() const { return !refinements.empty() || amr_state.has_value(); }
    using AmrChoice = std::map<std::uint32_t, std::vector<std::array<std::uint32_t, 3>>>;
    void amr_declare(const Amr&);
    void amr_check() const;
    void amr_plan_spec();
    void amr_capacity(const turbolbm::backend::Device&, const turbolbm::model::ModuleRegistry&, const turbolbm::model::ModelConfig& root_cfg);
    void amr_eligibility(const turbolbm::sim::refine::MultiLevelEngine&);
    void amr_setups(const turbolbm::model::ModelConfig& root_cfg, const std::array<double, 3>& f0, std::vector<turbolbm::sim::refine::MultiLevelEngine::PatchSetup>& out) const;
    void amr_upload_tiles(turbolbm::sim::refine::MultiLevelEngine&, std::uint32_t level) const;
    void amr_give_walls(turbolbm::sim::refine::MultiLevelEngine&) const;
    std::string amr_text() const;                                                         // for a checkpoint
    std::vector<std::vector<std::uint32_t>> amr_restore(const void* root_table);          // the tiles by level and slot
    void amr_restore_walls(turbolbm::sim::refine::MultiLevelEngine&, const turbolbm::sim::ckpt::Loaded&, const std::vector<std::vector<std::uint32_t>>& slots);
    void amr_start(turbolbm::sim::refine::MultiLevelEngine&, turbolbm::backend::Device&, const std::function<void()>& upload_root);
    static std::vector<std::vector<std::uint32_t>> amr_ids(const std::vector<turbolbm::sim::refine::ActiveTiles>&);
    std::vector<turbolbm::sim::refine::Signals> amr_signals(turbolbm::sim::refine::MultiLevelEngine&, turbolbm::backend::Device&);
    void amr_count(const std::vector<turbolbm::sim::refine::LevelPlan>&, std::uint64_t step);
    double amr_cost(const turbolbm::sim::refine::MultiLevelEngine&) const;
    void amr_warn_cost(const turbolbm::sim::refine::MultiLevelEngine&, const turbolbm::backend::Device&, std::uint64_t step, bool chosen);
    void amr_warn_buffer();
    void amr_warn_restart(std::uint64_t step);
    std::uint64_t amr_interval() const;
    bool amr_alone(const turbolbm::sim::refine::MultiLevelEngine&) const;
    void amr_fill(std::vector<turbolbm::sim::refine::LevelPlan>& plan, const turbolbm::sim::refine::MultiLevelEngine&);
    std::uint64_t next_amr_step(std::uint64_t t) const;
    void amr_follow();
    template <class F>
    void amr_advise(F&& f) const {   /* an error for lack of device memory also names the ways to need less of it */
        try {
            f();
        } catch (const turbolbm::Error& e) {
            const std::string more = amr_state ? turbolbm::sim::refine::memory_advice(e.what()) : std::string();
            if (more.empty()) throw;
            throw turbolbm::Error(e.kind(), e.what() + more);
        }
    }
    void require_amr(const char* call, std::optional<std::uint32_t> level = std::nullopt);
    void amr_regrid(const std::optional<AmrChoice>& choice);
    std::vector<std::array<std::uint32_t, 3>> amr_tiles(std::uint32_t level);
    AmrInfo amr_info();
    AmrField amr_field(const std::string& name, std::uint32_t level);
    FieldArray amr_composite(const std::string& name, std::optional<std::uint32_t> level);
    std::string amr_describe() const;
    std::vector<std::uint8_t> shape_cells(const GeomDecl& g, const turbolbm::sim::refine::PatchGeometry& pg, std::vector<turbolbm::sim::geo::MeshNote>* notes, bool of_level = false) const;
    void stamp_thermal(const turbolbm::sim::refine::PatchGeometry& pg, const turbolbm::sim::geo::Grid& grid, const std::vector<std::int32_t>& gsrc, const std::vector<std::int32_t>& order, std::vector<std::uint8_t>& tfixed, std::vector<float>* Tfield) const;
    std::optional<turbolbm::sim::geo::Frame::Whole> whole_level(const std::array<double, 3>& origin, const std::array<double, 3>& step) const;
    turbolbm::sim::geo::Grid box_grid(const turbolbm::sim::refine::PatchGeometry& pg, std::vector<std::int32_t>* src = nullptr, std::vector<std::int32_t>* order = nullptr, std::vector<turbolbm::sim::geo::MeshNote>* notes = nullptr) const;
    std::vector<std::byte> box_celltypes(const turbolbm::sim::refine::PatchGeometry& pg, const turbolbm::sim::BuiltModel& built, const turbolbm::model::ModelRegistry& of_box, std::vector<turbolbm::sim::geo::MeshNote>* notes = nullptr) const;
    std::size_t patch_count() const;
    RefinementPatch patch_info(std::size_t patch) const;
    FieldArray field_host_patch(const std::string& name, std::size_t patch);
    FieldArray field_slice(const std::string& name, const std::vector<std::uint32_t>& z_indices, std::size_t patch,
                           std::optional<std::array<std::uint32_t, 4>> xy_box);
    ProbeLines probe_lines_z(const std::string& name, const std::vector<std::array<std::uint32_t, 2>>& ij_list, std::size_t patch);
    void spanwise_stats_reset(std::size_t patch);
    void spanwise_stats_accum(std::size_t patch);
    SpanwiseStats spanwise_stats_read(std::size_t patch);
    std::uint64_t patch_time(std::size_t patch) const;
    void finalize_refined();
    void check_ibb_interfaces(std::size_t patch, const turbolbm::sim::geo::Grid& grid, const std::vector<std::int32_t>& src, const std::vector<std::uint8_t>* thermal_rule = nullptr) const;
    void check_rule_interfaces(std::size_t patch, const turbolbm::sim::geo::Grid& grid) const;
    void run_refined(std::uint64_t steps);
    void restart_refined(turbolbm::sim::ckpt::Loaded& loaded, const std::vector<std::vector<std::uint32_t>>& amr_slots);
    void write_checkpoint_refined();
    std::size_t force_patch(turbolbm::sim::refine::MultiLevelEngine& ml, std::uint32_t body, const std::string& who);
    turbolbm::sim::ForceBody patch_force_body(const turbolbm::sim::refine::PatchGeometry& pg, const BodyInfo& b) const;
    void open_refined_series(turbolbm::sim::refine::MultiLevelEngine& ml, std::uint64_t step);
    Simulation::ForceValue forces_refined(Body b);

    void fill(const ShapeSpec&);
    FsMass mass_total();
    FsCurvature curvature_sums(double kappa_t);
    void check_output_fields() const;
    void fs_check_declarations() const;
    void pf_check_declarations() const;
    void pf_check_parameter(const std::string& name, const std::vector<double>& value) const;
    void fs_fill_one(const FillDecl&, std::vector<float>& out) const;
    void fs_prepare_read(const std::string& field);
    void fs_add_modules(turbolbm::model::ModelConfig&) const;
    bool fs_on() const { return opt.free_surface.has_value(); }
    FieldArray fs_phase_view();
    void fs_refuse_host_write(const std::string& field) const;

    void finalize();
    void require_own_ckpt_root() const;
    turbolbm::model::ModelConfig build_config() const;
    std::array<bool, 3> periodic_axes() const;
    std::vector<std::shared_ptr<turbolbm::backend::Device>> open_engine_devices();
    std::shared_ptr<turbolbm::backend::Device> open_one_device();
    void warn_processor(const std::string& text);
    turbolbm::sim::DriverOptions driver_options() const;
    void after_open();
    void check_script();
    void undo_open();

    const Particles& particle_decl(const std::string& name) const;
    void particles_add(const std::string& set, std::vector<std::array<double, 3>> positions, std::string kind, std::vector<std::array<double, 3>> force, bool si);
    void particles_set_force(const std::string& set, std::vector<std::uint64_t> ids, std::vector<std::array<double, 3>> forces);
    turbolbm::sim::lagrangian::ParticleImage particles_image(const std::string& set);
    void output_particles(std::string path, std::string set, std::vector<std::string> attributes, std::uint64_t every, std::uint32_t flush, std::vector<std::string> formats);
    void apply_pending_particles();
    void open_particle_samplers();
    void sample_particles(std::uint64_t t);
    void flush_particle_outputs();
    void check_thermal_particles() const;
    std::string particles_text() const;

    void check_images_model(const turbolbm::model::ModelConfig&, const turbolbm::model::ModuleRegistry&) const;
    void open_images();
    turbolbm::sim::api::BodySample body_sample() const;
    std::vector<ShapeSpec> smooth_shapes() const;
    std::string images_describe() const;
    void images_fill_manifest(turbolbm::sim::run::Manifest&) const;
    void drain_images();
    std::string images_text() const;

    void run(std::uint64_t steps);
    void run_until(std::uint64_t end_step);
    void require_healthy(std::uint64_t min_steps);
    void write_checkpoint();
    void write_outputs(std::uint64_t t);
    void drain_outputs();
    void flush_diagnostics();
    void flush_diagnostic(DiagDecl&);
    void write_manifests(const std::string& status_now, const std::optional<turbolbm::sim::HealthReport>& health = std::nullopt, bool strict = false);
    std::vector<Path> manifest_dirs() const;

    std::string front_end_text() const;
    void restart_from(turbolbm::sim::ckpt::Loaded&&, const MotionFunctions&, bool repartition_asked = false, const std::optional<std::vector<Images>>& images = std::nullopt);
    void restart_impl(turbolbm::sim::ckpt::Loaded&&, const MotionFunctions&, bool repartition_asked, const std::optional<std::vector<Images>>& images);

    std::string motion_text() const;
    void motion_restore(const void* root_table, const MotionFunctions&);
    void moving_finalise(const std::vector<std::uint8_t>& owner, const std::vector<std::uint8_t>& kind, const std::vector<std::uint8_t>& kind_before);
    void moving_lists(const std::vector<std::uint8_t>& kind, turbolbm::sim::api::Engine&);
    std::uint64_t plan_motion(std::uint64_t t0, std::uint64_t n);
    void set_wall_tables(std::uint64_t t0, std::uint64_t n, turbolbm::sim::api::Engine* target = nullptr);
    void revoxelise(std::uint64_t t);
    std::array<double, 3> shifted_torque(const MovingBody&, const turbolbm::sim::ForceResult&) const;
    std::uint64_t empty_total() const;
    std::vector<std::uint8_t> raster_moving_full(const MovingBody&) const;
    turbolbm::sim::geo::ShapePtr posed_shape(const MovingBody&, double t) const;
    turbolbm::sim::ForceBody force_body_of(const BodyInfo&) const;
};

struct SimulationTestAccess {
    static Simulation::Impl& impl(Simulation& s) { return *s.impl_; }
};

Options options_from_front_end(const std::string& front_end_table);
std::pair<std::string, std::string> script_from_front_end(const std::string& front_end_table);

turbolbm::sim::geo::ShapePtr build_shape(const ShapeSpec&);
bool has_mesh(const ShapeSpec&);

std::optional<std::array<int, 3>> output_dim(const std::string& field);

turbolbm::model::Elem elem_parse(const std::string&);

}
