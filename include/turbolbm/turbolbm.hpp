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

#include "turbolbm/images.hpp"

namespace turbolbm {

struct Collision {
    std::string kind = "TRT";
    double viscosity = 0.1;
    std::optional<double> magic;
    std::string preset = "trt";
    std::optional<double> bulk_viscosity;
    std::optional<double> sigma;
    std::optional<double> bulk_rate;
};

struct Thermal {
    std::optional<double> alpha, tau;
    double beta = 0, T0 = 1;
    std::optional<double> T_ref;
    std::array<double, 3> gravity{};
    std::optional<std::string> storage;
};

struct Particles {
    std::string name = "particles", kernel = "phi2", integrator = "euler", coupling = "two_way";
    std::uint32_t capacity = 0;
};

struct FreeSurface {
    double sigma = 0;
    double mark_epsilon = 0.01;
    double velocity_clamp = 0.57735027;
    bool curvature = false;
    std::string init_repair = "demote";
};

struct PhaseField {
    double rho_light = 1, rho_heavy = 1, nu_light = 0.1, nu_heavy = 0.1, sigma = 0, xi = 4, mobility = 0.02;
    std::array<double, 3> gravity{};
};

struct FsMass {
    std::uint64_t n_f = 0, n_i = 0, n_g = 0, n_inv5 = 0;
    double mass = 0, fluid_mass = 0;
    std::uint64_t step = 0;
};

struct FsCurvature {
    double abs_dev = 0, sum = 0;
    std::uint64_t count = 0;
};

struct Sponge {
    std::vector<std::string> faces;
    std::uint32_t thickness = 0;
    double strength = 1.0;
    double density = 1.0;
    std::array<double, 3> velocity{};
};

struct Options {
    std::array<std::uint32_t, 3> shape{};
    std::string lattice = "D3Q19";
    Collision collision;
    std::string storage = "f32";
    std::string devices = "auto";
    std::string wall_mode = "one_step";
    std::string policy = "auto";
    bool health = true;
    std::optional<std::array<std::pair<double, double>, 3>> units;
    std::array<std::uint32_t, 3> blocks{1, 1, 1};
    std::filesystem::path modules_dir;
    std::filesystem::path script;
    std::string streaming;
    std::optional<Thermal> thermal;
    std::vector<Particles> particles;
    std::optional<FreeSurface> free_surface;
    std::optional<Sponge> sponge;
    std::optional<PhaseField> phase_field;
};

struct ShapeSpec {
    std::string type;
    std::map<std::string, std::vector<double>> args;
    std::string op = "union";
    std::vector<ShapeSpec> with;
    bool si = false;
    std::string path;
    std::vector<std::pair<std::string, std::vector<double>>> transforms;
    bool repair = false;
    bool interpolated = false;
    double wall_function = 0.0;
};

struct Body {
    std::uint32_t id = 0;
};

struct Motion {
    std::vector<double> times;
    std::vector<std::array<double, 3>> position;
    std::vector<double> angle;
    std::function<std::array<double, 3>(double)> position_fn;
    std::function<double(double)> angle_fn;
    std::string position_name, angle_name;
    int axis = 2;
    std::array<double, 3> point{};
    double threshold = 0.25;
    double time_unit = 1.0, length_unit = 1.0;
};

struct MotionFunctions {
    std::map<std::string, std::function<std::array<double, 3>(double)>> position;
    std::map<std::string, std::function<double(double)>> angle;
};

struct RestartOptions {
    MotionFunctions motions;
    std::optional<std::array<std::uint32_t, 3>> blocks;
    std::optional<std::vector<Images>> images = std::nullopt;
    std::optional<Window> window = std::nullopt;
    std::filesystem::path modules_dir = {};
};

struct FaceCondition {
    std::string kind;
    std::array<double, 3> velocity{};
    double density = 1.0;
    std::optional<double> temperature;
    double sigma = 0.25;
    std::optional<double> length;
    double mach = 0.0;
    std::optional<double> tangential_rate;
};

struct SyntheticTurbulence {
    std::array<double, 3> lo{};
    std::array<double, 3> hi{};
    double intensity = 0.05;
    double length_scale = 4.0;
    std::array<double, 3> convection{};
    std::array<double, 3> ramp{};
    std::string mode = "force";
    std::uint32_t n_modes = 64;
    std::uint64_t seed = 42;
    double force_gain = 1.0;
};

struct RefinementPatch {
    std::uint32_t index = 0;
    std::uint32_t parent = 0;
    std::uint32_t level = 0;
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> hi{};
    std::array<std::uint32_t, 3> interior{};
    std::array<double, 3> origin{};
    double dx = 1.0;
};

/* Adaptive refinement: levels of tiles that a sensor switches on and off during the run. A block of level l has `block` cells of level l - 1 per axis; in use it is a tile of 2 * block cells per axis. */
struct Amr {
    std::uint32_t levels = 1;
    std::uint32_t block = 16;                // even, at least 4; divides the shape
    std::string sensor = "vorticity";        // "vorticity", "gradient" (of the velocity) or "scalar" (the gradient of T)
    double u_ref = 0.05;                     // the sensor is divided by it; for "scalar" a temperature
    double refine = 0.05;                    // a block with a larger value is refined
    std::optional<double> coarsen;           // a tile below this value is switched off; none: refine / 2
    std::optional<std::uint64_t> every;      // steps between two evaluations; 0: only the start and amr_regrid(); none: the steps in which 2 u_ref crosses the buffer (scalar: 16)
    std::uint32_t buffer = 4;                // cells around a feature that are refined as well, below `block`
    std::uint32_t dwell = 2;                 // evaluations in a row below `coarsen` before a tile goes
    std::vector<std::uint32_t> max_tiles;    // one number for all levels or one per level; empty: all blocks, or as many as the memory allows
    std::optional<std::array<std::array<std::uint32_t, 3>, 2>> region;   // (lo, hi) in cells of the unrefined grid: only blocks inside are refined
    bool fill = true;                        // refine other blocks too where that makes the run faster
};
struct AmrInfo {
    struct Level {
        std::uint32_t level = 0, tiles = 0, capacity = 0, candidates = 0;
        std::uint64_t cells = 0;             // of the tiles in use
        bool whole = false;                  // stored as one grid with room for every block; else tile by tile
    };
    std::uint32_t block = 0;
    std::vector<Level> levels;
    std::uint64_t regrids = 0, added = 0, removed = 0;   // after the start of the run
    std::uint64_t dropped = 0, blocked = 0;              // summed over the start and all regrids
    double cost = 0.0;                                   // estimated time of a step over that on a uniform grid of the finest cells
    double seconds = 0.0;                                // host time of all regrids and its parts: the sensor, the plan, the change of the tiles
    double seconds_sensor = 0.0, seconds_plan = 0.0, seconds_change = 0.0;
};
/* A field on the tiles in use of one level: [c][tile][k][j][i]. */
struct AmrField {
    std::vector<std::array<std::uint32_t, 3>> tiles;
    std::string element;
    std::array<std::uint32_t, 3> shape{};    // cells of one tile
    std::uint32_t components = 1;
    std::vector<std::byte> bytes;
};

struct FieldArray {
    std::string field, element;
    std::array<std::uint32_t, 3> shape{};
    std::uint32_t components = 1;
    std::vector<std::byte> bytes;
    std::optional<std::uint64_t> valid_time;
};

struct WallFunctionData {
    std::vector<std::int64_t> cells;
    std::vector<float> geometry, state;
};

struct ProbeLines {
    std::uint32_t n_probes = 0;
    std::uint32_t nz = 0;
    std::uint32_t components = 1;
    std::vector<float> data;
};

struct SpanwiseStats {
    std::uint32_t nx = 0;
    std::uint32_t ny = 0;
    std::uint64_t count = 0;
    std::vector<float> u, v, w;
    std::vector<float> urms, vrms, wrms;
    std::vector<float> uv, uuv, uvv;
    std::vector<float> rho;
};

struct ParticleCounters {
    std::array<std::uint64_t, 3> lost_count{};
    std::array<double, 3> lost_force{};
    std::uint64_t next_id = 0;
};

class Simulation;
struct SimulationTestAccess;

class ParticleHandle {
public:
    void add(std::vector<std::array<double, 3>> positions, std::string kind = "tracer", std::vector<std::array<double, 3>> force = {}, bool si = false);
    void set_force(std::vector<std::uint64_t> ids, std::vector<std::array<double, 3>> forces);
    std::vector<std::array<double, 3>> positions();
    std::vector<std::uint64_t> ids();
    std::vector<std::uint8_t> active();
    ParticleCounters counters();

private:
    friend class Simulation;
    ParticleHandle(void* impl, std::string name) : impl_(impl), name_(std::move(name)) {}
    void* impl_;
    std::string name_;
};

enum class StopReason { none, signal, file };

class Simulation {
public:
    explicit Simulation(Options);
    static Simulation restart(const std::filesystem::path&, const std::filesystem::path& script = {}, const RestartOptions& options = {});
    static std::pair<std::string, std::string> stored_script(const std::filesystem::path& checkpoint);
    ~Simulation();
    Simulation(Simulation&&) noexcept;
    Simulation& operator=(Simulation&&) noexcept;

    void fill(const ShapeSpec&);
    FsMass mass_total();
    FsCurvature curvature_sums(double kappa_t);
    void add_body_force(std::array<double, 3>);
    void add_subgrid(std::string model, double constant);
    void add_synthetic_turbulence(const SyntheticTurbulence&);
    Body geometry_add(const ShapeSpec&, std::string kind, std::optional<std::array<double, 3>> velocity = {}, bool force_body = false, std::optional<double> temperature = {});
    Body geometry_add_moving(const ShapeSpec&, const Motion&, bool force_body = false, std::optional<double> temperature = {});
    void boundary(std::string face, const FaceCondition&);
    void init(std::string field, std::string expression, std::map<std::string, double> constants = {}, bool si = false);
    std::uint32_t add_refinement(std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t parent = 0);
    /* Adaptive refinement. A declaration: before the first run, not together with add_refinement. */
    void amr(const Amr& settings);
    /* Evaluates the sensor now, or switches to the given blocks {level: [(i, j, k), ...]} with the parents that they need. At the next multiple of `every` the sensor decides again (every = 0: never). */
    void amr_regrid(const std::optional<std::map<std::uint32_t, std::vector<std::array<std::uint32_t, 3>>>>& tiles = std::nullopt);
    std::vector<std::array<std::uint32_t, 3>> amr_tiles(std::uint32_t level);
    AmrInfo amr_info();
    AmrField amr_field(std::string name, std::uint32_t level);
    /* The whole domain with the cells of `level` (none: the finest). Every cell has the value of the finest level up to `level` that covers it. Refused above 2 GiB. */
    FieldArray amr_composite(std::string name, std::optional<std::uint32_t> level = std::nullopt);
    std::size_t patch_count() const;
    RefinementPatch patch_info(std::size_t patch) const;
    FieldArray field_host_patch(std::string name, std::size_t patch);
    WallFunctionData wall_function_data(std::size_t patch = 0);
    FieldArray field_slice(std::string name, std::vector<std::uint32_t> z_indices, std::size_t patch = 0,
                           std::optional<std::array<std::uint32_t, 4>> xy_box = std::nullopt);
    ProbeLines probe_lines_z(std::string name, std::vector<std::array<std::uint32_t, 2>> ij_list, std::size_t patch = 0);
    void spanwise_stats_reset(std::size_t patch = 0);
    void spanwise_stats_accum(std::size_t patch = 0);
    SpanwiseStats spanwise_stats_read(std::size_t patch = 0);
    std::uint64_t patch_time(std::size_t patch) const;
    void diagnostic_force(std::string name, Body, std::uint64_t every, std::uint32_t flush = 1000, std::uint64_t start = 0);
    std::vector<std::array<double, 7>> diagnostic_values(std::string name);
    struct ForceValue {
        std::array<double, 3> force{}, torque{};
        std::uint64_t links = 0;
        std::uint64_t step = 0;
    };
    ForceValue forces(Body);
    void output_fields(std::string path, std::vector<std::string> fields, std::uint64_t every, std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box = {},
                       std::uint32_t stride = 1, std::vector<std::string> formats = {"vtkhdf"}, const std::string& levels = "root");
    void output_particles(std::string path, std::string set, std::vector<std::string> attributes, std::uint64_t every, std::uint32_t flush = 1000, std::vector<std::string> formats = {"vtkhdf"});
    ParticleHandle particles(std::string name);
    void output_images(const Images&);
    void live_window(const Window&);
    bool window_open() const;
    bool show();
    void checkpoint(std::filesystem::path path, std::uint64_t every, std::uint32_t keep = 2);
    void write_checkpoint();
    void set_parameter(std::string name, std::vector<double> value);
    void finalize();
    void run(std::uint64_t steps);
    void run_until(std::uint64_t end_step);
    bool stopped() const;
    StopReason stop_reason() const;
    std::uint64_t time() const;
    std::vector<std::string> field_names();
    FieldArray field_host(std::string name);
    void field_upload(std::string name, const FieldArray& base, const FieldArray& edited);
    std::string describe();
    std::vector<std::string> warnings();
    std::optional<std::array<double, 3>> units_m_kg_s() const;

private:
    friend class ParticleHandle;
    friend struct SimulationTestAccess;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
