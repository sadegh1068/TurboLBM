#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "base/exact_sum.hpp"
#include "model/assembler/assembler.hpp"
#include "model/gen_storage/selftest.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/consumers.hpp"
#include "sim/core/force_series.hpp"
#include "sim/core/schedule.hpp"
#include "sim/core/stability.hpp"
#include "sim/lagrangian/particle_set.hpp"
#include "sim/scheduler/params.hpp"

namespace turbolbm::sim {

namespace lagrangian {
class ParticleSet;
}

struct StorageFaults { model::F16sFault f16s = model::F16sFault::none; model::F16cFault f16c = model::F16cFault::none; model::InitFault init = model::InitFault::none; };
struct StorageCheck {
    bool f16s_used = false, f16c_used = false;
    model::F16sVariant requested = model::F16sVariant::hardware;
    model::F16sSelfTest f16s{};
    std::string line() const;
};
struct BuiltModel {
    model::ModelConfig config; model::ActiveSet active; model::ModelRegistry registry;
    model::ProgramSource source; std::unique_ptr<backend::Program> program;
    const model::ModuleRegistry* modules = nullptr;
    StorageCheck storage{};
    model::InitFault init_fault = model::InitFault::none;
};
BuiltModel build_model(backend::Device&, const model::ModuleRegistry&, model::ModelConfig, StorageFaults = {});
struct Reassembly { model::ModelConfig config; model::ProgramSource source; std::unique_ptr<backend::Program> program; };
Reassembly prepare_reassembly(backend::Device&, const BuiltModel& built, model::ModelConfig cfg);
void commit_reassembly(BuiltModel& built, Reassembly&& r);
enum class ReadPolicy : std::uint8_t { automatic, strict };
enum class CheckPolicy : std::uint8_t { warn, strict };
struct Segment {
    const ScheduledPass* exchange = nullptr;
    std::uint64_t t = 0;
    std::vector<std::pair<std::string, std::uint32_t>> parity;
};
struct Activation { std::string set; std::vector<std::uint64_t> cells; std::vector<float> values; };
enum class GeometryFault : std::uint8_t { none, no_refile, store_before_types, refile_owned_only, block_local_lever, ghost_density_one, ghost_temperature_ref, t_w_owned_only };
enum class ForcePass : std::uint8_t { automatic, full };
struct OddRate {
    double lambda = 0.0, nu = 0.0;
};

struct DriverOptions {
    std::uint32_t work_group = 64;
    std::uint32_t event_stride = 64;
    std::uint32_t max_ahead = 256;
    ReadPolicy read_policy = ReadPolicy::automatic;
    CheckPolicy checks = CheckPolicy::warn;
    GeometryFault geometry_fault = GeometryFault::none;
    std::uint32_t reduce_work_group = 256;
    std::uint32_t health_interval = 1000;
    double health_velocity = 0.57735026918962576;
    bool segments = false;
    std::optional<std::array<bool, 3>> periodic;
    std::array<std::int32_t, 3> origin{0, 0, 0};
    bool refined_root = false;           // the unrefined grid of a run with refined patches (set by MultiLevelEngine): adds refined_trt_warning
    std::uint32_t level = 0;             // refinement level of the grid (set by MultiLevelEngine): it makes 2^level steps in one step of the run
    std::optional<OddRate> mrt_trt = std::nullopt;  // MRT preset trt, whose matrix does not show the two numbers
    bool allow_lagrangian = false;
    std::array<std::uint32_t, 3> global_shape{0, 0, 0};
    std::uint32_t block_index = 0;
    bool test_ghosts_before_advection = false;
    bool test_bin_highest_storage_cell_only = false;
    ForcePass force_pass = ForcePass::automatic;
    std::shared_ptr<backend::Queue> queue = nullptr;   // shared with other drivers of the same device; empty: a queue of its own
    bool fs_init_promote = false;
};
struct HealthReport {
    std::uint64_t step = 0;
    std::uint32_t block = 0;
    std::uint64_t invalid = 0, fast = 0;
    std::optional<std::array<std::uint32_t, 3>> first_invalid, first_fast;
    bool first_invalid_thermal = false;
    double max_speed = 0.0;
    bool ok() const { return invalid == 0 && fast == 0; }
};
struct ExactScale { std::optional<double> bound; std::optional<int> s; };
struct IncomingSums {
    std::uint64_t step = 0, cells = 0;
    int s = 62;
    turbolbm::Fixed128 mass_raw;
    std::array<turbolbm::Fixed128, 3> momentum_raw;
};
struct FsCurvatureSums {
    double abs_dev = 0.0, sum = 0.0;
    std::uint64_t count = 0;
    turbolbm::Fixed128 abs_dev_raw, sum_raw;
};
struct FsMassSums {
    std::uint64_t n_f = 0, n_i = 0, n_g = 0;
    std::uint64_t n_inv5 = 0;
    int s = 40;
    turbolbm::Fixed128 mass_raw;
    double mass = 0.0;
    double fluid_mass = 0.0;
    turbolbm::Fixed128 fluid_mass_raw;
};
struct Box { std::array<std::uint32_t, 3> lo{}, hi{}; };
struct ReduceResult {
    std::uint64_t step = 0;
    std::uint64_t count = 0;
    std::uint32_t components = 1;
    int s = 62, s_sq = 62;
    std::vector<turbolbm::Fixed128> sum_raw, sum_sq_raw;
    std::vector<double> sum, sum_sq;
    std::vector<float> min, max;
};
struct ProbeSeries {
    std::string field;
    std::vector<std::uint64_t> cells;
    std::uint64_t start = 0, every = 1;
    std::uint32_t flush = 1000;
};
struct ProbeSample { std::uint64_t step = 0; std::vector<float> values; };
class DiagState;
struct ForceResult {
    std::uint64_t step = 0;
    std::uint64_t links = 0;
    std::array<double, 3> force{}, torque{};
    std::array<double, 3> force_rel{}, torque_rel{};
    std::array<float, 3> R{};
    std::array<double, 3> point{};
    int s_force = 60, s_torque = 0;
    std::array<turbolbm::Fixed128, 12> raw{};
};
ForceResult decode_force(const std::uint64_t* w, std::uint64_t step, const std::array<double, 3>& R, int s_t);
struct RawForceSample {
    struct Body { std::array<turbolbm::Fixed128, 12> raw{}; std::uint64_t errors = 0, links = 0; std::array<double, 3> R{}; int s_t = 0; };
    std::uint64_t step = 0;
    std::vector<Body> bodies;
};
struct RunStats {
    std::uint64_t step = 0;
    std::uint64_t steps = 0;
    std::uint64_t cells = 0;
    double wall_seconds = 0.0;
    double host_seconds = 0.0;
    double wait_seconds = 0.0;
    std::uint64_t writing_steps = 0, moments_passes = 0;
    double mlups() const;
    double host_fraction() const;
};
struct UserListState { std::string field; std::vector<std::uint64_t> cells; };
struct RawState {
    std::uint64_t step = 0;
    std::vector<std::pair<std::string, std::uint8_t>> parity;
    std::vector<std::pair<std::string, std::vector<std::byte>>> fields;
    std::vector<std::pair<std::string, std::optional<std::uint64_t>>> valid;
    std::vector<std::string> prepared{};
    std::vector<UserListState> user_lists{};
    std::optional<lagrangian::ParticleImage> particles{};
    std::array<std::uint32_t, 3> brick{};   // the order of the cells: bricks of this size, or 0 for x fastest
    bool plain_order = false;               // taken after set_plain_order(true): the fields are in the plain order, the lists in the order of the bricks; such a state cannot be restored or stored
};
class PreparedMove {
public:
    PreparedMove();
    ~PreparedMove();
    PreparedMove(PreparedMove&&) noexcept;
    PreparedMove& operator=(PreparedMove&&) noexcept;
    PreparedMove(const PreparedMove&) = delete;
    PreparedMove& operator=(const PreparedMove&) = delete;
    bool empty() const { return d_ == nullptr; }
    struct Data;

private:
    std::unique_ptr<Data> d_;
    friend class Driver;
};

class Driver {
public:
    Driver(backend::Device&, BuiltModel&, Schedule, DriverOptions = {});
    ~Driver();
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;
    lagrangian::ParticleSet& particle_set();
    void check_particle_health();
    void write_field(std::string_view field, std::span<const std::byte>);
    std::vector<std::byte> read_field(std::string_view field);
    std::vector<std::uint64_t> sparse_cells(std::string_view field);
    std::vector<float> incoming(std::string_view set);
    std::vector<float> outgoing(std::string_view set);
    void write_incoming(std::string_view set, std::span<const float> v);
    IncomingSums sum_incoming(std::string_view set, ExactScale = {});
    FsCurvatureSums fs_curvature(float kappa_t);
    FsMassSums fs_mass_total();
    void run_pass_in_order_for_test(std::string_view pass, std::span<const std::uint32_t> cells);
    ReduceResult reduce(std::string_view field, Box box, std::uint32_t kind_mask, ExactScale = {});
    std::size_t add_probe_series(ProbeSeries);
    std::vector<ProbeSample> take_probe_series(std::size_t id);
    void remove_probe_series(std::size_t id);
    void check_diagnostic(const char* what, bool outside_callback);
    bool bring_current(std::string_view field);
    void set_sparse_list(std::string_view field, std::vector<std::uint64_t> cells, std::vector<std::byte> payload);
    std::vector<std::uint64_t> user_list_cells(std::string_view field) const;
    std::vector<std::byte> sparse_payload(std::string_view field);
    std::vector<ForceResult> forces(std::string_view set, std::span<const ForceBody> bodies);
    std::string force_pass_kind(std::string_view set) const;
    void set_force_extent(std::array<std::uint32_t, 3> extent);
    std::size_t add_force_series(ForceSeries);
    std::vector<ForceResult> take_force_series(std::size_t id);
    std::vector<RawForceSample> take_force_series_raw(std::size_t id);
    void remove_force_series(std::size_t id);
    // `shorten`, if given, may replace the bytes of each field but the sparse ones before the next field is read. `lengthen` gives the bytes of a field that the state holds empty, for the time that they are needed.
    // So the memory of the host never holds a large level twice.
    RawState raw_state(const std::function<void(const model::FieldSpec& field, std::vector<std::byte>& bytes)>& shorten = {});
    void restore(const RawState&, const std::function<std::vector<std::byte>(std::string_view field)>& lengthen = {});
    // Applies the rules of the cell types again to the cells that `add` appends for each part, and then the tag of cells next to a wall.
    void retag(std::size_t parts, const std::function<void(std::size_t part, std::vector<std::uint64_t>& cells)>& add);
    // Whether a rule of the cell types can depend on a cell with one of these words.
    bool rules_see(std::span<const std::byte> words) const;
    void change_cells(std::span<const std::byte> celltype, std::span<const Activation> activations);
    std::vector<float> body_densities(std::string_view set, std::span<const std::uint64_t> cells);
    std::vector<float> body_temperatures(std::string_view set, std::span<const std::uint64_t> cells);
    std::vector<float> body_input_temperatures(std::string_view set, std::span<const std::uint64_t> cells);
    bool has_scalar_set() const;
    void move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words, std::span<const float> rho_a);
    void move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words, std::span<const float> rho_a, std::span<const float> T_a);
    void sample_frame_series();
    std::size_t pending_series_samples(std::size_t id) const;
    void set_force_series_point(std::size_t id, std::size_t body, const std::array<double, 3>& R);
    void check_move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words);
    PreparedMove prepare_move(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words);
    void move_body(PreparedMove&& prepared, std::span<const float> rho_a);
    void move_body(PreparedMove&& prepared, std::span<const float> rho_a, std::span<const float> T_a);
    bool is_current(const PreparedMove& prepared) const;
    bool celltype_mirror_matches();
    void setup();
    std::vector<std::string> warnings() const;
    std::vector<Warning> warning_records() const;
    void set_fs_user_types();
    void add_host_warning(std::string requirement, std::string text);
    void run_pass_for_test(std::string_view pass);
    void run(std::uint64_t n, std::string_view step_class);
    void run(std::uint64_t n);
    std::size_t add_consumer(Consumer);
    void remove_consumer(std::size_t);
    std::vector<std::byte> read(std::string_view field);
    std::optional<std::uint64_t> valid_time(std::string_view field) const;
    void invalidate_derived();
    bool started() const;
    // The passes over cells, the moments passes and the health check cover only the first `cells` cells of the memory (rounded up to whole work groups). A pass over a list of cells runs over its whole list.
    void set_cell_limit(std::optional<std::uint64_t> cells);
    // The passes over cells of a step launch the work items [skip, items) of the list of rows or of the tiles; empty: every cell.
    void set_step_items(std::optional<std::uint64_t> items, std::uint64_t skip = 0);
    void set_caller_flushes(bool on);   // run(n) leaves the flushes of a shared queue to the caller
    backend::Buffer* tile_links();      // null for a block without tiles
    void set_cell_rows(const std::vector<std::uint32_t>& words);   // CellRowsTable::words
    // The caller has put the fields of a block of bricks into the plain order of a grid (x fastest), or back: from now on the kernels and the lists of cells use it.
    // The caller converts the memory through buffer(). Meanwhile read_field() and raw_state() give the memory as it is, and what finds cells by their coordinates throws. Refused while a consumer or a series takes samples.
    void set_plain_order(bool on);
    bool plain_order() const;
    // Every cell of the list of rows is fluid: the passes do not read the cell types. Holds until the caller takes it back or sets another list, also when the cell types change.
    void set_all_fluid(bool on);
    bool observed() const;              // a consumer or a force series is registered
    void set_cells_due(bool on);        // cells of this grid hold old values: until this is off, everything that reads or changes the state throws
    RunStats finish();
    std::uint64_t step() const;
    bool failed() const;   // step() refuses
    void settle() noexcept;   // after a failure of another driver of the run: waits for the queue, so that known_step() counts all steps of this one
    std::uint64_t known_step(bool others_failed = false) const;   // step(); after a failure of this or of another block, when step() refuses, the last step that surely ended
    double setup_speed() const;               // the largest velocity that the last host step found
    void set_patch_speed(double u);           // the largest setup_speed() of the patches of this unrefined grid, for refined_trt_warning; before setup() or restore()
    void set_parameter(std::string_view name, std::vector<double> value);
    std::optional<Reassembly> prepare_parameter(std::string_view name, const std::vector<double>& value);
    void set_parameter(std::string_view name, std::vector<double> value, std::optional<Reassembly> prepared);
    void set_parameter(std::string_view name, ParamTable table);
    std::string describe() const;
    Segment next_segment(std::string_view record);
    std::uint32_t next_parity(std::string_view set) const;
    backend::Queue& queue();
    backend::Kernel& kernel(std::string_view name);
    backend::Buffer& buffer(std::string_view field);
    HealthReport check_health();
    void require_healthy();
    std::optional<HealthReport> health_failure() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<DiagState> diag_;
};

}
