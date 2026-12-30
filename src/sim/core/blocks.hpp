#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "domain/partition.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim {

enum class ExchangeFault : std::uint8_t { none, faces_only, no_prepared_moments, no_second_generation, g_limited_faces, ghosts_before_advection, u_halo_width_one, bin_highest_storage_cell_only };

enum class FsInitFault : std::uint8_t { none, per_block_s2 };

enum class ExchangePath : std::uint8_t { merged, merged_host_staged, per_message };

struct BlockGroupConfig {
    model::ModelConfig model;
    domain::PartitionSpec partition;
    DriverOptions driver{};
    ScheduleOptions schedule{};
    ExchangeFault fault = ExchangeFault::none;
    FsInitFault fs_init_fault = FsInitFault::none;
    ExchangePath exchange_path = ExchangePath::merged;
};

struct ExchangeCounters { std::uint64_t points = 0, messages = 0, bytes = 0; };

class PreparedGroupMove {
public:
    PreparedGroupMove();
    ~PreparedGroupMove();
    PreparedGroupMove(PreparedGroupMove&&) noexcept;
    PreparedGroupMove& operator=(PreparedGroupMove&&) noexcept;
    PreparedGroupMove(const PreparedGroupMove&) = delete;
    PreparedGroupMove& operator=(const PreparedGroupMove&) = delete;
    bool empty() const { return d_ == nullptr; }
    struct Data;

private:
    std::unique_ptr<Data> d_;
    friend class BlockGroup;
};

class BlockGroup {
public:
    BlockGroup(std::span<backend::Device* const> devices, const model::ModuleRegistry&, BlockGroupConfig);
    ~BlockGroup();
    BlockGroup(const BlockGroup&) = delete;
    BlockGroup& operator=(const BlockGroup&) = delete;

    std::size_t size() const;
    const domain::Partition& partition() const;
    Driver& driver(std::size_t block);
    const BuiltModel& model(std::size_t block) const;
    std::vector<double> block_parameter(std::size_t block, std::string_view name, std::vector<double> value) const;
    void write_field(std::string_view field, std::span<const std::byte> global);
    std::vector<std::byte> read_field(std::string_view field);
    void setup();
    void set_fs_user_types();
    void run(std::uint64_t n, std::string_view step_class);
    std::uint64_t step() const;
    std::uint64_t known_step() const;   // step(); after a failure the last step that surely ended on every block
    std::vector<float> incoming(std::string_view set);
    std::vector<float> outgoing(std::string_view set);
    std::vector<std::byte> raw_owned(std::string_view set);
    void change_cells(std::span<const std::byte> celltype_global, std::span<const Activation> activations);
    void move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words);
    std::uint64_t empty_activation_count() const;
    PreparedGroupMove prepare_move(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words);
    void move_body(PreparedGroupMove&& prepared);
    void sample_frame_series();
    void set_force_series_point(std::size_t id, std::size_t body, const std::array<double, 3>& R);
    IncomingSums sum_incoming(std::string_view set, ExactScale = {});
    FsMassSums fs_mass_total();
    FsCurvatureSums fs_curvature(float kappa_t);
    void set_sparse_list(std::string_view field, std::vector<std::uint64_t> global_cells, std::vector<std::byte> payload);
    std::vector<std::uint64_t> user_list_cells(std::string_view field) const;
    std::vector<ForceResult> forces(std::string_view set, std::span<const ForceBody> bodies);
    void run_record(std::string_view record);
    std::vector<RawState> raw_states();
    void restore(std::span<const RawState>);
    std::vector<HealthReport> check_health();
    std::size_t add_force_series(ForceSeries);
    std::vector<ForceResult> take_force_series(std::size_t id);
    void invalidate_derived();
    std::vector<ExchangeCounters> counters() const;
    std::uint64_t field_exchanges(std::string_view field) const;
    std::string describe() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend struct BlockGroupTestAccess;
};

}
