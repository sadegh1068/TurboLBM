#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "render/core/inputs.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/consumers.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/fields.hpp"
#include "sim/core/force_series.hpp"
#include "sim/core/stability.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::api {

struct DeviceUse {
    backend::DeviceInfo info;
    std::vector<std::uint32_t> blocks;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual void upload_initial(std::string_view field, std::span<const std::byte> global) = 0;
    virtual void setup() = 0;
    virtual void set_fs_user_types() = 0;
    virtual void run(std::uint64_t n) = 0;
    virtual void finish() = 0;
    virtual std::uint64_t step() const = 0;
    virtual std::uint64_t known_step() const = 0;   // step(); after a failure, when step() refuses, the last step that surely ended
    virtual bool started() const = 0;
    virtual HostArray host(std::string_view field) = 0;
    virtual void upload(std::string_view field, const HostArray& base, const HostArray& edited) = 0;
    virtual std::size_t add_consumer(Consumer) = 0;
    virtual void remove_consumer(std::size_t) = 0;
    virtual ForceResult force(const ForceBody&) = 0;
    virtual std::size_t add_force_series(ForceSeries) = 0;
    virtual std::vector<ForceResult> take_force_series(std::size_t) = 0;
    virtual void require_healthy() = 0;
    virtual std::optional<HealthReport> health_failure() const = 0;
    virtual void set_parameter(std::string_view, std::vector<double>) = 0;
    virtual void set_parameter_table(std::string_view, ParamTable) = 0;
    virtual void set_sparse_list(std::string_view field, std::vector<std::uint64_t> global_cells, std::vector<std::byte> payload) = 0;
    virtual std::vector<std::uint64_t> user_list_cells(std::string_view field) const = 0;
    virtual std::vector<std::byte> sparse_payload(std::string_view field) = 0;
    virtual void move_body(std::uint32_t body, std::span<const std::uint64_t> global_cells, std::span<const std::uint32_t> words) = 0;
    struct PreparedEngineMove {
        virtual ~PreparedEngineMove() = default;
    };
    virtual std::unique_ptr<PreparedEngineMove> prepare_move(std::uint32_t body, std::span<const std::uint64_t> global_cells, std::span<const std::uint32_t> words) = 0;
    virtual void commit_move(std::unique_ptr<PreparedEngineMove> prepared) = 0;
    virtual void set_force_point(std::size_t series, std::size_t body, const std::array<double, 3>& R) = 0;
    virtual void sample_frame() = 0;
    virtual std::uint64_t empty_activation_count() const = 0;
    virtual std::vector<RawState> raw_states() = 0;
    virtual void restore(std::span<const RawState>) = 0;
    virtual std::vector<RawState> repartition(const ckpt::Loaded&) = 0;
    virtual std::vector<ckpt::BlockPlace> partition() const = 0;
    virtual std::vector<Warning> warnings() const = 0;
    virtual std::string describe() const = 0;
    virtual const model::FieldRegistry& registry() const = 0;
    virtual const model::CelltypeLayout& celltypes() const = 0;
    virtual const model::ModelConfig& config() const = 0;
    virtual std::string storage_line() const = 0;
    virtual std::vector<DeviceUse> device_infos() const = 0;
    virtual bool has_particles() const = 0;
    virtual std::vector<std::uint64_t> particle_create(std::vector<lagrangian::ParticleRecord> records) = 0;
    virtual lagrangian::ParticleImage particle_image() = 0;
    virtual void particle_set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces) = 0;
    virtual std::size_t particle_sampler_open(std::uint32_t slots, lagrangian::SampleSpec) = 0;
    virtual void particle_sample(std::size_t sampler, std::uint64_t step) = 0;
    virtual std::uint32_t particle_pending(std::size_t sampler) const = 0;
    virtual std::vector<lagrangian::SampledStep> particle_sample_flush(std::size_t sampler) = 0;
    virtual std::uint32_t particle_capacity() const = 0;
    virtual bool bring_current(std::string_view field) = 0;
    virtual FsMassSums fs_mass_total() = 0;
    virtual FsCurvatureSums fs_curvature(float kappa_t) = 0;
    virtual std::size_t block_count() const = 0;
    virtual render::BlockInputs render_block(std::size_t b, const std::vector<std::string>& fields = {}) = 0;
};

std::unique_ptr<Engine> make_single_engine(backend::Device&, const model::ModuleRegistry&, model::ModelConfig, DriverOptions);
std::unique_ptr<Engine> make_engine(const std::array<std::uint32_t, 3>& blocks, const std::array<bool, 3>& periodic, std::span<backend::Device* const> devices, const model::ModuleRegistry&, model::ModelConfig, DriverOptions);
std::unique_ptr<Engine> make_group_engine(std::span<backend::Device* const>, const model::ModuleRegistry&, BlockGroupConfig);

}
