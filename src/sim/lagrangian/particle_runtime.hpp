#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "backend/backend.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::lagrangian {

enum class LagPass : std::uint8_t { none = 0, particle_step, particle_finish, spread_gather, exchange, spread_scatter, particle_lost };

struct ParticleRuntimeConfig {
    std::array<std::uint32_t, 3> shape{};
    std::array<std::uint32_t, 3> domain{};
    std::array<std::int32_t, 3> origin{};
    std::array<std::uint32_t, 3> pad{};
    std::uint32_t block = 0;
    bool ghosts_before_advection = false;
    bool bin_highest_storage_cell_only = false;
    std::array<bool, 3> periodic{};
    std::uint32_t capacity = 0;
    int kernel = 0;
    bool gather = false;
    bool scatter = false;
};

class ParticleRuntime {
public:
    ParticleRuntime(backend::Device& device, backend::Queue& queue, backend::Program& program, const ParticleRuntimeConfig& config);
    ~ParticleRuntime();
    ParticleRuntime(const ParticleRuntime&) = delete;
    ParticleRuntime& operator=(const ParticleRuntime&) = delete;

    ParticleSet& set();

    static LagPass pass_of(const std::string& kernel_name);

    backend::Event launch(LagPass which, backend::Kernel& kernel);
    backend::Event exchange_single();

    void check_health();

    static constexpr std::uint64_t health_bytes() { return 16; }
    void copy_health(backend::Buffer& dst, std::uint64_t dst_offset);
    void raise_health(const std::uint32_t* h);
    void clear_health();

    /* force_spread was written by something else than the spreading pass: with zeros, or with values that the next spreading has to replace. */
    void stored_force_written(bool zeros);

    void set_periodic(const std::array<bool, 3>& periodic);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}
