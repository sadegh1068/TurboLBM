#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "backend/backend.hpp"
#include "base/exact_sum.hpp"

namespace turbolbm::sim::lagrangian {

struct ParticleRecord {
    std::uint64_t id;
    std::array<std::int32_t, 3> index;
    std::array<float, 3> offset;
    std::uint8_t active, kind;
    std::array<float, 3> force;
    std::array<float, 3> u_prev;
    std::uint8_t u_prev_valid;
};

struct GhostRecord {
    std::uint64_t id;
    std::array<std::int32_t, 3> index;
    std::array<float, 3> offset;
    std::array<float, 3> force;
};

struct ParticleState {
    std::uint64_t next_id = 0;
    std::array<std::uint64_t, 3> lost_count{};
    std::array<Fixed128, 3> lost_force{};
};

struct ParticleImage {
    std::vector<ParticleRecord> owned;
    ParticleState state;
    bool allow_unsorted_owned = false;
};

struct BinGrid {
    std::array<std::int32_t, 3> lo;
    std::array<std::uint32_t, 3> extent;
    std::array<std::int32_t, 3> domain{};
    std::array<bool, 3> periodic{};
};

struct BinOptions {
    bool sort_by_id = true;
    bool highest_storage_cell_only = false;
};

struct Bins {
    std::vector<std::uint32_t> start;
    std::vector<std::uint64_t> ids;
};

struct E2Geometry {
    std::array<std::int32_t, 3> domain{};
    std::array<bool, 3> periodic{};
    std::array<std::uint32_t, 3> blocks{1, 1, 1};
    std::array<std::vector<std::int32_t>, 3> starts;
    std::uint32_t self = 0;
    std::int32_t reach_lo = 0, reach_hi = 0;
    bool ghosts = false;
    bool ghosts_before_advection = false;
};
struct E2Counts {
    std::uint32_t kept = 0, inactive = 0;
    std::vector<std::uint32_t> migrate, ghost;
};
struct E2Records {
    std::vector<std::vector<ParticleRecord>> migrate;
    std::vector<std::vector<GhostRecord>> ghost;
};

struct SampleSpec {
    bool kind = false, force = false, u_prev = false;
};
struct SampledStep {
    std::uint64_t step = 0;
    std::vector<ParticleRecord> owned;
};

class ParticlePass;
class SpreadGather;
class ParticleRuntime;

class ParticleSet {
public:
    ParticleSet(backend::Device&, std::uint32_t capacity);
    ParticleSet(backend::Device&, std::uint32_t capacity, backend::Queue&);
    ~ParticleSet();
    ParticleSet(const ParticleSet&) = delete;
    ParticleSet& operator=(const ParticleSet&) = delete;

    std::vector<std::uint64_t> create(std::span<const ParticleRecord>);
    void add(std::span<const ParticleRecord>);
    void merge_arrivals(std::span<const ParticleRecord> arrivals, std::span<const GhostRecord> ghosts);
    void set_active(std::span<const std::uint64_t> ids, bool active);
    void set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces);
    std::uint32_t compact();
    E2Counts e2_count(const E2Geometry&);
    E2Records e2_extract(const E2Counts&);
    void keep_positions();
    backend::Event e2_single();
    void bin(const BinGrid&, BinOptions = {});
    Bins read_bins() const;

    struct RenderView {
        backend::Buffer& arrays;
        std::uint32_t owned_bound, capacity;
    };
    RenderView render_view() const;
    std::uint32_t owned_count() const;
    std::uint32_t ghost_count() const;
    std::uint32_t capacity() const;
    std::vector<ParticleRecord> read_owned() const;
    std::vector<ParticleRecord> read_slots() const;
    std::vector<GhostRecord> read_ghosts() const;
    std::array<std::uint64_t, 3> counters() const;
    ParticleState state() const;
    void set_read_guard(std::function<void()> guard);
    void set_state(const ParticleState&);
    ParticleImage checkpoint_image() const;
    static std::uint64_t sample_buffer_bytes(std::uint32_t capacity, std::uint32_t slots, SampleSpec spec);
    std::size_t sample_open(std::uint32_t slots, SampleSpec spec);
    void sample_take(std::size_t sampler, std::uint64_t step);
    std::uint32_t sample_pending(std::size_t sampler) const;
    std::vector<SampledStep> sample_flush(std::size_t sampler);
    void restore(const ParticleImage&);

private:
    friend class ParticlePass;
    friend class SpreadGather;
    friend class ParticleRuntime;
    struct PassView {
        backend::Queue& queue;
        backend::Buffer& arrays;
        backend::Buffer& state;
        std::uint32_t capacity, owned;
        bool carries_force;
    };
    PassView pass_view();
    bool spreads_force() const;
    struct GatherView {
        backend::Queue& queue;
        backend::Buffer& arrays;
        backend::Buffer& bin_start;
        backend::Buffer& bin_slots;
        std::uint32_t capacity, owned;
    };
    GatherView gather_view();
    void compact_device();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

std::vector<std::uint8_t> serialise(const ParticleImage&);
ParticleImage deserialise(std::span<const std::uint8_t>);
ParticleImage merge_images(std::span<const ParticleImage>);

}
