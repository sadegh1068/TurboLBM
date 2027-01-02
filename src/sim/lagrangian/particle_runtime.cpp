#include "sim/lagrangian/particle_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "model/gen_particles/particle_step.hpp"
#include "model/gen_particles/services.hpp"
#include "model/gen_particles/spread_gather.hpp"

namespace turbolbm::sim::lagrangian {

namespace be = turbolbm::backend;
using turbolbm::model::kParticleAccWords;
using turbolbm::model::kParticleGroup;
using turbolbm::model::kParticleHealthWords;

struct ParticleRuntime::Impl {
    be::Device& dev;
    be::Queue& queue;
    be::Program& program;
    ParticleRuntimeConfig cfg;
    ParticleSet particles;
    std::unique_ptr<be::Buffer> health, fail, acc;
    std::uint64_t cells;
    be::Event last_event;            // of the last pass that was started: a pass that is left out returns it, because it can be the last of a step, on which the host waits
    bool stored_force_zero = false;  // force_spread is known to be zero in every cell

    Impl(be::Device& d, be::Queue& q, be::Program& p, const ParticleRuntimeConfig& c)
        : dev(d), queue(q), program(p), cfg(c), particles(d, c.capacity, q), cells(static_cast<std::uint64_t>(c.shape[0]) * c.shape[1] * c.shape[2]) {
        for (int a = 0; a < 3; ++a) {
            if (cfg.shape[a] == 0) throw Error(ErrorKind::InvalidArgument, "EXT-8: the particle passes need a domain of at least one cell per axis");
            if (cfg.domain[a] == 0) cfg.domain[a] = cfg.shape[a];
        }
        if (cells >= 0xffffffffull) throw Error(ErrorKind::Configuration, "EXT-33: the spreading gather has " + std::to_string(cells) + " cells, more than 2^32 - 1");
        turbolbm::model::particle_check_capacity(cfg.kernel, cfg.capacity);
        health = dev.allocate(be::BufferDesc{4ull * kParticleHealthWords});
        fail = dev.allocate(be::BufferDesc{24ull * cfg.capacity});
        acc = dev.allocate(be::BufferDesc{4ull * kParticleAccWords});
        const std::uint32_t zero[kParticleAccWords] = {};
        (void)queue.write(*acc, 0, sizeof zero, zero);
        queue.finish();
        clear_health();
        const std::uint32_t pmask = static_cast<std::uint32_t>((cfg.periodic[0] ? 1u : 0u) | (cfg.periodic[1] ? 2u : 0u) | (cfg.periodic[2] ? 4u : 0u));
        const std::int32_t L[3] = {static_cast<std::int32_t>(cfg.domain[0]), static_cast<std::int32_t>(cfg.domain[1]), static_cast<std::int32_t>(cfg.domain[2])};
        {
            be::Kernel& k = program.kernel("particle_step");
            k.set("cap", cfg.capacity);
            k.set("L0", L[0]);
            k.set("L1", L[1]);
            k.set("L2", L[2]);
            k.set("pmask", pmask);
            k.set("health", *health);
            k.set("fail", *fail);
            k.set("acc", *acc);
            const char* const on[3] = {"ps_ox", "ps_oy", "ps_oz"};
            for (int a = 0; a < 3; ++a) k.set(on[a], cfg.origin[a]);
        }
        program.kernel("particle_finish").set("acc", *acc);
        {
            be::Kernel& k = program.kernel("particle_lost");
            k.set("cap", cfg.capacity);
            k.set("L0", L[0]);
            k.set("L1", L[1]);
            k.set("L2", L[2]);
            k.set("pmask", pmask);
            k.set("health", *health);
            k.set("acc", *acc);
            const char* const on[3] = {"ps_ox", "ps_oy", "ps_oz"};
            for (int a = 0; a < 3; ++a) k.set(on[a], cfg.origin[a]);
        }
        if (cfg.scatter) {
            be::Kernel& k = program.kernel("spread_scatter");
            k.set("cap", cfg.capacity);
            k.set("L0", L[0]);
            k.set("L1", L[1]);
            k.set("L2", L[2]);
            k.set("pmask", pmask);
            const char* const on[3] = {"ps_ox", "ps_oy", "ps_oz"};
            for (int a = 0; a < 3; ++a) k.set(on[a], cfg.origin[a]);
        }
        if (cfg.gather) {
            be::Kernel& k = program.kernel("spread_gather");
            k.set("cap", cfg.capacity);
            k.set("L0", static_cast<std::int32_t>(cfg.shape[0]));
            k.set("L1", static_cast<std::int32_t>(cfg.shape[1]));
            k.set("L2", static_cast<std::int32_t>(cfg.shape[2]));
            k.set("pmask", pmask);
            k.set("olo", static_cast<std::int32_t>(turbolbm::model::spread_gather_offset_lo(cfg.kernel)));
            k.set("ohi", static_cast<std::int32_t>(turbolbm::model::spread_gather_offset_hi(cfg.kernel)));
            k.set("rev", std::uint32_t{0});
            k.set("ncell", static_cast<std::uint32_t>(cells));
            const char* const gn[3] = {"gs_gx", "gs_gy", "gs_gz"};
            const char* const on[3] = {"gs_ox", "gs_oy", "gs_oz"};
            for (int a = 0; a < 3; ++a) {
                k.set(gn[a], L[a]);
                k.set(on[a], cfg.origin[a]);
            }
        }
    }

    void clear_health() {
        const std::uint32_t h[kParticleHealthWords] = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 0u, 0u};
        (void)queue.write(*health, 0, sizeof h, h);
        queue.finish();
    }

    be::Launch items(std::uint64_t n) const {
        be::Launch l;
        l.dims = 1;
        l.global = {std::max<std::uint64_t>((n + kParticleGroup - 1) / kParticleGroup, 1) * kParticleGroup, 1, 1};
        l.local = {kParticleGroup, 1, 1};
        return l;
    }
};

ParticleRuntime::ParticleRuntime(be::Device& device, be::Queue& queue, be::Program& program, const ParticleRuntimeConfig& config) : p_(std::make_unique<Impl>(device, queue, program, config)) {}
ParticleRuntime::~ParticleRuntime() = default;

ParticleSet& ParticleRuntime::set() { return p_->particles; }

LagPass ParticleRuntime::pass_of(const std::string& name) {
    if (name == "particle_step") return LagPass::particle_step;
    if (name == "particle_lost") return LagPass::particle_lost;
    if (name == "particle_finish") return LagPass::particle_finish;
    if (name == "spread_gather") return LagPass::spread_gather;
    if (name == "spread_scatter") return LagPass::spread_scatter;
    return LagPass::none;
}

be::Event ParticleRuntime::launch(LagPass which, be::Kernel& kernel) {
    Impl& s = *p_;
    switch (which) {
        case LagPass::particle_step: {
            if (s.cfg.ghosts_before_advection) s.particles.keep_positions();
            const ParticleSet::PassView view = s.particles.pass_view();
            kernel.set("pb", view.arrays);
            kernel.set("nown", view.owned);
            return s.last_event = view.queue.launch(kernel, s.items(view.owned));
        }
        case LagPass::particle_finish: {
            const ParticleSet::PassView view = s.particles.pass_view();
            kernel.set("st", view.state);
            return view.queue.launch(kernel, be::Launch{});
        }
        case LagPass::spread_gather: {
            const bool force = s.particles.spreads_force();
            if (!force && s.stored_force_zero) return s.last_event;
            BinGrid grid;
            for (int a = 0; a < 3; ++a) {
                grid.lo[a] = s.cfg.origin[a] - static_cast<std::int32_t>(s.cfg.pad[a]);
                grid.extent[a] = s.cfg.shape[a] + 2 * s.cfg.pad[a];
                grid.domain[a] = static_cast<std::int32_t>(s.cfg.domain[a]);
            }
            grid.periodic = s.cfg.periodic;
            BinOptions bo;
            bo.highest_storage_cell_only = s.cfg.bin_highest_storage_cell_only;
            s.particles.bin(grid, bo);
            const ParticleSet::GatherView view = s.particles.gather_view();
            kernel.set("pb", view.arrays);
            kernel.set("bstart", view.bin_start);
            kernel.set("bslots", view.bin_slots);
            kernel.set("nown", view.owned);
            s.last_event = view.queue.launch(kernel, s.items(s.cells));
            s.stored_force_zero = !force;
            return s.last_event;
        }
        case LagPass::particle_lost:
        case LagPass::spread_scatter: {
            const ParticleSet::PassView view = s.particles.pass_view();
            if (which == LagPass::particle_lost && !view.carries_force) return s.last_event;
            kernel.set("pb", view.arrays);
            kernel.set("nown", view.owned);
            return s.last_event = view.queue.launch(kernel, s.items(view.owned));
        }
        case LagPass::exchange:
        case LagPass::none: break;
    }
    throw Error(ErrorKind::Internal, "EXT-41: ParticleRuntime::launch for a kernel that is not a particle pass");
}

backend::Event ParticleRuntime::exchange_single() { return p_->last_event = p_->particles.e2_single(); }

void ParticleRuntime::stored_force_written(bool zeros) { p_->stored_force_zero = zeros; }

void ParticleRuntime::check_health() {
    Impl& s = *p_;
    std::uint32_t h[4] = {};
    s.queue.read(*s.health, 0, sizeof h, h).wait();
    raise_health(h);
}

void ParticleRuntime::clear_health() { p_->clear_health(); }

void ParticleRuntime::copy_health(be::Buffer& dst, std::uint64_t dst_offset) { (void)p_->queue.copy(*p_->health, 0, dst, dst_offset, health_bytes()); }

void ParticleRuntime::raise_health(const std::uint32_t* h) {
    Impl& s = *p_;
    if (h[3] != 0u) throw Error(ErrorKind::Numerical, "ARCH-33: a lost-force contribution of the particle pass has a magnitude above the bound 1 of the exact reduction (scale 62) or is not finite; the sums are not exact (block " + std::to_string(s.cfg.block) + ")");
    if (h[0] == 0u) return;
    std::uint32_t rec[6] = {};
    s.queue.read(*s.fail, 24ull * h[2], sizeof rec, rec).wait();
    float d;
    std::memcpy(&d, &rec[1], 4);
    const std::uint64_t id = static_cast<std::uint64_t>(rec[2]) | (static_cast<std::uint64_t>(rec[3]) << 32);
    char moved[40];
    std::snprintf(moved, sizeof moved, "%.9g", static_cast<double>(d));
    const std::uint64_t step = static_cast<std::uint64_t>(rec[4]) | (static_cast<std::uint64_t>(rec[5]) << 32);
    if (rec[0] >= 4u)
        throw Error(ErrorKind::Numerical, "ARCH-30: particle " + std::to_string(id) + " moved " + moved + " cells on axis " + std::string(1, "xyz"[std::min<std::uint32_t>(rec[0] - 4u, 2)]) + " in the pass with step number " + std::to_string(step) +
                                              " and crossed the edge of block " + std::to_string(s.cfg.block) + "; with several blocks and the kernel phi2 such a particle may move at most half a cell per step. Use the kernel phi3, a lower speed or one block");
    const std::string axis(1, "xyz"[std::min<std::uint32_t>(rec[0], 2)]);
    throw Error(ErrorKind::Numerical, "ARCH-30: particle " + std::to_string(id) + " moved " + moved + " cells on axis " + axis + " in the pass with step number " + std::to_string(step) + " (block " + std::to_string(s.cfg.block) + "); EXT-32 allows less than 1");
}

void ParticleRuntime::set_periodic(const std::array<bool, 3>& periodic) {
    Impl& s = *p_;
    s.cfg.periodic = periodic;
    const std::uint32_t pmask = static_cast<std::uint32_t>((periodic[0] ? 1u : 0u) | (periodic[1] ? 2u : 0u) | (periodic[2] ? 4u : 0u));
    s.program.kernel("particle_step").set("pmask", pmask);
    s.program.kernel("particle_lost").set("pmask", pmask);
    if (s.cfg.gather) s.program.kernel("spread_gather").set("pmask", pmask);
    if (s.cfg.scatter) s.program.kernel("spread_scatter").set("pmask", pmask);
}

}
