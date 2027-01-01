#include "sim/lagrangian/particle_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "model/gen_particles/particle_step.hpp"
#include "model/gen_particles/services.hpp"

namespace turbolbm::sim::lagrangian {

namespace be = turbolbm::backend;
using turbolbm::model::kParticleAccWords;
using turbolbm::model::kParticleGroup;
using turbolbm::model::kParticleHealthWords;

struct ParticlePass::Impl {
    be::Device& dev;
    ParticleSet& set;
    PassDomain domain;
    std::unique_ptr<be::Program> prog;
    std::unique_ptr<be::Buffer> health, fail, acc, u, cls;
    std::uint64_t cells;
    std::uint64_t steps = 0;
    bool have_fields = false;
    std::uint32_t block = 0;

    Impl(be::Device& d, ParticleSet& s, const PassDomain& dom, InterpKernel k, Integrator integ) : dev(d), set(s), domain(dom), cells(static_cast<std::uint64_t>(dom.shape[0]) * dom.shape[1] * dom.shape[2]) {
        for (int a = 0; a < 3; ++a)
            if (dom.shape[a] == 0) throw Error(ErrorKind::InvalidArgument, "EXT-8: the particle pass needs a domain of at least one cell per axis");
        turbolbm::model::ParticleStepOptions opt;
        opt.kernel = static_cast<int>(k);
        opt.adams_bashforth = integ == Integrator::adams_bashforth;
        prog = dev.build(std::string(be::portability_prologue()) + turbolbm::model::particle_step_harness_source(opt), turbolbm::model::particle_step_harness_signatures(), be::BuildOptions{});
        turbolbm::model::particle_check_capacity(opt.kernel, set.capacity());
        const std::uint32_t cap = set.capacity();
        health = dev.allocate(be::BufferDesc{4ull * kParticleHealthWords});
        fail = dev.allocate(be::BufferDesc{24ull * cap});
        acc = dev.allocate(be::BufferDesc{4ull * kParticleAccWords});
        const std::uint32_t h[kParticleHealthWords] = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u, 0u, 0u, 0u};
        const std::uint32_t zero[kParticleAccWords] = {};
        be::Queue& q = set.pass_view().queue;
        (void)q.write(*health, 0, sizeof h, h);
        (void)q.write(*acc, 0, sizeof zero, zero);
        q.finish();
    }
};

ParticlePass::ParticlePass(be::Device& device, ParticleSet& set, const PassDomain& domain, InterpKernel kernel, Integrator integrator) : p_(std::make_unique<Impl>(device, set, domain, kernel, integrator)) {}
ParticlePass::~ParticlePass() = default;

void ParticlePass::set_fields(std::span<const float> u, std::span<const CellClass> classes) {
    Impl& s = *p_;
    if (u.size() != 3 * s.cells || classes.size() != s.cells)
        throw Error(ErrorKind::InvalidArgument, "EXT-8: the frozen field of the particle pass holds " + std::to_string(3 * s.cells) + " velocity values and " + std::to_string(s.cells) + " cell classes, got " + std::to_string(u.size()) +
                                                    " and " + std::to_string(classes.size()));
    if (!s.u) {
        s.u = s.dev.allocate(be::BufferDesc{4ull * 3 * s.cells});
        s.cls = s.dev.allocate(be::BufferDesc{s.cells});
    }
    be::Queue& q = s.set.pass_view().queue;
    (void)q.write(*s.u, 0, 4ull * 3 * s.cells, u.data());
    (void)q.write(*s.cls, 0, s.cells, classes.data());
    q.finish();
    s.have_fields = true;
}

void ParticlePass::step() {
    Impl& s = *p_;
    if (!s.have_fields) throw Error(ErrorKind::Internal, "EXT-8: ParticlePass::step before set_fields");
    const ParticleSet::PassView view = s.set.pass_view();
    if (view.owned > 0) {
        be::Kernel& k = s.prog->kernel("particle_step");
        k.set("pb", view.arrays);
        k.set("cap", view.capacity);
        k.set("nown", view.owned);
        k.set("step_number", s.steps);
        k.set("L0", static_cast<std::int32_t>(s.domain.shape[0]));
        k.set("L1", static_cast<std::int32_t>(s.domain.shape[1]));
        k.set("L2", static_cast<std::int32_t>(s.domain.shape[2]));
        k.set("pmask", static_cast<std::uint32_t>((s.domain.periodic[0] ? 1u : 0u) | (s.domain.periodic[1] ? 2u : 0u) | (s.domain.periodic[2] ? 4u : 0u)));
        k.set("health", *s.health);
        k.set("fail", *s.fail);
        k.set("acc", *s.acc);
        k.set("gu", *s.u);
        k.set("gcls", *s.cls);
        k.set("ncell", static_cast<std::uint32_t>(s.cells));
        be::Launch l;
        l.dims = 1;
        const std::uint64_t groups = (static_cast<std::uint64_t>(view.owned) + kParticleGroup - 1) / kParticleGroup;
        l.global = {groups * kParticleGroup, 1, 1};
        l.local = {kParticleGroup, 1, 1};
        (void)view.queue.launch(k, l);
        be::Kernel& w = s.prog->kernel("particle_lost");
        w.set("pb", view.arrays);
        w.set("cap", view.capacity);
        w.set("nown", view.owned);
        w.set("L0", static_cast<std::int32_t>(s.domain.shape[0]));
        w.set("L1", static_cast<std::int32_t>(s.domain.shape[1]));
        w.set("L2", static_cast<std::int32_t>(s.domain.shape[2]));
        w.set("pmask", static_cast<std::uint32_t>((s.domain.periodic[0] ? 1u : 0u) | (s.domain.periodic[1] ? 2u : 0u) | (s.domain.periodic[2] ? 4u : 0u)));
        w.set("health", *s.health);
        w.set("acc", *s.acc);
        w.set("gcls", *s.cls);
        w.set("ncell", static_cast<std::uint32_t>(s.cells));
        (void)view.queue.launch(w, l);
        be::Kernel& f = s.prog->kernel("particle_finish");
        f.set("acc", *s.acc);
        f.set("st", view.state);
        (void)view.queue.launch(f, be::Launch{});
    }
    ++s.steps;
}

std::uint64_t ParticlePass::steps_done() const { return p_->steps; }

void ParticlePass::check_health() {
    Impl& s = *p_;
    be::Queue& q = s.set.pass_view().queue;
    std::uint32_t h[4] = {};
    q.read(*s.health, 0, sizeof h, h).wait();
    if (h[3] != 0u) throw Error(ErrorKind::Numerical, "ARCH-33: a lost-force contribution of the particle pass has a magnitude above the bound 1 of the exact reduction (scale 62) or is not finite; the sums are not exact");
    if (h[0] == 0u) return;
    std::uint32_t rec[6] = {};
    q.read(*s.fail, 24ull * h[2], sizeof rec, rec).wait();
    float d;
    std::memcpy(&d, &rec[1], 4);
    const std::uint64_t id = static_cast<std::uint64_t>(rec[2]) | (static_cast<std::uint64_t>(rec[3]) << 32);
    char moved[40];
    std::snprintf(moved, sizeof moved, "%.9g", static_cast<double>(d));
    const std::uint64_t step = static_cast<std::uint64_t>(rec[4]) | (static_cast<std::uint64_t>(rec[5]) << 32);
    const std::string axis(1, "xyz"[std::min<std::uint32_t>(rec[0], 2)]);
    throw Error(ErrorKind::Numerical, "ARCH-30: particle " + std::to_string(id) + " moved " + moved + " cells on axis " + axis + " in the pass with step number " + std::to_string(step) + " (block " + std::to_string(s.block) + "); EXT-32 allows less than 1");
}

}
