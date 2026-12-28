#include "m47_rig.hpp"

#include "backend/probe.hpp"
#include "model/gen_particles/particle_step.hpp"

using namespace turbolbm::test::m47;

namespace {

turbolbm::backend::Device& dev() { return device("m47_limits"); }

constexpr std::uint32_t kAccWords = turbolbm::model::kParticleAccWords;
constexpr std::uint32_t kStWords = 9;

}

TEST_CASE("F1 particle_finish gives the same 128-bit state for a launch of 1, 64 and 200 work items, bit for bit, 20 repetitions; control: a state that differs from the accumulators is detected") {
    turbolbm::backend::Device& d = dev();
    namespace be = turbolbm::backend;
    auto prog = d.build(std::string(be::portability_prologue()) + turbolbm::model::particle_step_harness_source(turbolbm::model::ParticleStepOptions{}), turbolbm::model::particle_step_harness_signatures(), be::BuildOptions{});
    be::Kernel& finish = prog->kernel("particle_finish");
    auto q = d.queue();
    auto acc = d.allocate(be::BufferDesc{4ull * kAccWords});
    auto st = d.allocate(be::BufferDesc{8ull * kStWords});
    std::mt19937_64 g(47401);
    std::uint32_t a0[kAccWords];
    for (std::uint32_t i = 0; i < kAccWords; ++i) a0[i] = static_cast<std::uint32_t>(g() % 40000000u);
    for (std::uint32_t c = 0; c < 3; ++c) a0[3 + 9 * c + 8] = static_cast<std::uint32_t>(0u - static_cast<std::uint32_t>(g() % 1000u));
    for (std::uint32_t i = 0; i < 3; ++i) a0[i] = static_cast<std::uint32_t>(g() % 100000u);
    a0[30] = a0[31] = 0u;
    std::uint64_t s0[kStWords];
    for (std::uint64_t& w : s0) w = g();
    auto run = [&](std::uint64_t global, std::uint32_t local, std::uint64_t* out, std::uint32_t* acc_after) {
        (void)q->write(*acc, 0, sizeof a0, a0);
        (void)q->write(*st, 0, sizeof s0, s0);
        q->finish();
        finish.set("acc", *acc);
        finish.set("st", *st);
        be::Launch l;
        l.dims = 1;
        l.global = {global, 1, 1};
        l.local = {local, 1, 1};
        (void)q->launch(finish, l);
        q->finish();
        (void)q->read(*st, 0, 8ull * kStWords, out);
        (void)q->read(*acc, 0, 4ull * kAccWords, acc_after);
        q->finish();
    };
    std::uint64_t ref[kStWords];
    std::uint32_t acc_ref[kAccWords];
    run(1, 1, ref, acc_ref);
    for (std::uint32_t i = 0; i < kAccWords; ++i) CHECK(acc_ref[i] == 0u);
    bool changed = false;
    for (std::uint32_t i = 0; i < kStWords; ++i) changed = changed || ref[i] != s0[i];
    CHECK(changed);
    for (std::uint32_t k = 0; k < 3; ++k) CHECK(ref[k] == s0[k] + a0[k]);
    const std::uint64_t sizes[] = {64, 200};
    for (int rep = 0; rep < 20; ++rep)
        for (const std::uint64_t n : sizes) {
            INFO("repetition " << rep << " global " << n);
            std::uint64_t got[kStWords];
            std::uint32_t acc_after[kAccWords];
            run(n, n == 64 ? 64u : 8u, got, acc_after);
            for (std::uint32_t i = 0; i < kStWords; ++i) CHECK(got[i] == ref[i]);
            for (std::uint32_t i = 0; i < kAccWords; ++i) CHECK(acc_after[i] == 0u);
        }
}

TEST_CASE("F2 capacity bound: a capacity above floor(2^24 / nodes) is refused at construction of the pass with a Configuration error naming the bound and the kernel; a capacity at the bound is accepted") {
    struct Case { InterpKernel k; std::uint32_t bound; };
    const Case cases[] = {{InterpKernel::phi4, 262144u}, {InterpKernel::phi4p, 262144u}, {InterpKernel::phi3, 621378u}, {InterpKernel::phi2, 2097152u}};
    for (const Case& c : cases) {
        INFO("kernel " << kernel_name(c.k) << " bound " << c.bound);
        {
            ParticleSet set(dev(), c.bound + 1);
            turbolbm::ErrorKind kind{};
            std::string text;
            try {
                ParticlePass pass(dev(), set, PassDomain{{8, 8, 8}, {true, true, true}}, c.k, Integrator::euler);
            } catch (const turbolbm::Error& e) {
                kind = e.kind();
                text = e.what();
            }
            REQUIRE_FALSE(text.empty());
            CHECK(kind == turbolbm::ErrorKind::Configuration);
            CHECK(contains(text, std::to_string(c.bound)));
            CHECK(contains(text, "phi" + std::string(c.k == InterpKernel::phi2 ? "2" : c.k == InterpKernel::phi3 ? "3" : "4")));
        }
        {
            ParticleSet set(dev(), c.bound);
            CHECK_NOTHROW(ParticlePass(dev(), set, PassDomain{{8, 8, 8}, {true, true, true}}, c.k, Integrator::euler));
        }
    }
}
