// The spreading of the particle forces is left out as long as no particle carries a force. Reference: the same particles with a force of zero, for which it always runs.
#include "m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

const Cuts kOne{}, kTwo{std::vector<std::uint32_t>{12}, {}, {}};

Case flow_case() {
    Case c;
    c.box = {24, 12, 14};
    c.capacity = 1024;
    c.kernel = 1;
    c.u_amp = 0.01f;
    c.u_seed = 5;
    c.u_mean = {0.04f, 0.0f, 0.0f};
    return c;
}

std::vector<HP> tracers(const Case& c, std::size_t n, bool zero_force) {
    std::vector<HP> v = random_particles(11, n, {0.1, 0.1, 1.0}, {c.box[0] - 0.1, c.box[1] - 0.1, c.box[2] - 2.0}, 1e-3);
    for (HP& p : v) p.force_carrying = zero_force, p.F = {0.0f, 0.0f, 0.0f};
    return v;
}

std::vector<HP> with_force(const Case& c, std::size_t n, std::uint64_t first_id) {
    std::vector<HP> v = random_particles(12, n, {0.1, 0.1, 1.0}, {c.box[0] - 0.1, c.box[1] - 0.1, c.box[2] - 2.0}, 2e-3);
    for (HP& p : v) p.id += first_id;
    return v;
}

std::unique_ptr<sm::BlockGroup> start(const Case& c, const Cuts& cuts, const std::vector<HP>& particles) {
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, particles);
    return g;
}

void run(sm::BlockGroup& g, std::uint64_t steps) {
    for (std::uint64_t i = 0; i < steps; ++i) g.run(1, kStepClass);
}

std::size_t nonzero(const std::vector<float>& v) {
    return static_cast<std::size_t>(std::count_if(v.begin(), v.end(), [](float x) { return std::bit_cast<std::uint32_t>(x) != 0u; }));
}

// The kind is the only thing in which tracers may differ from particles with a force of zero.
Snapshot state_of(sm::BlockGroup& g) {
    Snapshot s = snapshot(g);
    for (ParticleRecord& r : s.image.owned)
        if (r.force == std::array<float, 3>{}) r.kind = 0;
    return s;
}

void check_same(sm::BlockGroup& a, sm::BlockGroup& b) {
    const Diff d = diff(state_of(a), state_of(b));
    INFO(describe(d));
    CHECK(d.total() == 0);
}

template <class F>
void on_one_and_two_blocks(const F& f) {
    init_cache();
    for (const Cuts& cuts : {kOne, kTwo}) {
        INFO((cuts[0].empty() ? "one block" : "two blocks"));
        f(cuts);
    }
}

}

TEST_CASE("spreading left out: tracers alone, the same bits as with the spreading") {
    on_one_and_two_blocks([](const Cuts& cuts) {
        const Case c = flow_case();
        const auto a = start(c, cuts, tracers(c, 200, false)), b = start(c, cuts, tracers(c, 200, true));
        run(*a, 30);
        run(*b, 30);
        check_same(*a, *b);
        CHECK(nonzero(snapshot(*a).force_spread) == 0);
    });
}

TEST_CASE("spreading left out: particles with a force that join tracers during the run act from the same step on") {
    on_one_and_two_blocks([](const Cuts& cuts) {
        const Case c = flow_case();
        const auto a = start(c, cuts, tracers(c, 200, false)), b = start(c, cuts, tracers(c, 200, true));
        for (const auto& g : {a.get(), b.get()}) {
            run(*g, 10);
            seed_particles(*g, c, with_force(c, 100, 200));
        }
        for (const std::uint64_t steps : {1, 1, 20}) {
            run(*a, steps);
            run(*b, steps);
            CHECK(nonzero(snapshot(*a).force_spread) > 0);
            check_same(*a, *b);
        }
    });
}

TEST_CASE("spreading left out: after a restart with a stored force and tracers only, the force acts in one step and is zero after it") {
    init_cache();
    const Case c = flow_case();
    const auto g = start(c, kTwo, with_force(c, 200, 0));
    run(*g, 10);
    const ck::Loaded saved = checkpoint_files(*g, c, "spread_tracers");
    on_one_and_two_blocks([&](const Cuts& cuts) {
        std::vector<std::unique_ptr<sm::BlockGroup>> v;
        for (const bool zero_force : {false, true}) {
            ck::Loaded l = saved;
            for (sm::RawState& s : l.states)
                for (ParticleRecord& r : s.particles->owned) r.kind = zero_force ? 1 : 0, r.force = {0.0f, 0.0f, 0.0f};
            v.push_back(make_group(c, cuts));
            restore_from(*v.back(), l);
            CHECK(nonzero(snapshot(*v.back()).force_spread) > 0);
        }
        for (const std::uint64_t steps : {1, 1, 15}) {
            run(*v[0], steps);
            run(*v[1], steps);
            CHECK(nonzero(snapshot(*v[0]).force_spread) == 0);
            check_same(*v[0], *v[1]);
        }
    });
}

TEST_CASE("spreading left out: a force written by the host acts in one step and is zero after it") {
    on_one_and_two_blocks([](const Cuts& cuts) {
        const Case c = flow_case();
        const auto a = start(c, cuts, tracers(c, 200, false)), b = start(c, cuts, tracers(c, 200, true)), plain = start(c, cuts, tracers(c, 200, false));
        const std::vector<float> force(3 * c.cells(), 1e-4f);
        for (const auto& g : {a.get(), b.get()}) {
            run(*g, 5);
            g->write_field("force_spread", turbolbm_m09b::bytes_of(force));
        }
        run(*plain, 5);
        for (const std::uint64_t steps : {1, 1, 15}) {
            for (const auto& g : {a.get(), b.get(), plain.get()}) run(*g, steps);
            CHECK(nonzero(snapshot(*a).force_spread) == 0);
            check_same(*a, *b);
            CHECK(differing_bytes(snapshot(*a).f, snapshot(*plain).f) > 0);
        }
    });
}

TEST_CASE("spreading left out: a block that is reached only by copies of particles from its neighbour still gets their force") {
    init_cache();
    Case c = flow_case();
    c.u_amp = 0.0f;
    c.u_mean = {0.0f, 0.0f, 0.0f};
    c.body_force = {0.0, 0.0, 0.0};
    std::vector<HP> at_edge = random_particles(13, 60, {11.55, 1.0, 2.0}, {11.9, 11.0, 11.0}, 1e-4);
    const auto one = start(c, kOne, {}), two = start(c, kTwo, {});
    for (const auto& g : {one.get(), two.get()}) {
        run(*g, 3);
        seed_particles(*g, c, at_edge);
    }
    for (const std::uint64_t steps : {1, 1, 10}) {
        run(*one, steps);
        run(*two, steps);
        CHECK(two->driver(1).particle_set().owned_count() == 0);
        CHECK(two->driver(1).particle_set().ghost_count() > 0);
        CHECK(nonzero(turbolbm_m09b::floats_of(two->driver(1).read_field("force_spread"))) > 0);
        check_same(*one, *two);
    }
}
