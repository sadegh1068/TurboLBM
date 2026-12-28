#include "m49_rig.hpp"

#include "sim/scheduler/graph.hpp"

using namespace turbolbm::test::m49;

namespace {

std::size_t exchange_records(const std::vector<sm::ScheduledPass>& passes) {
    std::size_t n = 0;
    for (const sm::ScheduledPass& p : passes) n += p.role == sm::PassRole::exchange ? 1u : 0u;
    return n;
}

}

TEST_CASE("particles, two-way coupling: the schedule has exactly 2 exchange points, E1 after the fused pass with the slots and the velocity, E2 between the particle pass and the gather; the plain-flow model has 1") {
    init_cache();
    Case c;
    c.box = {16, 16, 16};
    c.periodic = {true, true, true};
    c.kernel = 2;
    c.body_force = {0.0, 0.0, 0.0};
    const md::ModelConfig cfg = model_of(c);
    const sm::Schedule s = sm::make_schedule(sm::program_graph(registry(), cfg));
    const std::vector<sm::ScheduledPass>& passes = s.step_class(kStepClass).passes;
    CHECK(exchange_records(passes) == 2);

    std::ptrdiff_t fused = -1, e1 = -1, pstep = -1, e2 = -1, gather = -1;
    for (std::size_t i = 0; i < passes.size(); ++i) {
        const sm::ScheduledPass& p = passes[i];
        if (p.role == sm::PassRole::fused && fused < 0) fused = static_cast<std::ptrdiff_t>(i);
        if (p.kernel == "particle_step") pstep = static_cast<std::ptrdiff_t>(i);
        if (p.kernel == "spread_gather") gather = static_cast<std::ptrdiff_t>(i);
        if (p.role == sm::PassRole::exchange) (e1 < 0 ? e1 : e2) = static_cast<std::ptrdiff_t>(i);
    }
    REQUIRE(fused >= 0);
    REQUIRE(pstep >= 0);
    REQUIRE(gather >= 0);
    REQUIRE(e1 >= 0);
    REQUIRE(e2 >= 0);
    CHECK(fused < e1);
    CHECK(e1 < pstep);
    CHECK(pstep < e2);
    CHECK(e2 < gather);
    bool has_f = false, has_u = false;
    for (const sm::ExchangePart& part : passes[static_cast<std::size_t>(e1)].exchange) {
        has_f = has_f || (part.field == "f" && part.mode == md::HaloMode::ddf);
        has_u = has_u || part.field == "u";
    }
    CHECK(has_f);
    CHECK(has_u);

    md::ModelConfig plain = cfg;
    std::erase_if(plain.modules, [](const std::string& m) { return m == "particles" || m == "particles.two_way"; });
    for (const char* key : {"capacity", "kernel", "integrator"}) plain.params.erase(key);
    const sm::Schedule sp = sm::make_schedule(sm::program_graph(registry(), plain));
    CHECK(exchange_records(sp.step_class(kStepClass).passes) == 1);
}

TEST_CASE("particles executed: every block runs 2 exchange points per step (the points counter grows by 2 n in n steps), also in the steps where particles migrate and ghost copies are sent; 2 and 8 blocks") {
    init_cache();
    Case c;
    c.box = {16, 16, 16};
    c.periodic = {true, true, true};
    c.kernel = 1;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.05f;
    c.u_seed = 2001;
    c.u_mean = {0.1f, 0.0f, 0.0f};
    const std::vector<HP> ps = random_particles(2002, 80, {0.0, 0.0, 0.0}, {16.0, 16.0, 16.0}, 1e-3, 4);
    for (const Cuts& cuts : {Cuts{std::vector<std::uint32_t>{8}, {}, {}}, Cuts{std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{8}}}) {
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
        INFO(g->size() << " blocks");
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        const std::vector<sm::ExchangeCounters> a = g->counters();
        REQUIRE(a.size() == g->size());
        CrossTracker ct;
        ct.update(*g);
        g->run(20, kStepClass);
        ct.update(*g);
        CHECK(ct.crossings > 0);
        const std::vector<sm::ExchangeCounters> b = g->counters();
        for (std::size_t k = 0; k < g->size(); ++k) {
            CHECK(b[k].points - a[k].points == 40);
            CHECK(b[k].messages > a[k].messages);
            CHECK(b[k].bytes > a[k].bytes);
        }
        g->run(1, kStepClass);
        for (std::size_t k = 0; k < g->size(); ++k) CHECK(g->counters()[k].points - b[k].points == 2);
    }
}
