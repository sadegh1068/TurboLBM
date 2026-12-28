#include "m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

Case val4_case(int kernel, int integrator, sm::ExchangeFault fault = sm::ExchangeFault::none) {
    Case c;
    c.box = {24, 16, 18};
    c.periodic = {true, true, false};
    c.kernel = kernel;
    c.integrator = integrator;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.01f;
    c.u_seed = 4101;
    c.u_mean = {0.04f, 0.0f, 0.0f};
    c.u_edit = [](std::vector<float>& u, const Case& cc) {
        const std::size_t N = cc.cells();
        for (std::uint32_t z = 0; z < cc.box[2]; ++z)
            for (std::uint32_t y = 0; y < cc.box[1]; ++y)
                for (std::uint32_t x = 0; x < cc.box[0]; ++x) u[2 * N + cc.at(x, y, z)] += z < 9 ? -0.05f : 0.05f;
    };
    c.fault = fault;
    return c;
}

std::vector<HP> val4_particles() {
    std::vector<HP> v = random_particles(4102, 300, {1.0, 1.0, 2.0}, {23.0, 15.0, 16.0}, 2e-3, 4);
    for (std::size_t k = 0; k < 12; ++k) {
        HP p;
        p.id = 300 + k;
        const bool bottom = k < 6;
        p.i = {2 + 3 * static_cast<int>(k % 6), 3 + static_cast<int>(k), bottom ? 0 : 16};
        p.s = {0.3f, 0.4f, bottom ? 0.5f : std::nextafter(0.5f, 0.0f)};
        p.force_carrying = false;
        v.push_back(p);
    }
    return v;
}

struct Run4 {
    Snapshot fin;
    std::uint64_t crossings = 0;
    std::size_t order_violations = 0;
    std::size_t lost_next_to_cut = 0;
};

Run4 run_val4(const Case& c, const Cuts& cuts, std::uint64_t steps) {
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, val4_particles());
    CrossTracker ct;
    ct.update(*g);
    Run4 r;
    while (g->step() < steps) {
        g->run(kChunk, kStepClass);
        ct.update(*g);
        if (g->step() == kChunk) {
            r.lost_next_to_cut = 2;
            for (const ParticleRecord& q : image_of(*g).owned) r.lost_next_to_cut -= (q.id == 302 || q.id == 308) ? 1u : 0u;
        }
        for (std::size_t b = 0; b < g->size(); ++b) {
            const lag::ParticleSet& set = g->driver(b).particle_set();
            if (!turbolbm::test::m46::ascending_ids(set.read_slots()) || !ghosts_ascending(set.read_ghosts())) ++r.order_violations;
        }
    }
    r.fin = snapshot(*g);
    r.crossings = ct.crossings;
    return r;
}

void val4_row(int kernel, int integrator) {
    init_cache();
    INFO("kernel " << kernel_name(static_cast<InterpKernel>(kernel)) << ", integrator " << integrator);
    const Cuts four{std::vector<std::uint32_t>{9}, {}, std::vector<std::uint32_t>{7}};
    const Run4 one = run_val4(val4_case(kernel, integrator), cuts_one(), 80);
    const Run4 many = run_val4(val4_case(kernel, integrator), four, 80);
    CHECK(many.crossings >= 20);
    CHECK(many.fin.ghosts > 0);
    CHECK(one.fin.image.state.lost_count[0] > 0);
    CHECK(one.lost_next_to_cut >= 1);
    CHECK(many.lost_next_to_cut == one.lost_next_to_cut);
    CHECK(many.order_violations == 0);
    const Diff d = diff(one.fin, many.fin);
    CHECK_MESSAGE(d.total() == 0, "4 unequal blocks against 1 block: " << describe(d));
    const Run4 ctl = run_val4(val4_case(kernel, integrator, sm::ExchangeFault::ghosts_before_advection), four, 80);
    const Diff dc = diff(one.fin, ctl.fin);
    CHECK_MESSAGE(dc.total() > 0, "the control (ghosts from the positions before advection) must differ");
    MESSAGE("VAL-4 particles: crossings " << many.crossings << ", lost at walls " << one.fin.image.state.lost_count[0] << ", control differs in " << describe(dc));
}

}

TEST_CASE("particles: 4 unequal blocks (x cut at 9, z cut at 7) with walls at z = 0 and 17, phi3 and Adams-Bashforth, 80 steps, crossings and wall losses: every field, attribute and counter bit-identical to 1 block; control: ghosts from the positions before advection differ") {
    val4_row(1, 1);
}

TEST_CASE("particles: the same with the 2-point kernel (halo 1) and Euler") { val4_row(0, 0); }

TEST_CASE("A1 a model with particles on blocks split along x builds and runs: 2 blocks and 2 x 2 x 2 blocks, 50 particles, 10 steps, no particle is lost, the same particles as on one block") {
    init_cache();
    Case c;
    c.box = {32, 16, 16};
    c.periodic = {true, true, true};
    c.kernel = 1;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.02f;
    c.u_seed = 4103;
    const std::vector<HP> ps = random_particles(4104, 50, {0.0, 0.0, 0.0}, {32.0, 16.0, 16.0}, 1e-3, 5);
    Snapshot ref;
    for (const Cuts& cuts : {cuts_one(), cuts_two_x(), Cuts{std::vector<std::uint32_t>{16}, std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{8}}}) {
        std::unique_ptr<sm::BlockGroup> g;
        REQUIRE_NOTHROW(g = make_group(c, cuts));
        write_state(*g, c);
        REQUIRE_NOTHROW(g->setup());
        seed_particles(*g, c, ps);
        REQUIRE_NOTHROW(g->run(10, kStepClass));
        const Snapshot s = snapshot(*g);
        CHECK(s.image.owned.size() == 50);
        if (cuts[0].empty()) {
            ref = s;
        } else {
            CHECK(diff(ref, s).total() == 0);
        }
    }
}

TEST_CASE("A1 a block group of ONE block equals the single driver bit for bit (phi3, Adams-Bashforth, 16^3 periodic, 60 particles, 30 steps)") {
    init_cache();
    Case c;
    c.box = {16, 16, 16};
    c.periodic = {true, true, true};
    c.kernel = 1;
    c.integrator = 1;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.03f;
    c.u_seed = 4105;
    const std::vector<HP> ps = random_particles(4106, 60, {0.0, 0.0, 0.0}, {16.0, 16.0, 16.0}, 5e-4, 3);

    TwoWayOptions o;
    o.kernel = 1;
    o.integrator = 1;
    o.capacity = 1024;
    o.u_amp = 0.03f;
    o.u_seed = 4105;
    TwoWay tw(o);
    lag::particles_of(tw.drv).create(records_of(ps));
    tw.drv.run(30);
    tw.drv.finish();
    const ParticleImage single = lag::particles_of(tw.drv).checkpoint_image();
    const std::vector<float> u1 = tw.velocity(), fs1 = tw.force_spread();

    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_one());
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, ps);
    g->run(30, kStepClass);
    const Snapshot s = snapshot(*g);
    CHECK(differing_records(single.owned, s.image.owned) == 0);
    CHECK(same_state(single.state, s.image.state));
    CHECK(float_bits_differing(u1, s.u) == 0);
    CHECK(float_bits_differing(fs1, s.force_spread) == 0);
}

namespace {

struct HaloRun {
    Snapshot fin;
    std::vector<ParticleRecord> start;
};

HaloRun run_halo(sm::ExchangeFault fault, const Cuts& cuts, std::uint64_t steps) {
    Case c;
    c.box = {24, 12, 12};
    c.periodic = {true, true, true};
    c.kernel = 2;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.05f;
    c.u_seed = 4107;
    c.u_mean = {0.08f, 0.0f, 0.0f};
    c.fault = fault;
    std::vector<HP> ps;
    std::mt19937_64 g(4108);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    std::uint64_t id = 0;
    for (const int x : {10, 11, 12, 13, 22, 23, 0, 1})
        for (int k = 0; k < 8; ++k) {
            HP p;
            p.id = id++;
            p.i = {x, 3 + static_cast<int>(g() % 6), 3 + static_cast<int>(g() % 6)};
            p.s = {static_cast<float>(ur(g)), static_cast<float>(ur(g)), static_cast<float>(ur(g))};
            p.force_carrying = false;
            ps.push_back(p);
        }
    std::unique_ptr<sm::BlockGroup> grp = make_group(c, cuts);
    write_state(*grp, c);
    grp->setup();
    seed_particles(*grp, c, ps);
    HaloRun r;
    r.start = image_of(*grp).owned;
    grp->run(steps, kStepClass);
    r.fin = snapshot(*grp);
    return r;
}

}

TEST_CASE("A4 interpolation at halo width 2: 64 tracers within 2 cells of a cut and of the seam, phi4, 3 steps: positions and velocity field equal the 1-block run bit for bit; control: velocity exchanged at width 1 only differs") {
    init_cache();
    const HaloRun one = run_halo(sm::ExchangeFault::none, cuts_one(), 3);
    const HaloRun two = run_halo(sm::ExchangeFault::none, cuts_two_x(), 3);
    REQUIRE(one.fin.image.owned.size() == 64);
    const Diff d = diff(one.fin, two.fin);
    CHECK_MESSAGE(d.total() == 0, "2 blocks, width 2: " << describe(d));
    const double moved = max_position_error(one.fin.image.owned, one.start, {24.0, 12.0, 12.0});
    MESSAGE("A4: largest displacement of a tracer in 3 steps " << moved << " cells");
    CHECK(moved > 0.05);
    const HaloRun ctl = run_halo(sm::ExchangeFault::u_halo_width_one, cuts_two_x(), 3);
    const Diff dc = diff(one.fin, ctl.fin);
    CHECK_MESSAGE(dc.records > 0, "the control (velocity halo of width 1) must change at least one position: " << describe(dc));
}

TEST_CASE("E2 capacity check: owned plus ghost particles above the capacity of a block stop the run with a configuration error naming its requirement code and the counts; the same particles with room run") {
    init_cache();
    for (const std::uint32_t capacity : {64u, 40u}) {
        INFO("capacity " << capacity);
        Case c;
        c.box = {32, 16, 16};
        c.periodic = {true, true, true};
        c.kernel = 2;
        c.capacity = capacity;
        c.body_force = {0.0, 0.0, 0.0};
        std::vector<HP> ps;
        for (std::size_t q = 0; q < 60; ++q) {
            HP p;
            p.id = q;
            p.i = {14 + static_cast<int>(q % 4), 4 + static_cast<int>((q / 4) % 8), 4 + static_cast<int>(q / 32)};
            p.s = {0.3f + 0.01f * static_cast<float>(q % 7), 0.4f, 0.6f};
            p.F = {1e-6f, 0.0f, 0.0f};
            ps.push_back(p);
        }
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        const Stop s = catch_stop([&] { g->run(1, kStepClass); });
        INFO(s.text);
        if (capacity == 40u) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Configuration);
            CHECK(turbolbm::test::m47::contains(s.text, "EXT-44"));
            CHECK(turbolbm::test::m47::contains(s.text, "capacity"));
            CHECK(turbolbm::test::m47::contains(s.text, "40"));
        } else {
            CHECK_FALSE(s.thrown);
            CHECK(g->driver(0).particle_set().ghost_count() + g->driver(1).particle_set().ghost_count() >= 15);
        }
    }
}

namespace {

Case flag_case(float ux = 0.0f) {
    Case c;
    c.box = {32, 16, 16};
    c.periodic = {true, true, false};
    c.kernel = 0;
    c.capacity = 256;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_mean = {ux, 0.0f, 0.0f};
    return c;
}

HP bound_particle_at(std::uint64_t id, int x, bool above) {
    HP p;
    p.id = id;
    p.i = {x, 8, 0};
    p.s = {0.0f, 0.0f, 0.6f};
    p.F = {0.0f, 0.0f, above ? 2.525f : 2.475f};
    return p;
}

lag::ParticleImage image_of_one(const HP& p) {
    lag::ParticleImage img;
    img.owned = {make_record(p)};
    img.state.next_id = 2;
    return img;
}

}

TEST_CASE("A5 displacement across blocks: a tracer of block 1 that moves 1.0 cell stops the run of the group with the documented message naming block 1; u_x = 0.9 runs on and moves it") {
    init_cache();
    for (const float ux : {0.9f, 1.0f}) {
        INFO("u_x " << ux);
        const Case c = flag_case(ux);
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        HP p;
        p.id = 0;
        p.i = {20, 8, 8};
        p.s = {0.25f, 0.5f, 0.5f};
        p.force_carrying = false;
        seed_particles(*g, c, {p});
        REQUIRE(g->driver(1).particle_set().owned_count() == 1);
        const Stop s = catch_stop([&] { g->run(1, kStepClass); });
        INFO(s.text);
        if (ux >= 1.0f) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Numerical);
            CHECK(turbolbm::test::m47::contains(s.text, "ARCH-30: particle 0 moved "));
            CHECK(turbolbm::test::m47::contains(s.text, " cells on axis x in the pass with step number 0 (block 1); EXT-32 allows less than 1"));
            const Stop r = catch_stop([&] { (void)g->driver(1).particle_set().state(); });
            CHECK(r.thrown);
            CHECK(r.kind == turbolbm::ErrorKind::Numerical);
        } else {
            CHECK_FALSE(s.thrown);
            CHECK(g->driver(1).particle_set().read_owned().at(0).index[0] != 20);
        }
    }
}

TEST_CASE("A5 lost-force bound across blocks: a wall-node contribution above 1 on block 1 stops the run of the group naming block 1; the case just inside the bound (0.99) runs on and reports the lost force") {
    init_cache();
    for (const bool above : {false, true}) {
        INFO("contribution " << std::string(above ? "1.01 (above the bound)" : "0.99 (inside the bound)"));
        const Case c = flag_case();
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, {bound_particle_at(0, 20, above)});
        REQUIRE(g->driver(1).particle_set().owned_count() == 1);
        const Stop s = catch_stop([&] { g->run(1, kStepClass); });
        INFO(s.text);
        if (above) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Numerical);
            CHECK(turbolbm::test::m47::contains(s.text, "ARCH-33"));
            CHECK(turbolbm::test::m47::contains(s.text, "block 1"));
        } else {
            CHECK_FALSE(s.thrown);
            const std::array<double, 3> lost = turbolbm::test::m47::lost_force(image_of(*g).state);
            CHECK(std::fabs(lost[2] - 0.99) < 1e-4);
        }
    }
}

TEST_CASE("A5 setup() and restore() clear the particle health flags on EVERY block: both blocks flagged, then setup() or restore() of the raw states of time 0 with forces inside the bound, run(2) does not throw and the lost-force sums equal those of a fresh group bit for bit") {
    init_cache();
    const Case c = flag_case();
    const std::vector<HP> inside{bound_particle_at(0, 4, false), bound_particle_at(1, 20, false)};
    const std::vector<HP> above{bound_particle_at(0, 4, true), bound_particle_at(1, 20, true)};
    auto replace = [&](sm::BlockGroup& g, const std::vector<HP>& ps) {
        for (std::size_t b = 0; b < g.size(); ++b) g.driver(b).particle_set().restore(image_of_one(ps[b]));
    };
    std::array<turbolbm::Fixed128, 3> fresh_lost{};
    std::vector<ParticleRecord> fresh_owned;
    {
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, inside);
        g->run(2, kStepClass);
        const ParticleImage im = image_of(*g);
        fresh_lost = im.state.lost_force;
        fresh_owned = im.owned;
    }
    REQUIRE(!(fresh_lost[2] == turbolbm::Fixed128{}));
    for (const int row : {1, 2}) {
        INFO("row " << row << std::string(row == 1 ? " (setup)" : " (restore)"));
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, inside);
        std::vector<sm::RawState> raw;
        if (row == 2) raw = g->raw_states();
        replace(*g, above);
        const Stop flagged = catch_stop([&] { g->run(1, kStepClass); });
        REQUIRE(flagged.thrown);
        if (row == 1) {
            replace(*g, inside);
            write_state(*g, c);
            g->setup();
        } else {
            g->restore(raw);
        }
        const Stop again = catch_stop([&] { g->run(2, kStepClass); });
        INFO(again.text);
        CHECK_FALSE(again.thrown);
        if (!again.thrown) {
            const ParticleImage im = image_of(*g);
            CHECK(im.state.lost_force == fresh_lost);
            REQUIRE(im.owned.size() == fresh_owned.size());
            for (std::size_t q = 0; q < im.owned.size(); ++q) CHECK(turbolbm::test::m46::same(im.owned[q], fresh_owned[q]));
        }
    }
}
