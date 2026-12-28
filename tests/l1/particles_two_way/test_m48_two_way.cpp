#include "m48_rig.hpp"

#include "../../common/m46_particles.hpp"

#include <cstring>
#include <fstream>

using namespace turbolbm::test::m48;

namespace {

double p4a_threshold(InterpKernel k) { return k == InterpKernel::phi2 ? 4.4e-7 : k == InterpKernel::phi4p ? 1.6e-6 : 1.4e-6; }
double p4b_threshold(InterpKernel k) { return k == InterpKernel::phi2 ? 1.56e-5 : k == InterpKernel::phi3 ? 1.52e-5 : 1.55e-5; }

std::array<double, 3> sum3(const std::vector<float>& v) { return field_sum(v); }

double rel_norm(const std::array<double, 3>& a, const std::array<double, 3>& b, const std::array<double, 3>& norm) {
    std::array<double, 3> d{};
    for (int i = 0; i < 3; ++i) d[i] = a[i] - b[i];
    return max_abs(d) / max_abs(norm);
}

void init_cache() { (void)device_for("m48_two_way"); }

}

TEST_CASE("conservation of force and momentum in two-way coupling: 16^3 periodic D3Q19 SRT tau 0.8, fluid at rest, 24 force-carrying particles (sigma 1e-4), Euler, 300 steps, each kernel: (a) per-step spread total against the particle forces, (b) fluid momentum after 300 steps against the applied spread forces; controls") {
    init_cache();
    const std::filesystem::path dir = out_dir("m48_p4_two_way");
    std::ofstream series(dir / "p4_series.csv"), summary(dir / "p4_summary.csv");
    series << "kernel,step,norm_a,spread_x,spread_y,spread_z\n";
    std::ofstream balance(dir / "p4_balance.csv");
    balance << "kernel,step,P_x,P_y,P_z,impulse_x,impulse_y,impulse_z,lost_nm1_x,lost_nm1_y,lost_nm1_z,residual_x,residual_y,residual_z\n";
    summary << "kernel,norm_a_max,threshold_a,norm_b,threshold_b,norm_b_one_step_early\n";
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        TwoWayOptions o;
        o.kernel = static_cast<int>(k);
        TwoWay tw(o);
        const std::vector<HP> ps = p4_sample();
        particles_of(tw.drv).create(records_of(ps));
        const std::array<double, 3> total = force_sum(ps);
        REQUIRE(max_abs(total) > 0.0);
        constexpr int kSteps = 300;
        std::vector<std::array<double, 3>> spread_after;
        std::array<double, 3> lost_nm1{0.0, 0.0, 0.0};
        double norm_a = 0.0;
        for (int t = 0; t < kSteps; ++t) {
            tw.drv.run(1);
            const std::array<double, 3> s = sum3(tw.force_spread());
            spread_after.push_back(s);
            const double na = rel_norm(s, total, total);
            norm_a = std::max(norm_a, na);
            series << kernel_name(k) << ',' << t << ',' << na << ',' << s[0] << ',' << s[1] << ',' << s[2] << '\n';
            {
                const std::array<double, 3> Pn = tw.momentum();
                const std::array<double, 3> lost = lost_nm1;
                lost_nm1 = turbolbm::test::m47::lost_force(particles_of(tw.drv).state());
                balance << kernel_name(k) << ',' << (t + 1);
                for (int a = 0; a < 3; ++a) balance << ',' << Pn[a];
                for (int a = 0; a < 3; ++a) balance << ',' << t * total[a];
                for (int a = 0; a < 3; ++a) balance << ',' << lost[a];
                for (int a = 0; a < 3; ++a) balance << ',' << Pn[a] - (t * total[a] - lost[a]);
                balance << '\n';
            }
        }
        std::array<double, 3> A{0, 0, 0}, A_early{0, 0, 0};
        for (int t = 0; t < kSteps; ++t) {
            for (int a = 0; a < 3; ++a) {
                if (t < kSteps - 1) A[a] += spread_after[t][a];
                A_early[a] += spread_after[t][a];
            }
        }
        const std::array<double, 3> P = tw.momentum();
        const double norm_b = rel_norm(P, A, A);
        const double norm_b_early = rel_norm(P, A_early, A_early);
        summary << kernel_name(k) << ',' << norm_a << ',' << p4a_threshold(k) << ',' << norm_b << ',' << p4b_threshold(k) << ',' << norm_b_early << '\n';
        CHECK(norm_a < p4a_threshold(k));
        CHECK(norm_b < p4b_threshold(k));
        CHECK(norm_b_early > 10.0 * p4b_threshold(k));
        CHECK(max_abs(P) > 0.01);
    }
}

TEST_CASE("two-way coupling on the device: a force-carrying particle at rest in a periodic box at rest accelerates the fluid; after n steps the total momentum of the populations equals (n - 1) F_p (the force spread in step t acts in step t + 1), D3Q19; control: n F_p fails") {
    init_cache();
    const std::array<float, 3> F{1e-4f, -5e-5f, 2e-4f};
    for (const int kernel : {0, 1, 3}) {
        INFO("kernel parameter " << kernel);
        TwoWayOptions o;
        o.kernel = kernel;
        TwoWay tw(o);
        HP p;
        p.id = 0;
        p.i = {7, 8, 5};
        p.s = {0.3f, 0.6f, 0.2f};
        p.F = F;
        particles_of(tw.drv).create(records_of({p}));
        constexpr int n = 40;
        tw.drv.run(n);
        const std::array<double, 3> P = tw.momentum();
        std::array<double, 3> want{}, naive{};
        for (int a = 0; a < 3; ++a) {
            want[a] = (n - 1) * static_cast<double>(F[a]);
            naive[a] = n * static_cast<double>(F[a]);
        }
        const double thr = kernel == 0 ? 1.56e-5 : kernel == 1 ? 1.52e-5 : 1.55e-5;
        CHECK(rel_norm(P, want, want) < thr);
        CHECK(rel_norm(P, naive, naive) > 10.0 * thr);
    }
}

TEST_CASE("first step and time levels: force_spread is zero at time 0; a particle present at the start or created between steps changes the populations first in the second fused pass after its creation; the particle pass of step t interpolates the velocity of time t") {
    init_cache();
    const std::array<float, 3> F{1e-4f, -5e-5f, 2e-4f};
    for (const std::uint64_t t0 : {std::uint64_t{0}, std::uint64_t{5}}) {
        INFO("created at time " << t0);
        TwoWayOptions o;
        o.kernel = 1;
        TwoWay tw(o);
        for (const float v : tw.force_spread()) REQUIRE(v == 0.0f);
        if (t0 > 0) tw.drv.run(t0);
        for (const float v : tw.force_spread()) REQUIRE(v == 0.0f);
        HP p;
        p.id = 0;
        p.i = {7, 8, 5};
        p.s = {0.3f, 0.6f, 0.2f};
        p.F = F;
        particles_of(tw.drv).create(records_of({p}));
        const ParticleRecord at_creation = particles_of(tw.drv).read_owned().at(0);
        tw.drv.run(1);
        const std::array<double, 3> P1 = tw.momentum();
        for (int a = 0; a < 3; ++a) CHECK(P1[a] == 0.0);
        const std::array<double, 3> S1 = sum3(tw.force_spread());
        for (int a = 0; a < 3; ++a) CHECK(std::fabs(S1[a] - static_cast<double>(F[a])) <= 1e-6 * static_cast<double>(std::fabs(F[2])));
        const ParticleRecord after1 = particles_of(tw.drv).read_owned().at(0);
        CHECK(after1.index == at_creation.index);
        CHECK(turbolbm::test::m46::bits_equal(after1.offset, at_creation.offset));
        CHECK(after1.active == 1);
        tw.drv.run(1);
        const std::array<double, 3> P2 = tw.momentum();
        for (int a = 0; a < 3; ++a) CHECK(std::fabs(P2[a] - static_cast<double>(F[a])) <= 1e-5 * static_cast<double>(std::fabs(F[2])));
        const ParticleRecord after2 = particles_of(tw.drv).read_owned().at(0);
        const bool moved = after2.index != after1.index || !turbolbm::test::m46::bits_equal(after2.offset, after1.offset);
        CHECK(moved);
    }
}

namespace {

struct PathDiff {
    std::size_t particles = 0, force_cells = 0, state_steps = 0;
    std::size_t moved = 0, active = 0;
    double max_force = 0.0;
};

PathDiff run_paths(const TwoWayOptions& o, const CellField& f, const std::vector<HP>& ps, int steps, GatherOptions gopt = {}) {
    PathDiff d;
    TwoWay tw(o);
    particles_of(tw.drv).create(records_of(ps));
    const InterpKernel k = kKernels[static_cast<std::size_t>(o.kernel)];
    turbolbm::test::m47::Rig h(device_for("m48_two_way"), f, k, o.integrator == 0 ? Integrator::euler : Integrator::adams_bashforth, o.capacity);
    SpreadGather gather(device_for("m48_two_way"), h.set, pass_domain(f), k, gopt);
    gather.set_classes(f.cls);
    h.set.create(records_of(ps));
    for (int t = 0; t < steps; ++t) {
        tw.drv.run(1);
        const std::vector<float> u = tw.velocity();
        REQUIRE(u.size() == f.u.size());
        h.pass.set_fields(u, f.cls);
        h.run(1);
        gather.step();
        const std::vector<ParticleRecord> a = particles_of(tw.drv).read_owned(), b = h.set.read_owned();
        REQUIRE(a.size() == b.size());
        for (std::size_t q = 0; q < a.size(); ++q) d.particles += turbolbm::test::m46::same(a[q], b[q]) ? 0u : 1u;
        const std::vector<float> fa = tw.force_spread(), fb = gather.read_force_spread();
        REQUIRE(fa.size() == fb.size());
        for (std::size_t i = 0; i < fa.size(); ++i) d.force_cells += std::memcmp(&fa[i], &fb[i], sizeof(float)) != 0 ? 1u : 0u;
        d.state_steps += state_same(particles_of(tw.drv).state(), h.set.state()) ? 0u : 1u;
        if (t == steps - 1) {
            d.max_force = max_abs_diff(fa, std::vector<float>(fa.size(), 0.0f));
            for (std::size_t q = 0; q < a.size(); ++q) {
                const ParticleRecord r0 = make_record(ps[q]);
                d.moved += (a[q].index != r0.index || !turbolbm::test::m46::bits_equal(a[q].offset, r0.offset)) ? 1u : 0u;
                d.active += a[q].active;
            }
        }
    }
    return d;
}

CellField periodic_field() { return CellField(Domain{{16, 16, 16}, {true, true, true}}); }

CellField walls_field() {
    CellField f = periodic_field();
    f.set_class_where([](int, int, int z) { return z == 0 || z == 15; }, CellClass::wall);
    return f;
}

CellField faces_field(bool periodic_x) {
    CellField f(Domain{{16, 16, 16}, {periodic_x, true, true}});
    f.set_class_where([](int x, int, int) { return x == 0 || x == 15; }, CellClass::equilibrium);
    return f;
}

}

TEST_CASE("driver path against harness path: the same 60 particles and the same velocity give bit-identical particle state, force_spread and module state after each of 4 steps, Euler and Adams-Bashforth, phi2 and phi4; control: a harness gather in descending id order differs") {
    init_cache();
    for (const int integ : {0, 1}) {
        for (const int kernel : {0, 2}) {
            INFO("integrator " << integ << ", kernel parameter " << kernel);
            TwoWayOptions o;
            o.kernel = kernel;
            o.integrator = integ;
            o.capacity = 1024;
            o.u_amp = 0.05f;
            o.u_seed = 48400;
            const std::vector<HP> ps = random_set(48401, 60, {0, 0, 0}, {16, 16, 16}, 1e-4, 5, 0);
            const PathDiff d = run_paths(o, periodic_field(), ps, 4);
            CHECK(d.particles == 0);
            CHECK(d.force_cells == 0);
            CHECK(d.state_steps == 0);
            CHECK(d.max_force > 0.0);
            CHECK(d.moved > 30);
            if (integ == 0 && kernel == 0) {
                GatherOptions rev;
                rev.bin_order_reversed = true;
                const PathDiff dr = run_paths(o, periodic_field(), random_set(48402, 600, {4, 4, 4}, {6, 6, 6}, 1e-4, 0, 0), 2, rev);
                CHECK(dr.force_cells > 0);
            }
        }
    }
}

TEST_CASE("driver path against harness path with stationary walls at z = 0 and 15: particles, force_spread and module state (counts, exact lost force) bit-identical after 4 steps, each kernel; control: the lost force is non-zero") {
    init_cache();
    for (const int kernel : {0, 1, 2, 3}) {
        INFO("kernel parameter " << kernel);
        TwoWayOptions o;
        o.kernel = kernel;
        o.capacity = 1024;
        o.walls_z = true;
        o.u_amp = 0.05f;
        o.u_seed = 48410;
        const std::vector<HP> ps = random_set(48411, 200, {0, 0, 0.7}, {16, 16, 14.3}, 1e-4, 6, 0);
        const PathDiff d = run_paths(o, walls_field(), ps, 4);
        CHECK(d.particles == 0);
        CHECK(d.force_cells == 0);
        CHECK(d.state_steps == 0);
        CHECK(d.max_force > 0.0);
        CHECK(d.moved > 100);
        TwoWay probe(o);
        particles_of(probe.drv).create(records_of(ps));
        probe.drv.run(2);
        const std::array<double, 3> lost = turbolbm::test::m47::lost_force(particles_of(probe.drv).state());
        CHECK(max_abs(lost) > 0.0);
        GatherOptions rev;
        rev.bin_order_reversed = true;
        const PathDiff dr = run_paths(o, walls_field(), random_set(48412, 600, {4, 4, 4}, {6, 6, 6}, 1e-4, 0, 0), 2, rev);
        CHECK(dr.force_cells > 0);
    }
}

TEST_CASE("non-periodic x on the driver path: 120 particles near both x faces (index cell -1 with offset >= 1/2 included), particles, force_spread and module state bit-identical to the harness with non-periodic x; control: the harness with periodic x differs") {
    init_cache();
    for (const int kernel : {0, 2}) {
        INFO("kernel parameter " << kernel);
        TwoWayOptions o;
        o.kernel = kernel;
        o.capacity = 1024;
        o.eq_x = true;
        o.periodic = std::array<bool, 3>{false, true, true};
        o.u_amp = 0.05f;
        o.u_seed = 48420;
        const std::vector<HP> ps = random_set(48421, 120, {-0.45, 0.0, 0.0}, {15.45, 16.0, 16.0}, 1e-4, 6, 0);
        int low = 0, high = 0, minus_one = 0;
        for (const HP& p : ps) {
            low += p.i[0] <= 0 ? 1 : 0;
            high += p.i[0] >= 15 ? 1 : 0;
            minus_one += (p.i[0] == -1 && p.s[0] >= 0.5f) ? 1 : 0;
        }
        REQUIRE(low >= 3);
        REQUIRE(high >= 3);
        REQUIRE(minus_one >= 1);
        const PathDiff d = run_paths(o, faces_field(false), ps, 4);
        CHECK(d.particles == 0);
        CHECK(d.force_cells == 0);
        CHECK(d.state_steps == 0);
        CHECK(d.max_force > 0.0);
        const PathDiff dp = run_paths(o, faces_field(true), ps, 4);
        CHECK(dp.particles + dp.force_cells + dp.state_steps > 0);
    }
}

namespace {

struct Stop {
    bool thrown = false;
    turbolbm::ErrorKind kind{};
    std::string text;
};

template <class Fn>
Stop catch_stop(Fn&& fn) {
    Stop s;
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        s.thrown = true;
        s.kind = e.kind();
        s.text = e.what();
    }
    return s;
}

TwoWayOptions bound_options(bool health) {
    TwoWayOptions o;
    o.kernel = 0;
    o.walls_z = true;
    o.health = health;
    return o;
}

HP bound_particle(bool above) {
    HP p;
    p.id = 0;
    p.i = {8, 8, 0};
    p.s = {0.0f, 0.0f, 0.6f};
    p.F = {0.0f, 0.0f, above ? 2.525f : 2.475f};
    return p;
}

}

TEST_CASE("lost-force bound: a single wall-node contribution F_p,a w above 1 stops the run by itself (run(1) and finish() throw a numerical error, no explicit health call); the same case just inside the bound (0.99) runs on and reports the lost force") {
    init_cache();
    for (const bool above : {false, true}) {
        INFO("contribution " << std::string(above ? "1.01 (above the bound)" : "0.99 (inside the bound)"));
        TwoWay tw(bound_options(false));
        particles_of(tw.drv).create(records_of({bound_particle(above)}));
        const Stop s = catch_stop([&] {
            tw.drv.run(1);
            tw.drv.finish();
        });
        INFO(s.text);
        if (above) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Numerical);
            const Stop r = catch_stop([&] { (void)particles_of(tw.drv).state(); });
            CHECK(r.thrown);
            CHECK(r.kind == turbolbm::ErrorKind::Numerical);
        } else {
            CHECK_FALSE(s.thrown);
            const std::array<double, 3> lost = turbolbm::test::m47::lost_force(particles_of(tw.drv).state());
            CHECK(std::fabs(lost[2] - 0.99) < 1e-4);
        }
    }
}

TEST_CASE("lost-force bound with health_interval 1 (module observe.health): run(2) throws a numerical error at the latest; the case just inside the bound runs on") {
    init_cache();
    for (const bool above : {false, true}) {
        INFO("contribution " << std::string(above ? "1.01 (above the bound)" : "0.99 (inside the bound)"));
        TwoWay tw(bound_options(true));
        particles_of(tw.drv).create(records_of({bound_particle(above)}));
        const Stop s = catch_stop([&] { tw.drv.run(2); });
        INFO(s.text);
        if (above) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Numerical);
        } else {
            CHECK_FALSE(s.thrown);
        }
    }
}

TEST_CASE("displacement flag on the driver path: a uniform initial u_x = 1.0 gives a displacement of 1.0 cell per step, fabs(d) >= 1.0f stops the run with the documented message; u_x = 0.9 runs on and moves the particle") {
    init_cache();
    for (const float ux : {0.9f, 1.0f}) {
        INFO("u_x " << ux);
        TwoWayOptions o;
        o.u_uniform = std::array<float, 3>{ux, 0.0f, 0.0f};
        TwoWay tw(o);
        HP p;
        p.id = 0;
        p.i = {5, 8, 8};
        p.s = {0.25f, 0.5f, 0.5f};
        p.F = {0.0f, 0.0f, 0.0f};
        p.force_carrying = false;
        particles_of(tw.drv).create(records_of({p}));
        const Stop s = catch_stop([&] {
            tw.drv.run(1);
            tw.drv.finish();
        });
        INFO(s.text);
        if (ux >= 1.0f) {
            REQUIRE(s.thrown);
            CHECK(s.kind == turbolbm::ErrorKind::Numerical);
            CHECK(turbolbm::test::m47::contains(s.text, "ARCH-30: particle 0 moved "));
            CHECK(turbolbm::test::m47::contains(s.text, " cells on axis x in the pass with step number 0 (block 0); EXT-32 allows less than 1"));
            const Stop r = catch_stop([&] { (void)particles_of(tw.drv).state(); });
            CHECK(r.thrown);
            CHECK(r.kind == turbolbm::ErrorKind::Numerical);
        } else {
            CHECK_FALSE(s.thrown);
            const ParticleRecord q = particles_of(tw.drv).read_owned().at(0);
            CHECK(q.index != make_record(p).index);
        }
    }
}

TEST_CASE("setup() and restore() clear the particle health flags: after a flagged run, setup() or restore() of an earlier raw state with forces inside the bound, run(2) and finish() do not throw and the lost-force sums equal those of a fresh driver bit for bit") {
    init_cache();
    const TwoWayOptions o = bound_options(false);
    std::array<turbolbm::Fixed128, 3> fresh_lost{};
    std::vector<ParticleRecord> fresh_owned;
    {
        TwoWay fresh(o);
        particles_of(fresh.drv).create(records_of({bound_particle(false)}));
        fresh.drv.run(2);
        fresh.drv.finish();
        fresh_lost = particles_of(fresh.drv).state().lost_force;
        fresh_owned = particles_of(fresh.drv).read_owned();
    }
    REQUIRE(!(fresh_lost[2] == turbolbm::Fixed128{}));
    turbolbm::sim::lagrangian::ParticleImage inside;
    inside.owned = {make_record(bound_particle(false))};
    inside.state.next_id = 1;
    turbolbm::sim::lagrangian::ParticleImage above;
    above.owned = {make_record(bound_particle(true))};
    above.state.next_id = 1;
    for (const int row : {1, 2}) {
        INFO("row " << row << std::string(row == 1 ? " (setup)" : " (restore)"));
        TwoWay tw(o);
        particles_of(tw.drv).create(records_of({bound_particle(false)}));
        sm::RawState raw;
        if (row == 2) raw = tw.drv.raw_state();
        particles_of(tw.drv).restore(above);
        const Stop flagged = catch_stop([&] {
            tw.drv.run(1);
            tw.drv.finish();
        });
        REQUIRE(flagged.thrown);
        particles_of(tw.drv).restore(inside);
        if (row == 1) {
            tw.reload();
            tw.drv.setup();
        } else {
            tw.drv.restore(raw);
        }
        const Stop again = catch_stop([&] {
            tw.drv.run(2);
            tw.drv.finish();
        });
        INFO(again.text);
        CHECK_FALSE(again.thrown);
        if (!again.thrown) {
            const std::array<turbolbm::Fixed128, 3> lost = particles_of(tw.drv).state().lost_force;
            CHECK(lost == fresh_lost);
            const std::vector<ParticleRecord> owned = particles_of(tw.drv).read_owned();
            REQUIRE(owned.size() == fresh_owned.size());
            for (std::size_t q = 0; q < owned.size(); ++q) CHECK(turbolbm::test::m46::same(owned[q], fresh_owned[q]));
        }
    }
}

TEST_CASE("HOST-WORK RULE: 50 steps of the production path (fused pass, particle pass, binning, gather) over 2000 particles move no byte and issue no transfer or map between host and device (0 transfers of particle or force-field data per step); control: reading the force field does transfer") {
    init_cache();
    TwoWayOptions o;
    o.kernel = 2;
    o.integrator = 1;
    o.capacity = 4096;
    TwoWay tw(o);
    particles_of(tw.drv).create(records_of(random_set(48302, 2000, {0, 0, 0}, {16, 16, 16}, 1e-4, 4, 0)));
    tw.drv.run(3);
    tw.drv.finish();
    const turbolbm::backend::TransferStats s0 = turbolbm::backend::test_device().transfer_stats();
    tw.drv.run(50);
    const turbolbm::backend::TransferStats s1 = turbolbm::backend::test_device().transfer_stats();
    tw.drv.finish();
    const turbolbm::backend::TransferStats sf = turbolbm::backend::test_device().transfer_stats();
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.to_device_calls == s0.to_device_calls);
    CHECK(s1.maps == s0.maps);
    CHECK(s1.map_bytes == s0.map_bytes);
    CHECK(sf.to_host_calls - s1.to_host_calls <= 1);
    CHECK(sf.to_host_bytes - s1.to_host_bytes <= 16);
    CHECK(sf.to_device_bytes == s1.to_device_bytes);
    CHECK(sf.to_device_calls == s1.to_device_calls);
    CHECK(sf.maps == s1.maps);
    CHECK(sf.map_bytes == s1.map_bytes);
    const std::vector<float> fs = tw.force_spread();
    const turbolbm::backend::TransferStats s2 = turbolbm::backend::test_device().transfer_stats();
    CHECK(s2.to_host_calls > sf.to_host_calls);
    CHECK(max_abs_diff(fs, std::vector<float>(fs.size(), 0.0f)) > 0.0f);
}

TEST_CASE("both spreading modes build on the device: deterministic (0) and fast (1, after version 1, package; its tests are tests/l2/particles_blocks/test_fs_fast.cpp)") {
    init_cache();
    TwoWayOptions o;
    md::ModuleRegistry reg = TwoWay::make_registry();
    for (const double mode : {0.0, 1.0}) {
        INFO("spreading " << mode);
        md::ModelConfig cfg = two_way_config(o);
        cfg.params["spreading"] = md::ParamValue{{mode}, false};
        CHECK_NOTHROW(sm::build_model(be::test_device(), reg, cfg));
    }
}

TEST_CASE("thermal with particles: the force fragments are ordered body + spread + buoyancy whatever the module list order; beta = 0 reproduces the model without thermal bit for bit") {
    init_cache();
    constexpr std::size_t N = 16 * 16 * 16;
    std::mt19937_64 g(46);
    std::uniform_real_distribution<float> ft(0.9f, 1.1f), fs(-1e-4f, 1e-4f);
    std::vector<float> T(N), spread(3 * N);
    for (float& v : T) v = ft(g);
    for (float& v : spread) v = fs(g);
    auto run = [&](int thermal, float beta) {
        TwoWayOptions o;
        o.thermal = thermal;
        o.beta = beta;
        o.T0 = 1.0f;
        o.gravity = {0.3f, -0.5f, 0.7f};
        o.body_force = {3e-5f, -2e-5f, 1e-5f};
        if (thermal != 0) o.T_init = T;
        o.force_spread_init = spread;
        TwoWay tw(o);
        tw.drv.run(2);
        return tw.velocity();
    };
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; };
    const std::vector<float> ref = run(0, 0.0f);
    REQUIRE(ref.size() == 3 * N);
    CHECK(max_abs(std::array<double, 3>{static_cast<double>(ref[0]), static_cast<double>(ref[N]), static_cast<double>(ref[2 * N])}) > 0.0);
    const std::vector<float> a0 = run(1, 0.0f), b0 = run(2, 0.0f);
    CHECK(same(a0, ref));
    CHECK(same(b0, ref));
    const std::vector<float> a1 = run(1, 0.02f), b1 = run(2, 0.02f);
    CHECK(same(a1, b1));
    CHECK_FALSE(same(a1, ref));
}
