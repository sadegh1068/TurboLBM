#include "m47_rig.hpp"

#include <fstream>

using namespace turbolbm::test::m47;

namespace {

turbolbm::backend::Device& dev() { return device("m47_p2"); }

struct Run {
    std::vector<std::array<double, 3>> pos;
    std::vector<double> dz;
    std::vector<std::uint8_t> active;
    std::array<std::uint64_t, 3> counters_at_loss{};
    int lost_at = -1;
};

Run run_device(const CellField& f, InterpKernel k, const std::array<double, 3>& start, int n, Rig** keep = nullptr) {
    static std::unique_ptr<Rig> holder;
    holder = std::make_unique<Rig>(dev(), f, k, Integrator::euler);
    holder->set.create(std::vector<ParticleRecord>{record_at(start)});
    Run r;
    std::array<double, 3> prev = start;
    for (int i = 1; i <= n; ++i) {
        holder->pass.step();
        const ParticleRecord rec = holder->first();
        const std::array<double, 3> p = pos_of(rec);
        r.pos.push_back(p);
        r.dz.push_back(p[2] - prev[2]);
        r.active.push_back(rec.active);
        prev = p;
        if (rec.active == 0 && r.lost_at < 0) {
            r.lost_at = i;
            r.counters_at_loss = holder->set.counters();
        }
    }
    if (keep != nullptr) *keep = holder.get();
    return r;
}

}

TEST_CASE("walls: the tracer is lost at walls exactly after 609, 618, 632, 631 passes, counted once, with u_z tending to 0 near the wall plane, and follows the host oracle pass by pass") {
    const CellField f = p2a_field();
    std::ofstream csv(out_dir("m47_p2_wall_approach") / "trajectory.csv");
    csv << "kernel,pass,x,y,z,dz_device,dz_host,active\n";
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const int n_loss = p2a_time(k);
        Rig* rig = nullptr;
        const Run dv = run_device(f, k, kP2aStart, n_loss + 6, &rig);
        CHECK(dv.lost_at == n_loss);
        CHECK(dv.counters_at_loss == std::array<std::uint64_t, 3>{1, 0, 0});
        CHECK(rig->set.counters() == std::array<std::uint64_t, 3>{1, 0, 0});
        for (int i = 0; i + 1 < n_loss; ++i) CHECK(dv.active[static_cast<std::size_t>(i)] == 1);
        Tracer t = make_tracer(kP2aStart);
        double max_dz = 0.0;
        for (int i = 1; i <= n_loss; ++i) {
            host_pass(f, k, Integrator::euler, t);
            const double dzh = static_cast<double>(t.last_d[2]);
            max_dz = std::max(max_dz, std::fabs(dv.dz[static_cast<std::size_t>(i - 1)] - dzh));
            csv << kernel_name(k) << ',' << i << ',' << dv.pos[static_cast<std::size_t>(i - 1)][0] << ',' << dv.pos[static_cast<std::size_t>(i - 1)][1] << ',' << dv.pos[static_cast<std::size_t>(i - 1)][2] << ','
                << dv.dz[static_cast<std::size_t>(i - 1)] << ',' << dzh << ',' << static_cast<int>(dv.active[static_cast<std::size_t>(i - 1)]) << '\n';
        }
        CHECK(max_dz < 2e-6);
        CHECK(dv.dz[0] == doctest::Approx(-0.01).epsilon(1e-3));
        const double last = dv.dz[static_cast<std::size_t>(n_loss - 2)];
        CHECK(std::fabs(last) < 0.0075);
        CHECK(std::fabs(last) < std::fabs(dv.dz[0]));
        Tracer w = make_tracer(kP2aStart);
        Rules bad;
        bad.walls_from_field = true;
        CHECK(host_run_until_lost(f, k, Integrator::euler, w, 3000, bad) != n_loss);
        const std::vector<ParticleRecord> after = rig->set.read_slots();
        REQUIRE(after.size() == 1);
        CHECK(after[0].active == 0);
        CHECK(rig->set.compact() == 1u);
        CHECK(rig->set.counters() == std::array<std::uint64_t, 3>{1, 0, 0});
        CHECK(rig->set.owned_count() == 0u);
        const std::vector<std::uint64_t> ids = rig->set.create(std::vector<ParticleRecord>{record_at({8.3, 8.6, 6.4})});
        CHECK(ids == std::vector<std::uint64_t>{1});
    }
}

TEST_CASE("lost share: a force-carrying particle held at xi = (8.3, 8.6, 0.8) loses |F_p| times the weights of the nodes z <= 0 (0.2000000, 0.2769861, 0.3500000, 0.3394901) within 1e-6 |F_p|; a tracer loses nothing") {
    const CellField f = p2b_field();
    const std::array<float, 3> Fp{0.0f, 0.0f, -1e-5f};
    const double Fnorm = 1e-5;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler);
        const std::vector<std::uint64_t> ids = r.set.create(std::vector<ParticleRecord>{record_at(kP2bStart, kKindForceCarrying, Fp), record_at(kP2bStart, kKindTracer, Fp)});
        REQUIRE(ids.size() == 2);
        const Tracer t = make_tracer(kP2bStart);
        r.pass.step();
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == 2);
        CHECK(after[0].active == 1);
        CHECK(after[0].index == t.i);
        const turbolbm::sim::lagrangian::ParticleState st = r.set.state();
        const std::array<double, 3> lost = lost_force(st);
        const double share = p2b_share(k);
        const std::array<double, 3> expected{0.0, 0.0, -Fnorm * share};
        const double err = norm3({lost[0] - expected[0], lost[1] - expected[1], lost[2] - expected[2]});
        CHECK_MESSAGE(err <= 1e-6 * Fnorm, "lost z " << lost[2] << " expected " << expected[2]);
        CHECK(lost[0] == 0.0);
        CHECK(lost[1] == 0.0);
        CHECK(st.lost_count == std::array<std::uint64_t, 3>{0, 0, 0});
        CHECK(lost_share_d(f, k, t.i, t.s) == doctest::Approx(share).epsilon(1e-7));
        r.run(3);
        const std::array<double, 3> lost4 = lost_force(r.set.state());
        CHECK(lost4[2] == doctest::Approx(4.0 * lost[2]).epsilon(1e-12));
        if (k == InterpKernel::phi4 || k == InterpKernel::phi4p) {
            const AxisNodes az = axis_nodes(k, t.i[2], t.s[2]);
            double wall_only = 0.0;
            for (int j = 0; j < az.count; ++j)
                if (az.node[j] == 0) wall_only += az.wd[j];
            CHECK(std::fabs(-Fnorm * wall_only - lost[2]) > 1e-6 * Fnorm);
        }
        Rig r2(dev(), f, k, Integrator::euler);
        r2.set.create(std::vector<ParticleRecord>{record_at(kP2bStart, kKindTracer, Fp)});
        r2.run(2);
        CHECK(lost_force(r2.set.state()) == std::array<double, 3>{0.0, 0.0, 0.0});
    }
}

TEST_CASE("domain faces: out-of-domain nodes clamped to the equilibrium plane keep the tracer moving, it is lost at the face after 161 passes for every kernel and counted once") {
    const CellField f = p2c_field();
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{record_at(kP2cdStart)});
        r.run(kP2cTime - 1);
        CHECK(r.first().active == 1);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
        r.pass.step();
        CHECK(r.first().active == 0);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 1, 0});
        r.run(5);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 1, 0});
        Tracer t = make_tracer(kP2cdStart);
        REQUIRE(host_run_until_lost(f, k, Integrator::euler, t, 3000) == kP2cTime);
        const std::array<double, 3> pd = pos_of(r.first()), ph = pos_of(t);
        CHECK(std::fabs(pd[0] - ph[0]) < 5e-5);
        Tracer w = make_tracer(kP2cdStart);
        Rules bad;
        bad.outside_as_zero = true;
        CHECK(host_run_until_lost(f, k, Integrator::euler, w, 3000, bad) != kP2cTime);
    }
}

TEST_CASE("control (c2): every plane fluid, the out-of-grid nodes clamp to a fluid cell and contribute zero, so the tracer is lost at the face after 170, 174, 181, 181 passes (not the 161 of the equilibrium planes)") {
    CellField f(Domain{{16, 16, 12}, {false, true, true}});
    f.fill_u({0.02f, 0.0f, 0.0f});
    const int expect[4] = {170, 174, 181, 181};
    int i = 0;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const int n = expect[i++];
        Rig r(dev(), f, k, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{record_at(kP2cdStart)});
        r.run(n - 1);
        CHECK(r.first().active == 1);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
        r.pass.step();
        CHECK(r.first().active == 0);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 1, 0});
        Tracer t = make_tracer(kP2cdStart);
        CHECK(host_run_until_lost(f, k, Integrator::euler, t, 3000) == n);
        Tracer w = make_tracer(kP2cdStart);
        Rules bad;
        bad.fluid_outside_from_field = true;
        CHECK(host_run_until_lost(f, k, Integrator::euler, w, 3000, bad) != n);
    }
}

TEST_CASE("the lost force is formed at the position AFTER advection: a moving force-carrying particle near the wall loses F_p times the share of the new position, not of the old one") {
    CellField f = p2b_field();
    f.fill_u({0.0f, 0.0f, -0.1f});
    for (int z : {0, 11})
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x) f.set_u(x, y, z, {0.0f, 0.0f, 0.0f});
    const std::array<float, 3> Fp{0.0f, 0.0f, -1e-5f};
    for (const InterpKernel k : {InterpKernel::phi3, InterpKernel::phi4, InterpKernel::phi4p}) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{record_at({8.3, 8.6, 1.2}, kKindForceCarrying, Fp)});
        const ParticleRecord before = r.first();
        r.run(1);
        const ParticleRecord after = r.first();
        REQUIRE(after.active == 1);
        const double share_new = lost_share_d(f, k, {after.index[0], after.index[1], after.index[2]}, after.offset);
        const double share_old = lost_share_d(f, k, {before.index[0], before.index[1], before.index[2]}, before.offset);
        CHECK(std::fabs(share_new - share_old) > 1e-3);
        const std::array<double, 3> lost = lost_force(r.set.state());
        CHECK(std::fabs(lost[2] - (-1e-5 * share_new)) <= 1.6e-6 * 1e-5);
        CHECK(std::fabs(lost[2] - (-1e-5 * share_old)) > 1e-3 * 1e-5);
    }
}

TEST_CASE("outlet: pressure nodes with NaN velocity are excluded and the weights renormalised, the tracer stays finite and is lost at outlets after 136 passes, counted once") {
    const CellField f = p2d_field();
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{record_at(kP2cdStart)});
        for (int i = 1; i < kP2dTime; ++i) {
            r.pass.step();
            const ParticleRecord rec = r.first();
            REQUIRE(std::isfinite(rec.offset[0]));
            REQUIRE(std::isfinite(rec.offset[1]));
            REQUIRE(std::isfinite(rec.offset[2]));
            REQUIRE(rec.active == 1);
        }
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
        r.pass.step();
        const ParticleRecord lost = r.first();
        CHECK(lost.active == 0);
        CHECK(lost.index[0] == 15);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 1});
        r.run(4);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 1});
        CHECK(std::isfinite(r.set.state().lost_force[0].to_double(kLostForceScale)));
        const std::array<int, 3> idx{14, 8, 6};
        const std::array<float, 3> s{0.4f, 0.6f, 0.4f};
        Rules bad;
        bad.pressure_as_node = true;
        CHECK(std::isnan(interp_f(f, k, idx, s, bad).u[0]));
        Rig r2(dev(), f, k, Integrator::euler);
        r2.set.create(std::vector<ParticleRecord>{record_io(idx, s)});
        r2.pass.step();
        CHECK(std::isfinite(pos_of(r2.first())[0]));
        CHECK(pos_of(r2.first())[0] == doctest::Approx(14.4 + 0.02).epsilon(1e-6));
    }
}
