#include <algorithm>

#include "m47_rig.hpp"

#include "../../common/npz.hpp"
#include "m4_10_gate.hpp"

using namespace turbolbm::test::m47;

namespace {

turbolbm::backend::Device& dev() { return device("m4_10_l3_p"); }

const char* key_of(InterpKernel k) { return k == InterpKernel::phi2 ? "phi2" : k == InterpKernel::phi3 ? "phi3" : k == InterpKernel::phi4 ? "phi4" : "phi4p"; }

struct End {
    double err = 0.0, radius = 0.0;
};

End rotate(InterpKernel k, Integrator integ, turbolbm_g4::Csv& traj, int ki) {
    const Rotation rot;
    const CellField f = rot.field();
    Rig r(dev(), f, k, integ);
    r.set.create(std::vector<ParticleRecord>{record_at(rot.start())});
    std::array<double, 3> p = rot.start();
    for (int n = 1; n <= 20; ++n) {
        r.run(100);
        p = pos_of(r.first());
        const std::array<double, 3> ex = rot.exact_at(100 * n);
        traj.row({static_cast<double>(ki), integ == Integrator::euler ? 0.0 : 1.0, 100.0 * n, p[0], p[1], p[2], ex[0], ex[1], dist3(p, ex)});
    }
    REQUIRE(r.first().active == 1);
    End e;
    e.err = dist3(p, rot.start());
    e.radius = std::hypot(p[0] - rot.cx, p[1] - rot.cy) - rot.R0;
    return e;
}

}

TEST_CASE("to (d) walls, lost force, domain faces and outlet of the particle pass at the gate size, four kernels") {
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv wall({"kernel", "pass", "z"});
    turbolbm_g4::Csv sum({"kernel", "lost_wall_time", "lost_force_z", "expected_force_z", "face_time", "outlet_time"});
    const CellField fa = p2a_field(), fb = p2b_field(), fc = p2c_field(), fd = p2d_field();
    double worst_b = 0.0;
    int ki = 0;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const std::string kk = key_of(k);
        {
            const int n = p2a_time(k);
            Rig r(dev(), fa, k, Integrator::euler);
            r.set.create(std::vector<ParticleRecord>{record_at(kP2aStart)});
            double z_prev = 0.0, z_last = 0.0, z_first = kP2aStart[2];
            int done = 0;
            wall.row({static_cast<double>(ki), 0.0, kP2aStart[2]});
            while (done < n - 2) {
                const int step = std::min(10, n - 2 - done);
                r.run(step);
                done += step;
                const double z = pos_of(r.first())[2];
                wall.row({static_cast<double>(ki), static_cast<double>(done), z});
                z_prev = z;
            }
            r.run(1);
            z_last = pos_of(r.first())[2];
            const double dz_last = z_last - z_prev;
            const bool alive = r.first().active == 1 && r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0};
            r.run(1);
            const bool lost = r.first().active == 0 && r.set.counters() == std::array<std::uint64_t, 3>{1, 0, 0};
            r.run(5);
            const bool once = r.set.counters() == std::array<std::uint64_t, 3>{1, 0, 0};
            turbolbm_g4::exact("P2", "P2a_" + kk, "lost at walls exactly after n passes, counted once (1 = yes)", alive && lost && once ? 1.0 : 0.0, 1.0, clock, "n = " + std::to_string(n));
            CHECK(std::fabs(dz_last) < 0.0075);
            (void)z_first;
        }
        double lost_z = 0.0, expect_z = 0.0;
        {
            const std::array<float, 3> Fp{0.0f, 0.0f, -1e-5f};
            const double Fnorm = 1e-5, share = p2b_share(k);
            Rig r(dev(), fb, k, Integrator::euler);
            r.set.create(std::vector<ParticleRecord>{record_at(kP2bStart, kKindForceCarrying, Fp)});
            r.pass.step();
            const std::array<double, 3> lost = lost_force(r.set.state());
            const std::array<double, 3> expected{0.0, 0.0, -Fnorm * share};
            const double e1 = norm3({lost[0] - expected[0], lost[1] - expected[1], lost[2] - expected[2]}) / Fnorm;
            r.run(3);
            const std::array<double, 3> lost4 = lost_force(r.set.state());
            const double e4 = norm3({lost4[0] - 4.0 * expected[0], lost4[1] - 4.0 * expected[1], lost4[2] - 4.0 * expected[2]}) / (4.0 * Fnorm);
            CHECK(r.first().active == 1);
            worst_b = std::max({worst_b, e1, e4});
            lost_z = lost[2];
            expect_z = expected[2];
        }
        int face_time = -1, outlet_time = -1;
        {
            Rig r(dev(), fc, k, Integrator::euler);
            r.set.create(std::vector<ParticleRecord>{record_at(kP2cdStart)});
            r.run(kP2cTime - 1);
            const bool alive = r.first().active == 1 && r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0};
            r.run(1);
            const bool lost = r.first().active == 0 && r.set.counters() == std::array<std::uint64_t, 3>{0, 1, 0};
            r.run(5);
            const bool once = r.set.counters() == std::array<std::uint64_t, 3>{0, 1, 0};
            face_time = alive && lost && once ? kP2cTime : -1;
            turbolbm_g4::exact("P2", "P2c_" + kk, "lost at domain faces after exactly 161 passes, counted once (time, -1 = no)", face_time, kP2cTime, clock, "");
        }
        {
            Rig r(dev(), fd, k, Integrator::euler);
            r.set.create(std::vector<ParticleRecord>{record_at(kP2cdStart)});
            r.run(kP2dTime - 1);
            const ParticleRecord before = r.first();
            const bool finite = std::isfinite(before.offset[0]) && std::isfinite(before.offset[1]) && std::isfinite(before.offset[2]);
            const bool alive = before.active == 1 && r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0};
            r.run(1);
            const ParticleRecord lost = r.first();
            const bool ok = finite && alive && lost.active == 0 && lost.index[0] == 15 && r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 1};
            r.run(4);
            const bool once = r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 1} && std::isfinite(r.set.state().lost_force[0].to_double(kLostForceScale));
            outlet_time = ok && once ? kP2dTime : -1;
            turbolbm_g4::exact("P2", "P2d_" + kk, "lost at outlets after exactly 136 passes, counted once, never non-finite (time, -1 = no)", outlet_time, kP2dTime, clock, "");
        }
        sum.row({static_cast<double>(ki), static_cast<double>(p2a_time(k)), lost_z, expect_z, static_cast<double>(face_time), static_cast<double>(outlet_time)});
        ++ki;
    }
    wall.write(turbolbm_g4::case_dir("P2") / "p2a_wall_approach.csv");
    sum.write(turbolbm_g4::case_dir("P2") / "p2_summary.csv");
    turbolbm_g4::judge("P2", "P2b", worst_b, clock, "after run(1) and run(4), four kernels");
}

TEST_CASE("tracer in solid-body rotation (Euler and Adams-Bashforth, four kernels, 2000 passes) and the interpolation error of the linear field (300 positions)") {
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv traj({"kernel_index", "integrator", "pass", "x", "y", "z", "x_exact", "y_exact", "dist_exact"});
    int ki = 0;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const End e = rotate(k, Integrator::euler, traj, ki);
        turbolbm_g4::judge("P3", std::string("P3_euler_") + key_of(k), e.err, clock, "radius drift " + std::to_string(e.radius));
        const End a = rotate(k, Integrator::adams_bashforth, traj, ki);
        turbolbm_g4::judge("P3", std::string("P3_ab_") + key_of(k), a.err, clock, "radius drift " + std::to_string(a.radius));
        ++ki;
    }
    traj.write(turbolbm_g4::case_dir("P3") / "p3_trajectory.csv");

    const Rotation rot;
    const CellField f = rot.field();
    const double om = rot.omega();
    turbolbm_g4::Csv ierr({"kernel_index", "particle", "x", "y", "err_ux_over_12omega", "err_uy_over_12omega"});
    const std::vector<std::int64_t> p3 = turbolbm::test::Npz(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/p3_interp_samples.npz").at("p3_interp_sample_bits").as<std::int64_t>();
    if (p3.size() != 3600) throw std::runtime_error("p3_interp_samples.npz: not 4 x 300 x 3");
    const auto p3x = [&](std::size_t kernel, std::size_t i, std::size_t c) { return std::bit_cast<double>(p3[(kernel * 300 + i) * 3 + c]); };
    ki = 0;
    for (const InterpKernel k : kKernels) {
        std::vector<ParticleRecord> recs;
        for (int i = 0; i < 300; ++i) recs.push_back(record_at({p3x(ki, i, 0), p3x(ki, i, 1), p3x(ki, i, 2)}));
        Rig r(dev(), f, k, Integrator::adams_bashforth, 1024);
        r.set.create(recs);
        r.pass.step();
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == 300);
        double worst = 0.0;
        for (std::size_t i = 0; i < 300; ++i) {
            REQUIRE(after[i].u_prev_valid == 1);
            const std::array<double, 3> p = pos_of(recs[i]);
            const double exx = -om * (p[1] - rot.cy), exy = om * (p[0] - rot.cx);
            const double ex = std::fabs(static_cast<double>(after[i].u_prev[0]) - exx) / (12.0 * om), ey = std::fabs(static_cast<double>(after[i].u_prev[1]) - exy) / (12.0 * om);
            const double ez = std::fabs(static_cast<double>(after[i].u_prev[2])) / (12.0 * om);
            worst = std::max({worst, ex, ey, ez});
            ierr.row({static_cast<double>(ki), static_cast<double>(i), p[0], p[1], ex, ey});
        }
        turbolbm_g4::judge("P3", std::string("P3_interp_") + key_of(k), worst, clock, "300 positions of numpy default_rng(3)");
        ++ki;
    }
    ierr.write(turbolbm_g4::case_dir("P3") / "p3_interp_error.csv");
}

TEST_CASE("position type: a tracer at xi_x = 4000.25 in a frozen uniform field u_x = 1e-4 moves 1 in 10^4 Euler passes") {
    turbolbm_g4::Clock clock;
    CellField f(Domain{{4100, 4, 4}, {false, true, true}});
    f.fill_u({1e-4f, 0.0f, 0.0f});
    Rig r(dev(), f, InterpKernel::phi2, Integrator::euler);
    r.set.create(std::vector<ParticleRecord>{record_at({4000.25, 1.5, 1.5})});
    const double x0 = pos_of(r.first())[0];
    turbolbm_g4::Csv csv({"pass", "displacement"});
    for (int n = 1; n <= 100; ++n) {
        r.run(100);
        csv.row({100.0 * n, pos_of(r.first())[0] - x0});
    }
    const ParticleRecord p = r.first();
    const double d = pos_of(p)[0] - x0;
    CHECK(p.index[0] == 4001);
    CHECK(p.active == 1);
    csv.write(turbolbm_g4::case_dir("P5") / "p5_displacement.csv");
    turbolbm_g4::judge("P5", "P5", std::fabs(d - 1.0), clock, "displacement " + std::to_string(d));
}
