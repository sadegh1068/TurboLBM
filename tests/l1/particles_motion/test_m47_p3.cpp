#include "m47_rig.hpp"

#include <fstream>

using namespace turbolbm::test::m47;

namespace {

turbolbm::backend::Device& dev() { return device("m47_p3"); }

struct Outcome {
    double end_error = 0.0;
    double max_path_dev = 0.0;
    double radius_end = 0.0;
};

Outcome run_rotation(const Rotation& rot, InterpKernel k, Integrator integ, std::ofstream* csv, int every) {
    const CellField f = rot.field();
    Rig r(dev(), f, k, integ);
    r.set.create(std::vector<ParticleRecord>{record_at(rot.start())});
    Outcome o;
    Tracer host = make_tracer(rot.start());
    std::array<double, 3> p = rot.start();
    for (int n = 1; n <= rot.n_rev; ++n) {
        r.pass.step();
        host_pass(f, k, integ, host);
        if (n % every == 0 || n == rot.n_rev) {
            p = pos_of(r.first());
            const std::array<double, 3> ex = rot.exact_at(n);
            const double dev_path = dist3(p, ex);
            o.max_path_dev = std::max(o.max_path_dev, dev_path);
            if (csv != nullptr) {
                const double radius = std::hypot(p[0] - rot.cx, p[1] - rot.cy) - rot.R0;
                *csv << kernel_name(k) << ',' << integrator_name(integ) << ',' << n << ',' << p[0] << ',' << p[1] << ',' << p[2] << ',' << radius << ',' << dev_path << ',' << dist3(pos_of(host), ex) << '\n';
            }
        }
    }
    REQUIRE(r.first().active == 1);
    o.end_error = dist3(p, rot.start());
    o.radius_end = std::hypot(p[0] - rot.cx, p[1] - rot.cy) - rot.R0;
    CHECK(dist3(p, pos_of(host)) < 1e-4);
    return o;
}

struct Ref {
    InterpKernel k;
    double euler_ref, euler_thr, ab_ref, ab_thr;
};

}

TEST_CASE("tracer in solid-body rotation: Euler and Adams-Bashforth errors after one revolution within the documented thresholds and not below half the references, for the four kernels; control: Euler fails the Adams-Bashforth thresholds") {
    const Ref refs[] = {{InterpKernel::phi2, 9.92e-2, 1.49e-1, 2.63e-4, 3.95e-4}, {InterpKernel::phi3, 9.92e-2, 1.49e-1, 2.62e-4, 3.93e-4}, {InterpKernel::phi4, 9.92e-2, 1.49e-1, 2.61e-4, 3.92e-4},
                        {InterpKernel::phi4p, 9.91e-2, 1.49e-1, 3.43e-3, 5.15e-3}};
    const Rotation rot;
    std::ofstream traj(out_dir("m47_p3_rotation") / "trajectory.csv");
    traj << "kernel,integrator,pass,x,y,z,radius_error,dist_exact_device,dist_exact_host\n";
    std::ofstream sum(out_dir("m47_p3_rotation") / "summary.csv");
    sum << "kernel,integrator,end_error,reference,threshold\n";
    for (const Ref& ref : refs) {
        INFO("kernel " << kernel_name(ref.k));
        const Outcome e = run_rotation(rot, ref.k, Integrator::euler, &traj, 20);
        const Outcome a = run_rotation(rot, ref.k, Integrator::adams_bashforth, &traj, 20);
        sum << kernel_name(ref.k) << ",euler," << e.end_error << ',' << ref.euler_ref << ',' << ref.euler_thr << '\n';
        sum << kernel_name(ref.k) << ",ab2," << a.end_error << ',' << ref.ab_ref << ',' << ref.ab_thr << '\n';
        CHECK(e.end_error <= ref.euler_thr);
        CHECK(e.end_error >= 0.5 * ref.euler_ref);
        CHECK(a.end_error <= ref.ab_thr);
        CHECK(a.end_error >= 0.5 * ref.ab_ref);
        CHECK(e.radius_end == doctest::Approx(rot.R0 * (std::pow(1.0 + rot.omega() * rot.omega(), rot.n_rev / 2.0) - 1.0)).epsilon(0.03));
        CHECK(std::fabs(a.radius_end) < 0.02 * e.radius_end);
        CHECK(e.end_error > 15.0 * ref.ab_thr);
        if (ref.k != InterpKernel::phi4p) CHECK(e.end_error > 100.0 * ref.ab_thr);
    }
}

TEST_CASE("order of the integrators by step halving: the Euler error halves and the Adams-Bashforth error falls by 4 when the passes per revolution double (phi2 and phi4)") {
    for (const InterpKernel k : {InterpKernel::phi2, InterpKernel::phi4}) {
        INFO("kernel " << kernel_name(k));
        double e[3], a[3];
        const int n[3] = {1000, 2000, 4000};
        for (int i = 0; i < 3; ++i) {
            Rotation rot;
            rot.n_rev = n[i];
            e[i] = run_rotation(rot, k, Integrator::euler, nullptr, 1000).end_error;
            a[i] = run_rotation(rot, k, Integrator::adams_bashforth, nullptr, 1000).end_error;
        }
        CHECK(e[0] / e[1] == doctest::Approx(2.0).epsilon(0.06));
        CHECK(e[1] / e[2] == doctest::Approx(2.0).epsilon(0.06));
        CHECK(a[0] / a[1] == doctest::Approx(4.0).epsilon(0.10));
        CHECK(a[1] / a[2] == doctest::Approx(4.0).epsilon(0.18));
        CHECK(e[0] / e[1] < 3.0);
        CHECK(a[0] / a[1] > 3.0);
    }
}
