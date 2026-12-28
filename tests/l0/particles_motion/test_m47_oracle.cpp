#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "../../common/m47_oracle.hpp"

using namespace turbolbm::test::m47;

TEST_CASE("oracle: deactivation passes of (a) walls, (c) domain faces, (d) outlet are the documented table for every kernel") {
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        {
            const CellField f = p2a_field();
            Tracer t = make_tracer(kP2aStart);
            CHECK(host_run_until_lost(f, k, Integrator::euler, t, 3000) == p2a_time(k));
            CHECK(t.why == Reason::wall);
        }
        {
            const CellField f = p2c_field();
            Tracer t = make_tracer(kP2cdStart);
            CHECK(host_run_until_lost(f, k, Integrator::euler, t, 3000) == kP2cTime);
            CHECK(t.why == Reason::face);
        }
        {
            const CellField f = p2d_field();
            Tracer t = make_tracer(kP2cdStart);
            CHECK(host_run_until_lost(f, k, Integrator::euler, t, 3000) == kP2dTime);
            CHECK(t.why == Reason::outlet);
            CHECK(std::isfinite(t.last_v[0]));
        }
    }
}

TEST_CASE("oracle: with every plane fluid the clamped out-of-grid nodes contribute zero and the loss passes are 170, 174, 181, 181; taking the clamped fluid cell from the field gives the old (161) behaviour") {
    CellField f(Domain{{16, 16, 12}, {false, true, true}});
    f.fill_u({0.02f, 0.0f, 0.0f});
    const int expect[4] = {170, 174, 181, 181};
    int i = 0;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Tracer t = make_tracer(kP2cdStart);
        CHECK(host_run_until_lost(f, k, Integrator::euler, t, 3000) == expect[i++]);
        CHECK(t.why == Reason::face);
        Tracer w = make_tracer(kP2cdStart);
        Rules old_rule;
        old_rule.fluid_outside_from_field = true;
        CHECK(host_run_until_lost(f, k, Integrator::euler, w, 3000, old_rule) == kP2cTime);
    }
}

TEST_CASE("oracle negative controls: out-of-domain nodes as zero velocity, wall nodes from the field, a missing wall test and unexcluded pressure nodes change the result") {
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        {
            const CellField f = p2c_field();
            Rules r;
            r.outside_as_zero = true;
            Tracer t = make_tracer(kP2cdStart);
            const int n = host_run_until_lost(f, k, Integrator::euler, t, 3000, r);
            CHECK(n != kP2cTime);
        }
        {
            const CellField f = p2a_field();
            Rules r;
            r.walls_from_field = true;
            Tracer t = make_tracer(kP2aStart);
            const int n = host_run_until_lost(f, k, Integrator::euler, t, 3000, r);
            CHECK(n != p2a_time(k));
        }
        {
            const CellField f = p2a_field();
            Rules r;
            r.nearest_ignored = true;
            Tracer t = make_tracer(kP2aStart);
            const int n = host_run_until_lost(f, k, Integrator::euler, t, 3000, r);
            CHECK(n != p2a_time(k));
        }
        {
            const CellField f = p2d_field();
            const std::array<int, 3> idx{14, 8, 6};
            const std::array<float, 3> s{0.4f, 0.6f, 0.4f};
            const InterpResult good = interp_f(f, k, idx, s);
            CHECK(std::isfinite(good.u[0]));
            Rules r;
            r.pressure_as_node = true;
            const InterpResult bad = interp_f(f, k, idx, s, r);
            CHECK(std::isnan(bad.u[0]));
            CHECK(good.u[0] == doctest::Approx(0.02).epsilon(1e-6));
        }
    }
    {
        CellField f(Domain{{16, 16, 12}, {false, true, true}});
        f.fill_u({0.1f, 0.0f, 0.0f});
        const std::array<int, 3> idx{0, 8, 6};
        const std::array<float, 3> s{0.3f, 0.5f, 0.5f};
        const AxisNodes ax = axis_nodes(InterpKernel::phi4, 0, 0.3f);
        const double expect = static_cast<double>(0.1f) * (1.0 - ax.wd[0]);
        CHECK(interp_d(f, InterpKernel::phi4, idx, s)[0] == doctest::Approx(expect).epsilon(1e-12));
        Rules r;
        r.fluid_outside_from_field = true;
        CHECK(interp_f(f, InterpKernel::phi4, idx, s, r).u[0] == doctest::Approx(0.1).epsilon(1e-5));
        CHECK(std::fabs(interp_f(f, InterpKernel::phi4, idx, s).u[0] - 0.1) > 1e-3);
    }
}

TEST_CASE("oracle: the lost share of a particle at xi = (8.3, 8.6, 0.8) is the table value, 0.2000000, 0.2769861, 0.3500000, 0.3394901; a tracer far from walls loses nothing") {
    const CellField f = p2b_field();
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const Tracer t = make_tracer(kP2bStart);
        CHECK(lost_share_d(f, k, t.i, t.s) == doctest::Approx(p2b_share(k)).epsilon(1e-7));
        CHECK(deactivation_reason(f, t) == Reason::none);
        const Tracer mid = make_tracer({8.3, 8.6, 6.4});
        CHECK(lost_share_d(f, k, mid.i, mid.s) == 0.0);
    }
}

TEST_CASE("oracle: Euler and Adams-Bashforth errors after one revolution match the documented references, and the orders by step halving are 1 and 2") {
    const Rotation rot;
    struct Ref { InterpKernel k; double euler, ab; };
    const Ref refs[] = {{InterpKernel::phi2, 9.92e-2, 2.63e-4}, {InterpKernel::phi3, 9.92e-2, 2.62e-4}, {InterpKernel::phi4, 9.92e-2, 2.61e-4}, {InterpKernel::phi4p, 9.91e-2, 3.43e-3}};
    auto final_error = [](const Rotation& r, InterpKernel k, Integrator integ) {
        const CellField f = r.field();
        Tracer t = make_tracer(r.start());
        for (int n = 0; n < r.n_rev; ++n) host_pass(f, k, integ, t);
        REQUIRE(t.active);
        return dist3({xi_of(t, 0), xi_of(t, 1), xi_of(t, 2)}, r.start());
    };
    for (const Ref& ref : refs) {
        INFO("kernel " << kernel_name(ref.k));
        const double e = final_error(rot, ref.k, Integrator::euler), a = final_error(rot, ref.k, Integrator::adams_bashforth);
        CHECK(e == doctest::Approx(ref.euler).epsilon(0.03));
        CHECK(a == doctest::Approx(ref.ab).epsilon(0.10));
        CHECK(a < ref.euler / 20.0);
    }
    for (const InterpKernel k : {InterpKernel::phi2, InterpKernel::phi4}) {
        INFO("kernel " << kernel_name(k));
        Rotation r1 = rot, r2 = rot;
        r1.n_rev = 1000;
        r2.n_rev = 2000;
        Rotation r3 = rot;
        r3.n_rev = 4000;
        const double e1 = final_error(r1, k, Integrator::euler), e2 = final_error(r2, k, Integrator::euler), e3 = final_error(r3, k, Integrator::euler);
        CHECK(e1 / e2 == doctest::Approx(2.0).epsilon(0.05));
        CHECK(e2 / e3 == doctest::Approx(2.0).epsilon(0.05));
        const double a1 = final_error(r1, k, Integrator::adams_bashforth), a2 = final_error(r2, k, Integrator::adams_bashforth), a3 = final_error(r3, k, Integrator::adams_bashforth);
        CHECK(a1 / a2 == doctest::Approx(4.0).epsilon(0.08));
        CHECK(a2 / a3 == doctest::Approx(4.0).epsilon(0.15));
    }
}

TEST_CASE("oracle: index plus offset moves 1.0000536 in 10^4 steps of 10^-4 at xi = 4000.25; a single FP32 coordinate does not move at all") {
    CellField f(Domain{{4100, 4, 4}, {false, true, true}});
    f.fill_u({1e-4f, 0.0f, 0.0f});
    Tracer t = make_tracer({4000.25, 1.5, 1.5});
    const double x0 = xi_of(t, 0);
    for (int n = 0; n < 10000; ++n) host_pass(f, InterpKernel::phi2, Integrator::euler, t);
    const double d = xi_of(t, 0) - x0;
    CHECK(std::fabs(d - 1.0) == doctest::Approx(5.4e-5).epsilon(0.2));
    CHECK(std::fabs(d - 1.0) < 5.4e-4);
    CHECK(t.i[0] == 4001);
    float x = 4000.25f;
    for (int n = 0; n < 10000; ++n) x = x + 1e-4f;
    CHECK(static_cast<double>(x) - 4000.25 == 0.0);
}

TEST_CASE("oracle: kernel weights sum to 1, the node sets contain every non-zero weight, phi2, phi3 and phi4 interpolate a linear field exactly and phi4' does not, phi2 of x^2 has the error s(1-s)") {
    std::mt19937_64 g(47001);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double max_sum_err = 0.0, max_lin[4] = {0, 0, 0, 0};
    for (int n = 0; n < 20000; ++n) {
        const float s = static_cast<float>(uni(g));
        for (int ki = 0; ki < 4; ++ki) {
            const InterpKernel k = kKernels[ki];
            const AxisNodes a = axis_nodes(k, 10, s);
            double sum = 0.0, first = 0.0;
            for (int j = 0; j < a.count; ++j) {
                sum += a.wd[j];
                first += a.wd[j] * (a.node[j] - 10 - static_cast<double>(s));
            }
            max_sum_err = std::max(max_sum_err, std::fabs(sum - 1.0));
            max_lin[ki] = std::max(max_lin[ki], std::fabs(first));
            const int lo = a.node[0] - 1, hi = a.node[a.count - 1] + 1;
            CHECK(phi_d(k, static_cast<double>(s) - (lo - 10)) == 0.0);
            CHECK(phi_d(k, static_cast<double>(s) - (hi - 10)) == 0.0);
            if (k == InterpKernel::phi2) {
                double q = 0.0;
                for (int j = 0; j < a.count; ++j) q += a.wd[j] * (a.node[j] - 10.0) * (a.node[j] - 10.0);
                CHECK(q - static_cast<double>(s) * s == doctest::Approx(static_cast<double>(s) * (1.0 - s)).epsilon(1e-12));
            }
        }
    }
    CHECK(max_sum_err < 1e-14);
    CHECK(max_lin[0] < 1e-14);
    CHECK(max_lin[1] < 1e-14);
    CHECK(max_lin[2] < 1e-14);
    CHECK(max_lin[3] > 1e-4);
    CHECK(axis_nodes(InterpKernel::phi2, 5, 0.3f).node[0] == 5);
    CHECK(axis_nodes(InterpKernel::phi2, 5, 0.3f).node[1] == 6);
    CHECK(axis_nodes(InterpKernel::phi3, 5, 0.3f).node[0] == 4);
    CHECK(axis_nodes(InterpKernel::phi3, 5, 0.7f).node[0] == 5);
    CHECK(axis_nodes(InterpKernel::phi3, 5, 0.7f).node[2] == 7);
    CHECK(axis_nodes(InterpKernel::phi4, 5, 0.3f).node[0] == 4);
    CHECK(axis_nodes(InterpKernel::phi4p, 5, 0.3f).node[3] == 7);
}

TEST_CASE("oracle: the carry rule keeps the offset in [0, 1): s' = 0, a tiny negative s', s' = 1, a displacement of -0.999") {
    int i = 5;
    float s = 0.5f;
    carry(i, s, -0.5f);
    CHECK(i == 5);
    CHECK(s == 0.0f);
    i = 5;
    s = 0.0f;
    carry(i, s, -1e-9f);
    CHECK(i == 5);
    CHECK(s == 0.0f);
    i = 5;
    s = 0.5f;
    carry(i, s, 0.5f);
    CHECK(i == 6);
    CHECK(s == 0.0f);
    i = 5;
    s = 0.25f;
    carry(i, s, -0.999f);
    CHECK(i == 4);
    CHECK(s >= 0.0f);
    CHECK(s < 1.0f);
    CHECK(i + static_cast<double>(s) == doctest::Approx(5.25 - 0.999).epsilon(1e-6));
}
