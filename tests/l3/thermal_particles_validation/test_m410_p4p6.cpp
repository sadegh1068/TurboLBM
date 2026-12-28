#include "m48_rig.hpp"

#include <algorithm>

#include "m4_10_gate.hpp"

using namespace turbolbm::test::m48;

namespace {

const char* key_of(InterpKernel k) { return k == InterpKernel::phi2 ? "phi2" : k == InterpKernel::phi3 ? "phi3" : k == InterpKernel::phi4 ? "phi4" : "phi4p"; }

turbolbm::backend::Device& dev() { return device_for("m4_10_l3_p4"); }

double rel_norm(const std::array<double, 3>& a, const std::array<double, 3>& b, const std::array<double, 3>& norm) {
    std::array<double, 3> d{};
    for (int i = 0; i < 3; ++i) d[i] = a[i] - b[i];
    return max_abs(d) / max_abs(norm);
}

}

TEST_CASE("conservation of force and momentum in two-way coupling at the gate size: 16^3 periodic, 24 particles, 300 steps, four kernels, (a) per-step spread total, (b) momentum after 300 steps") {
    (void)dev();
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv series({"kernel_index", "step", "norm_a"});
    turbolbm_g4::Csv balance({"kernel_index", "step", "P_x", "P_y", "P_z", "impulse_x", "impulse_y", "impulse_z"});
    int ki = 0;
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
        double norm_a = 0.0;
        for (int t = 0; t < kSteps; ++t) {
            tw.drv.run(1);
            const std::array<double, 3> s = field_sum(tw.force_spread());
            spread_after.push_back(s);
            const double na = rel_norm(s, total, total);
            norm_a = std::max(norm_a, na);
            series.row({static_cast<double>(ki), static_cast<double>(t), na});
            if ((t + 1) % 10 == 0) {
                const std::array<double, 3> Pn = tw.momentum();
                balance.row({static_cast<double>(ki), static_cast<double>(t + 1), Pn[0], Pn[1], Pn[2], t * total[0], t * total[1], t * total[2]});
            }
        }
        std::array<double, 3> A{0, 0, 0};
        for (int t = 0; t < kSteps - 1; ++t)
            for (int a = 0; a < 3; ++a) A[a] += spread_after[static_cast<std::size_t>(t)][a];
        const std::array<double, 3> P = tw.momentum();
        const double norm_b = rel_norm(P, A, A);
        CHECK(max_abs(P) > 0.01);
        turbolbm_g4::judge("P4", std::string("P4a_") + key_of(k), norm_a, clock, "300 steps, 24 particles");
        turbolbm_g4::judge("P4", std::string("P4b_") + key_of(k), norm_b, clock, "");
        ++ki;
    }
    series.write(turbolbm_g4::case_dir("P4") / "p4_series.csv");
    balance.write(turbolbm_g4::case_dir("P4") / "p4_balance.csv");
}

TEST_CASE("gather completeness at the gate size: 12^3 periodic, particles at every index cell j - o with the 60 offset combinations, four kernels") {
    turbolbm_g4::Clock clock;
    const CellField f = CellField(Domain{{12, 12, 12}, {true, true, true}});
    turbolbm_g4::Csv csv({"kernel_index", "particles", "norm_a", "norm_b", "max_abs_force"});
    double wa = 0.0, wb = 0.0;
    int ki = 0;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const std::vector<HP> ps = p6_sample(k);
        REQUIRE(ps.size() == (k == InterpKernel::phi2 ? 480u : 3840u));
        GRig r(dev(), f, k, 4096);
        r.set.add(records_of(ps));
        const std::vector<float> out = r.run();
        const double a = max_abs_diff(out, scatter_ref_d(f, k, ps));
        std::array<double, 3> d = field_sum(out);
        const std::array<double, 3> want = force_sum(ps);
        for (int c = 0; c < 3; ++c) d[c] -= want[c];
        const double b = max_abs(d) / max_abs(force_abs_sum(ps));
        const double top = max_abs_diff(out, std::vector<float>(out.size(), 0.0f));
        CHECK(top > 1.0);
        csv.row({static_cast<double>(ki), static_cast<double>(ps.size()), a, b, top});
        MESSAGE("P6 " << key_of(k) << ": (a) " << a << ", (b) " << b);
        wa = std::max(wa, a);
        wb = std::max(wb, b);
        ++ki;
    }
    csv.write(turbolbm_g4::case_dir("P6") / "p6.csv");
    turbolbm_g4::judge("P6", "P6a", wa, clock, "maximum over the four kernels");
    turbolbm_g4::judge("P6", "P6b", wb, clock, "");
}
