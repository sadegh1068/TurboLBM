#include "m48_rig.hpp"

#include <fstream>

using namespace turbolbm::test::m48;

namespace {

turbolbm::backend::Device& dev() { return device_for("m48_momentum"); }

double p4a_threshold(InterpKernel k) { return k == InterpKernel::phi2 ? 4.4e-7 : k == InterpKernel::phi4p ? 1.6e-6 : 1.4e-6; }
constexpr double kP6b = 1.3e-7;

CellField lossy_box() {
    CellField f(Domain{{16, 16, 12}, {false, true, false}});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    f.set_class_where([](int x, int, int z) { return (x == 0 || x == 15) && z > 0 && z < 11; }, CellClass::equilibrium);
    return f;
}

CellField periodic_box_u() {
    CellField f(Domain{{16, 16, 16}, {true, true, true}});
    fill_random_u(f, 48200, 0.1f);
    return f;
}

std::array<double, 3> lost_of(const turbolbm::sim::lagrangian::ParticleState& s) { return turbolbm::test::m47::lost_force(s); }

}

TEST_CASE("adjointness: sum_x F.u equals sum_p F_p.u(x_p) for every kernel with the gather of the device and the double interpolation of the oracle; and with the interpolation of the particle pass on the device; control: another kernel breaks it") {
    CellField f = periodic_box_u();
    const std::vector<HP> ps = random_set(48201, 3000, {0, 0, 0}, {16, 16, 16});
    const double norm = max_abs(force_abs_sum(ps)) * 0.1;
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        GRig r(dev(), f, k, 4096);
        r.set.add(records_of(ps));
        const std::vector<float> F = r.run();
        const double lhs = dot_field(f, F);
        const double rhs = dot_particles(f, k, ps);
        CHECK(std::fabs(lhs - rhs) < 1e-6 * norm);
        for (const InterpKernel other : kKernels)
            if (other != k) CHECK(std::fabs(lhs - dot_particles(f, other, ps)) > 1e-4 * norm);
        turbolbm::test::m47::Rig pass(dev(), f, k, Integrator::euler, 4096);
        pass.set.add(records_of(ps));
        pass.run(1);
        double rhs_device = 0.0;
        for (const ParticleRecord& q : pass.set.read_owned()) {
            const HP before = ps[static_cast<std::size_t>(q.id)];
            REQUIRE(before.id == q.id);
            for (int a = 0; a < 3; ++a) {
                double d = static_cast<double>(q.index[a] - before.i[a]) + (static_cast<double>(q.offset[a]) - static_cast<double>(before.s[a]));
                d -= 16.0 * std::round(d / 16.0);
                rhs_device += static_cast<double>(before.F[a]) * d;
            }
        }
        CHECK(std::fabs(lhs - rhs_device) < 1e-5 * norm);
        for (const InterpKernel other : kKernels)
            if (other != k) CHECK(std::fabs(rhs_device - dot_particles(f, other, ps)) > 1e-4 * norm);
    }
}

TEST_CASE("momentum: spread force plus lost force equals the sum of the particle forces, 24 particles with sigma 1e-4 in a walled box with equilibrium faces, five seeds, each kernel, after the particle pass and the gather (the lost force exact)") {
    const CellField f = lossy_box();
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        double worst = 0.0, worst_no_lost = 0.0;
        for (std::uint64_t seed = 0; seed < 5; ++seed) {
            std::vector<HP> ps = random_set(48210 + seed, 24, {-0.45, 0.0, 0.55}, {15.45, 16.0, 10.45}, 1e-4);
            turbolbm::test::m47::Rig r(dev(), f, k, Integrator::euler, 256);
            r.set.add(records_of(ps));
            SpreadGather gather(dev(), r.set, pass_domain(f), k);
            gather.set_classes(f.cls);
            r.run(1);
            gather.step();
            std::vector<HP> after;
            for (const ParticleRecord& q : r.set.read_owned()) after.push_back(make_hp(q));
            const std::array<double, 3> total = force_sum(after);
            REQUIRE(max_abs(total) > 0.0);
            std::array<double, 3> spread = field_sum(gather.read_force_spread());
            const std::array<double, 3> lost = lost_of(r.set.state());
            std::array<double, 3> d = spread, d_no_lost = spread;
            for (int a = 0; a < 3; ++a) {
                d[a] += lost[a] - total[a];
                d_no_lost[a] -= total[a];
            }
            worst = std::max(worst, max_abs(d) / max_abs(total));
            worst_no_lost = std::max(worst_no_lost, max_abs(d_no_lost) / max_abs(total));
            const std::array<double, 3> lost_host = lost_force_d(f, k, after);
            for (int a = 0; a < 3; ++a) CHECK(std::fabs(lost[a] - lost_host[a]) <= 1e-6 * max_abs(total));
        }
        CHECK(worst < p4a_threshold(k));
        CHECK(worst_no_lost > 10.0 * p4a_threshold(k));
    }
}

TEST_CASE("with walls: 3000 particles with forces of standard deviation 0.2 near walls, equilibrium faces and non-periodic faces: spread plus lost equals the sum of the particle forces within 1.3e-7 of the sum of |F_p|") {
    const CellField f = lossy_box();
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const std::vector<HP> ps = random_set(48220, 3000, {-0.45, 0.0, 0.55}, {15.45, 16.0, 10.45}, 0.2, 6, 0);
        turbolbm::test::m47::Rig r(dev(), f, k, Integrator::euler, 4096);
        r.set.add(records_of(ps));
        SpreadGather gather(dev(), r.set, pass_domain(f), k);
        gather.set_classes(f.cls);
        r.run(1);
        gather.step();
        std::vector<HP> after;
        for (const ParticleRecord& q : r.set.read_owned()) after.push_back(make_hp(q));
        const std::array<double, 3> total = force_sum(after), spread = field_sum(gather.read_force_spread()), lost = lost_of(r.set.state());
        std::array<double, 3> d{};
        for (int a = 0; a < 3; ++a) d[a] = spread[a] + lost[a] - total[a];
        CHECK(max_abs(d) / max_abs(force_abs_sum(after)) < kP6b);
        CHECK(max_abs(lost) > 1.0);
    }
}

TEST_CASE("with the gather: a force-carrying particle held at (8.3, 8.6, 0.8) in a zero field with walls at z = 0 and 11 spreads F_p times (1 - share) with the share 0.2000000, 0.2769861, 0.3500000, 0.3394901; spread plus lost equals F_p within 1e-6 |F_p|") {
    const CellField f = p2b_field();
    const std::array<InterpKernel, 4> ks = kKernels;
    for (const InterpKernel k : ks) {
        INFO("kernel " << kernel_name(k));
        const std::array<float, 3> F{0.0f, 0.0f, -1e-5f};
        turbolbm::test::m47::Rig r(dev(), f, k, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{turbolbm::test::m47::record_at(kP2bStart, turbolbm::test::m47::kKindForceCarrying, F)});
        SpreadGather gather(dev(), r.set, pass_domain(f), k);
        gather.set_classes(f.cls);
        r.run(1);
        gather.step();
        REQUIRE(r.set.read_slots().at(0).active == 1);
        const std::array<double, 3> spread = field_sum(gather.read_force_spread());
        const std::array<double, 3> lost = lost_of(r.set.state());
        const double share = p2b_share(k);
        const double fz = static_cast<double>(F[2]);
        CHECK(std::fabs(spread[2] - fz * (1.0 - share)) <= 1e-6 * std::fabs(fz));
        CHECK(std::fabs(spread[2] + lost[2] - fz) <= 1e-6 * std::fabs(fz));
        CHECK(std::fabs(spread[0]) <= 1e-6 * std::fabs(fz));
        CHECK(std::fabs(spread[1]) <= 1e-6 * std::fabs(fz));
        CHECK(std::fabs(spread[2] - fz) > 0.05 * std::fabs(fz));
    }
}
