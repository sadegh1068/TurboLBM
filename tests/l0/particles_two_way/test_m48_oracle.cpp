#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>

#include "../../common/m48_oracle.hpp"

using namespace turbolbm::test::m48;

TEST_CASE("kernel normalisation (host oracle): the weights of the node set sum to 1 per axis, for every kernel and 20000 random offsets (double 1e-12, FP32 1e-6)") {
    std::mt19937_64 g(48001);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    for (const InterpKernel k : kKernels) {
        INFO(kernel_name(k));
        double worst_d = 0.0, worst_f = 0.0;
        for (int n = 0; n < 20000; ++n) {
            const AxisNodes a = axis_nodes(k, 0, std::min(uf(g), std::nextafter(1.0f, 0.0f)));
            double sd = 0.0;
            float sf = 0.0f;
            for (int m = 0; m < a.count; ++m) {
                sd += a.wd[m];
                sf += a.wf[m];
            }
            worst_d = std::max(worst_d, std::fabs(sd - 1.0));
            worst_f = std::max(worst_f, std::fabs(static_cast<double>(sf) - 1.0));
        }
        CHECK(worst_d < 1e-12);
        CHECK(worst_f < 1e-6);
    }
}

TEST_CASE("oracle: the ordered FP32 gather of 2.6 agrees with the direct scatter in double within the P6 (a) threshold 4.3e-5 and the total force within 1.3e-7; control: three bins per axis for phi3 miss forces") {
    CellField f(Domain{{12, 12, 12}, {true, true, true}});
    for (const InterpKernel k : kKernels) {
        INFO(kernel_name(k));
        const std::vector<HP> ps = p6_set(k, 48002);
        REQUIRE(ps.size() == (k == InterpKernel::phi2 ? 480u : 3840u));
        const std::vector<float> g = gather_ref_f32(f, k, ps);
        const std::vector<double> s = scatter_ref_d(f, k, ps);
        CHECK(max_abs_diff(g, s) < 4.3e-5);
        const double norm = max_abs(force_abs_sum(ps));
        std::array<double, 3> d = field_sum(g);
        for (int a = 0; a < 3; ++a) d[a] -= force_sum(ps)[a];
        CHECK(max_abs(d) / norm < 1.3e-7);
        CHECK(max_abs_diff(g, s) > 0.0);
    }
    const std::vector<HP> ps = p6_set(InterpKernel::phi3, 48002);
    const std::vector<double> s = scatter_ref_d(f, InterpKernel::phi3, ps);
    for (const std::vector<int>& three : {std::vector<int>{-1, 0, 1}, std::vector<int>{-1, 0, 2}, std::vector<int>{-1, 1, 2}, std::vector<int>{0, 1, 2}}) {
        const std::vector<float> g3 = gather_ref_f32(f, InterpKernel::phi3, ps, three);
        CHECK(max_abs_diff(g3, s) > 0.05);
    }
}

TEST_CASE("negative control of the bit-identity tests: a scatter in FP32 in two particle orders differs in the last bits in many cells, the gather order of 2.6 does not depend on the order of the list") {
    CellField f(Domain{{16, 16, 16}, {true, true, true}});
    const std::vector<HP> ps = random_set(48003, 3000, {0, 0, 0}, {16, 16, 16});
    std::vector<int> fwd(ps.size()), rev(ps.size());
    std::iota(fwd.begin(), fwd.end(), 0);
    std::iota(rev.rbegin(), rev.rend(), 0);
    for (const InterpKernel k : {InterpKernel::phi2, InterpKernel::phi3, InterpKernel::phi4p}) {
        INFO(kernel_name(k));
        const std::vector<float> a = scatter_f32_in_order(f, k, ps, fwd);
        const std::vector<float> b = scatter_f32_in_order(f, k, ps, rev);
        CHECK(differing_bits(a, b) > 100);
        std::vector<HP> shuffled = ps;
        std::mt19937_64 g(48004);
        std::shuffle(shuffled.begin(), shuffled.end(), g);
        CHECK(differing_bits(gather_ref_f32(f, k, ps), gather_ref_f32(f, k, shuffled)) == 0);
    }
}

TEST_CASE("normalisation and (e) adjointness (host oracle, double): total spread force equals the particle forces, and sum_x F.u equals sum_p F_p.u(x_p) for every kernel; control: different kernels break the equality") {
    CellField f(Domain{{16, 16, 16}, {true, true, true}});
    fill_random_u(f, 48005, 0.1f);
    const std::vector<HP> ps = random_set(48006, 500, {0, 0, 0}, {16, 16, 16});
    const double norm = max_abs(force_abs_sum(ps)) * 0.1;
    for (const InterpKernel k : kKernels) {
        INFO(kernel_name(k));
        const std::vector<double> s = scatter_ref_d(f, k, ps);
        std::array<double, 3> d = field_sum(s);
        for (int a = 0; a < 3; ++a) d[a] -= force_sum(ps)[a];
        CHECK(max_abs(d) < 1e-9);
        const double lhs = dot_field(f, s), rhs = dot_particles(f, k, ps);
        CHECK(std::fabs(lhs - rhs) < 1e-9 * norm);
        for (const InterpKernel other : kKernels) {
            if (other == k) continue;
            CHECK(std::fabs(lhs - dot_particles(f, other, ps)) > 1e-6 * norm);
        }
    }
}

TEST_CASE("oracle: in a walled box the scattered force plus the lost force equals the force of the particles (double), the wall and equilibrium cells receive nothing") {
    CellField f(Domain{{16, 16, 12}, {true, true, false}});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    f.set_class_where([](int x, int, int z) { return x == 5 && z > 3 && z < 8; }, CellClass::equilibrium);
    const std::vector<HP> ps = random_set(48007, 400, {0, 0, 0.55}, {16, 16, 10.45});
    for (const InterpKernel k : kKernels) {
        INFO(kernel_name(k));
        const std::vector<double> s = scatter_ref_d(f, k, ps);
        std::array<double, 3> t = field_sum(s);
        const std::array<double, 3> lost = lost_force_d(f, k, ps), want = force_sum(ps);
        for (int a = 0; a < 3; ++a) t[a] += lost[a] - want[a];
        CHECK(max_abs(t) < 1e-9);
        CHECK(max_abs(lost) > 0.1);
        for (int z = 0; z < 12; ++z)
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x)
                    if (f.cls_at(x, y, z) != CellClass::fluid)
                        for (int a = 0; a < 3; ++a) CHECK(s[a * f.n() + f.at(x, y, z)] == 0.0);
    }
}
