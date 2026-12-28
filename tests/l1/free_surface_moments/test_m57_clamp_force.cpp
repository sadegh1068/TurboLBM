#include <doctest/doctest.h>

#include <cmath>
#include <vector>

#include "m57_rig.hpp"

using namespace turbolbm_m57;

namespace {

Par par_clamp(double clamp) {
    Par p;
    p.clamp = clamp;
    return p;
}

const sm::ParamTable& small_table() {
    static const sm::ParamTable t = force_table({1e-3, -1e-3, 2e-3}, {3e-3, 2e-3, -1e-3});
    return t;
}

std::vector<float> static_field(const Oracle& o) {
    const std::size_t N = o.N();
    std::vector<float> f(3 * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const auto c = coords_of(o.d, n);
        const double x = c[0], y = c[1], z = c[2];
        f[n] = static_cast<float>(0.01 * std::sin(0.4 * x + 0.3 * y + 0.2));
        f[N + n] = static_cast<float>(0.01 * std::cos(0.5 * y + 0.35 * z));
        f[2 * N + n] = static_cast<float>(-0.01 * std::sin(0.3 * x + 0.6 * z + 1.0));
    }
    return f;
}

}

TEST_CASE("bring-up: the clamped velocity is what the bring-up writes (clamp active in interface cells), equal to the writing step at times 0 and 2; negative control: under the default clamp the velocities are not limited") {
    const Oracle o = load_oracle("clamp");
    const std::vector<std::size_t> gl = gas_link_cells(o);
    REQUIRE(gl.size() > 20);
    const float c = 0.02f;
    turbolbm_m54::Single& s = rig57(o.d, par_clamp(0.02), Store::f32);
    for (const std::uint64_t t : {0ull, 2ull}) {
        INFO("time " << t);
        const Bring b = bringup_at(s, o, small_table(), t);
        const Moments w = written_at(s, o, small_table(), t);
        CHECK(b.moments_passes == 1);
        CHECK_MESSAGE(cells_differing(b.m.rho, w.rho, 1) == 0, "rho differs between the bring-up and the writing step");
        CHECK_MESSAGE(cells_differing(b.m.u, w.u, 3) == 0, "u differs between the bring-up and the writing step");
        std::size_t at_limit_gas = 0, at_limit_all = 0, above = 0;
        for (std::size_t n = 0; n < o.N(); ++n) {
            if (!updated(o.phase, n)) continue;
            for (std::size_t a = 0; a < 3; ++a) {
                const float v = float_at(b.m.u, a * o.N() + n);
                if (std::fabs(v) > c) ++above;
                if (std::fabs(v) == c) ++at_limit_all;
            }
        }
        std::size_t cells_at_limit_gas = 0;
        for (const std::size_t n : gl) {
            bool at = false;
            for (std::size_t a = 0; a < 3; ++a) at = at || std::fabs(float_at(w.u, a * o.N() + n)) == c;
            cells_at_limit_gas += at ? 1u : 0u;
        }
        at_limit_gas = cells_at_limit_gas;
        CHECK_MESSAGE(above == 0, above << " velocity components of updated cells exceed the clamp " << c << " in the bring-up");
        CHECK_MESSAGE(at_limit_all > 100, "the clamp is not active: " << at_limit_all << " components at the limit");
        MESSAGE("FS-33: " << at_limit_gas << " of " << gl.size() << " interface cells with a gas link have a component at the limit (time " << t << ")");
        CHECK_MESSAGE(at_limit_gas >= 1, "the clamp is not active in any interface cell with a gas link");
    }
    turbolbm_m54::Single& s2 = rig57(o.d, par_clamp(0.57735027), Store::f32);
    const Bring b2 = bringup_at(s2, o, small_table(), 0);
    float vmax = 0.0f;
    for (std::size_t n = 0; n < o.N(); ++n)
        if (updated(o.phase, n))
            for (std::size_t a = 0; a < 3; ++a) vmax = std::max(vmax, std::fabs(float_at(b2.m.u, a * o.N() + n)));
    CHECK_MESSAGE(vmax > 0.05f, "control: without the small clamp the largest component is only " << vmax);
    const Bring b1 = bringup_at(s, o, small_table(), 0);
    std::size_t rho_differs = 0;
    for (const std::size_t n : gl) rho_differs += std::memcmp(&b1.m.rho[4 * n], &b2.m.rho[4 * n], 4) != 0 ? 1u : 0u;
    CHECK_MESSAGE(rho_differs > 0, "control: the density of the interface cells with a gas link does not depend on the clamp");
}

TEST_CASE("D2 module force.static with a non-zero field: the bring-up equals the writing step of that model (times 0 and 2); negative control: the bring-up with a zero field differs") {
    const Oracle o = load_oracle("drop");
    Par p = par_of_drop(o);
    p.static_force = true;
    turbolbm_m54::Single& s = rig57(o.d, p, Store::f32);
    const std::vector<float> field = static_field(o);
    const std::vector<float> zeros(3 * o.N(), 0.0f);
    const sm::ParamTable tab = default_table();
    for (const std::uint64_t t : {0ull, 2ull}) {
        INFO("time " << t);
        const Bring b = bringup_at(s, o, tab, t, &field);
        const Moments w = written_at(s, o, tab, t, &field);
        CHECK(b.moments_passes == 1);
        const std::size_t dr = cells_differing(b.m.rho, w.rho, 1), du = cells_differing(b.m.u, w.u, 3);
        CHECK_MESSAGE(dr == 0, dr << " cells differ in rho between the bring-up and the writing step of the model with force.static");
        CHECK_MESSAGE(du == 0, du << " cells differ in u between the bring-up and the writing step of the model with force.static");
        CHECK_MESSAGE(raw_differences(b.before, b.after).empty(), "the bring-up changed the raw state");
        const Bring z = bringup_at(s, o, tab, t, &zeros);
        CHECK_MESSAGE(cells_differing(b.m.u, z.m.u, 3) > 100, "control: the static field of amplitude 0.01 changes fewer than 100 cells of u");
        CHECK_MESSAGE(cells_differing(b.m.rho, z.m.rho, 1) > 0, "control: the static field changes no density");
    }
}

TEST_CASE("D2 module force.static with an allocated field of zeros: the bring-up is bit-identical to the model without the module; negative control: one non-zero component in one interface cell breaks the identity") {
    const Oracle o = load_oracle("drop");
    const Par plain = par_of_drop(o);
    Par stat = plain;
    stat.static_force = true;
    turbolbm_m54::Single& sp = rig57(o.d, plain, Store::f32);
    turbolbm_m54::Single& ss = rig57(o.d, stat, Store::f32);
    const sm::ParamTable tab = default_table();
    const std::vector<std::size_t> gl = gas_link_cells(o);
    REQUIRE_FALSE(gl.empty());
    std::vector<float> zeros(3 * o.N(), 0.0f);
    for (const std::uint64_t t : {0ull, 2ull}) {
        INFO("time " << t);
        const Bring a = bringup_at(sp, o, tab, t);
        const Bring b = bringup_at(ss, o, tab, t, &zeros);
        const std::size_t dr = cells_differing(a.m.rho, b.m.rho, 1), du = cells_differing(a.m.u, b.m.u, 3);
        CHECK_MESSAGE(dr == 0, dr << " cells differ in rho between the model without force.static and the model with a zero field");
        CHECK_MESSAGE(du == 0, du << " cells differ in u between the model without force.static and the model with a zero field");
        std::vector<float> one = zeros;
        one[gl[gl.size() / 2]] = 1.0e-3f;
        const Bring c = bringup_at(ss, o, tab, t, &one);
        CHECK_MESSAGE(cells_differing(a.m.u, c.m.u, 3) + cells_differing(a.m.rho, c.m.rho, 1) > 0, "control: a static force of 1e-3 at one interface cell changes no value of the bring-up");
    }
}
