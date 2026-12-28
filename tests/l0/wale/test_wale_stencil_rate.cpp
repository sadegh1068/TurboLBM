#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>
#include <iterator>
#include <string>

#include "sgw_1_rig.hpp"

using namespace turbolbm_sgw1;

namespace {

wl::Side node(double v1) { return wl::Side{wl::Nb::node, v1, false, 0.0}; }
wl::Side node2(double v1, double v2) { return wl::Side{wl::Nb::node, v1, true, v2}; }
wl::Side wall(double v) { return wl::Side{wl::Nb::wall, v, false, 0.0}; }
wl::Side absent() { return wl::Side{wl::Nb::absent, 0.0, false, 0.0}; }

struct Quad {
    double c0, c1, c2;
    double operator()(double x) const { return c0 + c1 * x + c2 * x * x; }
};

}

TEST_CASE("stencil rows: exact for quadratics (second order) and linear functions (first order); X/X is zero") {
    Rng rng(31337);
    double worst = 0.0;
    int rows_checked = 0;
    for (int n = 0; n < 50; ++n) {
        const Quad q{rng.uni(-1.0, 1.0), rng.uni(-1.0, 1.0), rng.uni(-1.0, 1.0)};
        const Quad lin{q.c0, q.c1, 0.0};
        const double q0 = q(0.0), l0 = lin(0.0);
        const auto expect = [&](const char* row, double got, double want) {
            const double err = std::fabs(got - want);
            worst = std::max(worst, err);
            CHECK_MESSAGE(err <= 1e-13, "row " << row << ": " << got << " against " << want);
            ++rows_checked;
        };
        expect("N/N", wl::ddx(node(q(-1.0)), q0, node(q(1.0))), q.c1);
        expect("N/W", wl::ddx(node(q(-1.0)), q0, wall(q(0.5))), q.c1);
        expect("W/N", wl::ddx(wall(q(-0.5)), q0, node(q(1.0))), q.c1);
        expect("W/W", wl::ddx(wall(q(-0.5)), q0, wall(q(0.5))), q.c1);
        expect("N/X (far node)", wl::ddx(node2(q(-1.0), q(-2.0)), q0, absent()), q.c1);
        expect("X/N (far node)", wl::ddx(absent(), q0, node2(q(1.0), q(2.0))), q.c1);
        expect("N/X (no far node), linear", wl::ddx(node(lin(-1.0)), l0, absent()), lin.c1);
        expect("X/N (no far node), linear", wl::ddx(absent(), l0, node(lin(1.0))), lin.c1);
        expect("W/X, linear", wl::ddx(wall(lin(-0.5)), l0, absent()), lin.c1);
        expect("X/W, linear", wl::ddx(absent(), l0, wall(lin(0.5))), lin.c1);
        expect("N/X (no far node) q0 - q(-1)", wl::ddx(node(q(-1.0)), q0, absent()), q.c1 - q.c2);
        expect("X/N (no far node) q(1) - q0", wl::ddx(absent(), q0, node(q(1.0))), q.c1 + q.c2);
        expect("W/X 2 (q0 - w-)", wl::ddx(wall(q(-0.5)), q0, absent()), q.c1 - 0.5 * q.c2);
        expect("X/W 2 (w+ - q0)", wl::ddx(absent(), q0, wall(q(0.5))), q.c1 + 0.5 * q.c2);
        CHECK(wl::ddx(absent(), q0, absent()) == 0.0);
        expect("N/N with far values attached", wl::ddx(node2(q(-1.0), 1e6), q0, node2(q(1.0), -1e6)), q.c1);
    }
    CHECK(rows_checked == 50 * 15);
    CHECK_MESSAGE(worst <= 1e-13, "largest error of a stencil row " << worst);
}

TEST_CASE("stencil negative control: a central difference with the wall value at distance 1 gives 3/4 of the slope") {
    Rng rng(5);
    for (int n = 0; n < 20; ++n) {
        const double c1 = rng.uni(0.1, 1.0) * (rng.index(2) ? 1.0 : -1.0);
        const Quad lin{0.0, c1, 0.0};
        const double wrong = wl::ddx(node(lin(-1.0)), lin(0.0), node(lin(0.5)));
        CHECK(std::fabs(wrong - 0.75 * c1) <= 1e-14);
        const double right = wl::ddx(node(lin(-1.0)), lin(0.0), wall(lin(0.5)));
        CHECK(std::fabs(right - c1) <= 1e-13);
        CHECK(std::fabs(wrong - right) > 0.2 * std::fabs(c1));
    }
}

TEST_CASE("a moving wall enters with its velocity and a resting wall with 0: the half-way row on a shear profile") {
    const double s = 0.05, y0 = 0.0, yw = y0 + 0.5;
    const auto u = [&](double y) { return s * (yw - y); };
    CHECK(std::fabs(wl::ddx(node(u(y0 - 1.0)), u(y0), wall(0.0)) - (-s)) <= 1e-15);
    const double uw = 0.02;
    const auto v = [&](double y) { return uw + s * (yw - y); };
    CHECK(std::fabs(wl::ddx(node(v(y0 - 1.0)), v(y0), wall(uw)) - (-s)) <= 1e-15);
}

TEST_CASE("rate: omega = omega0 / (1 + 3 omega0 nu) = 1 / (1 / omega0 + 3 nu); the TRT rates come from the unchanged TRT fragment") {
    Rng rng(2026);
    double worst = 0.0;
    for (int n = 0; n < 1000; ++n) {
        const float w0 = static_cast<float>(rng.uni(1.0, 1.9996)), nu = static_cast<float>(rng.uni(0.0, 0.1));
        const double want = 1.0 / (1.0 / static_cast<double>(w0) + 3.0 * static_cast<double>(nu));
        worst = std::max(worst, rel(static_cast<double>(wl::omega(w0, nu)), want));
    }
    CHECK_MESSAGE(worst <= 2e-7, "largest relative error of omega(): " << worst);
    CHECK(wl::omega(1.0f, 0.0f) == 1.0f);

    const std::filesystem::path frag = std::filesystem::path(TURBOLBM_SOURCE_DIR) / "modules" / "collision" / "trt" / "trt_collide_noforce.clh";
    std::ifstream in(frag, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot read " << frag.string());
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK_MESSAGE(contains(text, "const float omega_m = 1.0f / (P.trt_lambda / (1.0f / f.omega - 0.5f) + 0.5f);"), "the TRT fragment does not form omega^- from f.omega");
    {
        const float lambda = 3.0f / 16.0f, w0 = 1.6f, nu = 0.01f;
        const float w = wl::omega(w0, nu);
        const float omega_m = 1.0f / (lambda / (1.0f / w - 0.5f) + 0.5f);
        const double tau = 1.0 / 1.6 + 3.0 * 0.01, tau_m = (3.0 / 16.0) / (tau - 0.5) + 0.5;
        CHECK(rel(static_cast<double>(w), 1.0 / tau) <= 2e-7);
        CHECK(rel(1.0 / static_cast<double>(w), tau) <= 2e-7);
        CHECK(rel(static_cast<double>(omega_m), 1.0 / tau_m) <= 1e-5);
    }
}
