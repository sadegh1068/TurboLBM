#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

Box junction_box(std::array<double, 3> inlet, double tau0) {
    Box b;
    b.shape = {48, 32, 4};
    b.tau0 = tau0;
    b.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}, {"x-", cond("EquilibriumBoundary", inlet, 1.0)}, {"x+", open_face(0.25)}};
    return b;
}

}

TEST_CASE("OPEN wall junction, row A: the rest state with a zero inlet is bit-exact for 200 steps") {
    ol::Simulation sim = make(junction_box({0.0, 0.0, 0.0}, 0.8));
    sim.run(200);
    const Raw raw = read_raw(sim, "f32");
    CHECK_MESSAGE(nonzero_slots(raw) == 0u, nonzero_slots(raw) << " raw slots are not numerically zero");
    const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
    std::size_t bad = 0;
    for (std::uint32_t k = 0; k < 4; ++k)
        for (std::uint32_t j = 1; j < 31; ++j)
            for (std::uint32_t i = 0; i < 48; ++i) {
                if (rho(0, i, j, k) != 1.0f) ++bad;
                for (std::uint32_t a = 0; a < 3; ++a)
                    if (u(a, i, j, k) != 0.0f) ++bad;
            }
    CHECK_MESSAGE(bad == 0u, bad << " values of rho, u away from (1, 0) in the cells that are not wall");
}

TEST_CASE("OPEN wall junction, row B: inlet (0.05, 0, 0), tau = 0.8, 5000 steps stay finite, |u| < 0.3 and 0.9 < rho < 1.1") {
    ol::Simulation sim = make(junction_box({0.05, 0.0, 0.0}, 0.8));
    double umax = 0.0, rmin = 10.0, rmax = 0.0;
    bool finite = true;
    for (int step = 100; step <= 5000; step += 100) {
        sim.run(100);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        for (std::uint32_t k = 0; k < 4; ++k)
            for (std::uint32_t j = 1; j < 31; ++j)
                for (std::uint32_t i = 0; i < 48; ++i) {
                    const double r = rho(0, i, j, k), sp = std::sqrt(static_cast<double>(u(0, i, j, k)) * u(0, i, j, k) + static_cast<double>(u(1, i, j, k)) * u(1, i, j, k) + static_cast<double>(u(2, i, j, k)) * u(2, i, j, k));
                    if (!std::isfinite(r) || !std::isfinite(sp)) finite = false;
                    umax = std::max(umax, sp);
                    rmin = std::min(rmin, r);
                    rmax = std::max(rmax, r);
                }
        REQUIRE_MESSAGE(finite, "a non-finite value at step " << step);
    }
    MESSAGE("max |u| " << umax << ", rho in [" << rmin << ", " << rmax << "]");
    CHECK(finite);
    CHECK_MESSAGE(umax < 0.3, "max |u| = " << umax);
    CHECK_MESSAGE(rmin > 0.9, "min rho = " << rmin);
    CHECK_MESSAGE(rmax < 1.1, "max rho = " << rmax);
}

TEST_SUITE_END();
