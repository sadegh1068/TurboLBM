#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

double mirror_error(const Field& u) {
    const std::uint32_t N = u.shape[2];
    double worst = 0.0, umax = 0.0;
    for (const float v : u.v) umax = std::max(umax, static_cast<double>(std::fabs(v)));
    if (umax == 0.0) return 0.0;
    for (std::uint32_t k = 0; k < N; ++k)
        for (std::uint32_t j = 0; j < u.shape[1]; ++j)
            for (std::uint32_t i = 0; i < u.shape[0]; ++i) {
                const std::uint32_t k2 = N - 1 - k;
                worst = std::max(worst, std::fabs(static_cast<double>(u(0, i, j, k)) - static_cast<double>(u(0, i, j, k2))));
                worst = std::max(worst, std::fabs(static_cast<double>(u(1, i, j, k)) - static_cast<double>(u(1, i, j, k2))));
                worst = std::max(worst, std::fabs(static_cast<double>(u(2, i, j, k)) + static_cast<double>(u(2, i, j, k2))));
            }
    return worst / umax;
}

std::vector<double> run_series(const std::string& u_init) {
    Setup s;
    s.shape = {24, 24, 24};
    s.tau0 = 0.52;
    s.wale = std::nullopt;
    s.faces = {{"x-", cond("Wall")}, {"x+", cond("Wall")}, {"y-", cond("Wall")}, {"y+", cond("MovingWall", {0.05, 0.0, 0.0})}, {"z-", cond("Wall")}, {"z+", cond("Wall")}};
    s.rho = "1";
    s.u = u_init;
    ol::Simulation sim = make_reg(s, "HRR", 0.9);
    std::vector<double> err;
    for (int t = 50; t <= 300; t += 50) {
        sim.run(50);
        err.push_back(mirror_error(read_field(sim, "u")));
    }
    return err;
}

}

TEST_CASE("REG mirror symmetry: the z-mirror error of a lid-driven cavity with HRR 0.9 at tau = 0.52 stays below 1e-5; an asymmetric perturbation exceeds 1e-3") {
    const std::vector<double> sym = run_series("0, 0, 0");
    REQUIRE(sym.size() == 6u);
    for (std::size_t i = 0; i < sym.size(); ++i) CHECK_MESSAGE(sym[i] <= 1e-5, "step " << 50 * (i + 1) << ": z-mirror error " << sym[i]);
    const std::vector<double> bad = run_series("0, 0, where(abs(x-12) + abs(y-12) + abs(z-6) < 0.5, 1e-2, 0)");
    double worst = 0.0;
    for (const double e : bad) worst = std::max(worst, e);
    CHECK_MESSAGE(worst > 1e-3, "the perturbed run reaches a mirror error of only " << worst << ": the comparison cannot tell an asymmetric flow from a symmetric one");
}
