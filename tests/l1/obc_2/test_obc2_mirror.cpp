#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

const char* const kPulse = "1 + 0.01*exp(-((x-11.5)**2 + (y-11.5)**2 + (z-11.5)**2)/18)";

double mirror_error(const Field& rho, const Field& u, int a) {
    const std::array<std::uint32_t, 3> n = rho.shape;
    double worst = 0.0;
    for (std::uint32_t k = 0; k < n[2]; ++k)
        for (std::uint32_t j = 0; j < n[1]; ++j)
            for (std::uint32_t i = 0; i < n[0]; ++i) {
                std::array<std::uint32_t, 3> m{i, j, k};
                m[static_cast<std::size_t>(a)] = n[static_cast<std::size_t>(a)] - 1u - m[static_cast<std::size_t>(a)];
                worst = std::max(worst, static_cast<double>(std::fabs(rho(0, i, j, k) - rho(0, m[0], m[1], m[2]))));
                for (std::uint32_t c = 0; c < 3; ++c) {
                    const double s = (static_cast<int>(c) == a) ? -1.0 : 1.0;
                    worst = std::max(worst, static_cast<double>(std::fabs(u(c, i, j, k) - s * u(c, m[0], m[1], m[2]))));
                }
            }
    return worst;
}

struct Result {
    double err[3];
};

Result run_row(const char* u_expr, double sigma_yp, double density_yp = 1.0) {
    Box b;
    b.shape = {24, 24, 24};
    b.tau0 = 0.6;
    b.faces = six_faces(open_face(0.25, 24.0));
    if (sigma_yp != 0.25)
        for (auto& f : b.faces)
            if (f.first == "y+") f.second = open_face(sigma_yp, 24.0);
    if (density_yp != 1.0)
        for (auto& f : b.faces)
            if (f.first == "y+") f.second = open_face(sigma_yp, 24.0, 0.0, density_yp);
    b.rho = kPulse;
    b.u = u_expr;
    ol::Simulation sim = make(b);
    Result r{{0.0, 0.0, 0.0}};
    for (int chunk = 0; chunk < 15; ++chunk) {
        sim.run(10);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        for (int a = 0; a < 3; ++a) r.err[a] = std::max(r.err[a], mirror_error(rho, u, a));
    }
    return r;
}

}

TEST_CASE("mirror symmetry, all six faces: the pulse leaves a box that is its own mirror image in x, y and z (rest and mean flow, sampled every 10 steps)") {
    const Result rest = run_row("0, 0, 0", 0.25);
    MESSAGE("rest: mirror errors x " << rest.err[0] << ", y " << rest.err[1] << ", z " << rest.err[2]);
    for (int a = 0; a < 3; ++a) CHECK_MESSAGE(rest.err[a] <= 1e-5, "mirror of axis " << a << ": " << rest.err[a]);
    const Result flow = run_row("0.05, 0, 0", 0.25);
    MESSAGE("mean flow: mirror errors y " << flow.err[1] << ", z " << flow.err[2]);
    CHECK_MESSAGE(flow.err[1] <= 1e-5, "mirror of axis y with the mean flow: " << flow.err[1]);
    CHECK_MESSAGE(flow.err[2] <= 1e-5, "mirror of axis z with the mean flow: " << flow.err[2]);
}

TEST_CASE("mirror symmetry, round-off sized normal velocity: u_t = 0.05 along the y faces, u_n = 1e-9 of both signs on mirror cells, the y mirror error stays below 1e-5") {
    const Result r = run_row("0.05, 1e-9, 0", 0.25);
    MESSAGE("u_y = 1e-9: mirror errors y " << r.err[1] << ", z " << r.err[2]);
    CHECK_MESSAGE(r.err[1] <= 1e-5, "mirror of axis y with u_n of round-off size: " << r.err[1]);
    CHECK_MESSAGE(r.err[2] <= 1e-5, "mirror of axis z with u_n of round-off size: " << r.err[2]);
}

TEST_CASE("mirror symmetry, negative control: a persisting perturbation on y+ (far density rho_inf = 1.001 on that face only) gives a maximum y mirror error of at least 1e-4") {
    const Result r = run_row("0, 0, 0", 0.25, 1.001);
    MESSAGE("persisting perturbation: mirror errors x " << r.err[0] << ", y " << r.err[1] << ", z " << r.err[2]);
    CHECK_MESSAGE(r.err[1] >= 1e-4, "the y mirror error is only " << r.err[1] << ": the check could not see a persisting asymmetry (margin 10x the threshold 1e-5 required)");
}

TEST_CASE("mirror symmetry, negative control: a different sigma on y+ breaks the y mirror by more than 1e-4") {
    const Result r = run_row("0, 0, 0", 2.0);
    MESSAGE("sigma(y+) = 2 against 0.25: mirror errors x " << r.err[0] << ", y " << r.err[1] << ", z " << r.err[2]);
    CHECK_MESSAGE(r.err[1] > 1e-4, "the y mirror error is only " << r.err[1]);
    CHECK_MESSAGE(r.err[0] <= 1e-5, "the x mirror maps y+ to itself and stays a symmetry of the box with one different sigma on y+: " << r.err[0]);
}

TEST_SUITE_END();
