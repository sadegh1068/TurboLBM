#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

struct Series {
    std::vector<int> t;
    std::vector<std::vector<double>> rho, ux;
};

Series run_wave(std::uint32_t nx, double sigma, std::optional<double> length) {
    Box b;
    b.shape = {nx, 4, 4};
    b.viscosity = 0.2;
    b.faces = {{"x-", cond("EquilibriumBoundary", {0.1, 0.0, 0.0}, 1.0)}, {"x+", open_face(sigma, length)}};
    b.rho = "1 + 0.1*exp(-(x-110)**2/200)";
    b.u = "0.1, 0.1*exp(-(x-110)**2/20), 0";
    ol::Simulation sim = make(b);
    Series s;
    for (int t = 0; t <= 330; t += 5) {
        if (t > 0) sim.run(5);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        std::vector<double> r(200, 0.0), ux(200, 0.0);
        for (std::uint32_t k = 0; k < 4; ++k)
            for (std::uint32_t j = 0; j < 4; ++j)
                for (std::uint32_t i = 0; i < 200; ++i) {
                    r[i] += rho(0, i, j, k) / 16.0;
                    ux[i] += u(0, i, j, k) / 16.0;
                }
        s.t.push_back(t);
        s.rho.push_back(r);
        s.ux.push_back(ux);
    }
    return s;
}

}

TEST_CASE("OPEN plane wave reflection (3D): the reflection of a normal wave is below 2 % (sigma = 0) and 4 % (sigma = 0.25, length 200) of the incident amplitude") {
    const Series ref = run_wave(800, 0.0, std::nullopt);
    double I_rho = 0.0, I_u = 0.0;
    for (std::size_t s = 0; s < ref.t.size(); ++s) {
        I_rho = std::max(I_rho, ref.rho[s][190] - 1.0);
        I_u = std::max(I_u, ref.ux[s][190] - 0.1);
    }
    REQUIRE_MESSAGE(I_rho > 0.02, "the reference carries no wave at x = 190: I_rho = " << I_rho);
    REQUIRE_MESSAGE(I_u > 0.005, "the reference carries no wave at x = 190: I_u = " << I_u);

    const fs::path dir = out_dir("open_plane_wave");
    Csv summary(dir / "summary.csv", "row,R_rho,R_u,limit_rho,limit_u,I_rho,I_u");
    struct Row {
        const char* name;
        double sigma;
        std::optional<double> length;
        double limit_rho, limit_u;
    };
    const Row rows[] = {{"sigma0", 0.0, std::nullopt, 0.02, 0.02}, {"sigma0.25", 0.25, 200.0, 0.04, -1.0}};
    for (const Row& row : rows) {
        INFO(row.name);
        const Series run = run_wave(200, row.sigma, row.length);
        REQUIRE(run.t == ref.t);
        Csv series(dir / (std::string("series_") + row.name + ".csv"), "t,max_rho_diff_over_I,max_u_diff_over_I");
        Csv profiles(dir / (std::string("profiles_") + row.name + ".csv"), "t,x,rho,rho_ref,ux,ux_ref");
        double R_rho = 0.0, R_u = 0.0;
        for (std::size_t s = 0; s < run.t.size(); ++s) {
            double dr = 0.0, du = 0.0;
            for (int x = 100; x <= 194; ++x) {
                dr = std::max(dr, std::fabs(run.rho[s][static_cast<std::size_t>(x)] - ref.rho[s][static_cast<std::size_t>(x)]) / I_rho);
                du = std::max(du, std::fabs(run.ux[s][static_cast<std::size_t>(x)] - ref.ux[s][static_cast<std::size_t>(x)]) / I_u);
            }
            series.row(run.t[s], dr, du);
            if (run.t[s] >= 140) {
                R_rho = std::max(R_rho, dr);
                R_u = std::max(R_u, du);
            }
            if (run.t[s] == 150 || run.t[s] == 200 || run.t[s] == 250 || run.t[s] == 300)
                for (int x = 0; x < 200; ++x) profiles.row(run.t[s], x, run.rho[s][static_cast<std::size_t>(x)], ref.rho[s][static_cast<std::size_t>(x)], run.ux[s][static_cast<std::size_t>(x)], ref.ux[s][static_cast<std::size_t>(x)]);
        }
        summary.row(row.name, R_rho, R_u, row.limit_rho, row.limit_u, I_rho, I_u);
        MESSAGE(row.name << ": R_rho = " << 100.0 * R_rho << " %, R_u = " << 100.0 * R_u << " %");
        CHECK_MESSAGE(R_rho < row.limit_rho, "R_rho = " << R_rho << " (limit " << row.limit_rho << ")");
        if (row.limit_u > 0.0) CHECK_MESSAGE(R_u < row.limit_u, "R_u = " << R_u << " (limit " << row.limit_u << ")");
    }
}

TEST_SUITE_END();
