#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "modules_core/m08_output.hpp"
#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

struct Run {
    bool d3;
    double tau_T, U;
};

struct Fit {
    double slope = 0.0, intercept = 0.0;
};
Fit fit_line(const std::vector<double>& t, const std::vector<double>& y) {
    const double n = static_cast<double>(t.size());
    double st = 0, sy = 0, stt = 0, sty = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        st += t[i];
        sy += y[i];
        stt += t[i] * t[i];
        sty += t[i] * y[i];
    }
    Fit f;
    f.slope = (n * sty - st * sy) / (n * stt - st * st);
    f.intercept = (sy - f.slope * st) / n;
    return f;
}

struct Thresholds {
    double v, dx, dy;
};
Thresholds thresholds(bool d3) { return d3 ? Thresholds{5.2e-7, 5.0e-6, 4.0e-6} : Thresholds{2.5e-7, 6.1e-6, 2.3e-6}; }

Thresholds run_t3(const Run& r, turbolbm_m09b::Csv17& series, std::vector<std::vector<double>>& norms) {
    Setup s;
    s.d3 = r.d3;
    s.box = {256, 256, 1};
    s.omega = 1.25;
    s.tau_T = r.tau_T;
    s.beta = 0.0;
    s.T0 = s.T_ref = 0.0;
    s.gravity = {0.0, 0.0, 0.0};
    s.body_force = {0.0, 0.0, 0.0};
    const std::size_t nx = s.box[0], ny = s.box[1], N = cells_of(s);
    State st(s, 0.0f);
    for (std::size_t y = 0; y < ny; ++y)
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t n = x + nx * y;
            st.u[n] = static_cast<float>(r.U);
            const double dx = static_cast<double>(x) - 76.8, dy = static_cast<double>(y) - 128.0;
            st.T[n] = static_cast<float>(std::exp(-(dx * dx + dy * dy) / (2.0 * 6.0 * 6.0)));
        }
    Sim sim(s);
    sim.load(st);
    sim.drv.setup();
    sim.drv.run(100, "lean");

    const turbolbm::Lattice& L = scalar_lattice(s);
    const double alpha = L.cs2 * (r.tau_T - 0.5);
    const double Dx_exact = alpha * (1.0 - r.U * r.U / L.cs2), Dy_exact = alpha;
    std::vector<double> ts, mu, vx, vy;
    for (std::uint64_t t = 100; t <= 600; t += 20) {
        const std::vector<float> T = sim.read_floats("T");
        double m0 = 0.0, mx = 0.0, my = 0.0;
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const double v = T[x + nx * y];
                m0 += v;
                mx += v * static_cast<double>(x);
                my += v * static_cast<double>(y);
            }
        mx /= m0;
        my /= m0;
        double sxx = 0.0, syy = 0.0;
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const double v = T[x + nx * y];
                sxx += v * (static_cast<double>(x) - mx) * (static_cast<double>(x) - mx);
                syy += v * (static_cast<double>(y) - my) * (static_cast<double>(y) - my);
            }
        ts.push_back(static_cast<double>(t));
        mu.push_back(mx);
        vx.push_back(sxx / m0);
        vy.push_back(syy / m0);
        series.row({r.d3 ? 3.0 : 2.0, r.tau_T, r.U, static_cast<double>(t), mx, sxx / m0, syy / m0, 76.8 + r.U * static_cast<double>(t), 36.0 + 2.0 * Dx_exact * static_cast<double>(t),
                    36.0 + 2.0 * Dy_exact * static_cast<double>(t), m0});
        if (t < 600) sim.drv.run(20, "lean");
    }
    const double v = fit_line(ts, mu).slope, Dx = 0.5 * fit_line(ts, vx).slope, Dy = 0.5 * fit_line(ts, vy).slope;
    Thresholds e{std::fabs(v / r.U - 1.0), std::fabs(Dx / Dx_exact - 1.0), std::fabs(Dy / Dy_exact - 1.0)};
    const Thresholds th = thresholds(r.d3);
    norms.push_back({r.d3 ? 3.0 : 2.0, r.tau_T, r.U, v, Dx, Dy, e.v, e.dx, e.dy, th.v, th.dx, th.dy});
    MESSAGE((r.d3 ? "D3Q7" : "D2Q5") << " tau_T " << r.tau_T << " U " << r.U << ": |v/U-1| " << e.v << " (limit " << th.v << "), Dx " << e.dx << " (" << th.dx << "), Dy " << e.dy << " (" << th.dy << ")");
    (void)N;
    return e;
}

void run_matrix(const std::vector<Run>& runs) {
    turbolbm_m09b::Csv17 series({"lattice_dim", "tau_T", "U", "t", "mu_x", "var_x", "var_y", "mu_x_exact", "var_x_exact", "var_y_exact", "mass"});
    std::vector<std::vector<double>> norms;
    std::vector<std::pair<Run, Thresholds>> results;
    for (const Run& r : runs) results.emplace_back(r, run_t3(r, series, norms));
    turbolbm_m09b::Csv17 nc({"lattice_dim", "tau_T", "U", "v", "Dx", "Dy", "err_v", "err_Dx", "err_Dy", "limit_v", "limit_Dx", "limit_Dy"});
    for (const auto& row : norms) nc.row(row);
    const auto dir = turbolbm_m08::output_dir("m41_t3");
    series.write(dir / "t3_series.csv");
    nc.write(dir / "t3_norms.csv");
    for (const auto& [r, e] : results) {
        INFO((r.d3 ? "D3Q7" : "D2Q5") << ", tau_T = " << r.tau_T << ", U = " << r.U);
        const Thresholds th = thresholds(r.d3);
        CHECK(e.v <= th.v);
        CHECK(e.dx <= th.dx);
        CHECK(e.dy <= th.dy);
    }
}

}

TEST_CASE("Gaussian hill in uniform flow: advection speed and the two diffusivities (extreme runs of each lattice)") {
    run_matrix({{true, 0.6, 0.05}, {true, 1.0, 0.1}, {false, 0.6, 0.05}, {false, 1.0, 0.1}});
}

TEST_CASE("full matrix: tau_T in {0.6, 1.0} x U in {0.05, 0.1} on both lattices" * doctest::skip(!turbolbm_m09b::env_is_one("TURBOLBM_M41_T3_FULL"))) {
    std::vector<Run> runs;
    for (const bool d3 : {true, false})
        for (const double tau : {0.6, 1.0})
            for (const double U : {0.05, 0.1}) runs.push_back({d3, tau, U});
    run_matrix(runs);
}
