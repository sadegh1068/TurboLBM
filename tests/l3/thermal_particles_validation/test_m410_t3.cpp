#include <ostream>

#include <doctest/doctest.h>

#include <stdexcept>

#include "m4_10_gate.hpp"
#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

struct Norms {
    double v, dx, dy;
};

Norms run_t3(bool d3, double tau_T, double U, turbolbm_g4::Csv& series, turbolbm_g4::Csv& norms) {
    Setup s;
    s.d3 = d3;
    s.box = {256, 256, 1};
    s.omega = 1.25;
    s.tau_T = tau_T;
    s.T0 = s.T_ref = 0.0;
    s.streaming = turbolbm_g4::streaming();
    const std::size_t nx = s.box[0], ny = s.box[1];
    State st(s, 0.0f);
    for (std::size_t y = 0; y < ny; ++y)
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t n = x + nx * y;
            st.u[n] = static_cast<float>(U);
            const double dx = static_cast<double>(x) - 76.8, dy = static_cast<double>(y) - 128.0;
            st.T[n] = static_cast<float>(std::exp(-(dx * dx + dy * dy) / (2.0 * 6.0 * 6.0)));
        }
    Sim sim(s);
    sim.load(st);
    sim.drv.setup();
    sim.drv.run(100, "lean");
    const turbolbm::Lattice& L = scalar_lattice(s);
    const double alpha = L.cs2 * (tau_T - 0.5);
    const double Dx_exact = alpha * (1.0 - U * U / L.cs2), Dy_exact = alpha;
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
        series.row({d3 ? 3.0 : 2.0, tau_T, U, static_cast<double>(t), mx, sxx / m0, syy / m0, 76.8 + U * static_cast<double>(t), 36.0 + 2.0 * Dx_exact * static_cast<double>(t), 36.0 + 2.0 * Dy_exact * static_cast<double>(t), m0});
        if (t < 600) sim.drv.run(20, "lean");
    }
    const double v = turbolbm_g4::fit_line(ts, mu).slope, Dx = 0.5 * turbolbm_g4::fit_line(ts, vx).slope, Dy = 0.5 * turbolbm_g4::fit_line(ts, vy).slope;
    const Norms e{std::fabs(v / U - 1.0), std::fabs(Dx / Dx_exact - 1.0), std::fabs(Dy / Dy_exact - 1.0)};
    norms.row({d3 ? 3.0 : 2.0, tau_T, U, v, Dx, Dy, e.v, e.dx, e.dy});
    MESSAGE((d3 ? "D3Q7" : "D2Q5") << " tau_T " << tau_T << " U " << U << ": |v/U-1| " << e.v << ", Dx " << e.dx << ", Dy " << e.dy);
    return e;
}

}

TEST_CASE("advection-diffusion of a Gaussian hill at the gate size: D3Q7 and D2Q5, tau_T 0.6 and 1.0, U 0.05 and 0.1, 600 steps, maximum over the four runs of each lattice") {
    turbolbm_g4::Clock clock;
    turbolbm_g4::Csv series({"lattice_dim", "tau_T", "U", "t", "mu_x", "var_x", "var_y", "mu_x_exact", "var_x_exact", "var_y_exact", "mass"});
    turbolbm_g4::Csv norms({"lattice_dim", "tau_T", "U", "v", "Dx", "Dy", "err_v", "err_Dx", "err_Dy"});
    for (const bool d3 : {true, false}) {
        Norms worst{0.0, 0.0, 0.0};
        for (const double tau : {0.6, 1.0})
            for (const double U : {0.05, 0.1}) {
                const Norms e = run_t3(d3, tau, U, series, norms);
                worst.v = std::max(worst.v, e.v);
                worst.dx = std::max(worst.dx, e.dx);
                worst.dy = std::max(worst.dy, e.dy);
            }
        const std::string lat = d3 ? "d3q7" : "d2q5";
        turbolbm_g4::judge("T3", "T3_" + lat + "_v", worst.v, clock, "8 runs");
        turbolbm_g4::judge("T3", "T3_" + lat + "_dx", worst.dx, clock, "");
        turbolbm_g4::judge("T3", "T3_" + lat + "_dy", worst.dy, clock, "");
    }
    series.write(turbolbm_g4::case_dir("T3") / "t3_series.csv");
    norms.write(turbolbm_g4::case_dir("T3") / "t3_norms.csv");
}
