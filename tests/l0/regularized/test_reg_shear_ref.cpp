#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "rgl_1_rig.hpp"

using namespace turbolbm_rgl1;

namespace {

struct Row {
    std::string label;
    int nx, ny;
    double tau;
    std::string model;
    double sigma;
    bool diagonal;
    double expect;
    int steps;
    int every;
    bool tau_minus_half = false;
};

struct Result {
    std::vector<int> t;
    std::vector<double> amp;
    double rate = 0.0, ratio = 0.0, ref_rate = 0.0;
    double nu_k2 = 0.0;
};

Result run_row(const Row& row) {
    const Lat& l = d3q19();
    const int nx = row.nx, ny = row.ny, n = nx * ny, q = l.q;
    const double omega = 1.0 / row.tau, nu = (row.tau - 0.5) / 3.0;
    const double kx = 2.0 * 3.14159265358979323846 / row.nx, ky = row.diagonal ? kx : 0.0;
    const int pol = row.diagonal ? 2 : 1;
    const auto cell = [&](int x, int y) { return ((x % nx + nx) % nx) + nx * ((y % ny + ny) % ny); };
    std::vector<std::vector<double>> pop(static_cast<std::size_t>(n)), out(static_cast<std::size_t>(n));
    std::vector<Sym6> strain_prev(static_cast<std::size_t>(n), Sym6{}), strain_now(static_cast<std::size_t>(n), Sym6{});
    std::vector<Vec3> u(static_cast<std::size_t>(n));
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            Vec3 v{};
            v[static_cast<std::size_t>(pol)] = 1e-4 * std::sin(kx * x + ky * y);
            pop[static_cast<std::size_t>(cell(x, y))] = feq_sh(l, 1.0, v);
        }
    Result res;
    res.nu_k2 = nu * (kx * kx + ky * ky);
    const double tau_fd_scale = row.tau_minus_half ? (row.tau - 0.5) / row.tau : 1.0;
    for (int t = 0; t <= row.steps; ++t) {
        for (int c = 0; c < n; ++c) {
            const Mom m = moments_of(l, pop[static_cast<std::size_t>(c)]);
            for (std::size_t a = 0; a < 3; ++a) u[static_cast<std::size_t>(c)][a] = m.j[a] / m.rho;
        }
        if (t % row.every == 0) {
            double re = 0.0, im = 0.0;
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const double a = u[static_cast<std::size_t>(cell(x, y))][static_cast<std::size_t>(pol)];
                    re += a * std::cos(kx * x + ky * y);
                    im -= a * std::sin(kx * x + ky * y);
                }
            res.t.push_back(t);
            res.amp.push_back(2.0 / n * std::sqrt(re * re + im * im));
        }
        if (t == row.steps) break;
        for (int c = 0; c < n; ++c) {
            const std::size_t m = static_cast<std::size_t>(c);
            const Mom mo = moments_of(l, pop[m]);
            rg::State s;
            s.rho = mo.rho;
            s.u = u[m];
            if (row.model == "SRT") {
                const std::vector<double> feq = feq_sh(l, s.rho, s.u);
                out[m].resize(static_cast<std::size_t>(q));
                for (int i = 0; i < q; ++i) out[m][static_cast<std::size_t>(i)] = pop[m][static_cast<std::size_t>(i)] - omega * (pop[m][static_cast<std::size_t>(i)] - feq[static_cast<std::size_t>(i)]);
            } else if (row.model == "RR") {
                out[m] = rg::collide(l, pop[m], s, omega, nullptr, 1.0);
            } else {
                Sym6 sfd = strain_prev[m];
                for (double& v : sfd) v *= tau_fd_scale;
                out[m] = rg::collide(l, pop[m], s, omega, &sfd, row.sigma);
            }
        }
        if (row.model == "HRR")
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    double g[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                    for (std::size_t i = 0; i < 3; ++i) {
                        g[i][0] = 0.5 * (u[static_cast<std::size_t>(cell(x + 1, y))][i] - u[static_cast<std::size_t>(cell(x - 1, y))][i]);
                        if (ny > 1) g[i][1] = 0.5 * (u[static_cast<std::size_t>(cell(x, y + 1))][i] - u[static_cast<std::size_t>(cell(x, y - 1))][i]);
                    }
                    strain_now[static_cast<std::size_t>(cell(x, y))] = rg::strain(g);
                }
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                std::vector<double>& dst = pop[static_cast<std::size_t>(cell(x, y))];
                for (int i = 0; i < q; ++i) dst[static_cast<std::size_t>(i)] = out[static_cast<std::size_t>(cell(x - l.c[static_cast<std::size_t>(i)][0], y - l.c[static_cast<std::size_t>(i)][1]))][static_cast<std::size_t>(i)];
            }
        strain_prev = strain_now;
    }
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int m = 0;
    for (std::size_t i = 0; i < res.t.size(); ++i) {
        if (res.t[i] < 200) continue;
        const double x = res.t[i], y = std::log(res.amp[i]);
        sx += x, sy += y, sxx += x * x, sxy += x * y;
        ++m;
    }
    REQUIRE(m >= 20);
    res.rate = -(m * sxy - sx * sy) / (m * sxx - sx * sx);
    res.ratio = res.rate / res.nu_k2;
    res.ref_rate = row.expect * res.nu_k2;
    return res;
}

void write_csv(const Row& row, const Result& r) {
    const fs::path p = out_dir("reg_shear_wave_host") / (row.label + ".csv");
    std::ofstream out(p);
    out << "# " << row.label << ": tau " << row.tau << ", sigma " << row.sigma << ", nu k^2 " << fmt(r.nu_k2) << ", table ratio " << row.expect << ", measured ratio " << fmt(r.ratio) << "\n";
    out << "t,amplitude,reference\n";
    std::size_t first = 0;
    while (first < r.t.size() && r.t[first] < 200) ++first;
    for (std::size_t i = 0; i < r.t.size(); ++i) out << r.t[i] << "," << fmt(r.amp[i]) << "," << fmt(r.amp[first] * std::exp(-r.ref_rate * (r.t[i] - r.t[first]))) << "\n";
}

}

TEST_CASE("shear-wave damping of the host twin: SRT, RR and HRR at tau = 0.6 and 0.5003, axis-aligned and diagonal, within 1 % of the table; tau - 1/2 in the finite-difference term fails") {
    const std::vector<Row> rows = {
        {"tau0.6_L32_SRT", 32, 1, 0.6, "SRT", 1.0, false, 1.0031, 2200, 20},
        {"tau0.6_L32_RR", 32, 1, 0.6, "RR", 1.0, false, 1.0021, 2200, 20},
        {"tau0.6_L32_HRR0.9", 32, 1, 0.6, "HRR", 0.9, false, 1.0039, 2200, 20},
        {"tau0.5003_L16_RR", 16, 1, 0.5003, "RR", 1.0, false, 1.013, 7000, 100},
        {"tau0.5003_L16_HRR0.9", 16, 1, 0.5003, "HRR", 0.9, false, 4.383, 3200, 50},
        {"tau0.5003_L16_HRR0.95", 16, 1, 0.5003, "HRR", 0.95, false, 2.657, 5200, 50},
        {"tau0.5003_L32_HRR0.9", 32, 1, 0.5003, "HRR", 0.9, false, 1.847, 14000, 100},
        {"tau0.5003_diag16_RR", 16, 16, 0.5003, "RR", 1.0, true, 1.000, 3500, 50},
        {"tau0.5003_diag16_HRR0.95", 16, 16, 0.5003, "HRR", 0.95, true, 2.622, 2600, 50},
        {"tau0.5003_diag16_HRR0.9", 16, 16, 0.5003, "HRR", 0.9, true, 4.324, 1800, 25},
    };
    std::ofstream summary(out_dir("reg_shear_wave_host") / "summary.csv");
    summary << "row,rate,nu_k2,ratio,table_ratio,relative_error\n";
    for (const Row& row : rows) {
        INFO(row.label);
        const Result r = run_row(row);
        write_csv(row, r);
        const double err = std::fabs(r.ratio - row.expect) / row.expect;
        summary << row.label << "," << fmt(r.rate) << "," << fmt(r.nu_k2) << "," << fmt(r.ratio) << "," << row.expect << "," << fmt(err) << "\n";
        CHECK_MESSAGE(err <= 0.01, "rate / (nu k^2) = " << r.ratio << " against the table value " << row.expect << " (relative error " << err << ")");
    }
    {
        const Row bad{"tau0.5003_L16_HRR0.9_tauminushalf", 16, 1, 0.5003, "HRR", 0.9, false, 4.383, 1500, 10, true};
        const Result r = run_row(bad);
        write_csv(bad, r);
        summary << bad.label << "," << fmt(r.rate) << "," << fmt(r.nu_k2) << "," << fmt(r.ratio) << ",50,\n";
        CHECK_MESSAGE(r.ratio > 50.0, "with tau - 1/2 in the finite-difference term the ratio is " << r.ratio << ", expected: more than 50");
        const Row mild{"tau0.6_L32_HRR0.9_tauminushalf", 32, 1, 0.6, "HRR", 0.9, false, 1.0039, 2200, 20, true};
        const Result m = run_row(mild);
        summary << mild.label << "," << fmt(m.rate) << "," << fmt(m.nu_k2) << "," << fmt(m.ratio) << ",1.22,\n";
        INFO("tau 0.6, L 32, tau - 1/2: ratio " << m.ratio << " (reference 1.22; recorded, not asserted)");
        CHECK(m.ratio > 1.0039 * 1.05);
    }
}
