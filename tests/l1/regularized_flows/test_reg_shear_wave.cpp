#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

struct Row {
    std::string label, kind;
    std::optional<double> sigma;
    double tau;
    int L;
    bool diagonal;
    double expect;
};

struct Result {
    std::vector<int> t;
    std::vector<double> amp;
    double rate = 0.0, ratio = 0.0, nu_k2 = 0.0, ref_rate = 0.0;
    int steps = 0;
};

Result run_row(const Row& row) {
    const double pi = 3.14159265358979323846;
    const double kx = 2.0 * pi / row.L, ky = row.diagonal ? kx : 0.0;
    const double nu = (row.tau - 0.5) / 3.0;
    Result res;
    res.nu_k2 = nu * (kx * kx + ky * ky);
    res.ref_rate = row.expect * res.nu_k2;
    res.steps = static_cast<int>(std::ceil((0.5 / res.ref_rate + 200.0) / 100.0)) * 100;
    Setup s;
    s.shape = row.diagonal ? std::array<std::uint32_t, 3>{16, 16, 4} : std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(row.L), 4, 4};
    s.tau0 = row.tau;
    s.wale = std::nullopt;
    s.rho = "1";
    const std::string L = std::to_string(row.L);
    s.u = row.diagonal ? "0, 0, 1e-4*sin(2*pi*(x+y)/16)" : "0, 1e-4*sin(2*pi*x/" + L + "), 0";
    const std::uint32_t pol = row.diagonal ? 2u : 1u;
    ol::Simulation sim = make_reg(s, row.kind, row.sigma);
    const std::size_t cells = static_cast<std::size_t>(s.shape[0]) * s.shape[1] * s.shape[2];
    const int dt = std::max(10, res.steps / 20);
    for (int t = 0; t <= res.steps; t += dt) {
        if (t > 0) sim.run(dt);
        const Field u = read_field(sim, "u");
        double re = 0.0, im = 0.0;
        for (std::uint32_t k = 0; k < s.shape[2]; ++k)
            for (std::uint32_t j = 0; j < s.shape[1]; ++j)
                for (std::uint32_t i = 0; i < s.shape[0]; ++i) {
                    const double a = static_cast<double>(u(pol, i, j, k));
                    re += a * std::cos(kx * i + ky * j);
                    im -= a * std::sin(kx * i + ky * j);
                }
        res.t.push_back(t);
        res.amp.push_back(2.0 / static_cast<double>(cells) * std::sqrt(re * re + im * im));
    }
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int m = 0;
    for (std::size_t i = 0; i < res.t.size(); ++i) {
        if (res.t[i] < 200) continue;
        const double x = res.t[i], y = std::log(res.amp[i]);
        sx += x, sy += y, sxx += x * x, sxy += x * y;
        ++m;
    }
    REQUIRE(m >= 10);
    res.rate = -(m * sxy - sx * sy) / (m * sxx - sx * sx);
    res.ratio = res.rate / res.nu_k2;
    return res;
}

void write_csv(const Row& row, const Result& r) {
    std::ofstream out(out_dir("reg_shear_wave") / (row.label + ".csv"));
    out << "# " << row.label << ": tau " << row.tau << ", kind " << row.kind << ", sigma " << (row.sigma ? fmt(*row.sigma) : std::string("-")) << ", nu k^2 " << fmt(r.nu_k2) << ", table ratio " << row.expect << ", measured ratio " << fmt(r.ratio) << "\n";
    out << "t,amplitude,reference\n";
    std::size_t first = 0;
    while (first < r.t.size() && r.t[first] < 200) ++first;
    for (std::size_t i = 0; i < r.t.size(); ++i) out << r.t[i] << "," << fmt(r.amp[i]) << "," << fmt(r.amp[first] * std::exp(-r.ref_rate * (r.t[i] - r.t[first]))) << "\n";
}

}

TEST_CASE("shear-wave damping on the device: SRT and RR at nu k^2 times the factor, HRR at the host reference, axis-aligned and diagonal; HRR differs from SRT by more than 50 % at L = 16, tau = 0.5003") {
    const std::vector<Row> rows = {
        {"tau0.6_L32_SRT", "SRT", std::nullopt, 0.6, 32, false, 1.0031},
        {"tau0.6_L32_RR", "RR", std::nullopt, 0.6, 32, false, 1.0021},
        {"tau0.5003_L16_SRT", "SRT", std::nullopt, 0.5003, 16, false, 1.013},
        {"tau0.5003_L16_RR", "RR", std::nullopt, 0.5003, 16, false, 1.013},
        {"tau0.5003_L16_HRR0.9", "HRR", 0.9, 0.5003, 16, false, 4.383},
        {"tau0.5003_L16_HRR0.95", "HRR", 0.95, 0.5003, 16, false, 2.657},
        {"tau0.5003_L32_HRR0.9", "HRR", 0.9, 0.5003, 32, false, 1.847},
        {"tau0.5003_diag16_RR", "RR", std::nullopt, 0.5003, 16, true, 1.000},
        {"tau0.5003_diag16_HRR0.9", "HRR", 0.9, 0.5003, 16, true, 4.324},
    };
    std::ofstream summary(out_dir("reg_shear_wave") / "summary.csv");
    summary << "row,steps,rate,nu_k2,ratio,table_ratio,relative_error\n";
    double srt16 = 0.0, hrr16 = 0.0;
    for (const Row& row : rows) {
        INFO(row.label);
        const Result r = run_row(row);
        write_csv(row, r);
        const double err = std::fabs(r.ratio - row.expect) / row.expect;
        summary << row.label << "," << r.steps << "," << fmt(r.rate) << "," << fmt(r.nu_k2) << "," << fmt(r.ratio) << "," << row.expect << "," << fmt(err) << "\n";
        CHECK_MESSAGE(err <= 0.01, "rate / (nu k^2) = " << r.ratio << " against " << row.expect << " (relative error " << err << ", " << r.steps << " steps)");
        if (row.label == "tau0.5003_L16_SRT") srt16 = r.rate;
        if (row.label == "tau0.5003_L16_HRR0.9") hrr16 = r.rate;
    }
    REQUIRE(srt16 > 0.0);
    CHECK_MESSAGE(std::fabs(hrr16 - srt16) > 0.5 * srt16, "the HRR rate " << hrr16 << " differs from the SRT rate " << srt16 << " by less than 50 % at L = 16, tau = 0.5003: the comparison cannot tell HRR from SRT");
}
