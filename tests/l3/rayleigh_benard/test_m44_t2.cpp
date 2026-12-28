#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "thermal_bc_rig.hpp"

namespace {

namespace be = turbolbm::backend;
using turbolbm_m42::Sim;
using turbolbm_m42::World;
using turbolbm_m41::Setup;

constexpr std::uint32_t kNx = 32, kNz = 18;
constexpr double kH = 16.0, kPi = 3.14159265358979323846;
constexpr std::uint64_t kSteps = 24000, kEvery = 200;
const double kRa[5] = {1500.0, 1650.0, 1750.0, 1900.0, 2100.0};
const double kRef[5] = {-6.7714e-4, -2.1120e-4, 8.9140e-5, 5.2599e-4, 1.0853e-3};
const int kRefCount[5] = {21, 75, 91, 25, 15};
const double kSeed[5] = {3e-2, 1e-2, 1e-3, 1e-4, 1e-5};
const double kCtlSeed = 3e-2, kErrRef = 0.0097;

struct Sample {
    double t, a;
};
inline bool in_window(const Sample& p) { return p.t >= 3000.0 && p.a >= 1e-5 && p.a <= 3e-4; }
struct Run {
    double Ra = 0.0, sigma = 0.0, flux = 0.0, seconds = 0.0;
    std::vector<Sample> series;
    int count = 0;
};

World rb_world(const Setup& s, double seed) {
    World w(s, 1.0f);
    for (std::uint32_t z = 0; z < kNz; ++z)
        for (std::uint32_t x = 0; x < kNx; ++x) {
            const std::size_t n = turbolbm_m41::index_of(s, x, 0, z);
            if (z == 0 || z == kNz - 1) {
                w.kind[n] = "wall";
                w.tkind[n] = "fixed";
                w.T[n] = static_cast<float>(z == 0 ? 1.5 : 0.5);
                continue;
            }
            const double zc = static_cast<double>(z) - 0.5;
            w.T[n] = static_cast<float>(1.5 + (0.5 - 1.5) * zc / kH + seed * std::sin(2.0 * kPi * x / (2.0 * kH)) * std::sin(kPi * zc / kH));
        }
    return w;
}

void line_fit(const std::vector<double>& x, const std::vector<double>& y, double& slope, double& intercept) {
    const double n = static_cast<double>(x.size());
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    intercept = (sy - slope * sx) / n;
}

Run run_one(double Ra, double sign, double seed) {
    Setup s;
    s.d3 = true;
    s.box = {kNx, 1, kNz};
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.9;
    s.beta = 0.01;
    s.T0 = s.T_ref = 1.0;
    const double g = Ra * 0.1 * 0.1 / (0.01 * 1.0 * kH * kH * kH);
    s.gravity = {0.0, 0.0, -sign * g};
    const World w = rb_world(s, seed);
    Sim sim(s);
    sim.load(w);
    sim.drv.setup();
    Run r;
    r.Ra = Ra;
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(kNx) * kNz;
    for (std::uint64_t t = kEvery; t <= kSteps; t += kEvery) {
        sim.drv.run(kEvery, "lean");
        const std::vector<float> u = sim.read_floats("u");
        REQUIRE(u.size() == 3 * N);
        std::complex<double> c(0.0, 0.0);
        for (std::uint32_t x = 0; x < kNx; ++x) c += static_cast<double>(u[2 * N + turbolbm_m41::index_of(s, x, 0, 9)]) * std::polar(1.0, -2.0 * kPi * x / kNx);
        r.series.push_back({static_cast<double>(t), std::abs(c) / kNx});
    }
    const std::vector<float> u = sim.read_floats("u"), T = sim.read_floats("T");
    double sum = 0.0;
    for (std::uint32_t z = 1; z < kNz - 1; ++z) {
        double Tbar = 0.0;
        for (std::uint32_t x = 0; x < kNx; ++x) Tbar += T[turbolbm_m41::index_of(s, x, 0, z)];
        Tbar /= kNx;
        for (std::uint32_t x = 0; x < kNx; ++x) sum += static_cast<double>(u[2 * N + turbolbm_m41::index_of(s, x, 0, z)]) * (static_cast<double>(T[turbolbm_m41::index_of(s, x, 0, z)]) - Tbar);
    }
    r.flux = sum / (static_cast<double>(kNx) * (kNz - 2));
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<double> tt, ly;
    for (const Sample& p : r.series)
        if (in_window(p)) {
            tt.push_back(p.t);
            ly.push_back(std::log(p.a));
        }
    r.count = static_cast<int>(tt.size());
    if (tt.size() >= 2) {
        double icpt = 0.0;
        line_fit(tt, ly, r.sigma, icpt);
    }
    return r;
}

std::string tag_of(double Ra) {
    char b[32];
    std::snprintf(b, sizeof b, "%04d", static_cast<int>(Ra + 0.5));
    return b;
}

void write_series(const Run& r, const std::filesystem::path& path) {
    turbolbm_m09b::Csv17 csv({"t", "a", "ln_a", "in_window"});
    for (const Sample& p : r.series) csv.row({p.t, p.a, p.a > 0.0 ? std::log(p.a) : 0.0, in_window(p) ? 1.0 : 0.0});
    csv.write(path);
}

struct Outcome {
    double Ra_c = 0.0, error = 0.0;
    Run runs[5];
};

Outcome protocol(const std::filesystem::path& dir, bool gate) {
    Outcome o;
    turbolbm_m09b::Csv17 growth({"Ra", "n_samples", "sigma", "sigma_fit", "flux", "sigma_reference", "n_samples_reference"});
    std::vector<double> Ra, sg;
    for (int i = 0; i < 5; ++i) {
        o.runs[i] = run_one(kRa[i], 1.0, kSeed[i]);
        const Run& r = o.runs[i];
        INFO("Ra = " << r.Ra);
        MESSAGE("[T2 Ra = " << r.Ra << "] fit samples " << r.count << " (reference " << kRefCount[i] << "), growth rate " << r.sigma << " per step (reference " << kRef[i] << "), flux " << r.flux << ", " << r.seconds << " s");
        write_series(r, dir / ("series_" + tag_of(r.Ra) + ".csv"));
        if (gate) REQUIRE(r.count >= 3);
        Ra.push_back(r.Ra);
        sg.push_back(r.sigma);
    }
    double m = 0.0, c = 0.0;
    line_fit(Ra, sg, m, c);
    o.Ra_c = -c / m;
    o.error = std::fabs(o.Ra_c - 1708.0) / 1708.0;
    for (int i = 0; i < 5; ++i) growth.row({kRa[i], static_cast<double>(o.runs[i].count), o.runs[i].sigma, m * kRa[i] + c, o.runs[i].flux, kRef[i], static_cast<double>(kRefCount[i])});
    growth.write(dir / "growth_rate.csv");
    turbolbm_m09b::Csv17 line({"Ra", "sigma_line"});
    for (const double x : {1500.0, o.Ra_c, 2100.0}) line.row({x, m * x + c});
    line.write(dir / "fit_line.csv");
    turbolbm_m09b::Csv17 summary({"Ra_c", "error", "error_reference", "error_threshold", "flux_2100", "flux_reference", "slope", "intercept", "d_sigma_1500", "d_sigma_1650", "d_sigma_1750", "d_sigma_1900", "d_sigma_2100"});
    summary.row({o.Ra_c, o.error, kErrRef, 0.0144, o.runs[4].flux, 1.72e-3, m, c, o.runs[0].sigma - kRef[0], o.runs[1].sigma - kRef[1], o.runs[2].sigma - kRef[2], o.runs[3].sigma - kRef[3], o.runs[4].sigma - kRef[4]});
    for (int i = 0; i < 5; ++i) MESSAGE("[T2 report] Ra = " << kRa[i] << ": rate - float64 reference " << o.runs[i].sigma - kRef[i] << ", samples " << o.runs[i].count << " (reference " << kRefCount[i] << ")");
    summary.write(dir / "summary.csv");
    MESSAGE("[T2] Ra_c = " << o.Ra_c << ", |Ra_c - 1708| / 1708 = " << 100.0 * o.error << " % (reference 0.97 %, threshold 1.44 %), flux at Ra = 2100: " << o.runs[4].flux << " (reference +1.72e-3)");
    if (o.error < 0.00485 || o.error > 0.0194) MESSAGE("[T2] FINDING (VAL-10): the error is outside half to twice its reference of 0.97 % (0.485 % to 1.94 %)");
    return o;
}

}

TEST_CASE("Rayleigh-Benard onset, 32 x 1 x 18: Ra_c within 1.44 % of 1708, convective heat flux at Ra = 2100 positive, the fit sample counts reported" * doctest::test_suite("full")) {
    turbolbm_l3::require_gpu(be::test_device());
    const std::filesystem::path dir = turbolbm_m08::output_dir("m4_4");
    const Outcome o = protocol(dir, true);
    CHECK(o.error <= 0.0144);
    CHECK(o.runs[4].flux > 0.0);
    for (int i = 1; i < 5; ++i) CHECK(o.runs[i].sigma > o.runs[i - 1].sigma);
    CHECK(o.runs[0].sigma < 0.0);
    CHECK(o.runs[4].sigma > 0.0);

    const Run c = run_one(2100.0, -1.0, kCtlSeed);
    write_series(c, dir / "control_series.csv");
    double amax = 0.0;
    for (const Sample& p : c.series)
        if (p.t >= 3000.0) amax = std::max(amax, p.a);
    MESSAGE("[T2 control, gravity reversed, Ra = 2100, seed 3e-2] max a(t >= 3000) " << amax << ", flux " << c.flux);
    CHECK(amax < 1e-5);
    CHECK(std::fabs(c.flux) < 1e-6);
}

TEST_CASE("the protocol on any device, report only (the CPU runtime included)" * doctest::skip()) {
    const std::filesystem::path dir = turbolbm_m08::output_dir("m4_4_any_device");
    const Outcome o = protocol(dir, false);
    CHECK(std::isfinite(o.Ra_c));
}
