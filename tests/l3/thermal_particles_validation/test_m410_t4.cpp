#include <ostream>

#include <doctest/doctest.h>

#include <stdexcept>

#include "m4_10_gate.hpp"
#include "thermal_outlet_rig.hpp"

using namespace turbolbm_m43;

namespace {

constexpr double kU = 0.05, kTin = 2.0, kDT = 1.0, kCs2 = 0.25;
constexpr double kAlpha = kCs2 * (1.0 - 0.5);

double ogata_banks(double x, double t, double a) {
    const double s = 2.0 * std::sqrt(a * t);
    return 1.0 + 0.5 * kDT * (std::erfc((x - kU * t) / s) + std::exp(kU * x / a) * std::erfc((x + kU * t) / s));
}

std::vector<double> line_of(const World& w, const std::vector<float>& T) {
    std::vector<double> v(w.s.box[0]);
    for (std::uint32_t x = 0; x < w.s.box[0]; ++x) v[x] = T[turbolbm_m41::index_of(w.s, x, 0, 0)];
    return v;
}

double front_error(const std::vector<double>& T, std::uint32_t L, double t, double a) {
    double num = 0.0, den = 0.0;
    for (std::uint32_t x = 1; x <= L; ++x) {
        const double ex = ogata_banks(static_cast<double>(x), t, a) - 1.0;
        num += (T[x] - 1.0 - ex) * (T[x] - 1.0 - ex);
        den += ex * ex;
    }
    return std::sqrt(num / den);
}

}

TEST_CASE("thermal inflow and outflow at the gate size: D3Q7, L = 400 and L = 64, (a) front shape, (b) outlet influence at t = 1600 and 3200, (c) steady state at t = 20000") {
    turbolbm_g4::Clock clock;
    const double alpha_eff = kAlpha * (1.0 - kU * kU / kCs2);
    const std::vector<std::uint64_t> times{800, 1600, 2400, 3200};
    std::vector<std::vector<double>> long_line, short_line;
    {
        World w = channel_world(400, kU, kTin);
        w.s.streaming = turbolbm_g4::streaming();
        Sim sim(w.s);
        sim.load(w);
        sim.drv.setup();
        std::uint64_t t = 0;
        for (const std::uint64_t target : times) {
            sim.drv.run(target - t, "lean");
            t = target;
            long_line.push_back(line_of(w, sim.read_floats("T")));
        }
    }
    double steady_worst = 0.0;
    {
        World w64 = channel_world(64, kU, kTin);
        w64.s.streaming = turbolbm_g4::streaming();
        Sim sim(w64.s);
        sim.load(w64);
        sim.drv.setup();
        std::uint64_t t = 0;
        for (const std::uint64_t target : times) {
            sim.drv.run(target - t, "lean");
            t = target;
            short_line.push_back(line_of(w64, sim.read_floats("T")));
        }
        sim.drv.run(20000 - t, "lean");
        const std::vector<double> T = line_of(w64, sim.read_floats("T"));
        turbolbm_g4::Csv steady({"x", "T", "T_in"});
        for (std::uint32_t x = 1; x <= 64; ++x) {
            steady_worst = std::max(steady_worst, std::fabs(T[x] - kTin) / kDT);
            steady.row({static_cast<double>(x), T[x], kTin});
        }
        steady.write(turbolbm_g4::case_dir("T4") / "steady.csv");
    }
    {
        const double e = front_error(long_line[2], 400, 2400.0, alpha_eff);
        turbolbm_g4::Csv csv({"x", "T", "T_exact"});
        for (std::uint32_t x = 1; x <= 400; ++x) csv.row({static_cast<double>(x), long_line[2][x], ogata_banks(static_cast<double>(x), 2400.0, alpha_eff)});
        csv.write(turbolbm_g4::case_dir("T4") / "front_t2400.csv");
        turbolbm_g4::judge("T4", "T4a", e, clock, "L = 400, t = 2400");
    }
    {
        turbolbm_g4::Csv csv({"t", "max_diff_over_dT"});
        double at1600 = 0.0, at3200 = 0.0;
        for (std::size_t i = 0; i < times.size(); ++i) {
            double m = 0.0;
            for (std::uint32_t x = 1; x <= 64; ++x) m = std::max(m, std::fabs(short_line[i][x] - long_line[i][x]) / kDT);
            csv.row({static_cast<double>(times[i]), m});
            if (times[i] == 1600) at1600 = m;
            if (times[i] == 3200) at3200 = m;
        }
        csv.write(turbolbm_g4::case_dir("T4") / "outlet_influence.csv");
        turbolbm_g4::Csv prof({"x", "T_L64_t1600", "T_L400_t1600", "T_L64_t3200", "T_L400_t3200"});
        for (std::uint32_t x = 1; x <= 64; ++x) prof.row({static_cast<double>(x), short_line[1][x], long_line[1][x], short_line[3][x], long_line[3][x]});
        prof.write(turbolbm_g4::case_dir("T4") / "outlet_profile.csv");
        turbolbm_g4::judge("T4", "T4b1600", at1600, clock, "L = 64 against 400");
        turbolbm_g4::judge("T4", "T4b3200", at3200, clock, "");
    }
    turbolbm_g4::judge("T4", "T4c", steady_worst, clock, "L = 64, t = 20000");
}
