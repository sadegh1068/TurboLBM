#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "modules_core/m08_output.hpp"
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

TEST_CASE("thermal inflow and outflow, D3Q7: (a) front shape, (b) outlet influence, (c) steady state") {
    const double alpha_eff = kAlpha * (1.0 - kU * kU / kCs2);
    const std::vector<std::uint64_t> times{800, 1600, 2400, 3200};

    std::vector<std::vector<double>> long_line, short_line;
    {
        const World w = channel_world(400, kU, kTin);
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
    const World w64 = channel_world(64, kU, kTin);
    {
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
        double worst = 0.0;
        turbolbm_m09b::Csv17 steady({"x", "T", "T_in"});
        for (std::uint32_t x = 1; x <= 64; ++x) {
            worst = std::max(worst, std::fabs(T[x] - kTin) / kDT);
            steady.row({static_cast<double>(x), T[x], kTin});
        }
        MESSAGE("T4 (c): max |T - T_in| / dT at t = 20000, L = 64: " << worst << " (threshold 1.18e-3, reference 1.18e-4)");
        CHECK(worst <= 1.18e-3);
        steady.write(turbolbm_m08::output_dir("m43_t4") / "steady.csv");
    }
    {
        Sim sim(w64.s);
        sim.load(w64);
        sim.drv.setup();
        sim.drv.run(1000, "lean");
        const std::vector<double> T = line_of(w64, sim.read_floats("T"));
        double worst = 0.0;
        for (std::uint32_t x = 1; x <= 64; ++x) worst = std::max(worst, std::fabs(T[x] - kTin) / kDT);
        CHECK(worst >= 1e-2);
    }

    {
        const double e = front_error(long_line[2], 400, 2400.0, alpha_eff);
        MESSAGE("T4 (a): front rel L2 " << e << " (threshold 3.45e-4, reference 2.30e-4)");
        CHECK(e <= 3.45e-4);
        const double e_alpha = front_error(long_line[2], 400, 2400.0, kAlpha), e_shift = front_error(long_line[2], 400, 2410.0, alpha_eff);
        const double alpha_cs3 = (1.0 / 3.0) * 0.5 * (1.0 - kU * kU / (1.0 / 3.0)), e_cs3 = front_error(long_line[2], 400, 2400.0, alpha_cs3);
        MESSAGE("T4 (a) controls: alpha without correction " << e_alpha << ", front moved by 10 steps " << e_shift << ", c_sT^2 = 1/3 " << e_cs3 << " (3 x threshold = " << 3.0 * 3.45e-4 << ")");
        const double e_back = front_error(long_line[2], 400, 2399.0, alpha_eff);
        MESSAGE("T4 (a) control: front one step behind (t = 2399) " << e_back << " (threshold 3.45e-4; the spec quotes 7.45e-4 for the lagging initialisation)");
        CHECK(e_back > 3.45e-4);
        CHECK(e_alpha > 3.45e-4);
        CHECK(e_shift > 3.0 * 3.45e-4);
        CHECK(e_cs3 > 3.0 * 3.45e-4);
        turbolbm_m09b::Csv17 csv({"x", "T", "T_exact"});
        for (std::uint32_t x = 1; x <= 400; ++x) csv.row({static_cast<double>(x), long_line[2][x], ogata_banks(static_cast<double>(x), 2400.0, alpha_eff)});
        csv.write(turbolbm_m08::output_dir("m43_t4") / "front_t2400.csv");
    }

    {
        turbolbm_m09b::Csv17 csv({"t", "max_diff_over_dT"});
        double at1600 = 0.0, at3200 = 0.0;
        for (std::size_t i = 0; i < times.size(); ++i) {
            double m = 0.0;
            for (std::uint32_t x = 1; x <= 64; ++x) m = std::max(m, std::fabs(short_line[i][x] - long_line[i][x]) / kDT);
            csv.row({static_cast<double>(times[i]), m});
            if (times[i] == 1600) at1600 = m;
            if (times[i] == 3200) at3200 = m;
        }
        MESSAGE("T4 (b): outlet influence " << at1600 << " at t = 1600 (threshold 4.59e-2, reference 3.06e-2), " << at3200 << " at t = 3200 (threshold 1.18e-4, reference 7.87e-5)");
        CHECK(at1600 <= 4.59e-2);
        CHECK(at3200 <= 1.18e-4);
        CHECK(at1600 >= 3e-3);
        csv.write(turbolbm_m08::output_dir("m43_t4") / "outlet_influence.csv");
        turbolbm_m09b::Csv17 prof({"x", "T_L64_t1600", "T_L400_t1600", "T_L64_t3200", "T_L400_t3200"});
        for (std::uint32_t x = 1; x <= 64; ++x) prof.row({static_cast<double>(x), short_line[1][x], long_line[1][x], short_line[3][x], long_line[3][x]});
        prof.write(turbolbm_m08::output_dir("m43_t4") / "outlet_profile.csv");
    }
}

TEST_CASE("the thermal outlet keeps a uniform temperature uniform: D3Q7 and D2Q5, 200 steps; without the module it does not") {
    for (const bool d3 : {true, false}) {
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        double dev[2] = {0.0, 0.0};
        for (int with = 0; with < 2; ++with) {
            World w = channel_world(64, kU, 1.3, true, d3);
            std::fill(w.T.begin(), w.T.end(), 1.3f);
            Extras x;
            x.outlet = with == 1;
            Sim sim(w.s, x);
            sim.load(w);
            sim.drv.setup();
            sim.drv.run(200, "lean");
            const std::vector<float> T = sim.read_floats("T");
            for (std::size_t n = 0; n < w.cells(); ++n)
                if (w.kind[n] == "fluid") dev[with] = std::max(dev[with], std::fabs(static_cast<double>(T[n]) - 1.3) / 1.3);
        }
        MESSAGE((d3 ? "D3Q7" : "D2Q5") << ": max |T - 1.3| / 1.3 = " << dev[1] << " with the outlet module, " << dev[0] << " without");
        CHECK(dev[1] <= 2.4e-7);
        CHECK(dev[0] > 1e-3);
    }
}
