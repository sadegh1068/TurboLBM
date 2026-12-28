#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

struct Row {
    std::string label, kind, storage;
    std::optional<double> sigma;
    bool pressure_outlet;
};

struct Sample {
    int t;
    double umax, chi;
    bool finite;
};

struct Outcome {
    std::vector<Sample> samples;
    int diverged_at = -1;
    std::vector<double> profile;
};

Outcome run_row(const Row& row) {
    Setup s;
    s.shape = {96, 12, 4};
    s.storage = row.storage;
    s.tau0 = 0.50015;
    s.wale = std::nullopt;
    s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}, {"x-", cond("EquilibriumBoundary", {0.08, 0.0, 0.0}, 1.0)},
               {"x+", row.pressure_outlet ? cond("PressureOutlet") : cond("EquilibriumBoundary", {0.08, 0.0, 0.0}, 1.0)}};
    s.rho = "1";
    s.u = "0.08, 0, 0";
    Outcome out;
    ol::Simulation sim = make_reg(s, row.kind, row.sigma);
    int t = 0;
    const auto sample = [&]() {
        const Field u = read_field(sim, "u");
        Sample sm{t, 0.0, 0.0, true};
        for (const float v : u.v) {
            if (!std::isfinite(v)) sm.finite = false;
            else sm.umax = std::max(sm.umax, static_cast<double>(std::fabs(v)));
        }
        for (const std::uint32_t j : {1u, 10u})
            for (std::uint32_t k = 0; k < 4; ++k)
                for (std::uint32_t i = 2; i <= 93; ++i) {
                    const double d = std::fabs(static_cast<double>(u(0, i, j, k)) - 0.5 * (static_cast<double>(u(0, i - 1, j, k)) + static_cast<double>(u(0, i + 1, j, k))));
                    if (std::isfinite(d)) sm.chi = std::max(sm.chi, d);
                    else sm.finite = false;
                }
        out.samples.push_back(sm);
        if (out.diverged_at < 0 && (!sm.finite || sm.umax > 0.3)) out.diverged_at = t;
        if (sm.finite) {
            out.profile.assign(12, 0.0);
            for (std::uint32_t j = 0; j < 12; ++j) out.profile[j] = static_cast<double>(u(0, 48, j, 0));
        }
    };
    sample();
    try {
        for (t = 100; t <= 6000; t += 100) {
            sim.run(100);
            sample();
        }
    } catch (const std::exception&) {
        if (out.diverged_at < 0) out.diverged_at = t;
    }
    return out;
}

}

TEST_CASE("developing channel at tau_0 = 0.50015: HRR 0.9 stays stable in f32, SRT diverges before step 2000; RR and the pressure outlet are recorded") {
    const std::vector<Row> rows = {
        {"HRR0.9_f32", "HRR", "f32", 0.9, false},
        {"SRT_f32", "SRT", "f32", std::nullopt, false},
        {"RR_f32", "RR", "f32", std::nullopt, false},
        {"HRR0.9_f32_pressure_outlet", "HRR", "f32", 0.9, true},
    };
    std::ofstream summary(out_dir("reg_channel") / "summary.csv");
    summary << "row,diverged_at,max_chi_after_1000,max_umax\n";
    for (const Row& row : rows) {
        INFO(row.label);
        const Outcome o = run_row(row);
        double chi_late = 0.0, umax = 0.0;
        bool all_finite = true;
        for (const Sample& sm : o.samples) {
            all_finite = all_finite && sm.finite;
            umax = std::max(umax, sm.umax);
            if (sm.t > 1000) chi_late = std::max(chi_late, sm.chi);
        }
        {
            std::ofstream csv(out_dir("reg_channel") / (row.label + ".csv"));
            csv << "t,max_abs_u,chi\n";
            for (const Sample& sm : o.samples) csv << sm.t << "," << (sm.finite ? fmt(sm.umax) : std::string("nan")) << "," << (sm.finite ? fmt(sm.chi) : std::string("nan")) << "\n";
            std::ofstream prof(out_dir("reg_channel") / (row.label + "_profile.csv"));
            prof << "y,u_x_at_x48\n";
            for (std::size_t j = 0; j < o.profile.size(); ++j) prof << j << "," << fmt(o.profile[j]) << "\n";
        }
        summary << row.label << "," << o.diverged_at << "," << fmt(chi_late) << "," << fmt(umax) << "\n";
        MESSAGE(row.label << ": diverged at " << o.diverged_at << ", max chi after step 1000 " << chi_late << ", max|u| " << umax << ", " << o.samples.size() << " samples");
        if (row.label.rfind("HRR0.9_f", 0) == 0 && !row.pressure_outlet) {
            CHECK_MESSAGE(o.samples.size() == 61u, "the run stopped after " << o.samples.size() << " samples (diverged at " << o.diverged_at << ")");
            CHECK_MESSAGE(all_finite, "a sample is not finite");
            CHECK_MESSAGE(umax <= 0.2, "max|u| = " << umax);
            CHECK_MESSAGE(chi_late <= 0.02, "the odd-even indicator after step 1000 reaches " << chi_late << " (numpy f64: 9.7e-3)");
        } else if (row.kind == "SRT") {
            CHECK_MESSAGE((o.diverged_at >= 0 && o.diverged_at < 2000), "SRT did not diverge before step 2000 (diverged at " << o.diverged_at << "): the stability test has no discriminating power");
        }
    }
}
