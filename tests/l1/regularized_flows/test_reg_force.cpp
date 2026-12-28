#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

double total_momentum_x(ol::Simulation& sim) {
    const Raw r = read_raw(sim, "f32");
    double j = 0.0;
    for (std::uint64_t n = 0; n < r.N; ++n)
        for (int k = 1; k < r.lat->q; ++k) j += static_cast<double>(r.lat->c[static_cast<std::size_t>(k)][0]) * static_cast<double>(r.in(k, n));
    return j;
}

}

TEST_CASE("body force in a periodic box: the momentum gain over 100 steps is 100 F N to 1e-3 for RR and HRR (and SRT) at tau = 0.6 and 0.5003; without the first-order term it is not") {
    const double F = 1e-5;
    std::ofstream csv(out_dir("reg_force") / "momentum.csv");
    csv << "tau,kind,j100,j200,gain,expected,relative_deviation\n";
    for (const double tau : {0.6, 0.5003})
        for (const char* kind : {"SRT", "RR", "HRR"}) {
            INFO("tau " << tau << " " << std::string(kind));
            Setup s;
            s.shape = {8, 8, 8};
            s.tau0 = tau;
            s.wale = std::nullopt;
            s.body_force = std::array<double, 3>{F, 0.0, 0.0};
            s.rho = "1";
            s.u = "0, 0, 0";
            ol::Simulation sim = make_reg(s, kind, std::string(kind) == "HRR" ? std::optional<double>(0.9) : std::nullopt);
            sim.run(100);
            const double j100 = total_momentum_x(sim);
            sim.run(100);
            const double j200 = total_momentum_x(sim);
            const double expected = 100.0 * F * 512.0;
            const double dev = (j200 - j100 - expected) / expected;
            csv << tau << "," << kind << "," << fmt(j100) << "," << fmt(j200) << "," << fmt(j200 - j100) << "," << fmt(expected) << "," << fmt(dev) << "\n";
            CHECK_MESSAGE(std::fabs(dev) <= 1e-3, "momentum gain " << (j200 - j100) << " against " << expected << " (relative deviation " << dev << ")");
        }
    {
        using namespace turbolbm_rgl1;
        const Lat& l = d3q19();
        for (const double tau : {0.6, 0.5003}) {
            rg::State st;
            st.rho = 1.0;
            st.u = {1e-3, 0.0, 0.0};
            st.force = {F, 0.0, 0.0};
            st.forcing = true;
            std::vector<double> pop = feq_sh(l, st.rho, st.u);
            for (int i = 0; i < l.q; ++i) pop[static_cast<std::size_t>(i)] += W(l, i) * (cc(l, i, 0) * (-0.5 * F)) / kCs2;
            const double omega = 1.0 / tau;
            const auto gain = [&](bool first_order) {
                RefOptions o;
                o.first_order = first_order;
                const Mom after = moments_of(l, ref_collide(l, pop, st, omega, o)), before = moments_of(l, pop);
                return after.j[0] - before.j[0];
            };
            const double with = gain(true), without = gain(false);
            const double rel = std::fabs(without / with - 1.0);
            INFO("tau " << tau << ": gain per step with the first-order term " << with << " (F = " << F << "), without " << without << ", relative deviation " << rel);
            CHECK(std::fabs(with / F - 1.0) <= 1e-9);
            CHECK_MESSAGE(rel > 1e-3, "the reconstruction without the first-order term would pass the criterion: the control cannot fail");
            if (tau < 0.51) CHECK_MESSAGE(rel > 0.3, "at tau = 0.5003 the deviation is about 50 %, it is " << rel);
        }
    }
}

TEST_CASE("Poiseuille channel: RR and HRR 0.9 pass the SRT threshold of the forced channel (0.62 %, f32)") {
    const std::uint32_t R = 15;
    const double tau = 0.6, nu = (tau - 0.5) / 3.0, umax = 0.1;
    const double f = 2.0 * nu * umax / (static_cast<double>(R) * R);
    const double threshold = 0.0062;
    std::ofstream prof(out_dir("reg_force") / "poiseuille.csv");
    prof << "kind,y,u_x_computed,u_x_analytic\n";
    std::ofstream summary(out_dir("reg_force") / "poiseuille_error.csv");
    summary << "kind,E,threshold\n";
    for (const char* kind : {"SRT", "RR", "HRR"}) {
        INFO(std::string(kind));
        Setup s;
        s.shape = {4, 2 * R + 2, 1};
        s.lattice = "D2Q9";
        s.tau0 = tau;
        s.wale = std::nullopt;
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
        s.body_force = std::array<double, 3>{f, 0.0, 0.0};
        s.rho = "1";
        s.u = "0, 0";
        ol::Simulation sim = make_reg(s, kind, std::string(kind) == "HRR" ? std::optional<double>(0.9) : std::nullopt);
        sim.run(60000);
        const Field u = read_field(sim, "u");
        double num = 0.0, den = 0.0;
        for (std::uint32_t j = 1; j <= 2 * R; ++j) {
            const double ya = f / (2.0 * nu) * (static_cast<double>(R) * R - (j - static_cast<double>(R) - 0.5) * (j - static_cast<double>(R) - 0.5));
            const double us = std::hypot(static_cast<double>(u(0, 1, j, 0)), static_cast<double>(u(1, 1, j, 0)));
            num += (us - ya) * (us - ya);
            den += ya * ya;
            prof << kind << "," << j << "," << fmt(us) << "," << fmt(ya) << "\n";
        }
        const double E = std::sqrt(num / den);
        summary << kind << "," << fmt(E) << "," << threshold << "\n";
        MESSAGE("[Poiseuille R = " << R << ", tau = 0.6] " << std::string(kind) << ": E = " << E * 100.0 << " %");
        CHECK_MESSAGE(E <= threshold, "profile error " << E * 100.0 << " % against the threshold " << threshold * 100.0 << " % (SRT row of the forced channel)");
    }
}
