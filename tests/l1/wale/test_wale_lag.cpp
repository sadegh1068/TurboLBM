#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"

using namespace turbolbm_sgw2;

TEST_CASE("lag measurement: the one-step lag of the eddy viscosity of the Taylor-Green vortex at Re = 1600 stays below 10 %") {
    const double u0 = 0.05, L = 48.0 / (2.0 * 3.14159265358979323846), Re = 1600.0, nu0 = u0 * L / Re;
    Setup s;
    s.shape = {48, 48, 48};
    s.tau0 = 0.5 + 3.0 * nu0;
    s.u = "0.05*sin(2*pi*x/48)*cos(2*pi*y/48)*cos(2*pi*z/48), -0.05*cos(2*pi*x/48)*sin(2*pi*y/48)*cos(2*pi*z/48), 0";
    s.rho = "1 + 3*0.05*0.05/16*(cos(4*pi*x/48) + cos(4*pi*y/48))*(cos(4*pi*z/48) + 2)";
    ol::Simulation sim = make(s);
    const Cells ct = read_cells(sim);
    const std::array<bool, 3> per{true, true, true};
    REQUIRE(ct.count(K::fluid) == 48u * 48u * 48u);
    Csv csv(out_dir("wale_lag") / "lag.csv", "s,lag,max_nu,max_nu_host_at_s,twin_difference");
    double worst_lag = 0.0;
    std::string series;
    for (std::uint64_t at = 100; at <= 900; at += 100) {
        sim.run(at - sim.time());
        const Field u_s = read_field(sim, "u");
        sim.run(1);
        const std::vector<float> nu_dev = read_nu(sim);
        const Field u_s1 = read_field(sim, "u");
        const std::vector<double> host_s = host_nu(u_s, ct, per, 3, 0.5);
        const std::vector<double> host_s1 = host_nu(u_s1, ct, per, 3, 0.5);
        const Compare c = compare_nu(nu_dev, host_s, ct);
        double num = 0.0, den = 0.0, max_nu = 0.0;
        bool finite = true;
        for (std::size_t n = 0; n < nu_dev.size(); ++n) {
            const double a = static_cast<double>(nu_dev[n]), b = host_s1[n];
            finite = finite && std::isfinite(a) && std::isfinite(b);
            num += (b - a) * (b - a);
            den += a * a;
            max_nu = std::max(max_nu, a);
        }
        INFO("s = " << at);
        REQUIRE_MESSAGE(finite, "a non-finite value of nu_t");
        REQUIRE_MESSAGE(den > 0.0, "wale_nu_t is zero everywhere at s = " << at);
        const double lag = std::sqrt(num / den);
        worst_lag = std::max(worst_lag, lag);
        series += " " + std::to_string(at) + ":" + fmt(lag);
        csv.row(at, fmt(lag), fmt(max_nu), fmt(c.max_host), fmt(c.max_abs_diff));
        CHECK_MESSAGE(c.outside == 0u, "the device nu_t differs from the host twin on u(s) in " << c.outside << " cells (largest difference " << c.max_abs_diff << ", max host " << c.max_host << ")");
        CHECK_MESSAGE(lag <= 0.10, "lag " << lag << " at s = " << at << " exceeds 0.10");
        REQUIRE(sim.time() == at + 1u);
    }
    MESSAGE("measured lag series (s:l):" << series << "; largest " << worst_lag);
}
