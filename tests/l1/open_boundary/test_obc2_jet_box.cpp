#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "jet_box.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

TEST_CASE("OPEN jet-like box with backflow: 12000 steps stay bounded, the inflow branch is exercised on y- and y+, the mass drifts by less than 1 %") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        ol::Simulation sim = make(jet_box(storage));
        const std::uint32_t nx = kJetShape[0], ny = kJetShape[1], nz = kJetShape[2];
        const fs::path dir = out_dir("open_jet_box");
        Csv csv(dir / (std::string("series_") + storage + ".csv"), "step,max_speed,min_rho,max_rho,frac_xm,frac_xp,frac_ym,frac_yp,mass");
        const auto mass_of = [&](const Field& rho) {
            double m = 0.0;
            for (std::uint32_t k = 0; k < nz; ++k)
                for (std::uint32_t j = 0; j < ny; ++j)
                    for (std::uint32_t i = 0; i < nx; ++i)
                        if (!jet_solid(i, j)) m += rho(0, i, j, k);
            return m;
        };
        const double m0 = mass_of(read_field(sim, "rho"));
        std::vector<double> mean_ux(static_cast<std::size_t>(nx) * ny, 0.0);
        int mean_samples = 0;
        double frac_ym_max = 0.0, frac_yp_max = 0.0, m_end = m0;
        bool finite = true;
        double umax_all = 0.0, rmin_all = 10.0, rmax_all = 0.0;
        for (std::uint64_t step = 0; step < 12000; step += 100) {
            set_inlet(sim, kJetU * jet_ramp(step));
            sim.run(100);
            const std::uint64_t t = step + 100;
            const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
            double umax = 0.0, rmin = 10.0, rmax = 0.0;
            for (std::uint32_t k = 0; k < nz; ++k)
                for (std::uint32_t j = 0; j < ny; ++j)
                    for (std::uint32_t i = 0; i < nx; ++i) {
                        if (jet_solid(i, j)) continue;
                        const double r = rho(0, i, j, k);
                        const double sp = std::sqrt(static_cast<double>(u(0, i, j, k)) * u(0, i, j, k) + static_cast<double>(u(1, i, j, k)) * u(1, i, j, k) + static_cast<double>(u(2, i, j, k)) * u(2, i, j, k));
                        if (!std::isfinite(r) || !std::isfinite(sp)) finite = false;
                        umax = std::max(umax, sp);
                        rmin = std::min(rmin, r);
                        rmax = std::max(rmax, r);
                    }
            REQUIRE_MESSAGE(finite, "a non-finite value at step " << t);
            std::size_t in_xm = 0, in_xp = 0, in_ym = 0, in_yp = 0;
            for (std::uint32_t k = 0; k < nz; ++k) {
                for (std::uint32_t j = 1; j + 1 < ny; ++j) {
                    if (-u(0, 0, j, k) < 0.0f) ++in_xm;
                    if (u(0, nx - 1, j, k) < 0.0f) ++in_xp;
                }
                for (std::uint32_t i = 1; i + 1 < nx; ++i) {
                    if (-u(1, i, 0, k) < 0.0f) ++in_ym;
                    if (u(1, i, ny - 1, k) < 0.0f) ++in_yp;
                }
            }
            const double fx = static_cast<double>(nz) * (ny - 2), fy = static_cast<double>(nz) * (nx - 2);
            const double mass = mass_of(rho);
            csv.row(t, umax, rmin, rmax, in_xm / fx, in_xp / fx, in_ym / fy, in_yp / fy, mass);
            umax_all = std::max(umax_all, umax);
            rmin_all = std::min(rmin_all, rmin);
            rmax_all = std::max(rmax_all, rmax);
            if (t > 10000) {
                frac_ym_max = std::max(frac_ym_max, in_ym / fy);
                frac_yp_max = std::max(frac_yp_max, in_yp / fy);
                for (std::uint32_t j = 0; j < ny; ++j)
                    for (std::uint32_t i = 0; i < nx; ++i) mean_ux[static_cast<std::size_t>(j) * nx + i] += u(0, i, j, 0);
                ++mean_samples;
            }
            m_end = mass;
            CHECK_MESSAGE(umax < 0.3, "step " << t << ": max |u| = " << umax);
            CHECK_MESSAGE((rmin > 0.9 && rmax < 1.1), "step " << t << ": rho in [" << rmin << ", " << rmax << "]");
        }
        std::vector<float> mean(mean_ux.size());
        std::vector<std::uint8_t> solid(mean_ux.size());
        for (std::uint32_t j = 0; j < ny; ++j)
            for (std::uint32_t i = 0; i < nx; ++i) {
                const std::size_t id = static_cast<std::size_t>(j) * nx + i;
                mean[id] = static_cast<float>(mean_ux[id] / std::max(mean_samples, 1));
                solid[id] = jet_solid(i, j) ? 1u : 0u;
            }
        write_npz(dir / (std::string("mean_ux_") + storage + ".npz"), {{"ux_mean", {ny, nx}, mean, {}}, {"solid", {ny, nx}, {}, solid}});
        MESSAGE(storage << ": max |u| " << umax_all << ", rho in [" << rmin_all << ", " << rmax_all << "], inflow fraction max on y- " << frac_ym_max << ", y+ " << frac_yp_max << ", mass drift " << (m_end / m0 - 1.0));
        CHECK(finite);
        CHECK_MESSAGE(frac_ym_max >= 0.10, "the inflow branch is not exercised on y-: the largest fraction of inflow cells in the last 2000 steps is " << frac_ym_max);
        CHECK_MESSAGE(frac_yp_max >= 0.10, "the inflow branch is not exercised on y+: the largest fraction of inflow cells in the last 2000 steps is " << frac_yp_max);
        CHECK_MESSAGE(std::fabs(m_end / m0 - 1.0) < 1e-2, "mass drift " << (m_end / m0 - 1.0));
    }
}

TEST_SUITE_END();
