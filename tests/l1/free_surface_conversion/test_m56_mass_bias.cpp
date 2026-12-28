#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "m56_dseries.hpp"

using namespace turbolbm_m56;

namespace {

constexpr int kSteps = 400;
constexpr int kEvery = 10;
constexpr double kDBound0 = 1.5;
constexpr double kDBound001 = 0.8;

DSeries reduced_faucet(double eps, const char* csv_name) {
    const std::uint32_t Lx = 24, Ly = 48, Lz = 32;
    const turbolbm::test::m54::Dims dims{Lx, Ly, Lz};
    turbolbm_m55::Par par;
    par.force = {0.0, 0.0, -2e-4};
    par.eps = eps;
    md::ModelConfig cfg = turbolbm_m55::config_of_par(dims, par);
    cfg.params["omega"] = md::ParamValue{{1.0 / 0.56}, false};
    turbolbm_m54::Single s(cfg);
    turbolbm_m54::Case c;
    c.dims = dims;
    const std::size_t N = static_cast<std::size_t>(Lx) * Ly * Lz;
    c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < Lz; ++z)
        for (std::uint32_t y = 0; y < Ly; ++y)
            for (std::uint32_t x = 0; x < Lx; ++x) {
                const std::size_t n = turbolbm::test::m54::index_of(dims, x, y, z);
                const bool side = x == 0 || x == Lx - 1 || y == 0 || y == Ly - 1;
                const double rr = (x - 11.5) * (x - 11.5) + (y - 23.5) * (y - 23.5);
                const bool plate = z == 8 && !(rr < 16.0);
                if (side || plate) {
                    c.kind[n] = turbolbm::test::m54::FsKind::wall;
                    continue;
                }
                if (z >= 8 && z <= 13) c.phi_in[n] = 1.0f;
            }
    s.load(c);
    s.drv.setup();
    return run_d_series(s.drv, kSteps, kEvery, results_dir() / csv_name);
}

}

TEST_CASE("fix A fix D: reduced faucet start-up (24 x 48 x 32, gravity, tau 0.56), the exact mass total drifts by rounding only: D <= kDBound over the first 400 steps, mark_epsilon 0 and 0.01") {
    const DSeries a = reduced_faucet(0.0, "m5_6_mass_bias_eps0.csv");
    const DSeries b = reduced_faucet(0.01, "m5_6_mass_bias_eps001.csv");
    MESSAGE("reduced faucet, " << kSteps << " steps (N_FI " << a.n_fi << "): max D = " << a.max_D << " at mark_epsilon 0, " << b.max_D << " at mark_epsilon 0.01");
    CHECK_MESSAGE(a.max_D <= kDBound0, "mark_epsilon 0: max D " << a.max_D << " exceeds " << kDBound0);
    CHECK_MESSAGE(b.max_D <= kDBound001, "mark_epsilon 0.01: max D " << b.max_D << " exceeds " << kDBound001);
}
