#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"

using namespace turbolbm_sgw2;

namespace {

struct Row {
    const char* label;
    int normal;
    int flow;
    const char* storage;
    const char* collision;
};

Setup couette_setup(const Row& r) {
    Setup s;
    s.tau0 = 0.8;
    s.storage = r.storage;
    s.collision = r.collision;
    const double wall_speed = 0.05;
    std::array<double, 3> v{0, 0, 0};
    v[static_cast<std::size_t>(r.flow)] = wall_speed;
    const char* lo = r.normal == 1 ? "y-" : "x-";
    const char* hi = r.normal == 1 ? "y+" : "x+";
    s.shape = r.normal == 1 ? std::array<std::uint32_t, 3>{4, 32, 4} : std::array<std::uint32_t, 3>{32, 4, 4};
    s.faces = {{lo, cond("Wall")}, {hi, cond("MovingWall", v)}};
    const std::string coord = r.normal == 1 ? "y" : "x";
    const std::string prof = "0.05*min(max((" + coord + " - 0.5)/30, 0), 1)";
    const char* zero = "0";
    s.u = std::string(r.flow == 0 ? prof : zero) + ", " + (r.flow == 1 ? prof : zero) + ", " + (r.flow == 2 ? prof : zero);
    s.rho = "1";
    return s;
}

std::vector<double> smagorinsky_control(const Field& u, const Cells& ct, std::array<bool, 3> per) {
    Gradient grad{u, ct, per, 3, Variant::standard};
    std::vector<double> nu(ct.kind.size(), 0.0);
    for (std::uint32_t k = 0; k < ct.shape[2]; ++k)
        for (std::uint32_t j = 0; j < ct.shape[1]; ++j)
            for (std::uint32_t i = 0; i < ct.shape[0]; ++i) {
                if (ct.kind[ct.index(i, j, k)] != K::fluid) continue;
                double g[3][3];
                grad.at(i, j, k, g);
                double ss = 0.0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        const double s = 0.5 * (g[a][b] + g[b][a]);
                        ss += s * s;
                    }
                nu[ct.index(i, j, k)] = 0.01 * std::sqrt(2.0 * ss);
            }
    return nu;
}

void run_row(const Row& r, Csv* csv) {
    INFO(r.label);
    const Setup s = couette_setup(r);
    ol::Simulation sim = make(s);
    const Cells ct = read_cells(sim);
    const std::array<bool, 3> per = periodic_of(s.faces);
    REQUIRE(ct.count(K::fluid) > 0u);
    const bool f16 = std::string(r.storage) == "f16s";
    double worst = 0.0, smag_min_all = 1e300;
    for (const std::uint64_t target : {500u, 1000u, 1500u, 2000u}) {
        sim.run(target - sim.time());
        const std::vector<float> nu = read_nu(sim);
        const Field u = read_field(sim, "u");
        const std::vector<double> smag = smagorinsky_control(u, ct, per);
        double nu_max = 0.0, smag_min = 1e300;
        for (std::size_t n = 0; n < nu.size(); ++n) {
            if (ct.kind[n] != K::fluid) continue;
            nu_max = std::max(nu_max, static_cast<double>(nu[n]));
            smag_min = std::min(smag_min, smag[n]);
        }
        worst = std::max(worst, nu_max);
        smag_min_all = std::min(smag_min_all, smag_min);
        CHECK_MESSAGE(smag_min > 1e-6, "step " << target << ": the Smagorinsky control is not above 1e-6 in every fluid cell (minimum " << smag_min << "): the shear is too small to tell zero from small");
        if (f16) CHECK_MESSAGE(nu_max <= 1e-4 * smag_min, "step " << target << ": max wale_nu_t " << nu_max << " exceeds 1e-4 of the Smagorinsky minimum " << smag_min);
        else CHECK_MESSAGE(nu_max <= 1e-12, "step " << target << ": max wale_nu_t " << nu_max << " exceeds 1e-12");
        if (target == 2000u && csv != nullptr) {
            const std::uint32_t n_wall = ct.shape[static_cast<std::size_t>(r.normal)];
            for (std::uint32_t p = 0; p < n_wall; ++p) {
                const std::uint32_t i = r.normal == 0 ? p : 0, j = r.normal == 1 ? p : 0, k = 0;
                const std::size_t n = ct.index(i, j, k);
                csv->row(r.label, p, fmt(u(static_cast<std::uint32_t>(r.flow), i, j, k)), fmt(ct.kind[n] == K::fluid ? static_cast<double>(nu[n]) : -1.0), fmt(ct.kind[n] == K::fluid ? smag[n] : -1.0));
            }
        }
    }
    INFO("largest wale_nu_t over the samples " << worst << ", smallest Smagorinsky control " << smag_min_all);
}

}

TEST_CASE("WALE pure shear at the wall (Couette): wale_nu_t stays at rounding level, in every fluid cell, also in the first layers, with the Smagorinsky control far above") {
    Csv csv(out_dir("wale_couette") / "couette.csv", "row,index,u_flow,nu_wale,nu_smagorinsky_control");
    const Row rows[] = {
        {"shear_x_walls_y_f32", 1, 0, "f32", "SRT"},
        {"shear_z_walls_x_f32", 0, 2, "f32", "SRT"},
        {"shear_x_walls_y_f16s", 1, 0, "f16s", "SRT"},
    };
    for (const Row& r : rows) run_row(r, &csv);
}

TEST_CASE("TRT row: plane Couette with TRT (Lambda = 3/16) gives wale_nu_t <= 1e-12 as well") {
    const Row r{"shear_x_walls_y_f32_TRT", 1, 0, "f32", "TRT"};
    run_row(r, nullptr);
}
