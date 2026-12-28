#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"
#include "sgw_3_rig.hpp"

using namespace turbolbm_rgl2;
using turbolbm_sgw3::expected_pops;
using turbolbm_sgw3::twin_jet_like_box;

namespace {

void run_row(bool wale) {
    Setup s = twin_jet_like_box(wale);
    {
        ol::Simulation sim = make_reg(s, "HRR", 0.9);
        const std::string d = sim.describe();
        INFO(d);
        const std::vector<std::string> lines = lines_of(d);
        for (const char* cls : {"step class lean", "step class writing"}) {
            const std::vector<std::string> sec = section(lines, cls);
            if (std::string(cls) == "step class writing") REQUIRE_MESSAGE(!sec.empty(), "no section " << cls);
            if (sec.empty()) continue;
            INFO(cls);
            int fused = -1, wale_nu = -1, strain = -1, target = -1, rebuild = -1;
            for (std::size_t i = 0; i < sec.size(); ++i) {
                if (txt_has(sec[i], "fused ") && fused < 0) fused = static_cast<int>(i);
                if (txt_has(sec[i], "pass wale_nu:") && wale_nu < 0) wale_nu = static_cast<int>(i);
                if (txt_has(sec[i], "pass reg_strain:") && strain < 0) strain = static_cast<int>(i);
                if (txt_has(sec[i], "pass open_target:") && target < 0) target = static_cast<int>(i);
                if (txt_has(sec[i], "pass open_rebuild:") && rebuild < 0) rebuild = static_cast<int>(i);
            }
            CHECK_MESSAGE((fused >= 0 && strain > fused && target > strain && rebuild > target), "order fused " << fused << ", reg_strain " << strain << ", open_target " << target << ", open_rebuild " << rebuild);
            if (wale) CHECK_MESSAGE((wale_nu > fused && wale_nu < target), "wale_nu is not between fused and open_target: " << wale_nu);
        }
    }
    ol::Simulation sim = make_reg(s, "HRR", 0.9);
    const Field u_before = read_field(sim, "u");
    const Cells ct = read_cells(sim);
    const std::array<bool, 3> per = periodic_of(s.faces);
    REQUIRE((per[0] == false && per[1] == false && per[2] == true));
    sim.run(1);
    const Field rho1 = read_field(sim, "rho"), u_after = read_field(sim, "u");
    const Field sdev = read_reg_s(sim);
    const Raw raw = read_raw(sim, "f32");
    REQUIRE(raw.step == 1u);
    const std::vector<float> nu = wale ? read_nu(sim) : std::vector<float>{};

    Gradient before{u_before, ct, per, 3}, after{u_after, ct, per, 3};
    const auto strain_at = [&](const Gradient& g, std::uint32_t i, std::uint32_t j, std::uint32_t k) {
        double gg[3][3];
        g.at(i, j, k, gg);
        return rg::strain(gg);
    };
    double smax = 0.0;
    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t i = 0; i < s.shape[0]; ++i)
                if (ct.kind[ct.index(i, j, k)] == K::fluid)
                    for (const double v : strain_at(before, i, j, k)) smax = std::max(smax, std::fabs(v));
    REQUIRE(smax > 0.0);
    const turbolbm_obc2::Planes planes = turbolbm_obc2::planes_of(s.faces);
    double worst_before = 0.0, worst_after = 0.0, worst_all = 0.0;
    std::size_t open_cells = 0;
    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t i = 0; i < s.shape[0]; ++i) {
                if (ct.kind[ct.index(i, j, k)] != K::fluid) continue;
                const rg::Sym6 sb = strain_at(before, i, j, k), sa = strain_at(after, i, j, k);
                const bool open = !turbolbm_obc2::faces_of_cell(planes, s.shape, {i, j, k}).empty();
                open_cells += open ? 1u : 0u;
                for (std::uint32_t c = 0; c < 6; ++c) {
                    const double dev = static_cast<double>(sdev(c, i, j, k));
                    worst_all = std::max(worst_all, std::fabs(dev - sb[c]));
                    if (open) {
                        worst_before = std::max(worst_before, std::fabs(dev - sb[c]));
                        worst_after = std::max(worst_after, std::fabs(dev - sa[c]));
                    }
                }
            }
    const double tol = 1e-5 * smax + 1e-12;
    CHECK(open_cells == 2u * 8u * 16u + 2u * 8u * 24u - 4u * 8u);
    CHECK_MESSAGE(worst_all <= tol, "reg_s against the strain of the velocity before the step, every fluid cell: " << worst_all << " (limit " << tol << ")");
    CHECK_MESSAGE(worst_before <= tol, "reg_s at the open cells against the strain of the velocity before the step: " << worst_before << " (limit " << tol << ")");
    CHECK_MESSAGE(worst_after > tol, "negative control: the strain of the velocity after the step (the open_target values) agrees with reg_s at the open cells (" << worst_after << " <= " << tol << "): the order is not tested");

    double worst = 0.0, worst_other = 0.0;
    std::size_t face_cells = 0;
    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t i = 0; i < s.shape[0]; ++i) {
                const std::array<std::uint32_t, 3> c{i, j, k};
                const std::vector<int> fs = turbolbm_obc2::faces_of_cell(planes, s.shape, c);
                if (fs.size() != 1u) continue;
                ++face_cells;
                const std::uint64_t n = turbolbm_obc2::cell_index(s.shape, i, j, k);
                const double tau_f = s.tau0 + (wale ? 3.0 * static_cast<double>(nu[n]) : 0.0);
                const std::vector<double> e = expected_pops(raw, rho1, u_after, s.shape, planes, fs[0], c, tau_f);
                const std::vector<double> e0 = expected_pops(raw, rho1, u_after, s.shape, planes, fs[0], c, s.tau0);
                for (int q = 0; q < raw.lat->q; ++q) {
                    worst = std::max(worst, std::fabs(e[static_cast<std::size_t>(q)] - raw.in(q, n)));
                    worst_other = std::max(worst_other, std::fabs(e0[static_cast<std::size_t>(q)] - raw.in(q, n)));
                }
            }
    CHECK(face_cells == 2u * 8u * (16u - 2u) + 2u * 8u * (24u - 2u));
    CHECK_MESSAGE(worst <= 2e-6, "incoming populations of the face cells against open_bc::reconstruct with tau_f: " << worst);
    if (wale) CHECK_MESSAGE(worst_other > 2e-5, "negative control: with tau_0 in place of tau_f the comparison must exceed 2e-5, it is " << worst_other);
}

}

TEST_CASE("with open faces: reg_strain runs before open_target, reg_s at the open cells is the strain of the velocity before the step, the rebuilt populations use tau_0 (unchanged)") {
    run_row(false);
}

TEST_CASE("with open faces and WALE: the same, and the face rate of test 1 holds (tau_f = tau_0 + 3 wale_nu_t)") {
    run_row(true);
}
