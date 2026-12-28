#include <ostream>

#include <doctest/doctest.h>

#include "sgw_3_rig.hpp"

using namespace turbolbm_sgw3;

TEST_CASE("face rate: the incoming populations of every face cell are rebuilt with tau_f = tau_0 + 3 wale_nu_t, not with tau_0") {
    const Setup s = twin_jet_like_box(true);
    ol::Simulation sim = make(s);
    sim.run(1);
    const Field rho1 = read_field(sim, "rho"), u1 = read_field(sim, "u");
    const Raw raw = read_raw(sim, "f32");
    REQUIRE(raw.step == 1u);
    const std::vector<float> nu = read_nu(sim);
    const Planes planes = planes_of(s.faces);
    double worst = 0.0, worst_tau0 = 0.0, largest_tau_shift = 0.0;
    std::size_t face_cells = 0;
    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t i = 0; i < s.shape[0]; ++i) {
                const std::array<std::uint32_t, 3> c{i, j, k};
                const std::vector<int> fs = faces_of_cell(planes, s.shape, c);
                if (fs.size() != 1u) continue;
                ++face_cells;
                const std::uint64_t n = cell_index(s.shape, i, j, k);
                const double tau_f = s.tau0 + 3.0 * static_cast<double>(nu[n]);
                largest_tau_shift = std::max(largest_tau_shift, tau_f - s.tau0);
                const std::vector<double> e = expected_pops(raw, rho1, u1, s.shape, planes, fs[0], c, tau_f);
                const std::vector<double> e0 = expected_pops(raw, rho1, u1, s.shape, planes, fs[0], c, s.tau0);
                for (int q = 0; q < raw.lat->q; ++q) {
                    worst = std::max(worst, std::fabs(e[static_cast<std::size_t>(q)] - raw.in(q, n)));
                    worst_tau0 = std::max(worst_tau0, std::fabs(e0[static_cast<std::size_t>(q)] - raw.in(q, n)));
                }
            }
    MESSAGE(face_cells << " face cells; largest population difference " << worst << ", with tau_0 in place of tau_f " << worst_tau0 << ", largest tau_f - tau_0 " << largest_tau_shift);
    CHECK(face_cells == 2u * 8u * (16u - 2u) + 2u * 8u * (24u - 2u));
    CHECK_MESSAGE(worst <= 2e-6, "incoming populations against open_bc::reconstruct with tau_f = tau_0 + 3 wale_nu_t: " << worst);
    CHECK_MESSAGE(worst_tau0 > 2e-5, "negative control: with tau_0 in place of tau_f the comparison must exceed 2e-5, it is " << worst_tau0);
    CHECK_MESSAGE(largest_tau_shift > 0.01, "the eddy viscosity at the face cells is too small to be seen (largest tau_f - tau_0 " << largest_tau_shift << "): the box does not test OPEN-7");
}

TEST_CASE("order with open faces: fused, wale_nu, open_target, open_rebuild; wale_nu_t at the open cells is the twin on the velocity before the step") {
    const Setup s = twin_jet_like_box(true);
    ol::Simulation sim = make(s);
    const std::string d = sim.describe();
    INFO(d);
    const std::vector<std::string> lines = lines_of(d);
    for (const char* cls : {"step class lean", "step class writing"}) {
        const std::vector<std::string> sec = section(lines, cls);
        if (std::string(cls) == "step class writing") REQUIRE_MESSAGE(!sec.empty(), "no section " << cls);
        if (sec.empty()) continue;
        INFO(cls);
        int fused = -1, wale = -1, target = -1, rebuild = -1;
        for (std::size_t i = 0; i < sec.size(); ++i) {
            if (txt_has(sec[i], "fused ") && fused < 0) fused = static_cast<int>(i);
            if (txt_has(sec[i], "pass wale_nu:") && wale < 0) wale = static_cast<int>(i);
            if (txt_has(sec[i], "pass open_target:") && target < 0) target = static_cast<int>(i);
            if (txt_has(sec[i], "pass open_rebuild:") && rebuild < 0) rebuild = static_cast<int>(i);
        }
        CHECK_MESSAGE((fused >= 0 && wale > fused && target > wale && rebuild > target), "order fused " << fused << ", wale_nu " << wale << ", open_target " << target << ", open_rebuild " << rebuild);
    }

    ol::Simulation sim2 = make(s);
    const Field u_before = read_field(sim2, "u");
    const Cells ct = read_cells(sim2);
    const std::array<bool, 3> per = periodic_of(s.faces);
    REQUIRE((per[0] == false && per[1] == false && per[2] == true));
    sim2.run(1);
    const std::vector<float> dev = read_nu(sim2);
    const Field u_after = read_field(sim2, "u");
    const std::vector<double> host_before = host_nu(u_before, ct, per, 3, 0.5);
    const std::vector<double> host_after = host_nu(u_after, ct, per, 3, 0.5);
    const Compare all = compare_nu(dev, host_before, ct);
    CHECK_MESSAGE(all.outside == 0u, all.outside << " of " << all.cells << " fluid cells outside 1e-5 max(host) + 1e-12 against the twin on the velocity before the step (largest difference " << all.max_abs_diff << ", max host " << all.max_host << ")");
    const Planes planes = planes_of(s.faces);
    double worst_before = 0.0, worst_after = 0.0;
    std::size_t open_cells = 0;
    for (std::uint32_t k = 0; k < s.shape[2]; ++k)
        for (std::uint32_t j = 0; j < s.shape[1]; ++j)
            for (std::uint32_t i = 0; i < s.shape[0]; ++i) {
                if (faces_of_cell(planes, s.shape, {i, j, k}).empty()) continue;
                ++open_cells;
                const std::size_t n = ct.index(i, j, k);
                worst_before = std::max(worst_before, std::fabs(static_cast<double>(dev[n]) - host_before[n]));
                worst_after = std::max(worst_after, std::fabs(static_cast<double>(dev[n]) - host_after[n]));
            }
    const double tol = 1e-5 * all.max_host + 1e-12;
    CHECK(open_cells == 2u * 8u * 16u + 2u * 8u * 24u - 4u * 8u);
    CHECK_MESSAGE(worst_before <= tol, "wale_nu_t at the open cells against the twin on the velocity before the step: " << worst_before << " (limit " << tol << ")");
    CHECK_MESSAGE(worst_after > tol, "negative control: the twin on the velocity after the step (the open_target values) agrees with the device at the open cells (" << worst_after << " <= " << tol << "): the order is not tested");
}
