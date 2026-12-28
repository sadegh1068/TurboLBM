#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

void check_row(const std::string& label, const StepResult& r, bool hrr, bool plot) {
    INFO(label);
    REQUIRE(r.cells > 0u);
    CHECK_MESSAGE(r.outside == 0u, r.outside << " of " << r.cells << " compared cells have a population outside 4e-7 max|f| + 1e-9; largest |dev - ref| " << r.max_diff << ", max|f| " << r.max_f);
    if (r.storage == "f16s") CHECK_MESSAGE(r.flips * 50u <= r.cells * static_cast<std::size_t>(r.q), r.flips << " populations differ by one step of the f16s codec (more than 2 % of " << r.cells * static_cast<std::size_t>(r.q) << ")");
    if (hrr) {
        REQUIRE(r.s_max > 0.0);
        CHECK_MESSAGE(r.s_outside == 0u, r.s_outside << " of " << r.s_cells << " fluid cells have a reg_s component outside 1e-5 max|S| + 1e-12; largest difference " << r.s_diff << ", max|S| " << r.s_max);
        CHECK_MESSAGE(r.nonzero_s_before > 0.0, "reg_s read before the step is zero everywhere: the lag is not tested");
        CHECK_MESSAGE(r.sensitivity > 1e-4 * r.max_fneq, "setting reg_s to 0 in the reference changes a population by only " << r.sensitivity << " (max|f_neq| " << r.max_fneq << "): the strain term is not tested");
    }
    if (plot) write_step_planes("reg_device_vs_host", label, r, r.shape[2] == 1u ? std::vector<std::uint32_t>{0} : std::vector<std::uint32_t>{1, 2, 8, 13});
}

}

TEST_CASE("device against host twin: RR and HRR, with and without force, WALE, Smagorinsky, on the box of test 2") {
    struct Row {
        std::string label, kind, storage;
        std::optional<double> sigma;
        bool force, wale, smag;
    };
    const std::vector<Row> rows = {
        {"RR", "RR", "f32", std::nullopt, false, false, false},
        {"RR_force", "RR", "f32", std::nullopt, true, false, false},
        {"HRR0.9", "HRR", "f32", 0.9, false, false, false},
        {"HRR0.9_force", "HRR", "f32", 0.9, true, false, false},
        {"HRR0.9_wale", "HRR", "f32", 0.9, false, true, false},
        {"HRR0.9_smagorinsky", "HRR", "f32", 0.9, false, false, true},
    };
    for (const Row& row : rows) {
        Setup s = reg_box(row.storage.c_str());
        if (row.force) s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        if (row.wale) s.wale = 0.5;
        if (row.smag) s.smag = 0.1;
        const StepResult r = step_check(s, row.kind, row.sigma, 3);
        CHECK(r.ct.count(K::wall) > 0u);
        CHECK(r.ct.count(K::moving_wall) > 0u);
        CHECK(r.ct.count(K::equilibrium) > 0u);
        CHECK(r.ct.count(K::pressure) > 0u);
        CHECK_MESSAGE(r.excluded < r.ct.count(K::fluid) / 5u, r.excluded << " of " << r.ct.count(K::fluid) << " fluid cells are excluded");
        check_row(row.label, r, row.kind == "HRR", row.label == "RR" || row.label == "HRR0.9");
    }
}

TEST_CASE("D2Q9 row: RR and HRR on a 48 x 32 box (x periodic, y- wall, y+ moving wall), the same criterion with the two D2Q9 third-order terms") {
    for (const char* kind : {"RR", "HRR"}) {
        Setup s;
        s.shape = {48, 32, 1};
        s.lattice = "D2Q9";
        s.tau0 = 0.6;
        s.wale = std::nullopt;
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("MovingWall", {0.02, 0.0, 0.0})}};
        s.rho = "1";
        s.u = kBox2dU;
        const bool hrr = std::string(kind) == "HRR";
        const StepResult r = step_check(s, kind, hrr ? std::optional<double>(0.9) : std::nullopt, 2);
        CHECK(r.ct.count(K::wall) > 0u);
        CHECK(r.ct.count(K::moving_wall) > 0u);
        CHECK(r.excluded == 0u);
        check_row(std::string("D2Q9_") + kind, r, hrr, true);
    }
}
