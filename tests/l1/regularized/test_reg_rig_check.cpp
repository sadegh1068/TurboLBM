#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

TEST_CASE("rig check: the step check reproduces SRT-Guo on the box of test 2 (f32, f16s, with force, WALE, Smagorinsky) and on a D2Q9 box") {
    struct Row {
        std::string label, storage;
        bool force, wale, smag;
    };
    const std::vector<Row> rows = {
        {"SRT", "f32", false, false, false}, {"SRT_force", "f32", true, false, false}, {"SRT_wale", "f32", false, true, false}, {"SRT_smagorinsky", "f32", false, false, true}, {"SRT_f16s", "f16s", false, false, false},
    };
    for (const Row& row : rows) {
        INFO(row.label);
        Setup s = reg_box(row.storage.c_str());
        if (row.force) s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        if (row.wale) s.wale = 0.5;
        if (row.smag) s.smag = 0.1;
        const StepResult r = step_check(s, "SRT", std::nullopt, 3, false);
        REQUIRE(r.cells > 0u);
        CHECK_MESSAGE(r.outside == 0u, r.outside << " of " << r.cells << " compared cells outside 4e-7 max|f| + 1e-9; largest |dev - ref| " << r.max_diff << ", max|f| " << r.max_f);
        CHECK_MESSAGE(r.max_f > 1e-3, "the populations are too small to compare: " << r.max_f);
        CHECK(r.excluded > 0u);
        if (r.storage == "f16s") CHECK_MESSAGE(r.flips * 50u <= r.cells * static_cast<std::size_t>(r.q), r.flips << " populations differ by one step of the f16s codec (more than 2 % of the populations)");
    }
    {
        Setup s;
        s.shape = {48, 32, 1};
        s.lattice = "D2Q9";
        s.tau0 = 0.6;
        s.wale = std::nullopt;
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("MovingWall", {0.02, 0.0, 0.0})}};
        s.rho = "1";
        s.u = kBox2dU;
        const StepResult r = step_check(s, "SRT", std::nullopt, 2, false);
        CHECK_MESSAGE(r.outside == 0u, r.outside << " of " << r.cells << " compared cells outside 4e-7 max|f| + 1e-9; largest |dev - ref| " << r.max_diff);
    }
    {
        const StepResult r = step_check(reg_box(), "SRT", std::nullopt, 3, false, 5, false);
        CHECK_MESSAGE(r.outside > 0u, "the comparison does not notice the missing moving-wall correction");
    }
}
