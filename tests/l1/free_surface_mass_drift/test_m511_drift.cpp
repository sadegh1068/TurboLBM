#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "m511_rig.hpp"

using namespace turbolbm_m511;

namespace {

constexpr int kSteps = 3000;
constexpr double kDropBound = 25.0;
constexpr double kLateDriftBound = 2e-5;
constexpr double kMovingLateDriftBound = 3e-4;
const std::array<double, 3>& kU0 = kMovingU0;

void a2(const std::string& lattice, md::Elem elem, bool moving) {
    const std::string tag = lattice + "_" + elem_name(elem) + (moving ? "_moving" : "");
    const DropResult r = run_drop_series(lattice, elem, true, kSteps, 0.01, results_dir() / ("m5_11_fix_d_drift_" + tag + ".csv"), moving ? kU0 : std::array<double, 3>{0.0, 0.0, 0.0});
    std::ofstream out = open_run_csv(results_dir() / "m5_11_a2_summary.csv", "lattice,storage,state,max_D,late_drift_3000_minus_1000,bound_D,bound_late,pops_checked,pops_not_exact");
    out.precision(17);
    out << lattice << ',' << elem_name(elem) << ',' << (moving ? "moving" : "rest") << ',' << r.max_D << ',' << r.late << ',' << kDropBound << ',' << (moving ? kMovingLateDriftBound : kLateDriftBound) << ',' << r.pops_checked << ',' << r.pops_not_exact << '\n';
    MESSAGE(std::string(moving ? "A4 " : "A2 ") << lattice << " " << elem_name(elem) << ": max D = " << r.max_D << " (bound " << kDropBound << "), M_tot(3000) - M_tot(1000) = " << r.late << " (bound " << (moving ? kMovingLateDriftBound : kLateDriftBound) << ")"
            << std::string(moving ? "; populations differing from the f32 equilibrium: " : "") << (moving ? std::to_string(r.pops_not_exact) + " of " + std::to_string(r.pops_checked) : std::string()));
    if (moving) {
        for (std::size_t a = 0; a < 3; ++a) CHECK_MESSAGE(std::fabs(r.u_mean[a] - kU0[a]) <= 0.1 * kU0[a], tag << ": mean velocity of the fluid cells at step " << kSteps << ", component " << a << ": " << r.u_mean[a] << " (initial " << kU0[a] << ", " << r.n_fluid_end << " cells)");
        MESSAGE(tag << ": mean fluid velocity at step " << kSteps << ": (" << r.u_mean[0] << ", " << r.u_mean[1] << ", " << r.u_mean[2] << ") of " << r.n_fluid_end << " cells");
    }
    if (moving && is_16bit(elem)) CHECK_MESSAGE(r.pops_not_exact * 100 >= r.pops_checked * 95, tag << ": control: only " << r.pops_not_exact << " of " << r.pops_checked << " stored populations differ from the f32 equilibrium (at least 95 % needed: f32 itself gives 47 %; the 16-bit format is not in effect)");
    CHECK_MESSAGE(r.max_D <= kDropBound, tag << ": max D " << r.max_D);
    CHECK_MESSAGE(std::fabs(r.late) <= (moving ? kMovingLateDriftBound : kLateDriftBound), tag << ": M_tot drifted by " << r.late << " between steps 1000 and 3000");
}

}

TEST_CASE("fix D D4 drift on d3q15, f32: max D and the late drift of the exact mass total stay inside the bounds of D4") { a2("d3q15", md::Elem::f32, false); }
TEST_CASE("fix D D4 drift on d3q27, f32: max D and the late drift of the exact mass total stay inside the bounds of D4") { a2("d3q27", md::Elem::f32, false); }
TEST_CASE("fix D D4 drift on d3q19, f16s: max D and the late drift of the exact mass total stay inside the bounds of D4") { a2("d3q19", md::Elem::f16s, false); }
TEST_CASE("fix D D4 drift on d3q19, f16c: max D and the late drift of the exact mass total stay inside the bounds of D4") { a2("d3q19", md::Elem::f16c, false); }
TEST_CASE("fix D A4 moving drop u = (0.05, 0.03, 0.02) on d3q19, f32 (baseline): max D and the late drift stay inside the bounds of D4") { a2("d3q19", md::Elem::f32, true); }
TEST_CASE("fix D A4 moving drop u = (0.05, 0.03, 0.02) on d3q19, f16s: max D and the late drift stay inside the bounds of D4, rounding of the format in effect") { a2("d3q19", md::Elem::f16s, true); }
TEST_CASE("fix D A4 moving drop u = (0.05, 0.03, 0.02) on d3q19, f16c: max D and the late drift stay inside the bounds of D4, rounding of the format in effect") { a2("d3q19", md::Elem::f16c, true); }
TEST_CASE("fix D A4 moving drop u = (0.05, 0.03, 0.02) on d3q27, f16s: max D and the late drift stay inside the bounds of D4, rounding of the format in effect") { a2("d3q27", md::Elem::f16s, true); }
