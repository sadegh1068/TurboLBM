#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>

#include "m511_rig.hpp"

using namespace turbolbm_m511;

namespace {

bool long_enabled() {
    std::string given;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_M511_LONG") == 0 && env != nullptr) {
        given = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_M511_LONG")) given = env;
#endif
    return given == "1";
}

constexpr int kLongSteps = 30000;
constexpr int kEvery = 100;

void long_case(const std::string& lattice, md::Elem elem) {
    const std::string tag = lattice + "_" + elem_name(elem);
    const auto t0 = std::chrono::steady_clock::now();
    const DropResult r = run_drop_series(lattice, elem, true, kLongSteps, 0.01, results_dir() / ("m5_11_fix_d_drift_long_" + tag + ".csv"), kMovingU0, kEvery);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto at = [&](int t) { return r.drift[static_cast<std::size_t>(t / kEvery) - 1]; };
    const auto spread = [&](int t_end) {
        double m = 0.0;
        for (int t = 1000; t <= t_end; t += kEvery) m = std::max(m, std::fabs(at(t) - at(1000)));
        return m;
    };
    const double s3 = spread(3000), sL = spread(kLongSteps);
    const double ratio = s3 > 0.0 ? sL / s3 : 0.0;
    const double rw = std::sqrt((kLongSteps - 1000.0) / 2000.0), lin = (kLongSteps - 1000.0) / 2000.0;
    std::ofstream out = open_run_csv(results_dir() / "m5_11_long_summary.csv", "lattice,storage,steps,seconds,drift_3000,drift_last,spread_1000_3000,spread_1000_last,ratio,ratio_random_walk,ratio_linear,max_D");
    out.precision(17);
    out << lattice << ',' << elem_name(elem) << ',' << kLongSteps << ',' << seconds << ',' << at(3000) << ',' << at(kLongSteps) << ',' << s3 << ',' << sL << ',' << ratio << ',' << rw << ',' << lin << ',' << r.max_D << '\n';
    MESSAGE("LONG " << tag << " (" << kLongSteps << " steps, " << seconds << " s): drift(3000) = " << at(3000) << ", drift(" << kLongSteps << ") = " << at(kLongSteps) << "; spread 1000..3000 = " << s3 << ", 1000.." << kLongSteps << " = " << sL << ", ratio " << ratio << " (random walk " << rw << ", linear " << lin << "); max D " << r.max_D << ". Reported only.");
}

}

TEST_CASE("REPORT (TURBOLBM_M511_LONG=1): moving drop 30000 steps on d3q19 f32, drift of the exact mass total (not judged)" * doctest::skip(!long_enabled())) { long_case("d3q19", md::Elem::f32); }
TEST_CASE("REPORT (TURBOLBM_M511_LONG=1): moving drop 30000 steps on d3q19 f16c, drift of the exact mass total (not judged)" * doctest::skip(!long_enabled())) { long_case("d3q19", md::Elem::f16c); }
TEST_CASE("REPORT (TURBOLBM_M511_LONG=1): moving drop 30000 steps on d3q27 f16s, drift of the exact mass total (not judged)" * doctest::skip(!long_enabled())) { long_case("d3q27", md::Elem::f16s); }
