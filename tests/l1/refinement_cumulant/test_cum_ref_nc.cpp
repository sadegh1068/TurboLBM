#include <cmath>
#include <cstring>

#include "m7_1_rig.hpp"
#include "sim/api/impl.hpp"

using namespace turbolbm_m71;

namespace {

constexpr std::uint32_t kN = 192;

std::vector<double> line_rho(ol::Simulation& sim) {
    const ol::FieldArray a = sim.field_host_patch("rho", 0);
    std::vector<float> v(a.bytes.size() / 4);
    std::memcpy(v.data(), a.bytes.data(), a.bytes.size());
    std::vector<double> out(a.shape[0]);
    for (std::uint32_t i = 0; i < a.shape[0]; ++i) out[i] = static_cast<double>(v[i]) - 1.0;
    return out;
}

std::vector<double> pulse(int level, bool patch, bool fault, double bulk) {
    const double f = level == 0 ? 1.0 : 2.0;
    ol::Options o = opts({kN * (level == 0 ? 1u : 2u), 4, 4}, "D3Q27", 0.01 * f);
    o.collision.kind = "CUMULANT";
    o.collision.bulk_rate = 1.0 / (0.5 + f * (1.0 / bulk - 0.5));
    ol::Simulation sim(o);
    const std::string x = level == 0 ? "x" : "((x + 0.5)/2 - 0.5)";
    const std::string g = "0.001*exp(-(((" + x + ") - 48)/6)**2)";
    sim.init("rho", "1 + " + g);
    sim.init("u", "0.5773502691896258*" + g + ", 0, 0");
    if (patch) sim.add_refinement({72, 0, 0}, {104, 4, 4});
    if (fault) turbolbm::SimulationTestAccess::impl(sim).test_faults.push_back("refine_trace_shear_ratio");
    sim.run(level == 0 ? 130u : 260u);
    return line_rho(sim);
}

double max_difference(const std::vector<double>& coarse, const std::vector<double>& fine) {
    double peak = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < coarse.size(); ++i) {
        const double b = 0.5 * (fine[2 * i] + fine[2 * i + 1]);
        peak = std::max(peak, std::fabs(b));
        worst = std::max(worst, std::fabs(coarse[i] - b));
    }
    return worst / peak;
}

}

TEST_CASE("negative control: the trace of f_neq rescaled by the shear ratio disturbs a sound pulse at the level boundary") {
    const std::vector<double> fine = pulse(1, false, false, 0.4);
    const double uniform = max_difference(pulse(0, false, false, 0.4), fine), ok = max_difference(pulse(0, true, false, 0.4), fine), bad = max_difference(pulse(0, true, true, 0.4), fine);
    MESSAGE("max difference from the uniform fine grid / peak: uniform coarse " << uniform << ", refined " << ok << ", refined with refine_trace_shear_ratio " << bad);
    CHECK(ok < 0.005);
    CHECK(bad > 3.0 * ok);
}
