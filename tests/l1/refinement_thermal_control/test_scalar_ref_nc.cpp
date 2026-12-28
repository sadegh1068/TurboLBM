#include <cmath>
#include <cstring>

#include "m7_1_rig.hpp"
#include "sim/api/impl.hpp"

using namespace turbolbm_m71;

namespace {

void inject_fault(ol::Simulation& sim, const std::string& name) { turbolbm::SimulationTestAccess::impl(sim).test_faults.push_back(name); }

double v3_error(bool fault) {
    ol::Options o = opts({4, 34, 4}, "D3Q19", 0.1);
    ol::Thermal th;
    th.tau = 1.0;
    th.T0 = 1.0;
    o.thermal = th;
    ol::Simulation sim(o);
    ol::FaceCondition hot = cond("Wall"), cold = cond("Wall");
    hot.temperature = 1.5;
    cold.temperature = 0.5;
    sim.boundary("y-", hot);
    sim.boundary("y+", cold);
    sim.init("T", "1.5 + (0.5 - 1.5) * (y - 0.5) / 32 + 0.1 * sin(pi * (y - 0.5) / 32)");
    const std::uint32_t p1 = sim.add_refinement({0, 12, 0}, {4, 22, 4});
    if (fault) inject_fault(sim, "refine_g_neq_unscaled");
    const std::uint64_t n = static_cast<std::uint64_t>(std::ceil(16.0 * 32 * 32 / (3.14159265358979323846 * 3.14159265358979323846 * 0.125)));
    sim.run(n);
    double worst = 0.0;
    for (std::uint32_t p : {0u, p1}) {
        const ol::FieldArray a = sim.field_host_patch("T", p);
        std::vector<float> T(a.bytes.size() / 4);
        std::memcpy(T.data(), a.bytes.data(), a.bytes.size());
        const ol::RefinementPatch info = sim.patch_info(p);
        for (std::uint32_t k = 0; k < a.shape[2]; ++k)
            for (std::uint32_t j = 0; j < a.shape[1]; ++j)
                for (std::uint32_t i = 0; i < a.shape[0]; ++i) {
                    const double y = p == 0 ? j : info.lo[1] - 0.25 + 0.5 * j;
                    if (y <= 0.5 || y >= 32.5) continue;
                    if (p == 0 && j >= 12 && j < 22) continue;
                    const double Tex = 1.5 + (0.5 - 1.5) * (y - 0.5) / 32;
                    worst = std::max(worst, std::fabs(static_cast<double>(T[i + static_cast<std::size_t>(a.shape[0]) * (j + static_cast<std::size_t>(a.shape[1]) * k)]) - Tex) / 1.0);
                }
    }
    return worst;
}

}

TEST_CASE("NC: g^neq copied without the ratio of the relaxation times breaks the interface (V3 case A, kink above 1e-3)") {
    const double ok = v3_error(false), bad = v3_error(true);
    MESSAGE("max |T - T_ex| / (T_h - T_c): without the fault " << ok << ", with refine_g_neq_unscaled " << bad);
    CHECK(ok <= 1e-4);
    CHECK(bad > 1e-3);
}
