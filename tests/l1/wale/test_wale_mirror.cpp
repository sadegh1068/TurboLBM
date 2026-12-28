#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"

using namespace turbolbm_sgw2;

namespace {

Setup lid_box() {
    Setup s;
    s.shape = {24, 24, 24};
    s.tau0 = 0.52;
    s.faces = {{"x-", cond("Wall")}, {"x+", cond("Wall")}, {"y-", cond("Wall")}, {"z-", cond("Wall")}, {"z+", cond("Wall")}, {"y+", cond("MovingWall", {0.05, 0.0, 0.0})}};
    return s;
}

struct Errors {
    double worst = 0.0, max_nu = 0.0;
    std::vector<double> per_sample;
};

Errors mirror_errors(const Setup& s) {
    ol::Simulation sim = make(s);
    Errors e;
    for (std::uint64_t step = 50; step <= 300; step += 50) {
        sim.run(step - sim.time());
        const std::vector<float> nu = read_nu(sim);
        REQUIRE(nu.size() == 24u * 24u * 24u);
        double max_nu = 0.0, diff = 0.0;
        for (std::uint32_t k = 0; k < 24; ++k)
            for (std::uint32_t j = 0; j < 24; ++j)
                for (std::uint32_t i = 0; i < 24; ++i) {
                    const std::size_t a = i + 24u * (j + 24u * k), b = i + 24u * (j + 24u * (23u - k));
                    max_nu = std::max(max_nu, static_cast<double>(nu[a]));
                    diff = std::max(diff, std::fabs(static_cast<double>(nu[a]) - static_cast<double>(nu[b])));
                }
        REQUIRE_MESSAGE(max_nu > 0.0, "wale_nu_t is zero everywhere at step " << step << ": the lid drives no gradient");
        e.per_sample.push_back(diff / max_nu);
        e.worst = std::max(e.worst, diff / max_nu);
        e.max_nu = std::max(e.max_nu, max_nu);
    }
    return e;
}

}

TEST_CASE("WALE mirror symmetry: the z-mirror error of wale_nu_t in the lid-driven box stays below 1e-4, a perturbation off the mirror plane exceeds 1e-3") {
    const Errors sym = mirror_errors(lid_box());
    CHECK_MESSAGE(sym.worst <= 1e-4, "largest z-mirror error " << sym.worst << " (largest nu_t " << sym.max_nu << ")");
    Setup p = lid_box();
    p.u = "0, 0, where(abs(x - 6) + abs(y - 18) + abs(z - 5) < 0.5, 1e-2, 0)";
    const Errors asym = mirror_errors(p);
    CHECK_MESSAGE(asym.worst > 1e-3, "the perturbed run has a mirror error of only " << asym.worst << ": the symmetric run cannot fail");
}
