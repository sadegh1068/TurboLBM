#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "force/m16_rig.hpp"

using namespace turbolbm_m16;
namespace be = turbolbm::backend;

namespace {

Spec wale_spec(std::vector<std::string> extra) {
    Spec s;
    s.lattice = "d3q19";
    s.box = {12, 10, 8};
    s.uniform = false;
    s.stat = false;
    s.omega = 1.9;
    s.extra = std::move(extra);
    return s;
}

md::ModelConfig config_of_spec(const Spec& s) {
    md::ModelConfig cfg = make_config(s);
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    return cfg;
}

struct NuRig {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit NuRig(const Spec& s)
        : built(sm::build_model(be::test_device(), registry(), config_of_spec(s))), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(registry(), built), sm::DriverOptions{}) {}
};

void load_state_of(NuRig& r, const State& st) {
    turbolbm_m09b::State s(st.N);
    s.rho = st.rho;
    s.u.assign(3 * st.N, 0.0f);
    std::copy(st.u.begin(), st.u.end(), s.u.begin());
    s.u.resize(static_cast<std::size_t>(st.dim) * st.N);
    turbolbm_m09b::load_state(r.drv, r.built, s);
}

struct Built {
    bool thrown = false;
    std::string message;
};

Built try_build(const Spec& s) {
    Built b;
    try {
        NuRig r(s);
    } catch (const std::exception& e) {
        b.thrown = true;
        b.message = e.what();
    }
    return b;
}

}

TEST_CASE("nu_t output: a sample of step t equals wale_nu_t as it stood before step t; nu_t without a subgrid model is refused") {
    const Spec s = wale_spec({"subgrid.wale", "subgrid.nu_t"});
    NuRig r(s);
    load_state_of(r, make_state(s.lattice, s.box, 0.0, 0.0));
    r.drv.setup();
    r.drv.run(3);
    const std::vector<float> before = floats(r.drv.read_field("wale_nu_t"));
    std::size_t nonzero = 0;
    for (const float v : before) nonzero += v != 0.0f ? 1u : 0u;
    REQUIRE_MESSAGE(nonzero > 0u, "wale_nu_t is zero everywhere after three steps: the comparison cannot fail");
    {
        const std::vector<float> on_demand = floats(r.drv.read("nu_t"));
        REQUIRE(on_demand.size() == before.size());
        std::size_t bad = 0;
        double worst = 0.0;
        for (std::size_t n = 0; n < before.size(); ++n) {
            const double d = std::fabs(static_cast<double>(on_demand[n]) - static_cast<double>(before[n]));
            worst = std::max(worst, d);
            if (!(d <= 2e-7 + 1e-5 * std::fabs(static_cast<double>(before[n])))) ++bad;
        }
        CHECK_MESSAGE(bad == 0u, bad << " cells of the on-demand nu_t differ from wale_nu_t before the step by more than 2e-7 + 1e-5 relative (largest " << worst << ")");
    }
    {
        r.drv.run(1);
        const std::vector<float> sample = floats(r.drv.read_field("nu_t"));
        REQUIRE(sample.size() == before.size());
        std::size_t bad = 0;
        double worst = 0.0;
        for (std::size_t n = 0; n < before.size(); ++n) {
            const double d = std::fabs(static_cast<double>(sample[n]) - static_cast<double>(before[n]));
            worst = std::max(worst, d);
            if (!(d <= 2e-7 + 1e-5 * std::fabs(static_cast<double>(before[n])))) ++bad;
        }
        CHECK_MESSAGE(bad == 0u, bad << " cells of the nu_t written by step 3 differ from wale_nu_t before step 3 by more than 2e-7 + 1e-5 relative (largest " << worst << ")");
        const std::vector<float> after = floats(r.drv.read_field("wale_nu_t"));
        double moved = 0.0;
        for (std::size_t n = 0; n < before.size(); ++n) moved = std::max(moved, std::fabs(static_cast<double>(after[n]) - static_cast<double>(before[n])));
        CHECK_MESSAGE(moved > 1e-6, "wale_nu_t did not change in step 3: the comparison with the value before the step cannot tell the two times apart");
    }
    {
        const Built alone = try_build(wale_spec({"subgrid.nu_t"}));
        CHECK_MESSAGE(alone.thrown, "subgrid.nu_t without a subgrid model was accepted");
        CHECK_FALSE(try_build(wale_spec({"subgrid.smagorinsky", "subgrid.nu_t"})).thrown);
        CHECK_FALSE(try_build(wale_spec({"subgrid.wale", "subgrid.nu_t"})).thrown);
    }
}
