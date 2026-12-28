#include <doctest/doctest.h>

#include <optional>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

turbolbm_m54::Case small_drop(int L) {
    turbolbm_m54::Case c;
    c.dims = {static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L)};
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const double r2 = (x - 7.5) * (x - 7.5) + (y - 7.5) * (y - 7.5) + (z - 7.5) * (z - 7.5);
                const std::size_t n = turbolbm::test::m54::index_of(c.dims, x, y, z);
                c.phi_in[n] = r2 < 16.0 ? 1.0f : (r2 < 25.0 ? 0.5f : 0.0f);
                if (c.phi_in[n] > 0.0f) {
                    c.u[n] = 0.04f;
                    c.u[N + n] = 0.02f;
                }
            }
    return c;
}

}

TEST_CASE("R3 after one step from time 0 the derived fields rho and u still carry valid_time 0; a consumer of u is served at every sample; a host read at the new time brings the fields to the present time") {
    constexpr int L = 16;
    turbolbm_m55::Par par;
    md::ModelConfig cfg = turbolbm_m55::config_of_par({L, L, L}, par);
    cfg.modules.insert(cfg.modules.end() - 1, "observe.probes");
    Single s(cfg);
    s.load(small_drop(L));
    sm::Driver& d = s.drv;
    d.setup();
    REQUIRE(d.valid_time("rho").has_value());
    CHECK(*d.valid_time("rho") == 0);
    d.run(1, "writing");
    REQUIRE(d.step() == 1);
    const std::optional<std::uint64_t> vr = d.valid_time("rho"), vu = d.valid_time("u");
    REQUIRE_MESSAGE(vr.has_value(), "valid_time of rho is never after one step");
    REQUIRE_MESSAGE(vu.has_value(), "valid_time of u is never after one step");
    CHECK_MESSAGE(*vr == 0, "valid_time(rho) = " << *vr << " after one step: P3' and P4' must not relabel the field (initialisers)");
    CHECK_MESSAGE(*vu == 0, "valid_time(u) = " << *vu << " after one step");

    SUBCASE("a sample consumer that lists u is served at every sample over three steps") {
        sm::ProbeSeries ps;
        ps.field = "u";
        ps.cells = {static_cast<std::uint64_t>(turbolbm::test::m54::index_of({L, L, L}, 7, 7, 7))};
        ps.start = 0;
        ps.every = 1;
        ps.flush = 1;
        std::size_t id = 0;
        REQUIRE_NOTHROW(id = d.add_probe_series(ps));
        CHECK_NOTHROW(d.run(3));
        const std::vector<sm::ProbeSample> samples = d.take_probe_series(id);
        CHECK_MESSAGE(samples.size() >= 3, "samples taken over three steps: " << samples.size());
        for (std::size_t i = 1; i < samples.size(); ++i) CHECK(samples[i].step == samples[i - 1].step + 1);
        d.remove_probe_series(id);
    }
    SUBCASE("a host read at the new time runs the moments-only sequence once: the field is valid at the present time afterwards") {
        CHECK_NOTHROW((void)d.read("rho"));
        const std::optional<std::uint64_t> after = d.valid_time("rho");
        REQUIRE(after.has_value());
        CHECK_MESSAGE(*after == d.step(), "valid_time(rho) = " << *after << " after the read at step " << d.step());
    }
}

TEST_CASE("R3 negative control: a module tree whose passes p3 and p4 lack the key `initialises` reports another valid_time of rho and u after the same step") {
    constexpr int L = 16;
    const TreeCopy tree;
    tree.key_remove("free_surface/module.toml", "p3", "initialises");
    tree.key_remove("free_surface/module.toml", "p4", "initialises");
    turbolbm_m55::Par par;
    TreeRig rig(tree.registry(), turbolbm_m55::config_of_par({L, L, L}, par));
    rig.load(small_drop(L));
    rig.drv.setup();
    rig.drv.run(1, "writing");
    const std::optional<std::uint64_t> vr = rig.drv.valid_time("rho"), vu = rig.drv.valid_time("u");
    MESSAGE("without the key: valid_time(rho) " << (vr ? std::to_string(*vr) : std::string("never")) << ", valid_time(u) " << (vu ? std::to_string(*vu) : std::string("never")));
    CHECK_MESSAGE((!vr.has_value() || *vr != 0), "the copy without `initialises` still reports valid_time(rho) = 0: the key has no effect");
    CHECK_MESSAGE((!vu.has_value() || *vu != 0), "the copy without `initialises` still reports valid_time(u) = 0: the key has no effect");
}
