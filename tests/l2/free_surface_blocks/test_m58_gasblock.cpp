#include "m58_case.hpp"

using namespace turbolbm_m58;

TEST_CASE("P0 on a block that is all gas next to a block with the interface (8 x 12 x 10 owned cells, two-block split): no crash, bit-identical to the single block over 20 steps") {
    const Case c = gas_block_case();
    const Par par = dynamic_par();
    constexpr std::uint64_t steps = 20;
    Single& s = single(c.dims, par);
    const md::ModelRegistry& reg = s.built.registry;
    const Trace tr = run_trace(s, c, steps);
    const Cuts cuts{{8}, {}, {}};
    std::size_t liquid0 = 0, liquid_end = 0;
    for (std::size_t n = 0; n < c.N(); ++n) {
        const auto p = turbolbm_m54::coords_of(c.dims, n);
        if (p[0] >= 8) continue;
        liquid0 += (tr.phase[0][n] == kPhaseF || tr.phase[0][n] == kPhaseI) ? 1u : 0u;
        liquid_end += (tr.phase[steps][n] == kPhaseF || tr.phase[steps][n] == kPhaseI) ? 1u : 0u;
    }
    CHECK_MESSAGE(liquid0 == 0, "block 0 holds " << liquid0 << " liquid or interface cells at the start: it is not a gas block");
    const Conv conv = conversions_over(tr, c.dims, cuts);
    MESSAGE("block 0: " << liquid_end << " liquid or interface cells after " << steps << " steps; conversions in the cut layers: " << conv.str());
    CHECK_MESSAGE(conv.gi > 0, "no G -> I conversion at the cut: the gas block never receives liquid");

    sm::BlockGroup& g = group(c.dims, cuts, par);
    REQUIRE(g.partition().blocks()[0].owned == (std::array<std::uint32_t, 3>{8, 12, 10}));
    const Run r = run_against(g, c, tr, reg, steps);
    CHECK_MESSAGE(r.error.empty(), "the group refused or failed: " << r.error);
    if (r.error.empty()) CHECK_MESSAGE(r.total == 0, "first difference at step " << (r.first_diff ? *r.first_diff : 0) << ": " << describe_diff(r.at_first));
}
