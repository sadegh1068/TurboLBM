#include "m58_rig.hpp"
#include "m58_case.hpp"

using namespace turbolbm_m58;

TEST_CASE("vacuity guard: the dynamic case on one block has conversions of every kind in the layers next to the cuts of every partition, over the steps of the run") {
    const Case c = dynamic_case();
    Single& s = single(c.dims, dynamic_par());
    const Trace tr = shared_trace(c);
    REQUIRE(tr.snaps.size() == kSteps + 1);
    CHECK_MESSAGE(conversions_over(tr, c.dims, Cuts{{}, {}, {}}, false).all() > 0, "no conversion at all in " << kSteps << " steps");
    std::ofstream csv(results_dir() / "m5_8_conversions.csv");
    csv << "partition,step,gi,i_f,ig,fi\n";
    for (const Part& p : split_parts()) {
        Conv total;
        for (std::size_t t = 1; t < tr.phase.size(); ++t) {
            const Conv k = conversions(tr.phase[t - 1], tr.phase[t], c.dims, p.cuts);
            csv << '"' << p.name << '"' << ',' << t << ',' << k.gi << ',' << k.i_f << ',' << k.ig << ',' << k.fi << '\n';
            total += k;
        }
        INFO(p.name << ": " << total.str());
        CHECK_MESSAGE(total.every_kind(), p.name << ": conversions of every kind in the layers next to its cuts are required (" << total.str() << ")");
        MESSAGE(p.name << ": " << total.str());
    }
    MESSAGE("whole grid: " << conversions_over(tr, c.dims, Cuts{{}, {}, {}}, false).str());
    const std::vector<bool> wa = wall_adjacent_cells(c);
    const Conv wall_conv = conversions_over(tr, c.dims, part_two().cuts, true, &wa);
    MESSAGE("2 blocks, cut-layer cells next to a wall: " << wall_conv.str());
    CHECK_MESSAGE(wall_conv.gi + wall_conv.fi + wall_conv.i_f + wall_conv.ig > 0, "no conversion at a wall-adjacent cell of the cut layers: the wall-adjacent interface at a cut is not exercised");
    CHECK_MESSAGE(conversions_over(tr, c.dims, part_two().cuts, true, nullptr).gi > 0, "no gas cell of a cut layer becomes interface");
    (void)s;
}
