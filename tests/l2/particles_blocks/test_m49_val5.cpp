#include "m49_p1.hpp"

using namespace turbolbm::test::m49;

namespace {

Cuts cuts_other_eight() { return Cuts{std::vector<std::uint32_t>{21}, std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{25}}; }

}

TEST_CASE("particles (settling-particle case checkpointed at step 250): restart on 8 blocks, on another 8-block partition with unequal blocks and on 1 block is bit-identical to the uninterrupted run, with the array order of the uninterrupted run of the target partition; control: restore keeping the stored array order differs") {
    init_cache();
    Case c;
    c.kernel = 1;
    c.integrator = 1;

    ck::Loaded from_one, from_eight;
    const RunOut one = run_p1(c, cuts_one(), "val5_one", &from_one);
    const RunOut eight = run_p1(c, cuts_eight(), "val5_eight", &from_eight);
    const RunOut other = run_p1(c, cuts_other_eight(), "val5_other");
    REQUIRE(eight.crossings >= 20);
    REQUIRE(other.crossings >= 20);
    CHECK(diff(one.fin, eight.fin).total() == 0);
    CHECK(diff(one.fin, other.fin).total() == 0);

    {
        std::vector<std::vector<ParticleRecord>> at_restore;
        const RunOut r = run_restart(c, cuts_eight(), from_one, false, &at_restore);
        const Diff d = diff(one.fin, r.fin);
        CHECK_MESSAGE(d.total() == 0, "1 -> 8 blocks: " << describe(d));
        CHECK(differing_slot_blocks(eight.slots_250, at_restore) == 0);
        CHECK(differing_slot_blocks(eight.slots_end, r.slots_end) == 0);
        CHECK(r.order_violations == 0);
    }
    {
        std::vector<std::vector<ParticleRecord>> at_restore;
        const RunOut r = run_restart(c, cuts_other_eight(), from_eight, false, &at_restore);
        const Diff d = diff(one.fin, r.fin);
        CHECK_MESSAGE(d.total() == 0, "8 -> other 8 blocks: " << describe(d));
        CHECK(differing_slot_blocks(other.slots_250, at_restore) == 0);
        CHECK(differing_slot_blocks(other.slots_end, r.slots_end) == 0);
        CHECK(r.order_violations == 0);

        std::vector<std::vector<ParticleRecord>> control_at_restore;
        const RunOut ctl = run_restart(c, cuts_other_eight(), from_eight, true, &control_at_restore);
        const std::size_t blocks_differing = differing_slot_blocks(other.slots_250, control_at_restore);
        CHECK_MESSAGE(blocks_differing > 0, "the control (stored array order kept) must give another array order than the uninterrupted run");
        CHECK((ctl.internal_error || differing_slot_blocks(other.slots_end, ctl.slots_end) > 0));
        bool control_unsorted = false, reference_unsorted = false;
        for (const std::vector<ParticleRecord>& v : control_at_restore) control_unsorted = control_unsorted || !turbolbm::test::m46::ascending_ids(v);
        for (const std::vector<ParticleRecord>& v : at_restore) reference_unsorted = reference_unsorted || !turbolbm::test::m46::ascending_ids(v);
        CHECK(control_unsorted);
        CHECK_FALSE(reference_unsorted);
        MESSAGE("VAL-5 control: " << blocks_differing << " of 8 blocks differ in array order at the restore");
    }
    {
        const RunOut r = run_restart(c, cuts_one(), from_eight);
        const Diff d = diff(one.fin, r.fin);
        CHECK_MESSAGE(d.total() == 0, "8 -> 1 block: " << describe(d));
        CHECK(differing_slot_blocks(one.slots_end, r.slots_end) == 0);
    }
}
