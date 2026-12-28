#include <doctest/doctest.h>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {
constexpr int kL = 8;
constexpr int kOrders = 20;
constexpr std::uint64_t kSeed = 100;
}

TEST_CASE("P2' and P4' in 20 random orders give identical state; control: P3' fused with P4' does not") {
    DevBox dev(kL);
    Box ref = make_box(kL, kSeed);
    dev.start(ref);
    sm::Driver& d = dev.drv();
    const std::size_t N = ref.N;
    std::size_t changed_p2 = 0, changed_p4 = 0, control_differs = 0, steps = 0, gi_total = 0;
    for (int st = 0; st < 3; ++st) {
        ++steps;
        p1(ref, make_step_data(ref, kSeed, st));
        dev.write(ref);
        const Snapshot s1 = snapshot(d);

        run_pass(d, "p2");
        const Snapshot nat2 = snapshot(d);
        CHECK_MESSAGE(!same_snapshot(nat2, s1), "step " << st << ": P2' changed nothing (the case is vacuous)");
        changed_p2 += same_snapshot(nat2, s1) ? 0u : 1u;
        std::size_t bad2 = 0;
        for (int r = 0; r < kOrders; ++r) {
            restore(d, s1);
            run_in_order(d, "p2", permutation(N, 1000 * st + r + 1));
            bad2 += same_snapshot(snapshot(d), nat2) ? 0u : 1u;
        }
        CHECK_MESSAGE(bad2 == 0, "step " << st << ": P2' differs from the natural order in " << bad2 << " of " << kOrders << " random orders");
        p2(ref);
        const DevBox::Diff d2 = dev.diff(nat2, ref);
        CHECK_MESSAGE(d2.total() == 0, "step " << st << ": P2' against the scatter reference: flags " << d2.flags << ", m " << d2.mass << ", rho " << d2.rho);
        for (const Fl f : ref.flag) gi_total += f == Fl::GI ? 1u : 0u;

        restore(d, nat2);
        run_pass(d, "p3");
        const Snapshot s3 = snapshot(d);
        run_pass(d, "p4");
        const Snapshot nat4 = snapshot(d);
        std::size_t bad4 = 0;
        for (int r = 0; r < kOrders; ++r) {
            restore(d, s3);
            run_in_order(d, "p4", permutation(N, 7000 + 1000 * st + r + 1));
            bad4 += same_snapshot(snapshot(d), nat4) ? 0u : 1u;
        }
        CHECK_MESSAGE(bad4 == 0, "step " << st << ": P4' differs from the natural order in " << bad4 << " of " << kOrders << " random orders");
        p3(ref);
        p4(ref);
        const DevBox::Diff d4 = dev.diff(nat4, ref);
        CHECK_MESSAGE(d4.total() == 0, "step " << st << ": P4' against the scatter reference: flags " << d4.flags << ", m " << d4.mass << ", phi " << d4.phi << ", m_ex " << d4.mex << ", rho " << d4.rho << ", u " << d4.u);
        changed_p4 += same_snapshot(nat4, s3) ? 0u : 1u;

        restore(d, nat2);
        for (const std::uint32_t n : permutation(N, 31000 + st)) {
            const std::uint32_t one[1] = {n};
            run_in_order(d, "p3", std::span<const std::uint32_t>(one, 1));
            run_in_order(d, "p4", std::span<const std::uint32_t>(one, 1));
        }
        control_differs += same_snapshot(snapshot(d), nat4) ? 0u : 1u;
    }
    CHECK(changed_p2 == steps);
    CHECK(changed_p4 == steps);
    CHECK_MESSAGE(gi_total >= 30, "GI cells over the three steps: " << gi_total << " (PROVISIONAL non-vacuity bound)");
    CHECK_MESSAGE(control_differs >= 2, "control: P3' fused with P4' differs from the published sequence in " << control_differs << " of " << steps << " steps (PROVISIONAL: at least 2); the test cannot detect an order dependence otherwise");
}

TEST_CASE("the test launcher honours its list: a list of one cell launches P4' for that cell only (control of the launcher, not of the pass)") {
    DevBox dev(kL);
    Box ref = make_box(kL, kSeed);
    dev.start(ref);
    sm::Driver& d = dev.drv();
    p1(ref, make_step_data(ref, kSeed, 0));
    p2(ref);
    dev.write(ref);
    run_pass(d, "p2");
    const Snapshot before = snapshot(d);
    std::size_t target = ref.N;
    for (std::size_t n = 0; n < ref.N && target == ref.N; ++n)
        if (ref.flag[n] == Fl::IF) target = n;
    REQUIRE_MESSAGE(target < ref.N, "no IF cell in the case");
    const std::uint32_t one[1] = {static_cast<std::uint32_t>(target)};
    run_in_order(d, "p4", std::span<const std::uint32_t>(one, 1));
    const Snapshot after = snapshot(d);
    const Words W = dev.words();
    std::size_t other_changed = 0;
    for (std::size_t n = 0; n < ref.N; ++n) {
        if (n == target) continue;
        std::uint32_t a = 0, b = 0;
        std::memcpy(&a, &before.words[n * W.w], W.w);
        std::memcpy(&b, &after.words[n * W.w], W.w);
        other_changed += a != b ? 1u : 0u;
        other_changed += before.mass[n] != after.mass[n] ? 1u : 0u;
    }
    CHECK_MESSAGE(other_changed == 0, other_changed << " values outside the launched cell changed: the launcher ran more than the listed cell");
    CHECK(W.value(after.words, target, "phase") == PH_F);
    CHECK(W.value(after.words, target, "mark") == MK_NONE);
}

TEST_CASE("item 9 mutant control: a copied-tree P4' that reads phase instead of the final type at its neighbours (the mark of the neighbour ignored) differs from the natural order in at least one of 20 random orders") {
    const TreeCopy tree;
    tree.replace_once("free_surface/fs_p4.clh", "const uint my = CELL_GROUP_AT(celltype, y, mark);", "const uint my = CELL_GROUP_AT(celltype, y, mark) & 0u;   /* MUTANT: ft(y) becomes the stored phase of y */");
    turbolbm_m55::Par par;
    TreeRig rig(tree.registry(), turbolbm_m55::config_of_par({kL, kL, kL}, par));
    DevBox dev(kL, rig.ref());
    Box ref = make_box(kL, kSeed);
    dev.start(ref);
    sm::Driver& d = dev.drv();
    const std::size_t N = ref.N;
    std::size_t differing_orders = 0, steps_differing = 0;
    for (int st = 0; st < 3; ++st) {
        p1(ref, make_step_data(ref, kSeed, st));
        dev.write(ref);
        run_pass(d, "p2");
        run_pass(d, "p3");
        const Snapshot s3 = snapshot(d);
        run_pass(d, "p4");
        const Snapshot nat4 = snapshot(d);
        std::size_t bad = 0;
        for (int r = 0; r < kOrders; ++r) {
            restore(d, s3);
            run_in_order(d, "p4", permutation(N, 9000 + 1000 * st + r + 1));
            bad += same_snapshot(snapshot(d), nat4) ? 0u : 1u;
        }
        differing_orders += bad;
        steps_differing += bad > 0 ? 1u : 0u;
        p2(ref);
        p3(ref);
        p4(ref);
    }
    CHECK_MESSAGE(differing_orders >= 1, "the mutant P4' gave the same state in all " << 3 * kOrders << " random orders: the random-order test cannot detect an order dependence of P4'");
    MESSAGE("mutant P4': " << differing_orders << " of " << 3 * kOrders << " random orders differ from the natural order (" << steps_differing << " of 3 steps)");
}
