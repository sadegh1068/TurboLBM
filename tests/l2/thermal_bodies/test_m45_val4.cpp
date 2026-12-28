#include <ostream>

#include <doctest/doctest.h>

#include "moving_blocks_rig.hpp"

using namespace turbolbm_m45;

namespace {

Cuts cuts(std::vector<std::uint32_t> x, std::vector<std::uint32_t> y = {}, std::vector<std::uint32_t> z = {}) { return Cuts{std::move(x), std::move(y), std::move(z)}; }

struct Totals {
    std::size_t views = 0;
    std::size_t at_end_fields = 0, at_end_celltype = 0;
};

Totals run(Pair& p, std::uint64_t steps) {
    Totals tot;
    for (std::uint64_t at = 100; at <= steps; at += 100) {
        p.advance(100);
        const Diffs d = p.diff();
        tot.views += d.total();
    }
    if (steps % 100 != 0) {
        p.advance(steps % 100);
        tot.views += p.diff().total();
    }
    p.writing_step();
    tot.views += p.diff().total();
    tot.at_end_fields = p.field_diff();
    tot.at_end_celltype = p.celltype_diff();
    return tot;
}

void require_not_vacuous(const Pair& p, std::uint64_t steps, bool d3, bool need_cross_qt = true) {
    CAPTURE(p.mw.name);
    CAPTURE(turbolbm_m44::cuts_label(p.cuts));
    CHECK(p.moves + 1 >= steps / 20);
    CHECK(p.covered > 0);
    CHECK(p.uncovered > 0);
    CHECK(p.thermal_changes > 0);
    CHECK(p.covered_foreign > 0);
    if (need_cross_qt) CHECK(p.cross_qt_members > 0);
    CHECK(p.cross_block_members > 0);
    const turbolbm::Lattice& lg = turbolbm::lattice(d3 ? "d3q7" : "d2q5");
    const turbolbm::Lattice& lf = turbolbm::lattice(d3 ? "d3q19" : "d2q9");
    CHECK(turbolbm_m44::cut_links(p.mw.w, p.group->partition(), lg).wall_like > 0);
    CHECK(turbolbm_m44::cut_links(p.mw.w, p.group->partition(), lf).wall_like > 0);
}

}

TEST_CASE("moving thermal body across cuts: adiabatic body, D2Q9 + D2Q5, 4 blocks x{24} y{24}, 400 steps, f, g and fields bit-identical to one block") {
    const MovingWorld m = moving_world(false, "adiabatic");
    Pair p(m, cuts({24}, {24}));
    const Totals t = run(p, 400);
    CHECK(t.views == 0);
    CHECK(t.at_end_fields == 0);
    CHECK(t.at_end_celltype == 0);
    require_not_vacuous(p, 400, false);
}

TEST_CASE("moving thermal body across cuts: adiabatic body, D2Q9 + D2Q5, 6 blocks x{24,56} y{24}, 800 steps (the leading edge crosses the second cut), bit-identical to one block") {
    const MovingWorld m = moving_world(false, "adiabatic");
    Pair p(m, cuts({24, 56}, {24}));
    const Totals t = run(p, 800);
    CHECK(t.views == 0);
    CHECK(t.at_end_fields == 0);
    CHECK(t.at_end_celltype == 0);
    require_not_vacuous(p, 800, false);
}

TEST_CASE("moving thermal body across cuts: fixed-temperature body T_w = 1.5, D2Q9 + D2Q5, 4 blocks, 400 steps, bit-identical to one block (the covered cells take T_w on every block)") {
    const MovingWorld m = moving_world(false, "fixed");
    Pair p(m, cuts({24}, {24}));
    const Totals t = run(p, 400);
    CHECK(t.views == 0);
    CHECK(t.at_end_fields == 0);
    CHECK(t.at_end_celltype == 0);
    require_not_vacuous(p, 400, false);
}

TEST_CASE("moving thermal body across cuts: adiabatic cube, D3Q19 + D3Q7, 12 blocks x{12,20} y{10} z{10}, 200 steps, bit-identical to one block") {
    const MovingWorld m = moving_world(true, "adiabatic");
    Pair p(m, cuts({12, 20}, {10}, {10}));
    const Totals t = run(p, 200);
    CHECK(t.views == 0);
    CHECK(t.at_end_fields == 0);
    CHECK(t.at_end_celltype == 0);
    require_not_vacuous(p, 200, true);
}

TEST_CASE("moving thermal body across cuts: a prescribed-equilibrium row owned by another block (x{24} y{16}, row y = 15 below the body), 400 steps, bit-identical to one block; control: a reference that leaves the prescribed neighbours out differs") {
    const MovingWorld m = moving_world(false, "adiabatic", 451, true);
    {
        Pair p(m, cuts({24}, {16}));
        const Totals t = run(p, 400);
        CHECK(t.views == 0);
        CHECK(t.at_end_fields == 0);
        CHECK(t.at_end_celltype == 0);
        require_not_vacuous(p, 400, false);
        CHECK(p.cross_eq_members > 0);
    }
    {
        Pair p(m, cuts({24}, {16}));
        p.mv->eq_mode = 1;
        const Totals t = run(p, 400);
        INFO("reference without the prescribed neighbours: differing values views " << t.views << ", fields " << t.at_end_fields);
        CHECK(t.views + t.at_end_fields > 0);
    }
}

TEST_CASE("moving thermal body across cuts T_w: fixed-temperature body whose leading edge crosses the cut x{40} (y{24}), 400 steps, bit-identical to one block; control: T_w written into owned cells only differs") {
    const MovingWorld m = moving_world(false, "fixed");
    {
        Pair p(m, cuts({40}, {24}));
        const Totals t = run(p, 400);
        CHECK(t.views == 0);
        CHECK(t.at_end_fields == 0);
        CHECK(t.at_end_celltype == 0);
        require_not_vacuous(p, 400, false, false);
        CHECK(p.covered_foreign_x > 0);
    }
    {
        Pair p(m, cuts({40}, {24}), fault_t_w_owned_only());
        const Totals t = run(p, 400);
        INFO("T_w into owned cells only: differing values views " << t.views << ", fields " << t.at_end_fields);
        CHECK(t.views + t.at_end_fields > 0);
    }
}

TEST_CASE("moving thermal body across cuts T_w: fixed-temperature body, x{24,56} y{24} over 800 steps (the leading edge crosses x = 56), bit-identical to one block") {
    const MovingWorld m = moving_world(false, "fixed");
    Pair p(m, cuts({24, 56}, {24}));
    const Totals t = run(p, 800);
    CHECK(t.views == 0);
    CHECK(t.at_end_fields == 0);
    CHECK(t.at_end_celltype == 0);
    require_not_vacuous(p, 800, false);
    CHECK(p.covered_foreign_x > 0);
}

TEST_CASE("moving thermal body control: activation_T of the ghost neighbours taken as T_ref breaks the bit identity (2D adiabatic and fixed, 3D adiabatic)") {
    struct Row {
        bool d3;
        const char* kind;
        Cuts c;
        std::uint64_t steps;
    };
    for (const Row& row : {Row{false, "adiabatic", cuts({24}, {24}), 400}, Row{false, "fixed", cuts({24}, {24}), 400}, Row{true, "adiabatic", cuts({12, 20}, {10}, {10}), 200}}) {
        const MovingWorld m = moving_world(row.d3, row.kind);
        Pair p(m, row.c, fault_ghost_T());
        const Totals t = run(p, row.steps);
        INFO(m.name << ", " << turbolbm_m44::cuts_label(row.c) << ": differing values with the fault: views " << t.views << ", fields " << t.at_end_fields);
        CHECK(t.views + t.at_end_fields > 0);
    }
}
