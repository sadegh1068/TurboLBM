#include "m49_p1.hpp"

using namespace turbolbm::test::m49;

namespace {

const char* integrator_name(int i) { return i == 0 ? "Euler" : "Adams-Bashforth"; }

void p1_row(int kernel, int integrator) {
    init_cache();
    const std::string combo = std::string(kernel_name(static_cast<InterpKernel>(kernel))) + " " + integrator_name(integrator);
    INFO("row " << combo);
    Case c;
    c.kernel = kernel;
    c.integrator = integrator;

    RunOut eight;
    for (const double bf : {1e-5, 2e-5}) {
        c.body_force = {bf, 0.0, 0.0};
        eight = run_p1(c, cuts_eight(), "p1_eight");
        if (eight.crossings >= 20) break;
    }
    INFO("body force " << c.body_force[0]);
    CHECK(eight.crossings >= 20);
    CHECK(eight.fin.ghosts > 0);
    CHECK(eight.order_violations == 0);

    ck::Loaded loaded;
    const RunOut one = run_p1(c, cuts_one(), "p1_one", &loaded);
    const RunOut two = run_p1(c, cuts_two_x(), "p1_two");
    const RunOut restart = run_restart(c, cuts_one(), loaded);
    CHECK(one.slots_checked > 0);
    CHECK(one.order_violations == 0);
    CHECK(two.order_violations == 0);

    REQUIRE(one.fin.image.owned.size() == 1024);
    CHECK(max_position_error(one.fin.image.owned, one.trace.owned.front()) > 0.5);
    float umax = 0.0f;
    for (const float v : one.fin.u) umax = std::max(umax, std::fabs(v));
    CHECK(umax > 1e-3f);

    const Diff d2 = diff(one.fin, two.fin), d8 = diff(one.fin, eight.fin), dr = diff(one.fin, restart.fin);
    CHECK_MESSAGE(d2.total() == 0, "2 blocks: " << describe(d2));
    CHECK_MESSAGE(d8.total() == 0, "8 blocks: " << describe(d8));
    CHECK_MESSAGE(dr.total() == 0, "restart on 1 block: " << describe(dr));
    for (std::size_t i = 0; i < one.trace.steps.size(); ++i) {
        CHECK(differing_records(one.trace.owned[i], two.trace.owned[i]) == 0);
        CHECK(differing_records(one.trace.owned[i], eight.trace.owned[i]) == 0);
    }
    CHECK(differing_slot_blocks(one.slots_end, restart.slots_end) == 0);

    Case cc = c;
    cc.fault = sm::ExchangeFault::ghosts_before_advection;
    const RunOut ctl = run_p1(cc, cuts_eight(), "p1_control");
    const Diff dc = diff(one.fin, ctl.fin);
    CHECK_MESSAGE(dc.total() > 0, "the control (ghosts from the positions before advection) must differ from the 1-block run");
    CHECK(dc.force_spread > 0);

    write_samples(combo, "2 blocks", two, one, 0);
    write_samples(combo, "8 blocks", eight, one, eight.crossings);
    write_samples(combo, "restart at 250", restart, one, 0);
    write_samples(combo, "control: ghosts from positions before advection", ctl, one, ctl.crossings);
    MESSAGE(combo << ": crossings of the 8-block run " << eight.crossings << ", ghost copies at step 500 " << eight.fin.ghosts << ", control differs in " << describe(dc));
}

}

TEST_CASE("partition and restart invariance: phi2, Euler: 1, 2 and 8 blocks and the restart at 250 are bit-identical in every field and attribute, at least 20 crossings; control: ghosts from the positions before advection differ") {
    p1_row(0, 0);
}

TEST_CASE("partition and restart invariance: phi4', Adams-Bashforth: 1, 2 and 8 blocks and the restart at 250 are bit-identical in every field and attribute, at least 20 crossings; control: ghosts from the positions before advection differ") {
    p1_row(3, 1);
}

TEST_CASE("matrix: phi2, Adams-Bashforth" * doctest::test_suite("matrix")) { p1_row(0, 1); }
TEST_CASE("matrix: phi3, Euler" * doctest::test_suite("matrix")) { p1_row(1, 0); }
TEST_CASE("matrix: phi3, Adams-Bashforth" * doctest::test_suite("matrix")) { p1_row(1, 1); }
TEST_CASE("matrix: phi4, Euler" * doctest::test_suite("matrix")) { p1_row(2, 0); }
TEST_CASE("matrix: phi4, Adams-Bashforth" * doctest::test_suite("matrix")) { p1_row(2, 1); }
TEST_CASE("matrix: phi4', Euler" * doctest::test_suite("matrix")) { p1_row(3, 0); }
