#include <doctest/doctest.h>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {
constexpr int kL = 10;
constexpr int kSteps = 12;
}

TEST_CASE("published sequence: P2', P3', P4' on three periodic 10^3 boxes for 12 steps equal the scatter-form host reference bit for bit") {
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        INFO("box seed " << seed);
        Box ref = make_box(kL, seed);
        DevBox dev(kL);
        dev.start(ref);
        sm::Driver& d = dev.drv();
        std::size_t changes = 0, gi = 0, mism_p2 = 0, mism_p3 = 0, mism_p4 = 0, signed_zero = 0, fallback = 0;
        for (int st = 0; st < kSteps; ++st) {
            const std::vector<Fl> stable = ref.flag;
            p1(ref, make_step_data(ref, seed, st));
            dev.write(ref);

            run_pass(d, "p2");
            p2(ref);
            const Snapshot s2 = snapshot(d);
            const DevBox::Diff d2 = dev.diff(s2, ref);
            mism_p2 += d2.total();
            signed_zero += d2.signed_zero;
            CHECK_MESSAGE(d2.total() == 0, "step " << st << " after P2': flags " << d2.flags << ", m " << d2.mass << ", m_ex " << d2.mex << ", rho " << d2.rho << ", u " << d2.u);
            for (const Fl f : ref.flag) gi += f == Fl::GI ? 1u : 0u;

            const Box pre3 = ref;
            run_pass(d, "p3");
            const Snapshot s3 = snapshot(d);
            Box exp3 = pre3;
            for (std::size_t n = 0; n < pre3.N; ++n)
                if (pre3.flag[n] == Fl::GI) {
                    float r = 0.0f;
                    std::array<float, 3> u{};
                    REQUIRE(gi_mean(pre3, n, pre3.flag, r, u));
                    exp3.rho[n] = r;
                    for (std::size_t a = 0; a < 3; ++a) exp3.u[a * pre3.N + n] = u[a];
                }
            const DevBox::Diff d3 = dev.diff(s3, exp3);
            mism_p3 += d3.total();
            CHECK_MESSAGE(d3.total() == 0, "step " << st << " after P3': flags " << d3.flags << " (P3' writes no cell-type bit), rho " << d3.rho << ", u " << d3.u << ", other " << d3.mass + d3.mex + d3.phi);
            p3(ref);
            run_pass(d, "p4");
            p4(ref, true);
            const Snapshot s4 = snapshot(d);
            const DevBox::Diff d4 = dev.diff(s4, ref);
            mism_p4 += d4.total();
            signed_zero += d4.signed_zero;
            CHECK_MESSAGE(d4.total() == 0, "step " << st << " after P4': flags " << d4.flags << ", m " << d4.mass << ", phi " << d4.phi << ", m_ex " << d4.mex << ", rho " << d4.rho << ", u " << d4.u);
            for (std::size_t n = 0; n < ref.N; ++n) fallback += ref.cnt[n] == 0 && ref.flag[n] != Fl::G ? 1u : 0u;
            for (std::size_t n = 0; n < ref.N; ++n) changes += stable[n] != ref.flag[n] ? 1u : 0u;
        }
        CHECK_MESSAGE(changes >= 300, "type changes: " << changes << " (PROVISIONAL non-vacuity bound)");
        CHECK_MESSAGE(gi >= 100, "GI cell-steps: " << gi << " (PROVISIONAL non-vacuity bound)");
        MESSAGE("box " << seed << ": type changes " << changes << ", GI cell-steps " << gi << ", signed-zero differences " << signed_zero << ", F/I cells with the zero-receiver fallback " << fallback);
        (void)mism_p2;
        (void)mism_p3;
        (void)mism_p4;
    }
}

TEST_CASE("negative control of the bit-identity on the device state: the host reference with receivers F, I, IF only gives another state than the device in every box") {
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        Box ref = make_box(kL, seed), control = ref;
        DevBox dev(kL);
        dev.start(ref);
        sm::Driver& d = dev.drv();
        for (int st = 0; st < kSteps; ++st) {
            p1(ref, make_step_data(ref, seed, st));
            p1(control, make_step_data(control, seed, st));
            dev.write(ref);
            run_pass(d, "p2");
            run_pass(d, "p3");
            run_pass(d, "p4");
            p2(ref);
            p3(ref);
            p4(ref, true);
            p2(control);
            p3(control);
            p4(control, false);
        }
        const Snapshot s = snapshot(d);
        const DevBox::Diff vs_ref = dev.diff(s, ref), vs_ctl = dev.diff(s, control);
        CHECK_MESSAGE(vs_ref.total() == 0, "seed " << seed << ": the device against the full reference differs in " << vs_ref.total() << " values");
        CHECK_MESSAGE(vs_ctl.total() > 0, "seed " << seed << ": the control (receivers without GI) equals the device: the case cannot tell the receiver sets apart");
        MESSAGE("seed " << seed << ": the control differs from the device in " << vs_ctl.flags << " flags, " << vs_ctl.mass << " m, " << vs_ctl.mex << " m_ex, " << vs_ctl.phi << " phi");
    }
}
