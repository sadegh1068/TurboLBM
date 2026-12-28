#include <doctest/doctest.h>

#include <cmath>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

constexpr double kUnit = 1.0 / (1u << 22);
constexpr double kConvHalf = 1.0 / (1ull << 41);

struct OldRow {
    float m_new, m_ex, phi;
};
OldRow old_interface_row(float m, float rho, std::uint32_t c) {
    const float excess = m > rho ? m - rho : (m < 0.0f ? m : 0.0f);
    float mn = std::min(std::max(m, 0.0f), rho);
    const float phi = std::min(std::max(0.0f, mn / rho), 1.0f);
    float mex = 0.0f;
    if (c != 0) mex = excess / static_cast<float>(c);
    else mn = mn + excess;
    return {mn, mex, phi};
}

double bound_of(const Box& pre) {
    double s = 0.0;
    std::size_t cells = 0;
    for (std::size_t n = 0; n < pre.N; ++n) {
        const bool gas = final_of(pre.flag[n]) == Fl::G;
        s += kUnit * (std::fabs(static_cast<double>(pre.m[n])) + (gas ? 0.0 : std::fabs(static_cast<double>(pre.rho[n]))));
        cells += (pre.m[n] != 0.0f || !gas) ? 1u : 0u;
    }
    return s + static_cast<double>(cells) * 40.0 * kConvHalf;
}

turbolbm::Fixed128 total_before(const Box& pre, int scale) {
    turbolbm::Fixed128 sum;
    for (std::size_t n = 0; n < pre.N; ++n) {
        const std::optional<std::int64_t> m = turbolbm::to_fixed(static_cast<double>(pre.m[n]), scale);
        REQUIRE(m.has_value());
        sum.add(*m);
        if (pre.was_f.size() > n && pre.was_f[n] != 0u) {
            const std::optional<std::int64_t> r = turbolbm::to_fixed(static_cast<double>(pre.rho[n]), scale);
            REQUIRE(r.has_value());
            sum.add(*r);
        }
    }
    return sum;
}

double drift(const turbolbm::Fixed128& before, const MassSums& after) {
    turbolbm::Fixed128 d = after.raw;
    d += -before;
    return d.to_double(after.s);
}

Box blank_box(int L) {
    Box b;
    build_topology(b, L);
    b.flag.assign(b.N, Fl::G);
    b.m.assign(b.N, 0.0f);
    b.phi.assign(b.N, 0.0f);
    b.mex.assign(b.N, 0.0f);
    b.rho.assign(b.N, 0.0f);
    b.u.assign(3 * b.N, 0.0f);
    b.cnt.assign(b.N, 0u);
    return b;
}

void put_cell(Box& b, std::size_t n, float m, float rho) {
    b.flag[n] = Fl::I;
    b.m[n] = m;
    b.rho[n] = rho;
    b.phi[n] = 0.5f;
}

}

TEST_CASE("fix B: P4' alone on interface cells with rho < 0 and m < rho < 0 (no, one, six receivers) changes the exact M_tot by rounding only; the device equals the reference bit for bit") {
    constexpr int L = 8;
    DevBox dev(L);
    Box b = blank_box(L);
    const std::size_t X1 = b.at(1, 1, 1);
    put_cell(b, X1, -0.2f, -0.05f);
    const std::size_t X3 = b.at(1, 5, 1), R3 = b.at(2, 5, 1);
    put_cell(b, X3, -0.2f, -0.05f);
    put_cell(b, R3, 0.5f, 1.0f);
    const std::size_t X4 = b.at(5, 5, 5);
    put_cell(b, X4, -0.2f, -0.05f);
    const int dirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const auto& c : dirs) put_cell(b, b.at(5 + c[0], 5 + c[1], 5 + c[2]), 0.5f, 1.0f);
    put_cell(b, b.at(5, 1, 1), -0.02f, -0.05f);
    put_cell(b, b.at(1, 1, 5), 0.3f, -0.05f);
    put_cell(b, b.at(5, 1, 5), -0.3f, 0.9f);
    put_cell(b, b.at(3, 3, 3), 1.4f, 0.9f);
    put_cell(b, b.at(3, 7, 3), 0.4f, 0.9f);

    dev.start(b);
    sm::Driver& d = dev.drv();
    dev.write(b);
    const turbolbm::Fixed128 before = total_before(b, 40);
    run_pass(d, "p4");
    const MassSums after = mass_total(d);
    const Snapshot s = snapshot(d);
    Box exp = b;
    p4(exp, true);
    const DevBox::Diff df = dev.diff(s, exp);
    CHECK_MESSAGE(df.total() == 0, "the device state differs from the reference (form) in flags " << df.flags << ", m " << df.mass << ", phi " << df.phi << ", m_ex " << df.mex << ", rho " << df.rho << ", u " << df.u);

    const double dM = drift(before, after);
    const double tol = bound_of(b);
    CHECK_MESSAGE(std::fabs(dM) <= tol, "the exact M_tot changed by " << dM << " over P4' alone (bound " << tol << "); the earlier form changes it by the density rho of each cell with m <= rho < 0: -0.15 in this state");
    double old_change = 0.0;
    for (const std::size_t n : {X1, X3, X4}) {
        const OldRow o = old_interface_row(b.m[n], b.rho[n], exp.cnt[n]);
        old_change += static_cast<double>(o.m_new) + static_cast<double>(exp.cnt[n]) * static_cast<double>(o.m_ex) - static_cast<double>(b.m[n]);
    }
    CHECK_MESSAGE(std::fabs(old_change + 0.15) < 1e-6, "control: the earlier row on the host changes the three cells by " << old_change << " (expected -0.15 = 3 rho)");
    CHECK_MESSAGE(std::fabs(old_change) > 1000.0 * tol, "control: the change of the earlier form " << old_change << " is not far above the bound " << tol);
    CHECK(exp.cnt[X1] == 0);
    CHECK(exp.cnt[X3] == 1);
    CHECK(exp.cnt[X4] == 6);
    CHECK_MESSAGE(s.mass[X3] == -0.05f, "the clamped mass of the pair cell is rho: " << s.mass[X3]);
    CHECK_MESSAGE(s.mass[X4] == -0.05f, "the clamped mass of the star cell is rho: " << s.mass[X4]);
    MESSAGE("layouts: M_tot change over P4' alone " << dM << " (bound " << tol << "), earlier form " << old_change);
}

TEST_CASE("fix B: P4' alone on random boxes with negative densities: device equals the reference bit for bit, equals the earlier branch form for rho >= 0, and keeps the exact M_tot to rounding") {
    constexpr int L = 10;
    constexpr int kSteps = 8;
    std::size_t cells_lost = 0, cells_neg_mid = 0, cells_neg_pos = 0, cells_m_neg = 0, cells_m_gt = 0, no_recv = 0, one_recv = 0, many_recv = 0, old_mismatch = 0, cells_checked = 0;
    double worst_ratio = 0.0, old_ctl = 0.0, tol_all = 0.0;
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        INFO("box seed " << seed);
        Box ref = make_box(L, seed);
        DevBox dev(L);
        dev.start(ref);
        sm::Driver& d = dev.drv();
        Rng rng(seed * 31ull + 7ull);
        for (int st = 0; st < kSteps; ++st) {
            p1(ref, make_step_data(ref, seed, st));
            p2(ref);
            p3(ref);
            double old_lost = 0.0;
            for (std::size_t n = 0; n < ref.N; ++n) {
                const Fl ft = final_of(ref.flag[n]);
                if (ft != Fl::I || ref.was_f[n] != 0u) continue;
                const std::size_t r = rng.below(10);
                if (r < 3) {
                    ref.rho[n] = -rng.range(0.01f, 0.1f);
                    switch (rng.below(3)) {
                        case 0: ref.m[n] = ref.rho[n] - rng.range(0.01f, 0.2f); break;
                        case 1: ref.m[n] = ref.rho[n] * rng.range(0.1f, 0.9f); break;
                        default: ref.m[n] = rng.range(0.0f, 0.3f); break;
                    }
                } else if (r < 5) {
                    ref.m[n] = -rng.range(0.01f, 0.3f);
                } else if (r < 7) {
                    ref.m[n] = ref.rho[n] + rng.range(0.01f, 0.3f);
                }
            }
            std::fill(ref.mex.begin(), ref.mex.end(), 0.0f);
            const Box pre = ref;
            Box wr = pre;
            for (std::size_t n = 0; n < wr.N; ++n)
                if (pre.was_f[n] != 0u && pre.flag[n] == Fl::I) wr.flag[n] = Fl::F;
            dev.write(wr);
            const turbolbm::Fixed128 before = total_before(pre, 40);
            run_pass(d, "p4");
            const MassSums after = mass_total(d);
            const Snapshot s = snapshot(d);
            p4(ref, true);
            const DevBox::Diff df = dev.diff(s, ref);
            CHECK_MESSAGE(df.total() == 0, "step " << st << ": the device differs from the reference (form) in flags " << df.flags << ", m " << df.mass << ", phi " << df.phi << ", m_ex " << df.mex << ", rho " << df.rho << ", u " << df.u);

            const double dM = drift(before, after);
            const double tol = bound_of(pre);
            tol_all = std::max(tol_all, tol);
            worst_ratio = std::max(worst_ratio, std::fabs(dM) / tol);
            CHECK_MESSAGE(std::fabs(dM) <= tol, "step " << st << ": the exact M_tot changed by " << dM << " over P4' alone (bound " << tol << ")");

            for (std::size_t n = 0; n < pre.N; ++n) {
                if (final_of(pre.flag[n]) != Fl::I) continue;
                const float r = pre.rho[n];
                const float m = (pre.was_f[n] != 0u) ? r + pre.m[n] : pre.m[n];
                const std::uint32_t c = ref.cnt[n];
                if (r >= 0.0f) {
                    const OldRow o = old_interface_row(m, r, c);
                    ++cells_checked;
                    const bool same = s.mass[n] == o.m_new && s.mex[n] == o.m_ex && s.phi[n] == o.phi;
                    old_mismatch += same ? 0u : 1u;
                    cells_m_neg += m < 0.0f ? 1u : 0u;
                    cells_m_gt += m > r ? 1u : 0u;
                } else {
                    cells_lost += m <= r ? 1u : 0u;
                    cells_neg_mid += (m > r && m < 0.0f) ? 1u : 0u;
                    cells_neg_pos += m >= 0.0f ? 1u : 0u;
                    if (m <= r) {
                        no_recv += c == 0 ? 1u : 0u;
                        one_recv += c == 1 ? 1u : 0u;
                        many_recv += c >= 2 ? 1u : 0u;
                        old_lost += static_cast<double>(r);
                    }
                }
            }
            old_ctl = std::max(old_ctl, std::fabs(old_lost));
        }
    }
    CHECK_MESSAGE(old_mismatch == 0, "cells with rho >= 0 whose result differs from the earlier branch form: " << old_mismatch << " of " << cells_checked);
    CHECK_MESSAGE(cells_lost >= 100, "cells with m <= rho < 0: " << cells_lost);
    CHECK_MESSAGE(cells_neg_mid >= 50, "cells with rho < m < 0: " << cells_neg_mid);
    CHECK_MESSAGE(cells_neg_pos >= 50, "cells with rho < 0 <= m: " << cells_neg_pos);
    CHECK_MESSAGE(cells_m_neg >= 100, "cells with rho >= 0 and m < 0: " << cells_m_neg);
    CHECK_MESSAGE(cells_m_gt >= 100, "cells with rho >= 0 and m > rho: " << cells_m_gt);
    CHECK_MESSAGE(many_recv >= 50, "cells with m <= rho < 0 and two or more receivers: " << many_recv);
    CHECK_MESSAGE(old_ctl > 1000.0 * tol_all, "control: the earlier form would change M_tot by up to " << old_ctl << " in a step, the bound of a box is " << tol_all);
    MESSAGE("random boxes: " << cells_lost << " cells with m <= rho < 0 (receivers 0/1/2+: " << no_recv << "/" << one_recv << "/" << many_recv << "), worst |dM| / bound " << worst_ratio << " (bound up to " << tol_all << "), earlier form up to " << old_ctl << " per step");
}
