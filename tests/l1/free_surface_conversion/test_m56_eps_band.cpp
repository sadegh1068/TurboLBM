#include <doctest/doctest.h>

#include <cmath>
#include <fstream>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

constexpr float kEps = 0.01f;

Box slab_box() {
    Box b;
    build_topology(b, 8);
    b.flag.assign(b.N, Fl::G);
    for (int z = 0; z < 4; ++z)
        for (int y = 0; y < 8; ++y)
            for (int x = 0; x < 8; ++x) b.flag[b.at(x, y, z)] = (z == 0 || z == 3) ? Fl::I : Fl::F;
    b.m.assign(b.N, 0.0f);
    b.phi.assign(b.N, 0.0f);
    b.mex.assign(b.N, 0.0f);
    b.rho.assign(b.N, 0.0f);
    b.u.assign(3 * b.N, 0.0f);
    b.cnt.assign(b.N, 0u);
    return b;
}

struct Trace {
    std::vector<std::uint32_t> phase_after, mark_after_main;
    std::vector<float> m_after, mex_after, m_before;
    std::vector<double> dM;
};

Trace run_cell(double m_start, double inflow, int steps) {
    constexpr int L = 8;
    DevBox dev(L, 0.0, false, static_cast<double>(kEps));
    Box b = slab_box();
    dev.start(b);
    sm::Driver& d = dev.drv();
    const Words W = dev.words();
    const std::size_t X = b.at(3, 3, 3);
    Trace t;
    float m = static_cast<float>(m_start);
    for (int st = 1; st <= steps; ++st) {
        Snapshot s = snapshot(d);
        for (std::size_t n = 0; n < s.mass.size(); ++n)
            if (W.value(s.words, n, "phase") == PH_F) s.mass[n] = 0.0f;
        s.mex.assign(s.mex.size(), 0.0f);
        if (st > 1) m = s.mass[X];
        m = m + static_cast<float>(inflow);
        s.mass[X] = m;
        restore(d, s);
        t.m_before.push_back(m);
        turbolbm_m55::run_fused(d);
        t.mark_after_main.push_back(W.value(d.read_field("celltype"), X, "mark"));
        run_pass(d, "p2");
        run_pass(d, "p3");
        const Snapshot sb = snapshot(d);
        const turbolbm::Fixed128 b4 = total_in_step(sb, phase_codes(W, sb.words), 40);
        run_pass(d, "p4");
        const MassSums a4 = mass_total(d);
        turbolbm::Fixed128 df = a4.raw;
        df += -b4;
        t.dM.push_back(df.to_double(a4.s));
        const Snapshot r = snapshot(d);
        t.phase_after.push_back(W.value(r.words, X, "phase"));
        t.m_after.push_back(r.mass[X]);
        t.mex_after.push_back(r.mex[X]);
    }
    return t;
}

double bound_one_step() {
    return 128.0 * 2.0 / (1u << 22) + 128.0 * 40.0 / (1ull << 41);
}

}

TEST_CASE("fix C unit: an interface cell that gains 0.004 rho per step with mark_epsilon 0.01 keeps its mass in the band, is marked IF at step 4 and converts; the exact total changes by rounding only") {
    const Trace t = run_cell(0.997, 0.004, 5);
    REQUIRE(t.phase_after.size() == 5);
    const std::uint32_t PHI = PH_I, PHF = PH_F;
    for (int st = 1; st <= 3; ++st) {
        const std::size_t i = static_cast<std::size_t>(st - 1);
        CHECK_MESSAGE(t.mark_after_main[i] == 0u, "step " << st << ": X is marked (mark " << t.mark_after_main[i] << ") although m = " << t.m_before[i] << " <= (1 + eps) rho");
        CHECK_MESSAGE(t.phase_after[i] == PHI, "step " << st << ": X is not interface after P4'");
        CHECK_MESSAGE(t.m_after[i] == t.m_before[i], "step " << st << ": the mass of X is clamped (m " << t.m_before[i] << " -> " << t.m_after[i] << "): inside the band [-eps rho, (1 + eps) rho] it must stay");
        CHECK_MESSAGE(t.mex_after[i] == 0.0f, "step " << st << ": the excess of X inside the band is " << t.mex_after[i] << ", expected +0");
    }
    CHECK_MESSAGE(t.mark_after_main[3] == MK_UP, "step 4: X (m = " << t.m_before[3] << " > 1.01 rho) is not marked IF (mark " << t.mark_after_main[3] << ")");
    CHECK_MESSAGE(t.phase_after[3] == PHF, "step 4: X does not convert to fluid (phase " << t.phase_after[3] << ")");
    for (std::size_t i = 0; i < t.dM.size(); ++i) CHECK_MESSAGE(std::fabs(t.dM[i]) <= bound_one_step(), "step " << i + 1 << ": the exact M_tot changed by " << t.dM[i] << " over P4' (rounding bound " << bound_one_step() << ")");
}

TEST_CASE("fix C unit, towards gas: an interface cell that loses 0.004 rho per step keeps m in [-0.01 rho, ...], is marked IG at step 4 (m = -0.013 rho) and becomes gas; the exact total changes by rounding only") {
    const Trace t = run_cell(0.003, -0.004, 5);
    REQUIRE(t.phase_after.size() == 5);
    const std::uint32_t PHI = PH_I, PHG = PH_G;
    for (int st = 1; st <= 3; ++st) {
        const std::size_t i = static_cast<std::size_t>(st - 1);
        CHECK_MESSAGE(t.mark_after_main[i] == 0u, "step " << st << ": X is marked (mark " << t.mark_after_main[i] << ") although m = " << t.m_before[i] << " >= -eps rho");
        CHECK_MESSAGE(t.phase_after[i] == PHI, "step " << st << ": X is not interface after P4'");
        CHECK_MESSAGE(t.m_after[i] == t.m_before[i], "step " << st << ": the mass of X is clamped (m " << t.m_before[i] << " -> " << t.m_after[i] << ")");
        CHECK_MESSAGE(t.mex_after[i] == 0.0f, "step " << st << ": the excess of X inside the band is " << t.mex_after[i] << ", expected +0");
    }
    CHECK_MESSAGE(t.mark_after_main[3] == MK_DOWN, "step 4: X (m = " << t.m_before[3] << " < -0.01 rho) is not marked IG (mark " << t.mark_after_main[3] << ")");
    CHECK_MESSAGE(t.phase_after[3] == PHG, "step 4: X does not convert to gas (phase " << t.phase_after[3] << ")");
    for (std::size_t i = 0; i < t.dM.size(); ++i) CHECK_MESSAGE(std::fabs(t.dM[i]) <= bound_one_step(), "step " << i + 1 << ": the exact M_tot changed by " << t.dM[i] << " over P4' (rounding bound " << bound_one_step() << ")");
}

TEST_CASE("fix C: published sequence with mark_epsilon 0.01 on three periodic 10^3 boxes for 12 steps: P2', P3', P4' equal the reference with the band rule bit for bit") {
    constexpr int kL = 10;
    constexpr int kSteps = 12;
    std::size_t outside = 0;
    for (std::uint64_t seed = 100; seed < 103; ++seed) {
        INFO("box seed " << seed);
        Box ref = make_box(kL, seed);
        ref.eps = kEps;
        DevBox dev(kL, 0.0, false, static_cast<double>(kEps));
        dev.start(ref);
        sm::Driver& d = dev.drv();
        std::size_t mism = 0;
        for (int st = 0; st < kSteps; ++st) {
            p1(ref, make_step_data(ref, seed, st));
            for (std::size_t n = 0; n < ref.N; ++n)
                if (final_of(ref.flag[n]) == Fl::I && (ref.m[n] < 0.0f || ref.m[n] > ref.rho[n])) ++outside;
            dev.write(ref);
            run_pass(d, "p2");
            run_pass(d, "p3");
            run_pass(d, "p4");
            p2(ref);
            p3(ref);
            p4(ref, true);
            const DevBox::Diff df = dev.diff(snapshot(d), ref);
            mism += df.total();
            CHECK_MESSAGE(df.total() == 0, "step " << st << ": flags " << df.flags << ", m " << df.mass << ", phi " << df.phi << ", m_ex " << df.mex << ", rho " << df.rho << ", u " << df.u);
        }
        (void)mism;
    }
    CHECK_MESSAGE(outside >= 50, "interface cells of final type I with m outside [0, rho] before P4': " << outside << " (PROVISIONAL non-vacuity bound)");
}

namespace {

constexpr double kEBound = 0.04;
constexpr double kMassBound = 5e-2;

}

TEST_CASE("fix C system: relaxed drop R = 8 with sigma 0.001 and mark_epsilon 0.01 for 3000 steps: the interface keeps converting, fill level and m / rho stay in their bands, E stays small, the mass is kept") {
    constexpr std::uint32_t L = 24;
    constexpr double R = 8.0;
    constexpr int kSteps = 3000;
    constexpr int kEvery = 10;
    turbolbm_m55::Par par;
    par.sigma = 0.001;
    par.eps = static_cast<double>(kEps);
    md::ModelConfig cfg = turbolbm_m55::config_of_par({L, L, L}, par);
    cfg.params["omega"] = md::ParamValue{{1.0}, false};
    turbolbm_m54::Single s(cfg);
    {
        turbolbm_m54::Case c;
        c.dims = {L, L, L};
        const std::size_t N = static_cast<std::size_t>(L) * L * L;
        c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
        c.phi_in.assign(N, 0.0f);
        c.rho.assign(N, 1.0f);
        c.u.assign(3 * N, 0.0f);
        const double c0 = 0.5 * (L - 1);
        const double cx = c0 + 0.31, cy = c0 + 0.17, cz = c0 - 0.23;
        for (std::uint32_t z = 0; z < L; ++z)
            for (std::uint32_t y = 0; y < L; ++y)
                for (std::uint32_t x = 0; x < L; ++x) {
                    constexpr int S = 8;
                    int inside = 0;
                    for (int k = 0; k < S; ++k)
                        for (int j = 0; j < S; ++j)
                            for (int i = 0; i < S; ++i) {
                                const double px = x - 0.5 + (i + 0.5) / S, py = y - 0.5 + (j + 0.5) / S, pz = z - 0.5 + (k + 0.5) / S;
                                inside += (px - cx) * (px - cx) + (py - cy) * (py - cy) + (pz - cz) * (pz - cz) < R * R ? 1 : 0;
                            }
                    c.phi_in[turbolbm::test::m54::index_of(c.dims, x, y, z)] = static_cast<float>(inside) / static_cast<float>(S * S * S);
                }
        s.load(c);
    }
    sm::Driver& d = s.drv;
    d.setup();
    const Words W(s.built.registry);
    const std::filesystem::path csv = results_dir() / "m5_6_eps_drop.csv";
    std::ofstream out(csv);
    out.precision(10);
    out << "step,E,interface_cells,pinned_phi0,conversions,dM,min_m_over_rho,max_m_over_rho\n";
    const MassSums m0 = mass_total(d);
    std::vector<std::uint8_t> prev = phase_codes(W, d.read_field("celltype"));
    std::size_t conversions = 0;
    double sumE = 0.0, max_dM = 0.0, min_ratio = 1e9, max_ratio = -1e9, min_phi = 1e9, max_phi = -1e9;
    std::size_t nE = 0;
    std::vector<std::size_t> pinned_series;
    std::vector<double> E_series;
    for (int t = kEvery; t <= kSteps; t += kEvery) {
        d.run(static_cast<std::uint64_t>(kEvery), "writing");
        if (t % 100 != 0) {
            const std::vector<std::uint8_t> p10 = phase_codes(W, d.read_field("celltype"));
            for (std::size_t n = 0; n < p10.size(); ++n) conversions += (t > 10 && p10[n] != prev[n]) ? 1u : 0u;
            prev = p10;
            continue;
        }
        const sm::FsCurvatureSums k = d.fs_curvature(static_cast<float>(-1.0 / R));
        const double E = k.abs_dev / (static_cast<double>(k.count) / R);
        const MassSums ms = mass_total(d);
        const Snapshot snap = snapshot(d);
        const std::vector<std::uint8_t> ph = phase_codes(W, snap.words);
        std::size_t changes = 0, pinned = 0, interface = 0;
        double lo = 1e9, hi = -1e9;
        for (std::size_t n = 0; n < ph.size(); ++n) {
            changes += ph[n] != prev[n] ? 1u : 0u;
            min_phi = std::min(min_phi, static_cast<double>(snap.phi[n]));
            max_phi = std::max(max_phi, static_cast<double>(snap.phi[n]));
            if (ph[n] != PH_I) continue;
            ++interface;
            pinned += snap.phi[n] == 0.0f ? 1u : 0u;
            const double r = static_cast<double>(snap.mass[n]) / static_cast<double>(snap.rho[n]);
            lo = std::min(lo, r);
            hi = std::max(hi, r);
        }
        prev = ph;
        conversions += changes;
        min_ratio = std::min(min_ratio, lo);
        max_ratio = std::max(max_ratio, hi);
        const double dM = ms.mass - m0.mass;
        max_dM = std::max(max_dM, std::fabs(dM));
        pinned_series.push_back(pinned);
        E_series.push_back(E);
        if (t >= 1000) {
            sumE += E;
            ++nE;
        }
        out << t << ',' << E << ',' << interface << ',' << pinned << ',' << changes << ',' << dM << ',' << lo << ',' << hi << '\n';
        CHECK_MESSAGE(pinned * 20 <= interface, "t = " << t << ": " << pinned << " of " << interface << " interface cells are pinned at phi = 0");
    }
    out.close();
    const double meanE = sumE / static_cast<double>(nE);
    MESSAGE("relaxed drop R = 8, eps 0.01, " << kSteps << " steps: mean E over steps 1000 to 3000 " << 100.0 * meanE << " % (E at 100: " << 100.0 * E_series.front() << " %, at 3000: " << 100.0 * E_series.back() << " %), conversions " << conversions
            << ", m/rho in [" << min_ratio << ", " << max_ratio << "], phi in [" << min_phi << ", " << max_phi << "], max |dM| " << max_dM << ", data " << csv.string());
    CHECK_MESSAGE(conversions >= 30, "phase changes after the first 10 steps: " << conversions << " (PROVISIONAL non-vacuity bound)");
    CHECK_MESSAGE((min_phi >= 0.0 && max_phi <= 1.0), "fill level outside [0, 1]: [" << min_phi << ", " << max_phi << "]");
    CHECK_MESSAGE((min_ratio >= -static_cast<double>(kEps) - 1e-5 && max_ratio <= 1.0 + static_cast<double>(kEps) + 1e-5), "m / rho of an interface cell outside [-eps, 1 + eps]: [" << min_ratio << ", " << max_ratio << "]");
    const std::size_t third = pinned_series.size() / 3;
    std::size_t first = 0, last = 0;
    for (std::size_t i = 0; i < third; ++i) {
        first = std::max(first, pinned_series[i]);
        last = std::max(last, pinned_series[pinned_series.size() - 1 - i]);
    }
    CHECK_MESSAGE(static_cast<double>(last) <= 1.5 * static_cast<double>(first) + 5.0, "pinned interface cells grow: at most " << first << " in the first third, " << last << " in the last third");
    CHECK_MESSAGE(meanE <= kEBound, "mean E " << meanE << " over steps 1000 to 3000 exceeds " << kEBound);
    CHECK_MESSAGE(max_dM <= kMassBound, "the exact total changed by " << max_dM << " (bound " << kMassBound << ")");
}
