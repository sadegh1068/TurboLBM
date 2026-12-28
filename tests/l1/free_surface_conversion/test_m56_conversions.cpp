#include <doctest/doctest.h>

#include <cmath>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

float fill_of(int x, int y, int z, double cx, double cy, double cz, double R) {
    constexpr int S = 8;
    int inside = 0;
    for (int k = 0; k < S; ++k)
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < S; ++i) {
                const double px = x - 0.5 + (i + 0.5) / S, py = y - 0.5 + (j + 0.5) / S, pz = z - 0.5 + (k + 0.5) / S;
                inside += (px - cx) * (px - cx) + (py - cy) * (py - cy) + (pz - cz) * (pz - cz) < R * R ? 1 : 0;
            }
    return static_cast<float>(inside) / static_cast<float>(S * S * S);
}

turbolbm_m54::Case drop_case(int L, double cx, double cy, double cz, double R, std::array<float, 3> u, bool closed) {
    turbolbm_m54::Case c;
    c.dims = {static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L)};
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    c.kind = closed ? turbolbm::test::m54::closed_box_kind(c.dims) : std::vector<turbolbm::test::m54::FsKind>(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const std::size_t n = turbolbm::test::m54::index_of(c.dims, x, y, z);
                if (c.kind[n] == turbolbm::test::m54::FsKind::wall) continue;
                const float v = fill_of(x, y, z, cx, cy, cz, R);
                c.phi_in[n] = v;
                if (v > 0.0f)
                    for (std::size_t a = 0; a < 3; ++a) c.u[a * N + n] = u[a];
            }
    return c;
}

std::uint32_t kind_of(const Words& W, const std::vector<std::byte>& words, std::size_t n) { return W.get(words, n) & W.grp("kind").mask(); }

}

TEST_CASE("case (a): an interface cell marked for emptying with only gas around parks its mass in the gas cell (exact total); a later step hands it on (m_ex = excess / c, total within the rounding of the division)") {
    constexpr int L = 8;
    DevBox dev(L);
    Box b;
    build_topology(b, L);
    b.flag.assign(b.N, Fl::G);
    const std::size_t X = b.at(3, 3, 3), Q = b.at(4, 3, 3);
    b.flag[X] = Fl::I;
    dev.start(b);
    sm::Driver& d = dev.drv();
    const Words W = dev.words();
    const std::size_t N = b.N;
    Snapshot s = snapshot(d);
    s.mass.assign(N, 0.0f);
    s.mass[X] = -0.3f;
    s.mex.assign(N, 0.0f);
    restore(d, s);
    const MassSums m0 = mass_total(d);
    REQUIRE(m0.n_i == 1);

    d.run(1, "writing");
    const Snapshot s1 = snapshot(d);
    CHECK_MESSAGE(W.value(s1.words, X, "phase") == PH_G, "X is gas after step 1");
    CHECK_MESSAGE(s1.mass[X] == -0.3f, "the mass of X is parked in the gas cell: m = " << s1.mass[X]);
    CHECK(s1.mex[X] == 0.0f);
    CHECK(s1.phi[X] == 0.0f);
    std::size_t other = 0;
    for (std::size_t n = 0; n < N; ++n) other += (n != X && (s1.mass[n] != 0.0f || s1.mex[n] != 0.0f)) ? 1u : 0u;
    CHECK_MESSAGE(other == 0, other << " other cells hold mass or excess");
    const MassSums m1 = mass_total(d);
    CHECK_MESSAGE(m1.raw == m0.raw, "the mass total is exact through the parking: " << m1.mass << " against " << m0.mass);
    d.run(1, "writing");
    const Snapshot s2 = snapshot(d);
    CHECK(s2.mass[X] == -0.3f);
    CHECK(mass_total(d).raw == m0.raw);

    {
        Snapshot e = s2;
        std::vector<std::byte> w = e.words;
        put_group(W, w, Q, "phase", PH_I);
        e.words = w;
        e.phi[Q] = 0.5f;
        e.mass[Q] = 1.5f;
        restore(d, e);
    }
    const MassSums before = mass_total(d);
    d.run(1, "writing");
    const Snapshot s3 = snapshot(d);
    const MassSums after = mass_total(d);
    CHECK_MESSAGE(W.value(s3.words, X, "phase") == PH_I, "X is a former GI cell: interface");
    CHECK(s3.mass[X] == 0.0f);
    CHECK(s3.phi[X] == 0.0f);
    CHECK_MESSAGE(W.value(s3.words, Q, "phase") == PH_F, "Q (IF) ends fluid: every neighbour of an IF cell is a GI cell, final type I, so the closing of the layer does not apply");
    const std::vector<std::uint8_t> ph = phase_codes(W, s3.words);
    Box topo;
    build_topology(topo, L);
    const std::vector<std::uint8_t> c = recount(topo, ph);
    REQUIRE(c[X] >= 1);
    REQUIRE(c[Q] >= 1);
    CHECK_MESSAGE(s3.mex[X] == -0.3f / static_cast<float>(c[X]), "m_ex of X " << s3.mex[X] << " against " << -0.3f / static_cast<float>(c[X]) << " (c = " << int(c[X]) << ")");
    CHECK_MESSAGE((s3.mass[Q] == 1.0f && s3.mex[Q] == 0.5f / static_cast<float>(c[Q])), "Q: m " << s3.mass[Q] << ", m_ex " << s3.mex[Q]);
    double handed = 0.0;
    for (std::size_t n = 0; n < N; ++n) handed += static_cast<double>(c[n]) * std::fabs(static_cast<double>(s3.mex[n]));
    turbolbm::Fixed128 diff = after.raw;
    diff += -before.raw;
    const double dM = std::fabs(diff.to_double(after.s));
    const double bound = std::ldexp(handed, -24) + std::ldexp(2.0 * 18.0 * static_cast<double>(N), -40);
    CHECK_MESSAGE(dM <= bound, "the mass total changed by " << dM << " through the hand-over; the rounding of the divisions allows " << bound);
    MESSAGE("hand-over: |dM| = " << dM << ", bound " << bound << ", handed on " << handed);
}

TEST_CASE("case (b): an interface cell whose only non-gas neighbour is a prescribed-equilibrium cell keeps m < 0 with phi = 0 and m_ex = 0 (the exception) and is counted; control: an interface neighbour in its place receives the mass") {
    constexpr int L = 8;
    for (const bool prescribed : {true, false}) {
        INFO(std::string(prescribed ? "prescribed neighbour" : "control: interface neighbour"));
        DevBox dev(L, 0.0, true);
        Box b;
        build_topology(b, L);
        b.flag.assign(b.N, Fl::G);
        const std::size_t X = b.at(4, 4, 4), P = b.at(5, 4, 4);
        b.flag[X] = Fl::I;
        dev.start(b);
        sm::Driver& d = dev.drv();
        const Words W = dev.words();
        const std::size_t N = b.N;
        Snapshot s = snapshot(d);
        s.mass.assign(N, 0.0f);
        s.mex.assign(N, 0.0f);
        s.phi.assign(N, 0.0f);
        s.rho.assign(N, 1.0f);
        s.u.assign(3 * N, 0.0f);
        s.mass[X] = -0.5f;
        s.phi[X] = 0.5f;
        if (prescribed) {
            W.put(s.words, P, "phase", "none");
            W.put(s.words, P, "kind", "equilibrium");
        } else {
            W.put(s.words, P, "phase", "I");
            s.phi[P] = 0.5f;
            s.mass[P] = 0.5f;
        }
        restore(d, s);
        run_pass(d, "p4");
        const Snapshot r = snapshot(d);
        CHECK(W.value(r.words, X, "phase") == PH_I);
        CHECK(W.value(r.words, X, "mark") == MK_NONE);
        CHECK(r.phi[X] == 0.0f);
        if (prescribed) {
            CHECK_MESSAGE(r.mass[X] == -0.5f, "m of X " << r.mass[X] << ": a cell without receiver keeps the negative mass (INV-2 exception)");
            CHECK(r.mex[X] == 0.0f);
            CHECK_MESSAGE(mass_total(d).n_inv5 == 1, "the FS-52 count: X has phi = 0 and a prescribed neighbour");
            run_pass(d, "p4");
            const Snapshot r2 = snapshot(d);
            CHECK(r2.mass[X] == -0.5f);
            CHECK(r2.mex[X] == 0.0f);
        } else {
            CHECK_MESSAGE(r.mass[X] == 0.0f, "control: with an interface neighbour the mass is handed on, m = " << r.mass[X]);
            CHECK_MESSAGE(r.mex[X] == -0.5f, "control: one receiver (P), m_ex = " << r.mex[X]);
        }
    }
}

TEST_CASE("after a real G to I conversion the outgoing view of the new interface cell equals the shifted equilibrium of the stored averages; controls: unchanged interface cells and the incoming view are far above the bound") {
    constexpr int L = 32;
    constexpr double kBound = 2.0e-8;
    turbolbm_m55::Par par;
    par.sigma = 0.01;
    Single& s = turbolbm_m55::rig({L, L, L}, par);
    s.load(drop_case(L, 15.5, 15.5, 15.5, 10.0, {0.05f, 0.03f, 0.02f}, false));
    sm::Driver& d = s.drv;
    d.setup();
    const Words W(s.built.registry);
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    std::vector<std::uint8_t> prev = phase_codes(W, d.read_field("celltype"));
    double worst_new = 0.0, worst_old = 1e300, worst_in = 1e300;
    std::size_t checked = 0, old_checked = 0;
    for (int t = 1; t <= 60; ++t) {
        d.run(1, "writing");
        const std::vector<std::uint8_t> ph = phase_codes(W, d.read_field("celltype"));
        std::vector<std::size_t> fresh, kept;
        for (std::size_t n = 0; n < N; ++n) {
            if (prev[n] == PH_G && ph[n] == PH_I) fresh.push_back(n);
            if (prev[n] == PH_I && ph[n] == PH_I && kept.size() < 200) kept.push_back(n);
        }
        prev = ph;
        if (fresh.empty()) continue;
        const std::vector<float> out = d.outgoing("f"), in = d.incoming("f");
        const std::vector<float> rho = turbolbm_m54::f32_of_bytes(d.read_field("rho")), u = turbolbm_m54::f32_of_bytes(d.read_field("u"));
        const auto err = [&](const std::vector<float>& view, std::size_t n) {
            double e = 0.0;
            const std::array<double, 3> uu{u[n], u[N + n], u[2 * N + n]};
            for (int k = 0; k < 19; ++k) e = std::max(e, std::fabs(static_cast<double>(view[static_cast<std::size_t>(k) * N + n]) - turbolbm_m55::host_feq_sh(k, rho[n], uu)));
            return e;
        };
        for (const std::size_t n : fresh) {
            worst_new = std::max(worst_new, err(out, n));
            worst_in = std::min(worst_in, err(in, n));
            ++checked;
        }
        for (const std::size_t n : kept) {
            worst_old = std::min(worst_old, err(out, n));
            ++old_checked;
        }
    }
    MESSAGE("FS-16: " << checked << " new interface cells, max |outgoing - feq_sh(rho, u)| " << worst_new << " (bound " << kBound << "); control: smallest error over unchanged I cells " << worst_old << ", smallest error of the incoming view of the new cells " << worst_in);
    CHECK_MESSAGE(checked >= 500, "new interface cells checked: " << checked << " (PROVISIONAL non-vacuity bound; measured 1408)");
    CHECK_MESSAGE(worst_new <= kBound, "the outgoing view of a new interface cell is " << worst_new << " away from the shifted equilibrium of its stored averages");
    CHECK_MESSAGE((old_checked > 0 && worst_old > 3.0 * kBound), "control: unchanged interface cells are within " << worst_old << " of the equilibrium of their own rho and u: the comparison cannot tell a stored equilibrium from another population");
    CHECK_MESSAGE(worst_in > 3.0 * kBound, "control: the incoming view of the new cells is within " << worst_in << " of the equilibrium: the comparison does not separate the views");
}

TEST_CASE("after a real G to I conversion next to a wall, the incoming value of every wall link of the new cell equals its outgoing value bit for bit, at the next P0 and after it; control: the other slot differs") {
    constexpr int L = 24;
    turbolbm_m55::Par par;
    turbolbm_m54::Single& s = turbolbm_m55::rig({L, L, L}, par);
    s.load(drop_case(L, 6.5, 12.5, 12.5, 5.5, {-0.06f, 0.0f, 0.0f}, true));
    sm::Driver& d = s.drv;
    d.setup();
    const Words W(s.built.registry);
    const turbolbm_m54::Dims dm = {L, L, L};
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::vector<std::uint8_t> prev = phase_codes(W, d.read_field("celltype"));
    std::size_t links = 0, cells = 0, bad_before = 0, bad_after = 0, ctl_differs = 0;
    for (int t = 1; t <= 150 && cells == 0; ++t) {
        d.run(1, "writing");
        const std::vector<std::byte> w = d.read_field("celltype");
        const std::vector<std::uint8_t> ph = phase_codes(W, w);
        std::vector<std::size_t> fresh;
        for (std::size_t n = 0; n < N; ++n) {
            if (!(prev[n] == PH_G && ph[n] == PH_I)) continue;
            bool wall = false;
            for (int k = 1; k < 19; ++k) wall = wall || kind_of(W, w, turbolbm_m55::nb(dm, n, k)) == W.grp("kind").code("wall");
            if (wall) fresh.push_back(n);
        }
        prev = ph;
        if (fresh.empty()) continue;
        cells = fresh.size();
        for (int stage = 0; stage < 2; ++stage) {
            if (stage == 1) turbolbm_m55::run_pass(d, "p0");
            const std::vector<float> in = d.incoming("f"), out = d.outgoing("f");
            for (const std::size_t n : fresh)
                for (int k = 1; k < 19; ++k) {
                    if (kind_of(W, w, turbolbm_m55::nb(dm, n, k)) != W.grp("kind").code("wall")) continue;
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const float a = in[static_cast<std::size_t>(lat.opp[ku]) * N + n], c = out[ku * N + n];
                    (stage == 0 ? bad_before : bad_after) += std::memcmp(&a, &c, 4) != 0 ? 1u : 0u;
                    if (stage == 0) {
                        ++links;
                        const float wrong = in[ku * N + n];
                        ctl_differs += std::memcmp(&wrong, &c, 4) != 0 ? 1u : 0u;
                    }
                }
        }
    }
    REQUIRE_MESSAGE(cells > 0, "no G to I conversion next to a wall in 150 steps: the case is vacuous");
    MESSAGE("FS-37: " << cells << " new wall-adjacent interface cells, " << links << " wall links");
    CHECK_MESSAGE(bad_before == 0, bad_before << " of " << links << " wall links have in != out before the next P0");
    CHECK_MESSAGE(bad_after == 0, bad_after << " of " << links << " wall links have in != out after the next P0");
    CHECK_MESSAGE(ctl_differs > 0, "control: the other slot (in[k] against out[k]) never differs: the bit comparison cannot fail");
}

TEST_CASE("sections 4.1.1 4.1.4: after P0 and the fused pass alone every interface cell carries the mark of the rule (up: m > rho or no gas neighbour; else down: m < 0 or no F neighbour), no other cell is marked; the step is finished with p2, p3, p4") {
    constexpr int L = 20;
    turbolbm_m55::Par par;
    par.sigma = 0.01;
    Single& s = turbolbm_m55::rig({L, L, L}, par);
    sm::Driver& d = s.drv;
    const Words W(s.built.registry);
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    Box topo;
    build_topology(topo, L);
    std::size_t ups = 0, downs = 0, none_interface = 0, bad = 0, others = 0, left_over = 0;
    for (const int steps : {0, 3, 8, 15}) {
        INFO("replayed steps " << steps);
        s.load(drop_case(L, 9.5, 9.5, 9.5, 6.0, {0.05f, 0.03f, 0.02f}, false));
        d.setup();
        if (steps > 0) d.run(static_cast<std::uint64_t>(steps), "writing");
        const std::vector<std::byte> w0 = d.read_field("celltype");
        const std::vector<std::uint8_t> ph = phase_codes(W, w0);
        turbolbm_m55::step_p0_fused(d);
        const std::vector<std::byte> w = d.read_field("celltype");
        const std::vector<float> m = turbolbm_m54::f32_of_bytes(d.read_field("mass")), rho = turbolbm_m54::f32_of_bytes(d.read_field("rho"));
        for (std::size_t n = 0; n < N; ++n) {
            const std::uint32_t got = W.value(w, n, "mark");
            if (ph[n] != PH_I) {
                others += got != MK_NONE ? 1u : 0u;
                continue;
            }
            bool gas = false, fluid = false;
            for (std::size_t q = 0; q < 18; ++q) {
                gas = gas || ph[topo.nb[n][q]] == PH_G;
                fluid = fluid || ph[topo.nb[n][q]] == PH_F;
            }
            std::uint32_t want = MK_NONE;
            if (m[n] > rho[n] || !gas) want = MK_UP;
            else if (m[n] < 0.0f || !fluid) want = MK_DOWN;
            bad += got != want ? 1u : 0u;
            ups += want == MK_UP ? 1u : 0u;
            downs += want == MK_DOWN ? 1u : 0u;
            none_interface += want == MK_NONE ? 1u : 0u;
        }
        turbolbm_m55::run_pass(d, "p2");
        turbolbm_m55::run_pass(d, "p3");
        turbolbm_m55::run_pass(d, "p4");
        const std::vector<std::byte> wf = d.read_field("celltype");
        for (std::size_t n = 0; n < N; ++n) left_over += W.value(wf, n, "mark") != MK_NONE ? 1u : 0u;
    }
    MESSAGE("INV-3: marks up " << ups << ", down " << downs << ", none " << none_interface << " over the replays");
    CHECK_MESSAGE(bad == 0, bad << " interface cells carry another mark than the rule of section 4.1 gives");
    CHECK_MESSAGE(others == 0, others << " cells that are not interface cells carry a mark");
    CHECK_MESSAGE(left_over == 0, left_over << " cells keep a mark after p4");
    CHECK_MESSAGE(ups >= 1, "non-vacuity: no cell was marked up in any replay");
    CHECK_MESSAGE(downs >= 1, "non-vacuity: no cell was marked down in any replay (PROVISIONAL: the drop may need more steps)");
}
