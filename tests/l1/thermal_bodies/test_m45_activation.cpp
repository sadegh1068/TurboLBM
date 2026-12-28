#include <doctest/doctest.h>

#include "thermal_body_rig.hpp"

namespace {

using namespace turbolbm_m45;
using turbolbm_m09b::bits_of;
using turbolbm_m09b::floats_of;

std::size_t bit_diff(const std::vector<float>& a, const std::vector<float>& b) { return m24::count_diff(a, b); }

struct Case {
    const char* lattice;
    bool d3;
    U3 box;
    double cx, cy, cz;
    std::array<double, 3> U, Om, R;
    std::vector<std::array<std::uint32_t, 3>> eq = {};
};

void check_activation_T(const Case& k) {
    Setup s;
    s.d3 = k.d3;
    s.box = k.box;
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.beta = 0.4;
    s.T0 = 1.2;
    s.T_ref = 1.0;
    s.gravity = {0.0, -0.01, 0.0};
    BodyDecl b;
    b.U = k.U;
    b.Omega = k.Om;
    b.R = k.R;
    World w = random_world(s, 4511, 1.3f, 0.2f);
    for (const auto& e : k.eq) {
        const std::size_t n = turbolbm_m41::index_of(s, e[0], e[1], e[2]);
        w.kind[n] = "equilibrium";
        w.tkind[n] = "fixed";
        w.T[n] = 1.9f;
        w.rho[n] = 1.0f;
        w.set_u(n, {0.03, 0.0, 0.0});
    }
    Hand h(config_of(s, b, !k.eq.empty()));
    Mover mv(w, h.built.registry.celltypes, b);
    const turbolbm::Lattice& tl = *mv.tl;
    const turbolbm::Lattice& hl = *mv.hl;
    const std::size_t N = mv.N();
    const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, k.cx, k.cy, k.cz, 4.0), new_m = bd::ball_mask(mv.c, k.cx + 1.0, k.cy, k.cz, 4.0);
    mv.stamp(w, old_m);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(8, "lean");
    REQUIRE(h.drv.step() == 8);

    const Conv r = mv.convert(new_m);
    INFO(k.lattice << ": " << r.cv.unc.size() << " uncovered cells, " << r.cv.covered << " covered cells");
    REQUIRE(r.cv.unc.size() >= 3);
    REQUIRE(r.cv.covered >= 3);
    REQUIRE(r.cv.empty_q == 0);
    REQUIRE(r.empty_qt == 0);
    bool averaged = false;
    for (const auto& q : r.qt) averaged = averaged || q.size() > 1;
    REQUIRE(averaged);
    std::size_t with_eq = 0;
    for (const auto& q : r.qt) {
        bool e = false;
        for (const std::uint64_t n : q) e = e || mv.sclass[n] == 2;
        with_eq += e ? 1u : 0u;
    }
    if (k.eq.empty()) CHECK(with_eq == 0);
    else REQUIRE(with_eq >= 2);

    const std::vector<float> gout = h.drv.outgoing("g"), fout = h.drv.outgoing("f");
    REQUIRE(gout.size() == static_cast<std::size_t>(tl.q) * N);
    const std::vector<float> Tout = temperatures_of(gout, N, tl.q, static_cast<float>(s.T_ref));
    const std::vector<float> Tfield = floats_of(h.drv.read_field("T"));
    REQUIRE(Tfield.size() == N);

    std::vector<float> want_T, stale_T;
    for (const std::uint64_t n : r.need_T) {
        want_T.push_back(Tout[n]);
        stale_T.push_back(Tfield[n]);
    }
    const std::vector<float> got_T = body_temperatures_of(h.drv, r.need_T);
    REQUIRE(got_T.size() == want_T.size());
    CHECK(bit_diff(got_T, want_T) == 0);
    CHECK(bit_diff(stale_T, want_T) > 0);

    const std::vector<float> Ta = mv.T_a(r, Tout);
    const std::vector<float> Ta_field = mv.T_a(r, Tfield);
    float tmin = 1e9f, tmax = -1e9f;
    for (const std::size_t j : r.cv.unc) {
        tmin = std::min(tmin, Ta[j]);
        tmax = std::max(tmax, Ta[j]);
    }
    CHECK(tmax - tmin > 1e-4f);
    const bd::F3 Uf = bd::f32_of({k.U[0], k.U[1], k.U[2]}), Of = bd::f32_of({k.Om[0], k.Om[1], k.Om[2]}), Rf = bd::f32_of({k.R[0], k.R[1], k.R[2]});
    const bool two_d = hl.dim == 2;
    std::vector<std::array<float, 3>> ua;
    for (const std::size_t j : r.cv.unc) {
        const std::uint64_t cell = r.cv.cells[j];
        const std::array<std::int64_t, 3> p = bd::coords_of(mv.c, cell);
        ua.push_back(bd::wall_velocity(two_d, Uf, Of, Rf, p[0], p[1], p[2]));
    }
    FeqSet feq_g(h.built, "g", tl.q), feq_f(h.built, "f", hl.q);
    const auto g_in4 = [&](const std::vector<float>& T) {
        std::vector<float> in4;
        for (std::size_t i = 0; i < r.cv.unc.size(); ++i) {
            in4.push_back(T[r.cv.unc[i]]);
            for (int a = 0; a < 3; ++a) in4.push_back(ua[i][static_cast<std::size_t>(a)]);
        }
        return in4;
    };
    const std::vector<float> exp_g = feq_g(g_in4(Ta)), exp_g_field = feq_g(g_in4(Ta_field));
    mv.eq_mode = 1;
    const std::vector<float> exp_g_noeq = feq_g(g_in4(mv.T_a(r, Tout)));
    mv.eq_mode = 0;
    if (!k.eq.empty()) {
        std::vector<std::uint64_t> eqc;
        for (const std::uint64_t n : r.need_T)
            if (mv.sclass[n] == 2) eqc.push_back(n);
        REQUIRE(!eqc.empty());
        const std::vector<float> got = body_input_temperatures_of(h.drv, eqc);
        REQUIRE(got.size() == eqc.size());
        std::size_t bad = 0;
        for (std::size_t i = 0; i < eqc.size(); ++i) {
            bad += bits_of(got[i]) != bits_of(Tfield[eqc[i]]) ? 1u : 0u;
        }
        CHECK(bad == 0);
        CHECK(bits_of(Tfield[eqc[0]]) == bits_of(1.9f));
    }

    std::vector<float> rho_host;
    const std::vector<std::uint64_t> need = bd::density_cells(r.cv);
    for (const std::uint64_t n : need) {
        float sum = fout[n];
        for (int q = 1; q < hl.q; ++q) sum += fout[static_cast<std::size_t>(q) * N + n];
        rho_host.push_back(sum + 1.0f);
    }
    const std::vector<float> rho_a = bd::mean_densities(r.cv, need, rho_host);
    const float beta = static_cast<float>(s.beta), T0 = static_cast<float>(s.T0);
    const float grav[3] = {static_cast<float>(s.gravity[0]), static_cast<float>(s.gravity[1]), static_cast<float>(s.gravity[2])};
    const auto f_in4 = [&](bool buoyancy) {
        std::vector<float> in4;
        for (std::size_t i = 0; i < r.cv.unc.size(); ++i) {
            const std::size_t j = r.cv.unc[i];
            const float ra = rho_a[j];
            in4.push_back(ra);
            for (int a = 0; a < 3; ++a) {
                float F = 0.0f + 0.0f;
                if (buoyancy) F = F - beta * (Ta[j] - T0) * grav[a];
                in4.push_back(a < hl.dim ? ua[i][static_cast<std::size_t>(a)] - F / (2.0f * ra) : 0.0f);
            }
        }
        return in4;
    };
    const std::vector<float> exp_f = feq_f(f_in4(true)), exp_f_nobuoy = feq_f(f_in4(false));

    REQUIRE(mv.move(h.drv, new_m));
    const std::vector<float> after_g = h.drv.outgoing("g"), after_f = h.drv.outgoing("f");
    std::size_t bad_g = 0, bad_ctl_g = 0, bad_f = 0, bad_ctl_f = 0, bad_noeq = 0;
    for (std::size_t i = 0; i < r.cv.unc.size(); ++i) {
        const std::uint64_t cell = r.cv.cells[r.cv.unc[i]];
        for (int q = 0; q < tl.q; ++q) {
            const float got = after_g[static_cast<std::size_t>(q) * N + cell];
            const float want = exp_g[i * static_cast<std::size_t>(tl.q) + static_cast<std::size_t>(q)];
            const float ctl = exp_g_field[i * static_cast<std::size_t>(tl.q) + static_cast<std::size_t>(q)];
            bad_g += std::memcmp(&got, &want, sizeof(float)) != 0 ? 1u : 0u;
            bad_ctl_g += std::memcmp(&got, &ctl, sizeof(float)) != 0 ? 1u : 0u;
            const float c1 = exp_g_noeq[i * static_cast<std::size_t>(tl.q) + static_cast<std::size_t>(q)];
            bad_noeq += std::memcmp(&got, &c1, sizeof(float)) != 0 ? 1u : 0u;
        }
        for (int q = 0; q < hl.q; ++q) {
            const float got = after_f[static_cast<std::size_t>(q) * N + cell];
            const float want = exp_f[i * static_cast<std::size_t>(hl.q) + static_cast<std::size_t>(q)];
            const float ctl = exp_f_nobuoy[i * static_cast<std::size_t>(hl.q) + static_cast<std::size_t>(q)];
            bad_f += std::memcmp(&got, &want, sizeof(float)) != 0 ? 1u : 0u;
            bad_ctl_f += std::memcmp(&got, &ctl, sizeof(float)) != 0 ? 1u : 0u;
        }
    }
    CHECK(bad_g == 0);
    CHECK(bad_ctl_g > 0);
    if (!k.eq.empty()) {
        CHECK(bad_noeq > 0);
    }
    CHECK(bad_f == 0);
    CHECK(bad_ctl_f > 0);
}

}

TEST_CASE("activation temperature: D2Q5 disc of radius 4 moved by one cell in x, stored g and f populations equal the host oracle bit for bit") {
    check_activation_T(Case{"d2q9 + d2q5", false, {32, 24, 1}, 12.0, 12.0, 0.0, {0.0431, -0.0217, 0.0}, {0.0, 0.0, 0.0123}, {12.3, 11.8, 0.0}});
}

TEST_CASE("activation temperature: D3Q7 sphere of radius 4 moved by one cell in x, stored g and f populations equal the host oracle bit for bit") {
    check_activation_T(Case{"d3q19 + d3q7", true, {20, 16, 16}, 8.0, 8.0, 8.0, {0.0625, 0.03125, -0.015625}, {0.001953125, -0.00390625, 0.005859375}, {8.25, 7.75, 8.0}});
}

TEST_CASE("covered cell: a fixed-temperature body writes T_w into the temperature field of its covered cells, leaves the field of the uncovered cells alone, and the words carry the body's thermal_kind") {
    Setup s;
    s.d3 = false;
    s.box = {32, 24, 1};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    BodyDecl b;
    b.thermal_kind = "fixed";
    b.T_w = 1.5;
    b.U = {0.0431, -0.0217, 0.0};
    World w = random_world(s, 4512, 1.3f, 0.2f);
    Hand h(config_of(s, b));
    Mover mv(w, h.built.registry.celltypes, b);
    const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
    mv.stamp(w, old_m);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(8, "lean");
    const Conv r = mv.convert(new_m);
    REQUIRE(r.cv.unc.size() >= 3);
    REQUIRE(r.cv.covered >= 3);
    const std::vector<float> before = floats_of(h.drv.read_field("T"));
    const std::vector<std::byte> ct_before = h.drv.read_field("celltype");
    const float Tw = static_cast<float>(b.T_w);
    std::size_t stale = 0;
    for (std::size_t j = 0; j < r.cv.cells.size(); ++j)
        if (new_m[r.cv.cells[j]] != 0) stale += bits_of(before[r.cv.cells[j]]) != bits_of(Tw) ? 1u : 0u;
    CHECK(stale >= 3);
    REQUIRE(mv.move(h.drv, new_m));
    const std::vector<float> after = floats_of(h.drv.read_field("T"));
    const std::vector<std::byte> ct_after = h.drv.read_field("celltype");
    const md::CelltypeLayout& layout = h.built.registry.celltypes;
    std::size_t covered_bad = 0, unc_changed = 0, word_bad = 0;
    for (std::size_t j = 0; j < r.cv.cells.size(); ++j) {
        const std::uint64_t n = r.cv.cells[j];
        if (new_m[n] != 0) {
            covered_bad += bits_of(after[n]) != bits_of(Tw) ? 1u : 0u;
            word_bad += group_code(layout, ct_after, "kind", n) != layout.find("kind")->code("moving_wall") ? 1u : 0u;
            word_bad += group_code(layout, ct_after, "thermal_kind", n) != layout.find("thermal_kind")->code("fixed") ? 1u : 0u;
        } else {
            unc_changed += bits_of(after[n]) != bits_of(before[n]) ? 1u : 0u;
            word_bad += group_code(layout, ct_after, "kind", n) != layout.find("kind")->code("fluid") ? 1u : 0u;
            word_bad += group_code(layout, ct_after, "thermal_kind", n) != 0u ? 1u : 0u;
        }
    }
    CHECK(covered_bad == 0);
    CHECK(unc_changed == 0);
    CHECK(word_bad == 0);
    (void)ct_before;
}

TEST_CASE("prescribed-equilibrium neighbour: a prescribed cell next to the trailing edge is a member of Q_T with its input temperature (D2Q5 disc and D3Q7 sphere), bit for bit; control: the mean over the fluid cells only") {
    check_activation_T(Case{"d2q9 + d2q5 with prescribed cells", false, {32, 24, 1}, 12.0, 12.0, 0.0, {0.0431, -0.0217, 0.0}, {0.0, 0.0, 0.0123}, {12.3, 11.8, 0.0}, {{8, 11, 0}, {8, 13, 0}}});
    check_activation_T(Case{"d3q19 + d3q7 with prescribed cells", true, {20, 16, 16}, 8.0, 8.0, 8.0, {0.0625, 0.03125, -0.015625}, {0.001953125, -0.00390625, 0.005859375}, {8.25, 7.75, 8.0}, {{4, 7, 8}, {4, 9, 8}}});
}
