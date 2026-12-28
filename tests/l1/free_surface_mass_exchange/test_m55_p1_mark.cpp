#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "m55_rig.hpp"

using namespace turbolbm_m55;

namespace {

enum Mark : std::uint32_t { M_none = 0, M_up = 1, M_down = 2 };

struct Edited {
    Oracle o;
    std::vector<float> mass;
    std::size_t A, B, C, P, Q, R, S, D, E;
    std::size_t G[5];
};

Edited make_edited(const Oracle& base) {
    Edited e{base, base.mass, 0, 0, 0, 0, 0, 0, 0, 0, 0, {0, 0, 0, 0, 0}};
    const Dims& d = e.o.d;
    const auto I = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z, float m) {
        const std::size_t n = index_of(d, x, y, z);
        e.mass[n] = m;
        return n;
    };
    e.A = I(3, 3, 6, 1.5f);
    e.B = I(4, 3, 6, -0.5f);
    e.C = I(5, 3, 6, 0.5f);
    e.P = I(3, 5, 6, 1.005f);
    e.Q = I(4, 5, 6, -0.005f);
    e.R = I(5, 5, 6, 1.02f);
    e.S = I(6, 5, 6, -0.02f);
    e.D = I(7, 5, 6, -0.5f);
    const std::uint32_t gx[5] = {7, 6, 8, 7, 7}, gy[5] = {5, 5, 5, 4, 6};
    for (int i = 0; i < 5; ++i) {
        const std::size_t n = index_of(d, gx[i], gy[i], 7);
        REQUIRE(e.o.phase[n] == PG);
        e.o.phase[n] = PI;
        e.o.phi[n] = 0.5f;
        e.mass[n] = 0.5f;
        e.G[i] = n;
    }
    e.E = index_of(d, 6, 2, 8);
    REQUIRE(e.o.phase[e.E] == PG);
    e.o.phase[e.E] = PI;
    e.o.phi[e.E] = 0.5f;
    e.mass[e.E] = 0.5f;
    return e;
}

void apply(turbolbm_m54::Single& s, const Edited& e, const Oracle& base) {
    const Words W(s.built.registry);
    std::vector<std::byte> words = s.drv.read_field("celltype");
    for (std::size_t n = 0; n < base.N(); ++n)
        if (e.o.phase[n] == PI && base.phase[n] == PG) W.put(words, n, "phase", "I");
    s.drv.write_field("celltype", words);
    s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(e.o.phi));
    s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(e.mass));
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = e.o.N();
    std::vector<float> v(19 * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n)
        if (updated(e.o.phase, n))
            for (int k = 1; k < 19; ++k)
                if (e.o.phase[nb(e.o.d, n, lat.opp[static_cast<std::size_t>(k)])] == PG) v[static_cast<std::size_t>(k) * N + n] = 0.37f;
    s.drv.write_incoming("f", v);
}

struct Step {
    std::vector<std::byte> words;
    std::vector<float> mass, rho, u;
};

Step one_step(turbolbm_m54::Single& s) {
    step_p0_fused(s.drv);
    Step r;
    r.words = s.drv.read_field("celltype");
    r.mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    r.rho = turbolbm_m54::f32_of_bytes(s.drv.read_field("rho"));
    r.u = turbolbm_m54::f32_of_bytes(s.drv.read_field("u"));
    return r;
}

bool has_class(const Oracle& o, std::size_t n, std::uint8_t cls) {
    for (int k = 1; k < 19; ++k)
        if (o.phase[nb(o.d, n, k)] == cls) return true;
    return false;
}

std::uint32_t host_mark(const Oracle& o, const std::vector<float>& m, const std::vector<float>& rho, std::size_t n, double eps, bool prescribed_neighbour) {
    const bool gas = has_class(o, n, PG);
    bool fluid = prescribed_neighbour;
    for (int k = 1; k < 19; ++k) fluid = fluid || o.phase[nb(o.d, n, k)] == PF;
    if (m[n] > (1.0 + eps) * rho[n] || !gas) return M_up;
    if (!prescribed_neighbour && (m[n] < -eps * rho[n] || !fluid)) return M_down;
    return M_none;
}

void check_all_marks(const char* what, const Step& r, const Edited& e, const Oracle& base, const Words& W, double eps, const std::vector<std::byte>& words0) {
    std::size_t bad = 0, checked = 0, others = 0, phase_changed = 0, bits_changed = 0;
    const md::BitGroup& mk = W.grp("mark");
    for (std::size_t n = 0; n < e.o.N(); ++n) {
        if (e.o.phase[n] == PW) continue;
        const std::uint32_t got = W.value(r.words, n, "mark");
        phase_changed += W.value(r.words, n, "phase") != W.value(words0, n, "phase") ? 1u : 0u;
        bits_changed += (W.get(r.words, n) & ~mk.mask()) != (W.get(words0, n) & ~mk.mask()) ? 1u : 0u;
        if (e.o.phase[n] != PI) {
            others += got != M_none ? 1u : 0u;
            continue;
        }
        ++checked;
        if (got != host_mark(e.o, r.mass, r.rho, n, eps, false)) ++bad;
    }
    CHECK_MESSAGE(bad == 0, what << ": " << bad << " of " << checked << " interface cells carry another mark than the rule of section 4.1 gives");
    CHECK_MESSAGE(others == 0, what << ": " << others << " cells that are not interface cells carry a mark");
    CHECK_MESSAGE(phase_changed == 0, what << ": the pass P1 changed `phase` (that is P4' business)");
    CHECK_MESSAGE(bits_changed == 0, what << ": the store of the word disturbed bits outside the group mark in " << bits_changed << " cells");
    (void)base;
}

}

TEST_CASE("marking, epsilon 0: m > rho gives IF, m < 0 gives IG, no gas neighbour gives IF first, no fluid neighbour gives IG; every other cell stays unmarked") {
    const Oracle base = load_oracle("rest");
    const Edited e = make_edited(base);
    turbolbm_m54::Single& s = rig(base.d, Par{});
    start_from(s, base);
    apply(s, e, base);
    const Words W(s.built.registry);
    const std::vector<std::byte> words0 = s.drv.read_field("celltype");
    const Step r = one_step(s);
    check_all_marks("epsilon 0", r, e, base, W, 0.0, words0);
    CHECK(r.rho[e.A] == 1.0f);
    CHECK(W.value(r.words, e.A, "mark") == M_up);
    CHECK(W.value(r.words, e.B, "mark") == M_down);
    CHECK(W.value(r.words, e.C, "mark") == M_none);
    CHECK(W.value(r.words, e.P, "mark") == M_up);
    CHECK(W.value(r.words, e.Q, "mark") == M_down);
    CHECK(W.value(r.words, e.R, "mark") == M_up);
    CHECK(W.value(r.words, e.S, "mark") == M_down);
    CHECK_MESSAGE(W.value(r.words, e.D, "mark") == M_up, "IF is tested first: m < 0 but no gas neighbour");
    CHECK_MESSAGE(W.value(r.words, e.E, "mark") == M_down, "no fluid neighbour: IG although m is inside [0, rho]");
    for (int i = 0; i < 5; ++i)
        CHECK_MESSAGE(W.value(r.words, e.G[i], "mark") == M_down, "cell above D, index " << i << ": only interface and gas neighbours, m 0.5 inside [0, rho]: an interface neighbour is not a fluid neighbour (FS-13, INV-3)");
    CHECK(r.mass[e.A] == 1.5f);
}

TEST_CASE("marking with mark_epsilon = 0.01: the relative form m > (1 + eps) rho and m < -eps rho; the cells inside the band stay unmarked") {
    const Oracle base = load_oracle("rest");
    const Edited e = make_edited(base);
    Par p;
    p.eps = 0.01;
    turbolbm_m54::Single& s = rig(base.d, p);
    start_from(s, base);
    apply(s, e, base);
    const Words W(s.built.registry);
    const std::vector<std::byte> words0 = s.drv.read_field("celltype");
    const Step r = one_step(s);
    check_all_marks("epsilon 0.01", r, e, base, W, 0.01, words0);
    CHECK(W.value(r.words, e.A, "mark") == M_up);
    CHECK(W.value(r.words, e.B, "mark") == M_down);
    CHECK_MESSAGE(W.value(r.words, e.P, "mark") == M_none, "m = 1.005 rho lies inside the tolerance band (epsilon 0 marks it)");
    CHECK_MESSAGE(W.value(r.words, e.Q, "mark") == M_none, "m = -0.005 rho lies inside the tolerance band");
    CHECK(W.value(r.words, e.R, "mark") == M_up);
    CHECK(W.value(r.words, e.S, "mark") == M_down);
    CHECK(W.value(r.words, e.D, "mark") == M_up);
    CHECK(W.value(r.words, e.E, "mark") == M_down);
    for (int i = 0; i < 5; ++i) CHECK(W.value(r.words, e.G[i], "mark") == M_down);
}

TEST_CASE("an interface cell with a prescribed-equilibrium neighbour is never marked IG, however negative its mass; the same cell next to a fluid cell is") {
    const Oracle base = load_oracle("rest");
    Par p;
    p.equilibrium = true;
    turbolbm_m54::Single& s = rig(base.d, p);
    const std::size_t cell = index_of(base.d, 4, 3, 6), presc = index_of(base.d, 3, 3, 5);
    REQUIRE(base.phase[cell] == PI);
    REQUIRE(base.phase[presc] == PF);
    const auto run = [&](bool prescribed) {
        start_from(s, base);
        const Words W(s.built.registry);
        std::vector<std::byte> words = s.drv.read_field("celltype");
        std::vector<float> mass = base.mass, phi = base.phi, mex = base.mex;
        if (prescribed) {
            W.put(words, presc, "kind", "equilibrium");
            W.put(words, presc, "phase", "none");
            mass[presc] = 0.0f;
            phi[presc] = 0.0f;
            mex[presc] = 0.0f;
        }
        s.drv.write_field("celltype", words);
        mass[cell] = -0.5f;
        s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(mass));
        s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(phi));
        s.drv.write_field("excess_mass", turbolbm_m54::bytes_of_f32(mex));
        const Step r = one_step(s);
        return W.value(r.words, cell, "mark");
    };
    const std::uint32_t with_presc = run(true);
    const std::uint32_t with_fluid = run(false);
    CHECK_MESSAGE(with_fluid == M_down, "control: the same mass next to a fluid cell is marked IG");
    CHECK_MESSAGE(with_presc != M_down, "an interface cell next to a prescribed-equilibrium cell is never marked IG (the interface row of section 4.4 hands the mass on)");
}

TEST_CASE("the velocity limiter of the fused pass: |u_a| <= 0.02 on the written velocity of a cell with velocity 0.10; with the default limit the velocity is untouched") {
    const Oracle o = load_oracle("clamp");
    const std::size_t cell = index_of(o.d, 6, 5, 3);
    REQUIRE(o.phase[cell] == PF);
    const std::size_t N = o.N();
    const auto u_after = [&](const Par& p) {
        turbolbm_m54::Single& s = rig(o.d, p);
        start_from(s, o);
        const Step r = one_step(s);
        return std::array<double, 3>{r.u[cell], r.u[N + cell], r.u[2 * N + cell]};
    };
    Par c;
    c.clamp = 0.02;
    const auto a = u_after(c);
    CHECK(a[0] == doctest::Approx(0.02).epsilon(1e-5));
    CHECK(a[1] == doctest::Approx(-0.02).epsilon(1e-5));
    CHECK(a[2] == doctest::Approx(0.02).epsilon(1e-5));
    const auto b = u_after(Par{});
    CHECK(b[0] == doctest::Approx(0.10).epsilon(1e-4));
    CHECK(b[1] == doctest::Approx(-0.08).epsilon(1e-4));
    CHECK(b[2] == doctest::Approx(0.05).epsilon(1e-4));
}

TEST_CASE("the volume force on an interface cell is the full, unweighted force: the written velocity of a pool cell and of an interface cell with fill level 0.3 to 0.7 shift by the same F / (2 rho)") {
    const Oracle o = load_oracle("unif");
    Par p;
    p.force = {1e-3, -2e-3, 3e-3};
    turbolbm_m54::Single& s = rig(o.d, p);
    start_from(s, o);
    const std::size_t N = o.N();
    const std::size_t pool = index_of(o.d, 6, 5, 3), iface = index_of(o.d, 6, 5, 6);
    REQUIRE(o.phase[iface] == PI);
    REQUIRE((o.phi[iface] > 0.25f && o.phi[iface] < 0.75f));
    const Views v = read_views(s.drv);
    const std::array<double, 3> F{p.force[0], p.force[1], p.force[2]};
    const HostMoments hp = host_moments(host_loaded(o, v, pool, 0.0, F, p.clamp, 0.0), F, p.clamp);
    const HostMoments hi = host_moments(host_loaded(o, v, iface, 0.0, F, p.clamp, 0.0), F, p.clamp);
    const Step r = one_step(s);
    double sep = 0.0;
    for (std::size_t a = 0; a < 3; ++a) {
        const double weighted = hi.u[a] - (1.0 - static_cast<double>(o.phi[iface])) * F[a] / (2.0 * hi.rho);
        sep = std::max(sep, std::fabs(weighted - hi.u[a]));
        CHECK_MESSAGE(std::fabs(r.u[a * N + pool] - hp.u[a]) < 2e-6, "pool, component " << a << ": " << r.u[a * N + pool] << " against " << hp.u[a]);
        CHECK_MESSAGE(std::fabs(r.u[a * N + iface] - hi.u[a]) < 2e-6, "interface, component " << a << ": " << r.u[a * N + iface] << " against " << hi.u[a] << " (weighting by the fill level would give " << weighted << ")");
    }
    CHECK(sep > 100.0 * 2e-6);
}
