#include <doctest/doctest.h>

#include <cmath>

#include "m56_rig.hpp"

using namespace turbolbm_m56;

namespace {

constexpr double kDBound = 150.0;

struct InvReport {
    std::size_t bad_combo = 0, inv1 = 0, inv2_f = 0, inv2_i = 0, inv2_g = 0, parked = 0;
    std::size_t total() const { return bad_combo + inv1 + inv2_f + inv2_i + inv2_g; }
};
InvReport check_invariants(const Words& W, const Snapshot& s, const Box& topo) {
    InvReport r;
    const std::size_t N = topo.N;
    std::vector<std::uint8_t> ph(N);
    for (std::size_t n = 0; n < N; ++n) {
        ph[n] = static_cast<std::uint8_t>(W.value(s.words, n, "phase"));
        const std::uint32_t mk = W.value(s.words, n, "mark");
        if (mk != MK_NONE || ph[n] == PH_NONE) ++r.bad_combo;
    }
    for (std::size_t n = 0; n < N; ++n) {
        const float m = s.mass[n], rho = s.rho[n], phi = s.phi[n];
        if (ph[n] == PH_F) {
            for (std::size_t q = 0; q < 18; ++q)
                if (ph[topo.nb[n][q]] == PH_G) {
                    ++r.inv1;
                    break;
                }
            if (!(m == rho) || !(phi == 1.0f)) ++r.inv2_f;
        } else if (ph[n] == PH_I) {
            if (!(m >= 0.0f && m <= rho) || !(phi >= 0.0f && phi <= 1.0f)) ++r.inv2_i;
        } else if (ph[n] == PH_G) {
            if (!(phi == 0.0f)) ++r.inv2_g;
            if (m != 0.0f) ++r.parked;
        }
    }
    return r;
}

float fill(int x, int y, int z, double c, double R) {
    constexpr int S = 8;
    int inside = 0;
    for (int k = 0; k < S; ++k)
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < S; ++i) {
                const double px = x - 0.5 + (i + 0.5) / S, py = y - 0.5 + (j + 0.5) / S, pz = z - 0.5 + (k + 0.5) / S;
                inside += (px - c) * (px - c) + (py - c) * (py - c) + (pz - c) * (pz - c) < R * R ? 1 : 0;
            }
    return static_cast<float>(inside) / static_cast<float>(S * S * S);
}

}

TEST_CASE("the invariants hold after every step of a moving drop (80 steps); the checker detects four kinds of corruption") {
    constexpr int L = 20, steps = 80;
    turbolbm_m55::Par par;
    par.sigma = 0.01;
    Single& s = turbolbm_m55::rig({L, L, L}, par);
    turbolbm_m54::Case c;
    c.dims = {L, L, L};
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const std::size_t n = turbolbm::test::m54::index_of(c.dims, x, y, z);
                const float v = fill(x, y, z, 9.5, 6.0);
                c.phi_in[n] = v;
                if (v > 0.0f) {
                    c.u[n] = 0.05f;
                    c.u[N + n] = 0.03f;
                    c.u[2 * N + n] = 0.02f;
                }
            }
    s.load(c);
    s.drv.setup();
    const Words W(s.built.registry);
    Box topo;
    build_topology(topo, L);
    const MassSums m0 = mass_total(s.drv);
    double sum_nfi = static_cast<double>(m0.n_f + m0.n_i);
    std::size_t phase_changes = 0, parked_max = 0, worst_steps = 0;
    std::vector<std::uint8_t> prev = phase_codes(W, s.drv.read_field("celltype"));
    Snapshot last;
    for (int t = 1; t <= steps; ++t) {
        s.drv.run(1, "writing");
        const Snapshot snap = snapshot(s.drv);
        const InvReport r = check_invariants(W, snap, topo);
        CHECK_MESSAGE(r.total() == 0, "after step " << t << ": invalid (phase, mark) " << r.bad_combo << ", INV-1 " << r.inv1 << ", INV-2 F " << r.inv2_f << " I " << r.inv2_i << " G " << r.inv2_g);
        worst_steps += r.total() == 0 ? 0u : 1u;
        parked_max = std::max<std::size_t>(parked_max, r.parked);
        const std::vector<std::uint8_t> ph = phase_codes(W, snap.words);
        for (std::size_t n = 0; n < N; ++n) phase_changes += ph[n] != prev[n] ? 1u : 0u;
        prev = ph;
        const MassSums ms = mass_total(s.drv);
        sum_nfi += static_cast<double>(ms.n_f + ms.n_i);
        turbolbm::Fixed128 diff = ms.raw;
        diff += -m0.raw;
        const double D = std::fabs(diff.to_double(ms.s)) / (std::ldexp(1.0, -24) * std::sqrt(std::max(static_cast<double>(t), 100.0) * sum_nfi / (t + 1)));
        CHECK_MESSAGE(D <= kDBound, "after step " << t << ": D = " << D);
        last = snap;
    }
    CHECK_MESSAGE(phase_changes >= 100, "phase changes over the run: " << phase_changes << " (PROVISIONAL non-vacuity bound)");
    MESSAGE("80 steps: " << phase_changes << " phase changes, most parked gas cells at a boundary " << parked_max << ", steps with a violation " << worst_steps);

    REQUIRE(check_invariants(W, last, topo).total() == 0);
    const auto find_cell = [&](std::uint8_t phase) {
        for (std::size_t n = 0; n < N; ++n)
            if (W.value(last.words, n, "phase") == phase) return n;
        return N;
    };
    SUBCASE("an F cell next to a G cell is an invariant violation") {
        Snapshot e = last;
        const std::size_t f = find_cell(PH_F);
        REQUIRE(f < N);
        W.put(e.words, topo.nb[f][0], "phase", "G");
        CHECK(check_invariants(W, e, topo).inv1 >= 1);
    }
    SUBCASE("a mark left at up is an invalid boundary state") {
        Snapshot e = last;
        const std::size_t i = find_cell(PH_I);
        REQUIRE(i < N);
        W.put(e.words, i, "mark", "up");
        CHECK(check_invariants(W, e, topo).bad_combo >= 1);
    }
    SUBCASE("an interface cell with m > rho is an invariant violation") {
        Snapshot e = last;
        const std::size_t i = find_cell(PH_I);
        REQUIRE(i < N);
        e.mass[i] = e.rho[i] * 1.5f;
        CHECK(check_invariants(W, e, topo).inv2_i >= 1);
    }
    SUBCASE("a fluid cell with m != rho is an invariant violation") {
        Snapshot e = last;
        const std::size_t f = find_cell(PH_F);
        REQUIRE(f < N);
        e.mass[f] = e.rho[f] * 0.5f;
        CHECK(check_invariants(W, e, topo).inv2_f >= 1);
    }
}

TEST_CASE("an interface cell with a prescribed-equilibrium neighbour is never marked for emptying, its fill level is clamped at zero, the excess is handed on, and such cells are counted; controls: the same mass next to fluid only empties the cell, a cell with phi 0 and no prescribed neighbour is not counted") {
    using namespace turbolbm_m55;
    const Oracle base = load_oracle("rest");
    Par p;
    p.equilibrium = true;
    turbolbm_m54::Single& s = rig(base.d, p);
    start_from(s, base);
    const Words W(s.built.registry);
    const Dims& dm = base.d;
    const std::size_t X = index_of(dm, 4, 3, 6), Y = index_of(dm, 7, 3, 6), Z = index_of(dm, 4, 6, 6), V = index_of(dm, 9, 3, 6), Wc = index_of(dm, 9, 6, 6);
    const std::size_t PX = index_of(dm, 3, 3, 5), PY = index_of(dm, 7, 3, 5), PZ = index_of(dm, 4, 6, 5);
    for (const std::size_t n : {X, Y, Z, V, Wc}) REQUIRE(base.phase[n] == PI);
    for (const std::size_t n : {PX, PY, PZ}) REQUIRE(base.phase[n] == PF);
    std::vector<std::byte> words = s.drv.read_field("celltype");
    for (const std::size_t n : {PX, PY, PZ}) {
        W.put(words, n, "kind", "equilibrium");
        W.put(words, n, "phase", "none");
    }
    s.drv.write_field("celltype", words);
    {
        std::vector<float> m0 = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass")), f0 = turbolbm_m54::f32_of_bytes(s.drv.read_field("fill_level")), e0 = turbolbm_m54::f32_of_bytes(s.drv.read_field("excess_mass"));
        for (const std::size_t n : {PX, PY, PZ}) m0[n] = f0[n] = e0[n] = 0.0f;
        s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(m0));
        s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(f0));
        s.drv.write_field("excess_mass", turbolbm_m54::bytes_of_f32(e0));
    }
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = base.N();

    for (int step = 1; step <= 3; ++step) {
        INFO("step " << step);
        std::vector<float> mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
        mass[X] = -0.5f;
        mass[Y] = -0.2f;
        mass[Z] = 0.3f;
        mass[Wc] = 0.0f;
        if (step == 1) mass[V] = -0.5f;
        s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(mass));
        s.drv.run(1, "writing");
        const std::vector<std::byte> w = s.drv.read_field("celltype");
        const std::vector<float> m = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
        const std::vector<float> phi = turbolbm_m54::f32_of_bytes(s.drv.read_field("fill_level"));
        const std::vector<float> mex = turbolbm_m54::f32_of_bytes(s.drv.read_field("excess_mass"));
        for (const std::size_t n : {X, Y}) {
            CHECK_MESSAGE(W.value(w, n, "phase") == PI, "cell next to a prescribed-equilibrium cell is no longer an interface cell (marked IG)");
            CHECK(W.value(w, n, "mark") == 0u);
            CHECK(m[n] == 0.0f);
            CHECK(phi[n] == 0.0f);
        }
        CHECK_MESSAGE(phi[Z] > 0.0f, "Z keeps a positive fill level");
        if (step == 1) CHECK_MESSAGE(W.value(w, V, "phase") == PG, "control: the cell with the same mass next to fluid only is emptied");
        std::uint32_t c = 0;
        for (int k = 1; k < 19; ++k) {
            const std::uint32_t ph = W.value(w, nb(dm, X, k), "phase");
            c += (ph == PF || ph == PI) ? 1u : 0u;
        }
        REQUIRE(c > 0);
        if (step == 1) CHECK_MESSAGE(mex[X] == -0.5f / static_cast<float>(c), "m_ex of X " << mex[X] << " against " << -0.5f / static_cast<float>(c) << " (c = " << c << ")");
        std::size_t negative = 0;
        for (std::size_t n = 0; n < N; ++n) negative += !(phi[n] >= 0.0f) ? 1u : 0u;
        CHECK_MESSAGE(negative == 0, negative << " cells with a negative (or NaN) fill level");
        std::uint64_t host_count = 0;
        for (std::size_t n = 0; n < N; ++n) {
            if (W.value(w, n, "phase") != PI || phi[n] != 0.0f) continue;
            for (int k = 1; k < 19; ++k) {
                const std::size_t y = nb(dm, n, k);
                if ((W.get(w, y) & W.grp("kind").mask()) == W.grp("kind").code("equilibrium")) {
                    ++host_count;
                    break;
                }
            }
        }
        CHECK_MESSAGE(host_count == 2, "host count " << host_count << " (X and Y; Z has phi > 0, W has no prescribed neighbour)");
        const MassSums ms = mass_total(s.drv);
        CHECK_MESSAGE(ms.n_inv5 == host_count, "the count reported by fs_mass_total is " << ms.n_inv5 << ", the host count " << host_count);
    }
    (void)lat;
}
