#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/boundary_open/open_ref.hpp"
#include "model/lattice/lattice.hpp"

namespace {

namespace ob = turbolbm::model::open_bc;

const double kCs2 = 1.0 / 3.0;
const double kCs = std::sqrt(1.0 / 3.0);

struct Rng {
    std::mt19937_64 g;
    explicit Rng(std::uint64_t seed) : g(seed) {}
    double uni(double lo, double hi) { return lo + (hi - lo) * std::uniform_real_distribution<double>(0.0, 1.0)(g); }
};

const char* const kLattices[] = {"d2q9", "d3q15", "d3q19", "d3q27"};

int tidx(int a, int b) {
    if (a == b) return a;
    const int lo = std::min(a, b), hi = std::max(a, b);
    return lo == 0 ? (hi == 1 ? 3 : 4) : 5;
}

double feq(const turbolbm::Lattice& lat, int i, double rho, const double u[3]) {
    const double cu = lat.c[static_cast<std::size_t>(i)][0] * u[0] + lat.c[static_cast<std::size_t>(i)][1] * u[1] + lat.c[static_cast<std::size_t>(i)][2] * u[2];
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    return lat.w[static_cast<std::size_t>(i)] * rho * (1.0 + cu / kCs2 + cu * cu / (2.0 * kCs2 * kCs2) - uu / (2.0 * kCs2));
}

double q_colon_pi(const turbolbm::Lattice& lat, int i, const double Pi[6]) {
    const auto& c = lat.c[static_cast<std::size_t>(i)];
    double s = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) s += (static_cast<double>(c[static_cast<std::size_t>(a)] * c[static_cast<std::size_t>(b)]) - (a == b ? kCs2 : 0.0)) * Pi[tidx(a, b)];
    return s;
}

std::vector<double> reconstruct_by(const turbolbm::Lattice& lat, const ob::State& b, const double Pi[6], double factor_power_of_cs2) {
    std::vector<double> g(static_cast<std::size_t>(lat.q));
    for (int i = 0; i < lat.q; ++i) {
        const double pref = lat.w[static_cast<std::size_t>(i)] / (2.0 * std::pow(kCs2, factor_power_of_cs2));
        g[static_cast<std::size_t>(i)] = feq(lat, i, b.rho, b.u) + pref * q_colon_pi(lat, i, Pi) - lat.w[static_cast<std::size_t>(i)];
    }
    return g;
}

struct Moments {
    double rho = 0.0, j[3] = {0, 0, 0}, pineq[6] = {0, 0, 0, 0, 0, 0};
};
Moments moments_of(const turbolbm::Lattice& lat, const std::vector<double>& g, const ob::State& b) {
    Moments m;
    m.rho = 1.0;
    for (int i = 0; i < lat.q; ++i) {
        const auto& c = lat.c[static_cast<std::size_t>(i)];
        const double f = g[static_cast<std::size_t>(i)] + lat.w[static_cast<std::size_t>(i)];
        m.rho += g[static_cast<std::size_t>(i)];
        for (int a = 0; a < 3; ++a) m.j[a] += c[static_cast<std::size_t>(a)] * g[static_cast<std::size_t>(i)];
        const double fn = f - feq(lat, i, b.rho, b.u);
        for (int a = 0; a < 3; ++a)
            for (int bb = a; bb < 3; ++bb) m.pineq[tidx(a, bb)] += c[static_cast<std::size_t>(a)] * c[static_cast<std::size_t>(bb)] * fn;
    }
    return m;
}

struct Case {
    ob::State b;
    double tau = 0.0, S[6] = {0, 0, 0, 0, 0, 0}, Pi[6] = {0, 0, 0, 0, 0, 0};
};
Case random_case(Rng& r, const turbolbm::Lattice& lat) {
    Case c;
    c.b.rho = r.uni(0.9, 1.1);
    for (int a = 0; a < 3; ++a) c.b.u[a] = (a < lat.dim) ? r.uni(-0.15, 0.15) : 0.0;
    c.tau = r.uni(0.5005, 1.5);
    for (int a = 0; a < 3; ++a)
        for (int b = a; b < 3; ++b) c.S[tidx(a, b)] = (a < lat.dim && b < lat.dim) ? r.uni(-0.01, 0.01) : 0.0;
    ob::pi_from_strain(c.b.rho, c.tau, c.S, c.Pi);
    return c;
}

std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

}

TEST_CASE("reconstruction moments: density, momentum and non-equilibrium stress of the rebuilt populations (D2Q9, D3Q15, D3Q19, D3Q27; 200 random cases each)") {
    Rng r(20261127u);
    double worst = 0.0, neg_worst = 0.0, own_worst = 0.0;
    for (const char* name : kLattices) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        INFO(name);
        for (int n = 0; n < 200; ++n) {
            const Case c = random_case(r, lat);
            std::vector<double> g(static_cast<std::size_t>(lat.q), 0.0);
            ob::reconstruct(lat, c.b, c.Pi, g.data());
            const Moments m = moments_of(lat, g, c.b);
            double err = std::fabs(m.rho - c.b.rho);
            for (int a = 0; a < 3; ++a) err = std::max(err, std::fabs(m.j[a] - c.b.rho * c.b.u[a]));
            for (int k = 0; k < 6; ++k) err = std::max(err, std::fabs(m.pineq[k] - c.Pi[k]));
            worst = std::max(worst, err);
            CHECK_MESSAGE(err <= 1e-12, "case " << n << ": largest moment error " << err);

            const Moments m_ok = moments_of(lat, reconstruct_by(lat, c.b, c.Pi, 2.0), c.b);
            const Moments m_bad = moments_of(lat, reconstruct_by(lat, c.b, c.Pi, 1.0), c.b);
            for (int k = 0; k < 6; ++k) {
                own_worst = std::max(own_worst, std::fabs(m_ok.pineq[k] - c.Pi[k]));
                neg_worst = std::max(neg_worst, std::fabs(m_bad.pineq[k] - c.Pi[k]));
            }
        }
    }
    MESSAGE("largest moment error of the twin " << worst << "; of the independent reconstruction " << own_worst << "; with the factor of the printed [Wi eq. (9)] " << neg_worst);
    CHECK(own_worst <= 1e-12);
    CHECK_MESSAGE(neg_worst > 1e-6, "negative control: the printed factor must break the Pi moment");
}

TEST_CASE("rest state exact: reconstruction and target of the rest state are exactly zero / (1, 0, 0, 0)") {
    for (const char* name : kLattices) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        INFO(name);
        const ob::State rest;
        const double Pi[6] = {0, 0, 0, 0, 0, 0};
        std::vector<double> g(static_cast<std::size_t>(lat.q), 7.0);
        ob::reconstruct(lat, rest, Pi, g.data());
        for (int i = 0; i < lat.q; ++i) CHECK_MESSAGE(g[static_cast<std::size_t>(i)] == 0.0, "population " << i << " = " << g[static_cast<std::size_t>(i)]);
    }
    const ob::Face faces[] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    for (const ob::Face f : faces) {
        for (const double k1 : {0.0, 1e-3})
            for (const double kt : {0.0, 1e-3}) {
                const ob::State s;
                const ob::State t = ob::target(f, k1, kt, 1.0, s, s, s);
                INFO("face " << static_cast<int>(f) << " k1 " << k1 << " kt " << kt);
                CHECK(t.rho == 1.0);
                for (int a = 0; a < 3; ++a) CHECK(t.u[a] == 0.0);
            }
    }
}

TEST_CASE("mirror and face symmetry: mirrored state gives the mirrored populations, rotated inputs the rotated target, bit for bit") {
    Rng r(1127u);
    for (const char* name : kLattices) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        INFO(name);
        for (int a = 0; a < lat.dim; ++a) {
            std::vector<int> mir(static_cast<std::size_t>(lat.q), -1);
            for (int i = 0; i < lat.q; ++i)
                for (int j = 0; j < lat.q; ++j) {
                    bool same = true;
                    for (int d = 0; d < 3; ++d) same = same && lat.c[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)] == (d == a ? -1 : 1) * lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)];
                    if (same) mir[static_cast<std::size_t>(i)] = j;
                }
            for (int i = 0; i < lat.q; ++i) REQUIRE(mir[static_cast<std::size_t>(i)] >= 0);
            for (int n = 0; n < 20; ++n) {
                const Case c = random_case(r, lat);
                ob::State bm = c.b;
                bm.u[a] = -bm.u[a];
                double Pim[6];
                for (int p = 0; p < 3; ++p)
                    for (int q = p; q < 3; ++q) Pim[tidx(p, q)] = (p != q && (p == a || q == a)) ? -c.Pi[tidx(p, q)] : c.Pi[tidx(p, q)];
                std::vector<double> g(static_cast<std::size_t>(lat.q)), gm(static_cast<std::size_t>(lat.q));
                ob::reconstruct(lat, c.b, c.Pi, g.data());
                ob::reconstruct(lat, bm, Pim, gm.data());
                for (int i = 0; i < lat.q; ++i)
                    CHECK_MESSAGE(bits(gm[static_cast<std::size_t>(i)]) == bits(g[static_cast<std::size_t>(mir[static_cast<std::size_t>(i)])]), "axis " << a << " direction " << i << ": " << gm[static_cast<std::size_t>(i)] << " against " << g[static_cast<std::size_t>(mir[static_cast<std::size_t>(i)])]);
            }
        }
    }
    const ob::Face faces[] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    for (const ob::Face f : faces) {
        const ob::Frame fr = ob::frame(f);
        INFO("face " << static_cast<int>(f) << " axis " << fr.axis << " sign " << fr.sign << " t1 " << fr.t1 << " t2 " << fr.t2);
        REQUIRE((fr.sign == 1 || fr.sign == -1));
        REQUIRE(fr.t1 < fr.t2);
        const auto to_global = [&](const ob::State& l) {
            ob::State g;
            g.rho = l.rho;
            g.u[fr.axis] = fr.sign * l.u[0];
            g.u[fr.t1] = l.u[1];
            g.u[fr.t2] = l.u[2];
            return g;
        };
        for (int n = 0; n < 100; ++n) {
            ob::State l0, l1, l2;
            ob::State* ls[3] = {&l0, &l1, &l2};
            for (ob::State* s : ls) {
                s->rho = r.uni(0.95, 1.05);
                for (int a = 0; a < 3; ++a) s->u[a] = r.uni(-0.1, 0.1);
            }
            if (n % 2 == 1) l0.u[0] = -std::fabs(l0.u[0]);
            const double k1 = r.uni(0.0, 0.01), kt = r.uni(0.0, 0.02), rinf = r.uni(0.98, 1.02);
            const ob::State ref = ob::target(ob::Face::xp, k1, kt, rinf, l0, l1, l2);
            const ob::State got = ob::target(f, k1, kt, rinf, to_global(l0), to_global(l1), to_global(l2));
            const ob::State want = to_global(ref);
            CHECK(bits(got.rho) == bits(want.rho));
            for (int a = 0; a < 3; ++a) CHECK_MESSAGE(bits(got.u[a]) == bits(want.u[a]), "u[" << a << "] " << got.u[a] << " against " << want.u[a]);
        }
    }
}

TEST_CASE("tau identity: the Smagorinsky rate at the face cell returns tau_face (closed form), C_S = 0 gives tau_0 exactly") {
    Rng r(7u);
    double worst = 0.0;
    for (int n = 0; n < 400; ++n) {
        double S[6];
        for (double& s : S) s = r.uni(-0.01, 0.01);
        const double tau0 = r.uni(0.5001, 1.0), rho = r.uni(0.9, 1.1);
        for (const double cs : {0.0, 0.1, 0.17}) {
            const double tf = ob::tau_face(tau0, cs, S);
            double Pi[6];
            ob::pi_from_strain(rho, tf, S, Pi);
            const double norm = std::sqrt(Pi[0] * Pi[0] + Pi[1] * Pi[1] + Pi[2] * Pi[2] + 2.0 * (Pi[3] * Pi[3] + Pi[4] * Pi[4] + Pi[5] * Pi[5]));
            const double closed = 0.5 * (tau0 + std::sqrt(tau0 * tau0 + 18.0 * std::sqrt(2.0) * cs * cs * norm / rho));
            const double rel = std::fabs(closed - tf) / tf;
            worst = std::max(worst, rel);
            CHECK_MESSAGE(rel <= 1e-12, "C_S " << cs << ": tau_face " << tf << ", closed form " << closed);
            if (cs == 0.0) CHECK(tf == tau0);
            else CHECK(tf > tau0);
        }
    }
    MESSAGE("largest relative difference " << worst);
}

namespace {

struct Local {
    double rho, un, ut1, ut2;
};
const double kUs = 0.01;
Local target_local(double k1, double kt, double rho_inf, const Local& s0, const Local& s1, const Local& s2, bool old_l1 = false) {
    const auto dn = [](double a0, double a1, double a2) { return 1.5 * a0 - 2.0 * a1 + 0.5 * a2; };
    const double L5 = (s0.un + kCs) * (kCs2 * dn(s0.rho, s1.rho, s2.rho) + s0.rho * kCs * dn(s0.un, s1.un, s2.un));
    const double un_in = std::min(0.0, s0.un);
    const double w_in = std::min(1.0, -un_in / kUs);
    const double e_in = 0.5 * s0.rho * (un_in * un_in + w_in * (s0.ut1 * s0.ut1 + s0.ut2 * s0.ut2));
    const double L1 = old_l1 ? k1 * kCs2 * (s0.rho - rho_inf) : k1 * kCs2 * (s0.rho - rho_inf) + k1 * e_in;
    Local o;
    o.rho = s0.rho - (L5 + L1) / (2.0 * kCs2);
    o.un = s0.un - (L5 - L1) / (2.0 * s0.rho * kCs);
    if (s0.un >= 0.0) {
        o.ut1 = s0.ut1 - s0.un * dn(s0.ut1, s1.ut1, s2.ut1);
        o.ut2 = s0.ut2 - s0.un * dn(s0.ut2, s1.ut2, s2.ut2);
    } else {
        o.ut1 = s0.ut1 - kt * w_in * s0.ut1;
        o.ut2 = s0.ut2 - kt * w_in * s0.ut2;
    }
    return o;
}

ob::State to_global(ob::Face f, const Local& l) {
    const ob::Frame fr = ob::frame(f);
    ob::State g;
    g.rho = l.rho;
    g.u[fr.axis] = fr.sign * l.un;
    g.u[fr.t1] = l.ut1;
    g.u[fr.t2] = l.ut2;
    return g;
}

}

TEST_CASE("target formulas: hand cases per face orientation (outflow, inflow with kt != k1, k1 = 0 with u_n0 = 0), and d_n(1, 2, 4) = -0.5") {
    CHECK(ob::dn(1.0, 2.0, 4.0) == doctest::Approx(-0.5).epsilon(1e-15));
    CHECK(ob::dn(3.0, 3.0, 3.0) == doctest::Approx(0.0).epsilon(1e-15));

    struct Hand {
        const char* what;
        double k1, kt;
        Local s0, s1, s2;
    };
    const Hand hands[] = {
        {"outflow u_n0 = 0.05", 1.2e-3, 0.7e-3, {1.01, 0.05, 0.02, -0.01}, {1.005, 0.045, 0.015, -0.012}, {1.0, 0.04, 0.012, -0.011}},
        {"inflow u_n0 = -0.03, kt != k1", 2.0e-3, 5.0e-3, {0.98, -0.03, 0.04, 0.01}, {0.985, -0.028, 0.03, 0.02}, {0.99, -0.02, 0.02, 0.03}},
        {"inflow u_n0 = -0.004, kt != k1 (weight 0.4)", 2.0e-3, 5.0e-3, {0.98, -0.004, 0.04, 0.01}, {0.985, -0.003, 0.03, 0.02}, {0.99, -0.002, 0.02, 0.03}},
        {"k1 = 0, u_n0 = 0 (outflow branch)", 0.0, 3.0e-3, {1.02, 0.0, 0.05, -0.03}, {1.015, 0.01, 0.04, -0.02}, {1.0, 0.012, 0.03, -0.01}},
        {"inflow u_n0 = -0.05 with |u_t| = 0.1, large k1", 2.0e-2, 1.0e-2, {1.004, -0.05, 0.08, -0.06}, {1.002, -0.045, 0.07, -0.05}, {1.0, -0.04, 0.06, -0.04}},
        {"inflow u_n0 = -0.004 with |u_t| = 0.1 (weight 0.4)", 2.0e-2, 1.0e-2, {1.004, -0.004, 0.08, -0.06}, {1.002, -0.003, 0.07, -0.05}, {1.0, -0.002, 0.06, -0.04}},
        {"inflow u_n0 = -0.01 = -u_s (weight 1)", 5.0e-3, 2.0e-3, {0.995, -0.01, -0.03, 0.02}, {0.997, -0.008, -0.025, 0.015}, {1.0, -0.006, -0.02, 0.01}},
    };
    const ob::Face faces[] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    for (const ob::Face f : faces)
        for (const Hand& h : hands) {
            INFO("face " << static_cast<int>(f) << ": " << h.what);
            const double rho_inf = 1.003;
            const Local want = target_local(h.k1, h.kt, rho_inf, h.s0, h.s1, h.s2);
            const ob::State got = ob::target(f, h.k1, h.kt, rho_inf, to_global(f, {h.s0.rho, h.s0.un, h.s0.ut1, h.s0.ut2}), to_global(f, {h.s1.rho, h.s1.un, h.s1.ut1, h.s1.ut2}),
                                             to_global(f, {h.s2.rho, h.s2.un, h.s2.ut1, h.s2.ut2}));
            const ob::State w = to_global(f, want);
            CHECK(got.rho == doctest::Approx(w.rho).epsilon(1e-14));
            for (int a = 0; a < 3; ++a) CHECK_MESSAGE(std::fabs(got.u[a] - w.u[a]) <= 1e-14, "u[" << a << "] " << got.u[a] << " against " << w.u[a]);
            if (h.k1 == 0.0) {
                const ob::State other = ob::target(f, 0.0, h.kt, 5.0, to_global(f, {h.s0.rho, h.s0.un, h.s0.ut1, h.s0.ut2}), to_global(f, {h.s1.rho, h.s1.un, h.s1.ut1, h.s1.ut2}),
                                                   to_global(f, {h.s2.rho, h.s2.un, h.s2.ut1, h.s2.ut2}));
                CHECK(bits(other.rho) == bits(got.rho));
            }
            if (h.s0.un < 0.0) {
                const ob::Frame fr = ob::frame(f);
                const double fac = 1.0 - h.kt * (h.s0.un <= -kUs ? 1.0 : 0.4);
                CHECK(got.u[fr.t1] == doctest::Approx(fac * h.s0.ut1).epsilon(1e-14));
                CHECK(got.u[fr.t2] == doctest::Approx(fac * h.s0.ut2).epsilon(1e-14));
            }
        }
}

TEST_CASE("total pressure on inflow: L1 recovered from the outputs of the twin equals the hand value K1 (c_s^2 (rho_0 - rho_inf) + e_in) at w_in = 1, w_in = 0.4 and on outflow") {
    struct Row {
        const char* what;
        ob::State s0;
        double e_in;
    };
    const auto st = [](double r, double ux, double uy, double uz) {
        ob::State s;
        s.rho = r;
        s.u[0] = ux;
        s.u[1] = uy;
        s.u[2] = uz;
        return s;
    };
    const Row rows[] = {{"w_in = 1", st(0.98, -0.03, 0.04, 0.01), 0.001274}, {"w_in = 0.4", st(0.98, -0.004, 0.04, 0.01), 0.00034104}, {"outflow", st(0.98, 0.03, 0.04, 0.01), 0.0}};
    const double k1 = 2.0e-3, kt = 5.0e-3, rho_inf = 1.003;
    for (const Row& r : rows) {
        INFO(r.what);
        const ob::State s1 = st(0.985, r.s0.u[0] * 0.9, 0.03, 0.02), s2 = st(0.99, r.s0.u[0] * 0.8, 0.02, 0.03);
        const ob::State o = ob::target(ob::Face::xp, k1, kt, rho_inf, r.s0, s1, s2);
        const double l1 = kCs2 * (r.s0.rho - o.rho) + r.s0.rho * kCs * (o.u[0] - r.s0.u[0]);
        const double want = k1 * (kCs2 * (0.98 - 1.003) + r.e_in);
        CHECK_MESSAGE(std::fabs(l1 - want) <= 1e-15, "L1 from the outputs " << l1 << ", by hand " << want);
        if (r.e_in > 0.0) CHECK_MESSAGE(std::fabs(l1 - k1 * kCs2 * (0.98 - 1.003)) > 1e-7, "negative control: the static form alone must differ");
    }
}

TEST_CASE("outflow keeps the bits of the form without e_in (evaluation order): every face, u_n0 > 0, +0 and -0, against the old formula and against bits recorded on the pinned reference") {
    struct Out {
        double k1, kt, rho_inf;
        Local s0, s1, s2;
    };
    const Out cases[] = {{1.2e-3, 0.7e-3, 1.003, {1.01, 0.05, 0.02, -0.01}, {1.005, 0.045, 0.015, -0.012}, {1.0, 0.04, 0.012, -0.011}},
                         {2.0e-3, 5.0e-3, 0.997, {0.99, 0.0, 0.07, 0.03}, {0.995, 0.004, 0.06, 0.02}, {1.0, 0.006, 0.05, 0.01}},
                         {2.0e-2, 1.0e-2, 1.0, {1.02, 0.11, -0.05, 0.04}, {1.01, 0.1, -0.04, 0.03}, {1.0, 0.09, -0.03, 0.02}},
                         {2.0e-3, 5.0e-3, 1.002, {0.99, -0.0, 0.07, 0.03}, {0.995, 0.004, 0.06, 0.02}, {1.0, 0.006, 0.05, 0.01}}};
    const std::uint64_t kMain[3][4] = {{0x3ff01747d8ce0c6dull, 0x3fa856d56c5e3111ull, 0x3f942c3c9eecbfb1ull, 0xbf84d6a161e4f766ull},
                                       {0x3fefce3c96e5c20dull, 0x3f62afb24d2e908aull, 0x3fb1eb851eb851ecull, 0x3f9eb851eb851eb8ull},
                                       {0x3ff02a277dca2148ull, 0x3fbacfa925e01ae1ull, 0xbfa9096bb98c7e28ull, 0x3fa3eab367a0f90aull}};
    const ob::Face faces[] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    for (std::size_t c = 0; c < 4; ++c) {
        const Out& o = cases[c];
        for (const ob::Face f : faces) {
            INFO("case " << c << " face " << static_cast<int>(f));
            const ob::State got = ob::target(f, o.k1, o.kt, o.rho_inf, to_global(f, o.s0), to_global(f, o.s1), to_global(f, o.s2));
            const ob::State old = to_global(f, target_local(o.k1, o.kt, o.rho_inf, o.s0, o.s1, o.s2, true));
            CHECK(bits(got.rho) == bits(old.rho));
            for (int a = 0; a < 3; ++a) CHECK_MESSAGE(bits(got.u[a]) == bits(old.u[a]), "u[" << a << "] " << got.u[a] << " against the old form " << old.u[a]);
            if (f == ob::Face::xp && c < 3) {
                CHECK(bits(got.rho) == kMain[c][0]);
                for (int a = 0; a < 3; ++a) CHECK(bits(got.u[a]) == kMain[c][1 + a]);
            }
        }
    }
}

namespace {

Local to_local(ob::Face f, const ob::State& g) {
    const ob::Frame fr = ob::frame(f);
    return {g.rho, fr.sign * g.u[fr.axis], g.u[fr.t1], g.u[fr.t2]};
}

ob::State edge_reference(int count, const ob::Face* faces, const double* k1, const double* kt, const double* rinf, const ob::State& s0, const ob::State* s1, const ob::State* s2) {
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < count; ++i) {
        const ob::State o = to_global(faces[i], target_local(k1[i], kt[i], rinf[i], to_local(faces[i], s0), to_local(faces[i], s1[i]), to_local(faces[i], s2[i])));
        acc[0] += o.rho - s0.rho;
        for (int a = 0; a < 3; ++a) acc[1 + a] += o.u[a] - s0.u[a];
    }
    if (count == 3)
        for (double& v : acc) v *= 2.0 / 3.0;
    ob::State r;
    r.rho = s0.rho + acc[0];
    for (int a = 0; a < 3; ++a) r.u[a] = s0.u[a] + acc[1 + a];
    return r;
}

}

TEST_CASE("host twin edge_target: the sum of the face increments with distinct parameters per face, 1-D limit exact, rest state exact") {
    Rng r(20261210u);
    const ob::Face edge[2] = {ob::Face::xp, ob::Face::yp};
    const ob::Face corner[3] = {ob::Face::xm, ob::Face::yp, ob::Face::zp};
    double worst = 0.0;
    for (int n = 0; n < 200; ++n) {
        const int count = n % 2 == 0 ? 2 : 3;
        const ob::Face* fs = count == 2 ? edge : corner;
        double k1[3], kt[3], rinf[3];
        ob::State s0, s1[3], s2[3];
        const auto draw = [&](ob::State& s) {
            s.rho = r.uni(0.97, 1.03);
            for (double& v : s.u) v = r.uni(-0.08, 0.08);
        };
        draw(s0);
        for (int i = 0; i < count; ++i) {
            k1[i] = r.uni(0.0, 0.05);
            kt[i] = r.uni(0.0, 0.05);
            rinf[i] = r.uni(0.98, 1.02);
            draw(s1[i]);
            draw(s2[i]);
        }
        const ob::State got = ob::edge_target(count, fs, k1, kt, rinf, s0, s1, s2);
        const ob::State want = edge_reference(count, fs, k1, kt, rinf, s0, s1, s2);
        double err = std::fabs(got.rho - want.rho);
        for (int a = 0; a < 3; ++a) err = std::max(err, std::fabs(got.u[a] - want.u[a]));
        worst = std::max(worst, err);
        CHECK_MESSAGE(err <= 1e-14, "draw " << n << " (" << count << " faces): largest difference " << err);
        const ob::State one = ob::target(fs[0], k1[0], kt[0], rinf[0], s0, s1[0], s2[0]);
        double d_one = std::fabs(one.rho - got.rho);
        for (int a = 0; a < 3; ++a) d_one = std::max(d_one, std::fabs(one.u[a] - got.u[a]));
        CHECK(d_one > 1e-6);
        double k1s[3] = {k1[0], k1[0], k1[0]}, kts[3] = {kt[0], kt[0], kt[0]}, rs[3] = {rinf[0], rinf[0], rinf[0]};
        const ob::State shared = ob::edge_target(count, fs, k1s, kts, rs, s0, s1, s2);
        CHECK(std::fabs(shared.rho - got.rho) + std::fabs(shared.u[0] - got.u[0]) + std::fabs(shared.u[1] - got.u[1]) + std::fabs(shared.u[2] - got.u[2]) > 1e-8);
    }
    MESSAGE("largest difference of edge_target from the independent sum: " << worst);

    for (const double uy : {0.0, -0.03125}) {
        INFO("u_y = " << uy);
        const auto at = [&](double rho, double ux, double uz) {
            ob::State s;
            s.rho = rho;
            s.u[0] = ux;
            s.u[1] = uy;
            s.u[2] = uz;
            return s;
        };
        const ob::State s0 = at(1.0078125, 0.046875, 0.015625), l1 = at(1.00390625, 0.04296875, 0.01171875), l2 = at(1.0, 0.0390625, 0.0078125);
        const double k1[2] = {0.01171875, 0.0}, kt[2] = {0.0078125, uy == 0.0 ? 0.015625 : 0.0}, rinf[2] = {1.0, 0.9921875};
        const ob::State s1[2] = {l1, s0}, s2[2] = {l2, s0};
        const ob::State face = ob::target(ob::Face::xp, k1[0], kt[0], rinf[0], s0, l1, l2);
        const ob::State e = ob::edge_target(2, edge, k1, kt, rinf, s0, s1, s2);
        CHECK(bits(e.rho) == bits(face.rho));
        for (int a = 0; a < 3; ++a) CHECK_MESSAGE(bits(e.u[a]) == bits(face.u[a]), "u[" << a << "] edge " << e.u[a] << " face " << face.u[a]);
        if (uy < 0.0) {
            const double kt2[2] = {kt[0], 0.015625};
            const ob::State e2 = ob::edge_target(2, edge, k1, kt2, rinf, s0, s1, s2);
            CHECK(std::fabs(e2.u[0] - face.u[0]) > 1e-6);
        }
    }

    for (const int count : {2, 3}) {
        const ob::Face* fs = count == 2 ? edge : corner;
        const double k1[3] = {0.01, 0.02, 0.03}, kt[3] = {0.03, 0.02, 0.01}, rinf[3] = {1.0, 1.0, 1.0};
        const ob::State s, ss[3];
        const ob::State e = ob::edge_target(count, fs, k1, kt, rinf, s, ss, ss);
        CHECK(e.rho == 1.0);
        for (int a = 0; a < 3; ++a) CHECK(e.u[a] == 0.0);
    }
}

TEST_CASE("continuity of the target in u_n: u_n0 = +-eps against 0 differs by < 1e-6 in the tangential components, the old jump form fails by 1e-2, mirror pairs are exact negatives") {
    const double kt = 0.1, k1 = 2.0e-3, rho_inf = 1.0;
    const ob::Face faces[] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    for (const ob::Face f : faces)
        for (const double eps : {1e-7, 1e-12}) {
            INFO("face " << static_cast<int>(f) << " eps " << eps);
            const Local l1{1.001, 0.0, 0.1, 0.1}, l2{1.002, 0.0, 0.12, 0.09};
            const auto at = [&](double un, double sgn) {
                const Local s0{1.0, un, sgn * 0.1, sgn * 0.1};
                const Local s1{l1.rho, un, sgn * l1.ut1, sgn * l1.ut2}, s2{l2.rho, un, sgn * l2.ut1, sgn * l2.ut2};
                return ob::target(f, k1, kt, rho_inf, to_global(f, s0), to_global(f, s1), to_global(f, s2));
            };
            const ob::Frame fr = ob::frame(f);
            const ob::State z = at(0.0, 1.0), p = at(eps, 1.0), m = at(-eps, 1.0);
            for (const int a : {fr.t1, fr.t2}) {
                CHECK(std::fabs(p.u[a] - z.u[a]) < 1e-6);
                CHECK(std::fabs(m.u[a] - z.u[a]) < 1e-6);
            }
            CHECK(std::fabs((1.0 - kt) * 0.1 - z.u[fr.t1]) > 5e-3);
            const ob::State pm = at(-eps, -1.0), pe = at(eps, -1.0);
            for (const int a : {fr.t1, fr.t2}) {
                CHECK(std::fabs(p.u[a] + pe.u[a]) <= 1e-14);
                CHECK(std::fabs(p.u[a] + pm.u[a]) <= 1e-14 + 50.0 * eps);
            }
        }
}

namespace {

bool refused_open5(const ob::FaceParams& p, double default_length) {
    for (int which = 0; which < 2; ++which) {
        try {
            (void)(which == 0 ? ob::k1(p, default_length) : ob::kt(p, default_length));
        } catch (const turbolbm::Error& e) {
            if (e.kind() == turbolbm::ErrorKind::Configuration && std::string(e.what()).find("OPEN-5") != std::string::npos) return true;
        }
    }
    return false;
}

}

TEST_CASE("parameters: K1 = sigma (1 - M^2) c_s / L, defaults, and the refusals naming its requirement code") {
    ob::FaceParams p;
    p.sigma = 0.4;
    p.length = 200.0;
    p.mach = 0.0;
    CHECK(std::fabs(ob::k1(p, 100.0) - 0.4 * std::sqrt(1.0 / 3.0) / 200.0) <= 1e-15);
    CHECK(std::fabs(ob::kt(p, 100.0) - ob::k1(p, 100.0)) <= 1e-15);

    ob::FaceParams q;
    q.sigma = 0.25;
    q.mach = 0.38;
    CHECK(std::fabs(ob::k1(q, 150.0) - 0.25 * (1.0 - 0.38 * 0.38) * std::sqrt(1.0 / 3.0) / 150.0) <= 1e-15);
    q.length = 75.0;
    CHECK(std::fabs(ob::k1(q, 150.0) - 0.25 * (1.0 - 0.38 * 0.38) * std::sqrt(1.0 / 3.0) / 75.0) <= 1e-15);

    ob::FaceParams t = p;
    t.tangential_rate = 0.002;
    CHECK(ob::kt(t, 100.0) == 0.002);
    CHECK(std::fabs(ob::k1(t, 100.0) - 0.4 * std::sqrt(1.0 / 3.0) / 200.0) <= 1e-15);

    {
        ob::FaceParams e;
        e.sigma = 0.0;
        CHECK_NOTHROW((void)ob::k1(e, 10.0));
        e.tangential_rate = 0.0;
        CHECK_NOTHROW((void)ob::kt(e, 10.0));
        e.tangential_rate = 1.0;
        CHECK_NOTHROW((void)ob::kt(e, 10.0));
        ob::FaceParams m;
        m.mach = 0.999;
        CHECK_NOTHROW((void)ob::k1(m, 10.0));
    }

    struct Bad {
        const char* what;
        ob::FaceParams p;
    };
    std::vector<Bad> bad;
    const auto with = [](auto&& edit) {
        ob::FaceParams f;
        edit(f);
        return f;
    };
    bad.push_back({"sigma < 0", with([](ob::FaceParams& f) { f.sigma = -0.1; })});
    bad.push_back({"length = 0", with([](ob::FaceParams& f) { f.length = 0.0; })});
    bad.push_back({"length < 0", with([](ob::FaceParams& f) { f.length = -5.0; })});
    bad.push_back({"mach < 0", with([](ob::FaceParams& f) { f.mach = -0.1; })});
    bad.push_back({"mach = 1", with([](ob::FaceParams& f) { f.mach = 1.0; })});
    bad.push_back({"mach > 1", with([](ob::FaceParams& f) { f.mach = 1.5; })});
    bad.push_back({"density = 0", with([](ob::FaceParams& f) { f.density = 0.0; })});
    bad.push_back({"density < 0", with([](ob::FaceParams& f) { f.density = -1.0; })});
    bad.push_back({"tangential_rate < 0", with([](ob::FaceParams& f) { f.tangential_rate = -0.1; })});
    bad.push_back({"tangential_rate > 1", with([](ob::FaceParams& f) { f.tangential_rate = 1.1; })});
    bad.push_back({"K1 > 1", with([](ob::FaceParams& f) { f.sigma = 10.0; f.length = 1.0; })});
    bad.push_back({"sigma not finite", with([](ob::FaceParams& f) { f.sigma = std::numeric_limits<double>::quiet_NaN(); })});
    for (const Bad& b : bad) {
        INFO(b.what);
        CHECK_MESSAGE(refused_open5(b.p, 100.0), "no configuration error naming OPEN-5 from k1() or kt()");
    }
    CHECK_MESSAGE(refused_open5(ob::FaceParams{}, 0.0), "default length 0 and no length given");
}
