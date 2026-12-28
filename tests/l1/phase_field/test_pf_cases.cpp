#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../../l0/phase_field/pf_ref.hpp"
#include "model/lattice/lattice.hpp"
#include "pf_rig.hpp"

using namespace turbolbm_m91;

namespace {

constexpr std::uint32_t kRows = 64;

Setup channel_setup(bool d3) {
    Setup s;
    s.d3 = d3;
    s.box = d3 ? std::array<std::uint32_t, 3>{4, 4, kRows + 2} : std::array<std::uint32_t, 3>{4, kRows + 2, 1};
    return s;
}

std::uint32_t row_of(const Setup& s, std::size_t n) {
    return s.d3 ? static_cast<std::uint32_t>(n / (static_cast<std::size_t>(s.box[0]) * s.box[1])) : static_cast<std::uint32_t>((n / s.box[0]) % s.box[1]);
}

State channel_state(const Setup& s, double y0) {
    State st(s);
    for (std::size_t n = 0; n < cells_of(s); ++n) {
        const std::uint32_t r = row_of(s, n);
        if (r == 0 || r == kRows + 1) {
            st.wall[n] = 1;
            continue;
        }
        st.phi[n] = static_cast<float>(tanh_phi(-((r - 0.5) - y0), s.xi));
    }
    return st;
}

State drop_state(const Setup& s, double cx, double cy, double R, std::uint32_t wall_rows = 0) {
    State st(s);
    for (std::uint32_t y = 0; y < s.box[1]; ++y)
        for (std::uint32_t x = 0; x < s.box[0]; ++x) {
            const std::size_t n = index_of(s, x, y, 0);
            if (y < wall_rows) {
                st.wall[n] = 1;
                continue;
            }
            const double d = std::hypot(x - cx, y - cy) - R;
            st.phi[n] = static_cast<float>(tanh_phi(d, s.xi));
        }
    return st;
}

double max_abs(const std::vector<float>& v) {
    double m = 0.0;
    for (const float x : v) m = std::max(m, std::fabs(static_cast<double>(x)));
    return m;
}

double max_speed(const std::vector<float>& u, std::size_t cells, int dim) {
    double m = 0.0;
    for (std::size_t n = 0; n < cells; ++n) {
        double s = 0.0;
        for (int a = 0; a < dim; ++a) s += static_cast<double>(u[static_cast<std::size_t>(a) * cells + n]) * u[static_cast<std::size_t>(a) * cells + n];
        m = std::max(m, std::sqrt(s));
    }
    return m;
}

struct T1Result {
    double phi_err = 0.0, u_max = 0.0;
};

T1Result run_t1(bool d3, double ratio, bool fault, std::uint64_t steps, turbolbm_m08::Csv* csv, double tag) {
    Setup s = channel_setup(d3);
    s.rho_heavy = 1.0;
    s.rho_light = 1.0 / ratio;
    if (fault) s.faults = {"pf_no_phase_source"};
    Sim sim(s);
    const State st = channel_state(s, 32.0);
    sim.load(st);
    sim.drv.run(steps);
    const std::vector<float> phi = sim.read("phi");
    const std::vector<float> u = sim.read("u");
    T1Result r;
    for (std::size_t n = 0; n < cells_of(s); ++n) {
        if (st.wall[n]) continue;
        const std::uint32_t row = row_of(s, n);
        const double ref = tanh_phi(-((row - 0.5) - 32.0), s.xi);
        r.phi_err = std::max(r.phi_err, std::fabs(phi[n] - ref));
        if (csv && n % s.box[0] == 0 && (!d3 || (n / s.box[0]) % s.box[1] == 0)) csv->row({tag, row - 0.5, static_cast<double>(phi[n]), ref});
    }
    r.u_max = max_speed(u, cells_of(s), d3 ? 3 : 2);
    return r;
}

}

TEST_CASE("PF T1 flat interface: the tanh profile is kept and the fluid stays at rest (D2Q9 and D3Q19, rho* 1 and 10); without F^phi the profile diffuses") {
    turbolbm_m08::Csv csv({"case", "y", "phi", "phi_tanh"});
    const std::uint64_t steps = 20000;
    int c = 0;
    for (const bool d3 : {false, true})
        for (const double ratio : {1.0, 10.0}) {
            const T1Result r = run_t1(d3, ratio, false, steps, &csv, c++);
            MESSAGE(std::string(d3 ? "D3Q19" : "D2Q9") << " rho* " << ratio << ": max|phi - phi_tanh| = " << r.phi_err << ", max|u| = " << r.u_max);
            CHECK(r.phi_err < 1e-2);
            CHECK(r.u_max < 1e-6);
        }
    const T1Result ctrl = run_t1(false, 1.0, true, steps, &csv, c++);
    MESSAGE("control (no F^phi), D2Q9 rho* 1: max|phi - phi_tanh| = " << ctrl.phi_err);
    CHECK(ctrl.phi_err > 1e-2);
    csv.write(out_dir() / "t1_profiles.csv");
}

namespace {

struct T2Result {
    double first = 0.0, rel_change = 0.0;
};

T2Result run_t2(bool wall, bool fault, turbolbm_m08::Csv& csv, double tag) {
    Setup s;
    s.box = {128, 128, 1};
    s.rho_heavy = 1.0;
    s.rho_light = 0.1;
    if (fault) s.faults = {"pf_rest_source"};
    Sim sim(s);
    const State st = wall ? drop_state(s, 64.0, 2.0 + 12.0, 24.0, 2) : drop_state(s, 64.0, 64.0, 24.0);
    sim.load(st);
    T2Result r;
    r.first = exact_phi_sum(sim.read("phi"), st);
    double last = r.first;
    for (int k = 1; k <= 20; ++k) {
        sim.drv.run(1000);
        last = exact_phi_sum(sim.read("phi"), st);
        csv.row({tag, 1000.0 * k, (last - r.first) / r.first});
    }
    r.rel_change = std::fabs(last - r.first) / r.first;
    return r;
}

}

TEST_CASE("PF T2 the exact sum of phi is conserved (free drop and a drop at a wall); a source with a non-zero sum is detected") {
    turbolbm_m08::Csv csv({"case", "step", "rel_change"});
    const T2Result free_drop = run_t2(false, false, csv, 0);
    const T2Result wall_drop = run_t2(true, false, csv, 1);
    MESSAGE("relative change of sum phi over 20000 steps: free drop " << free_drop.rel_change << ", drop at a wall " << wall_drop.rel_change);
    CHECK(free_drop.rel_change < 1e-6);
    CHECK(wall_drop.rel_change < 1e-6);
    const T2Result ctrl = run_t2(false, true, csv, 2);
    MESSAGE("control (source added to the rest population): " << ctrl.rel_change);
    CHECK_FALSE(ctrl.rel_change < 1e-6);
    csv.write(out_dir() / "t2_mass.csv");
}

double discrete_sigma_factor(double xi) {
    double s = 0.0;
    for (int n = -60; n <= 60; ++n) {
        const double d = 0.5 * (tanh_phi(n + 1.0, xi) - tanh_phi(n - 1.0, xi));
        s += d * d;
    }
    return 1.5 * xi * s;
}

TEST_CASE("PF T3 static drop D2Q9 (xi = 5): Delta p R = sigma_eff within 3 % for R = 16, 24, 32 and rho* = 1, 10 (sigma_eff of the discrete profile); slope of Delta p against 1/R within 3 % of sigma_eff") {
    turbolbm_m08::Csv csv({"ratio", "R", "dp", "dp_R_over_sigma", "u_spurious", "R_measured"});
    turbolbm_m08::Csv cut({"ratio", "R", "x", "phi", "p"});
    for (const double ratio : {1.0, 10.0}) {
        double sxy = 0.0, sxx = 0.0;
        for (const double R : {16.0, 24.0, 32.0}) {
            Setup s;
            s.box = {128, 128, 1};
            s.rho_heavy = 1.0;
            s.rho_light = 1.0 / ratio;
            s.xi = 5.0;
            Sim sim(s);
            const State st = drop_state(s, 64.0, 64.0, R);
            sim.load(st);
            sim.drv.run(40000);
            const std::vector<float> phi = sim.read("phi"), p = sim.read("p"), u = sim.read("u");
            double pin = 0.0, pout = 0.0;
            std::size_t nin = 0, nout = 0;
            for (std::size_t n = 0; n < phi.size(); ++n) {
                if (phi[n] > 0.99f) {
                    pin += p[n];
                    ++nin;
                } else if (phi[n] < 0.01f) {
                    pout += p[n];
                    ++nout;
                }
            }
            REQUIRE(nin > 0);
            REQUIRE(nout > 0);
            const double dp = pin / static_cast<double>(nin) - pout / static_cast<double>(nout);
            const double us = max_speed(u, phi.size(), 2);
            double area = 0.0;
            for (const float v : phi) area += v;
            const double Rm = std::sqrt(area / 3.141592653589793);
            const double se = discrete_sigma_factor(s.xi) * s.sigma;
            MESSAGE("rho* " << ratio << " R " << R << ": dp R / sigma = " << dp * R / s.sigma << ", dp R / sigma_eff = " << dp * R / se << " (sigma_eff / sigma " << se / s.sigma << "), spurious max|u| = " << us << ", measured radius " << Rm << " (dp R_measured / sigma " << dp * Rm / s.sigma << ")");
            CHECK(std::fabs(dp * R / se - 1.0) < 0.03);
            csv.row({ratio, R, dp, dp * R / s.sigma, us, Rm});
            for (std::uint32_t x = 0; x < 128; ++x) {
                const std::size_t n = index_of(s, x, 64, 0);
                cut.row({ratio, R, static_cast<double>(x), static_cast<double>(phi[n]), static_cast<double>(p[n])});
            }
            sxy += dp / R;
            sxx += 1.0 / (R * R);
        }
        const double slope = sxy / sxx;
        MESSAGE("rho* " << ratio << ": slope of dp against 1/R = " << slope << " (sigma 1e-3)");
        CHECK(std::fabs(slope / (discrete_sigma_factor(5.0) * 1e-3) - 1.0) < 0.03);
    }
    csv.write(out_dir() / "t3_laplace.csv");
    cut.write(out_dir() / "t3_cuts.csv");
}

TEST_CASE("PF T5 the rest state is exactly zero and stays zero; (b) a uniform heavy state is invariant") {
    for (const bool d3 : {false, true}) {
        Setup s = channel_setup(d3);
        s.rho_light = 0.1;
        Sim rest(s);
        State st = channel_state(s, 32.0);
        std::fill(st.phi.begin(), st.phi.end(), 0.0f);
        rest.load(st);
        rest.drv.run(50);
        for (const char* set : {"h", "f"}) {
            const std::vector<float> pop = rest.drv.incoming(set);
            std::size_t nonzero = 0;
            for (const float v : pop) nonzero += turbolbm_m09b::bits_of(v) != 0u ? 1u : 0u;
            CHECK_MESSAGE(nonzero == 0, std::string(d3 ? "D3Q19" : "D2Q9") << " set " << set << ": " << nonzero << " populations are not +0");
        }
        CHECK(max_abs(rest.read("phi")) == 0.0);
        CHECK(max_abs(rest.read("p")) == 0.0);
        CHECK(max_abs(rest.read("u")) == 0.0);

        Sim heavy(s);
        State hs = channel_state(s, 32.0);
        for (std::size_t n = 0; n < hs.phi.size(); ++n) hs.phi[n] = hs.wall[n] ? 0.0f : 1.0f;
        heavy.load(hs);
        heavy.drv.run(50);
        const std::vector<float> phi = heavy.read("phi");
        double dev = 0.0;
        for (std::size_t n = 0; n < phi.size(); ++n)
            if (!hs.wall[n]) dev = std::max(dev, std::fabs(phi[n] - 1.0));
        MESSAGE(std::string(d3 ? "D3Q19" : "D2Q9") << " uniform heavy: max|phi - 1| = " << dev << ", max|u| = " << max_abs(heavy.read("u")) << ", max|p| = " << max_abs(heavy.read("p")));
        CHECK(dev < 1e-6);
        CHECK(max_abs(heavy.read("u")) < 1e-7);
        CHECK(max_abs(heavy.read("p")) < 1e-7);
    }
}

namespace {

std::vector<double> poiseuille_reference(const std::vector<double>& phi_rows, const Setup& s, double g) {
    const std::size_t H = phi_rows.size();
    const auto phi_at = [&](double y) {
        const double t = y - 0.5;
        if (t <= 0.0) return phi_rows.front();
        if (t >= static_cast<double>(H - 1)) return phi_rows.back();
        const std::size_t i = static_cast<std::size_t>(t);
        const double f = t - static_cast<double>(i);
        return (1.0 - f) * phi_rows[i] + f * phi_rows[i + 1];
    };
    const std::size_t M = H * 100;
    const double dy = 1.0 / 100.0;
    std::vector<double> y(M + 1), rho(M + 1), mu(M + 1);
    for (std::size_t i = 0; i <= M; ++i) {
        y[i] = static_cast<double>(i) * dy;
        const double p = phi_at(y[i]);
        rho[i] = s.rho_light + p * (s.rho_heavy - s.rho_light);
        const double tau = 3.0 * s.nu_light + p * (3.0 * s.nu_heavy - 3.0 * s.nu_light);
        mu[i] = rho[i] * tau / 3.0;
    }
    std::vector<double> G(M + 1, 0.0), A(M + 1, 0.0), B(M + 1, 0.0);
    for (std::size_t i = 1; i <= M; ++i) {
        G[i] = G[i - 1] + 0.5 * dy * g * (rho[i - 1] + rho[i]);
        A[i] = A[i - 1] + 0.5 * dy * (1.0 / mu[i - 1] + 1.0 / mu[i]);
        B[i] = B[i - 1] + 0.5 * dy * (G[i - 1] / mu[i - 1] + G[i] / mu[i]);
    }
    const double C = B[M] / A[M];
    std::vector<double> out(H);
    for (std::size_t j = 0; j < H; ++j) {
        const std::size_t i = j * 100 + 50;
        out[j] = C * A[i] - B[i];
    }
    return out;
}

struct T6Result {
    double l2 = 0.0;
    std::uint64_t steps = 0;
    double last_change = 0.0;
};

T6Result run_t6(bool fault, turbolbm_m08::Csv& csv, double tag) {
    Setup s = channel_setup(false);
    s.rho_heavy = 1.0;
    s.rho_light = 0.1;
    s.nu_heavy = 1.0 / 6.0;
    s.nu_light = s.nu_heavy * 10.0 / 100.0;
    s.sigma = 0.0;
    s.gravity = {1e-6, 0.0, 0.0};
    if (fault) s.faults = {"pf_no_viscous_force"};
    Sim sim(s);
    const State st = channel_state(s, 32.0);
    sim.load(st);
    T6Result r;
    double prev = 0.0;
    const std::uint64_t cap = 400000;
    std::vector<float> u;
    while (r.steps < cap) {
        sim.drv.run(1000);
        r.steps += 1000;
        u = sim.read("u");
        double m = 0.0;
        for (std::size_t n = 0; n < cells_of(s); ++n) m = std::max(m, static_cast<double>(u[n]));
        r.last_change = prev > 0.0 ? std::fabs(m - prev) / m : 1.0;
        prev = m;
        if (r.last_change < 1e-6) break;
    }
    const std::vector<float> phi = sim.read("phi");
    std::vector<double> phi_rows(kRows), ux(kRows);
    for (std::uint32_t j = 0; j < kRows; ++j) {
        double sp = 0.0, su = 0.0;
        for (std::uint32_t x = 0; x < s.box[0]; ++x) {
            const std::size_t n = index_of(s, x, j + 1, 0);
            sp += phi[n];
            su += u[n];
        }
        phi_rows[j] = sp / s.box[0];
        ux[j] = su / s.box[0];
    }
    const std::vector<double> ref = poiseuille_reference(phi_rows, s, 1e-6);
    double num = 0.0, den = 0.0;
    for (std::uint32_t j = 0; j < kRows; ++j) {
        num += (ux[j] - ref[j]) * (ux[j] - ref[j]);
        den += ref[j] * ref[j];
        csv.row({tag, j + 0.5, ux[j], ref[j], phi_rows[j]});
    }
    r.l2 = std::sqrt(num / den);
    return r;
}

}

TEST_CASE("PF T6 layered Poiseuille flow (rho* 10, mu* 100, [Fa17] section IV A): ||du||_2 < 0.02 against the quadrature reference; without F_mu the error exceeds it") {
    turbolbm_m08::Csv csv({"case", "y", "ux", "ux_ref", "phi"});
    const T6Result r = run_t6(false, csv, 0);
    MESSAGE("T6: ||du||_2 = " << r.l2 << " after " << r.steps << " steps (last relative change of max u_x over 1000 steps " << r.last_change << ")");
    CHECK(r.l2 < 0.02);
    const T6Result ctrl = run_t6(true, csv, 1);
    MESSAGE("control (no F_mu): ||du||_2 = " << ctrl.l2 << " after " << ctrl.steps << " steps");
    CHECK(ctrl.l2 > 0.02);
    csv.write(out_dir() / "t6_poiseuille.csv");
}

TEST_CASE("PF device step equals the host twin pf_ref bit for bit: D3Q19 drop, rho* 10, tau(phi) with nu_light != nu_heavy, surface tension and gravity, one step after three") {
    Setup s;
    s.d3 = true;
    s.box = {12, 12, 12};
    s.rho_light = 0.1;
    s.nu_light = 0.05;
    s.nu_heavy = 0.1;
    s.sigma = 1e-2;
    s.gravity = {0.0, -1e-5, 0.0};
    Sim sim(s);
    State st(s);
    for (std::uint32_t z = 0; z < 12; ++z)
        for (std::uint32_t y = 0; y < 12; ++y)
            for (std::uint32_t x = 0; x < 12; ++x)
                st.phi[index_of(s, x, y, z)] = static_cast<float>(tanh_phi(std::sqrt((x - 5.6) * (x - 5.6) + (y - 6.2) * (y - 6.2) + (z - 5.9) * (z - 5.9)) - 3.5, s.xi));
    sim.load(st);
    sim.drv.run(3);
    const std::vector<float> phi = sim.read("phi"), hin = sim.drv.incoming("h"), gin = sim.drv.incoming("f");
    sim.drv.run(1);
    const std::vector<float> hout = sim.drv.outgoing("h"), gout = sim.drv.outgoing("f");
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    const std::size_t N = cells_of(s), Q = static_cast<std::size_t>(L.q);
    REQUIRE(hin.size() == Q * N);
    REQUIRE(gout.size() == Q * N);
    turbolbm_pf::Params P;
    P.rho_light = s.rho_light;
    P.rho_heavy = s.rho_heavy;
    P.nu_light = s.nu_light;
    P.nu_heavy = s.nu_heavy;
    P.sigma = s.sigma;
    P.xi = s.xi;
    P.mobility = s.mobility;
    P.gravity = s.gravity;
    double dh = 0.0, dg = 0.0, mh = 0.0, mg = 0.0, Fmax = 0.0;
    std::size_t bits = 0;
    for (std::uint32_t z = 0; z < 12; ++z)
        for (std::uint32_t y = 0; y < 12; ++y)
            for (std::uint32_t x = 0; x < 12; ++x) {
                const std::size_t n = index_of(s, x, y, z);
                turbolbm_pf::Cell<float> c;
                c.phi = phi[n];
                c.h.resize(Q);
                c.g.resize(Q);
                c.phi_nb.resize(Q);
                for (std::size_t k = 0; k < Q; ++k) {
                    c.h[k] = hin[k * N + n];
                    c.g[k] = gin[k * N + n];
                    const auto wrap = [](std::uint32_t a, int d) { return static_cast<std::uint32_t>((static_cast<int>(a) + d + 12) % 12); };
                    c.phi_nb[k] = phi[index_of(s, wrap(x, L.c[k][0]), wrap(y, L.c[k][1]), wrap(z, L.c[k][2]))];
                }
                const turbolbm_pf::Result<float> r = turbolbm_pf::update(L, P, c);
                Fmax = std::max(Fmax, static_cast<double>(std::fabs(r.F[0]) + std::fabs(r.F[1]) + std::fabs(r.F[2])));
                for (std::size_t k = 0; k < Q; ++k) {
                    const float a = hout[k * N + n], b = gout[k * N + n];
                    dh = std::max(dh, static_cast<double>(std::fabs(a - r.h[k])));
                    dg = std::max(dg, static_cast<double>(std::fabs(b - r.g[k])));
                    mh = std::max(mh, static_cast<double>(std::fabs(a)));
                    mg = std::max(mg, static_cast<double>(std::fabs(b)));
                    bits += (std::memcmp(&a, &r.h[k], sizeof a) != 0) + (std::memcmp(&b, &r.g[k], sizeof b) != 0);
                }
            }
    MESSAGE("device vs twin, D3Q19 one step: max|dh| / max|h| = " << dh / mh << ", max|dg| / max|g| = " << dg / mg << ", values not bit-identical " << bits << " of " << 2 * Q * N << ", max|F| " << Fmax);
    CHECK(Fmax > 1e-6);
    CHECK(bits == 0);
}
