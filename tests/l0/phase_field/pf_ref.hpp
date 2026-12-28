#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "model/lattice/lattice.hpp"

namespace turbolbm_pf {

struct Params {
    double rho_light = 1.0, rho_heavy = 1.0, nu_light = 0.1, nu_heavy = 0.1, sigma = 0.0, xi = 4.0, mobility = 0.02;
    std::array<double, 3> gravity{0.0, 0.0, 0.0};
};

template <class T>
struct Cell {
    std::vector<T> h, g;
    std::vector<T> phi_nb;
    T phi = 0;
};

template <class T>
struct Result {
    T phi = 0, lap = 0, p = 0, rho = 0, omega = 0, omega_phi = 0;
    std::array<T, 3> grad{}, j{}, F{}, u{};
    std::vector<T> h_eq, g_eq, h, g;
};

template <class T>
Result<T> update(const turbolbm::Lattice& L, const Params& P, const Cell<T>& c, bool no_mu = false) {
    const int Q = L.q, D = L.dim;
    const auto W = [&](int k) { return static_cast<T>(L.w[static_cast<std::size_t>(k)]); };
    const auto C = [&](int k, int a) { return static_cast<T>(L.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]); };
    const T third = T(1) / T(3);
    Result<T> r;
    r.phi = c.phi;
    T s[3] = {0, 0, 0}, sl = 0;
    for (int k = 1; k < Q; ++k) {
        const T pk = c.phi_nb[static_cast<std::size_t>(k)];
        const T wp = W(k) * pk;
        for (int a = 0; a < 3; ++a) s[a] = s[a] + C(k, a) * wp;
        sl = sl + W(k) * (pk - r.phi);
    }
    for (int a = 0; a < 3; ++a) r.grad[static_cast<std::size_t>(a)] = T(3) * s[a];
    r.lap = T(6) * sl;
    T sum = c.g[0];
    for (int k = 1; k < Q; ++k) sum = sum + c.g[static_cast<std::size_t>(k)];
    r.p = sum;
    for (int a = 0; a < 3; ++a) {
        T ja = 0;
        for (int k = 1; k < Q; ++k) ja = ja + C(k, a) * c.g[static_cast<std::size_t>(k)];
        r.j[static_cast<std::size_t>(a)] = ja;
    }
    const T rl = static_cast<T>(P.rho_light), rh = static_cast<T>(P.rho_heavy);
    r.rho = rl + r.phi * (rh - rl);
    const T phi = r.phi, drho = rh - rl, sigma = static_cast<T>(P.sigma), xi = static_cast<T>(P.xi);
    const T mu = (T(48) * sigma / xi) * phi * (phi - T(1)) * (phi - T(0.5)) - (T(1.5) * sigma * xi) * r.lap;
    T Fa[3], up[3];
    for (int a = 0; a < 3; ++a) Fa[a] = (mu * r.grad[static_cast<std::size_t>(a)] + r.rho * static_cast<T>(P.gravity[static_cast<std::size_t>(a)])) + (-r.p * third * drho * r.grad[static_cast<std::size_t>(a)]);
    for (int a = 0; a < 3; ++a) up[a] = r.j[static_cast<std::size_t>(a)] + Fa[a] / (T(2) * r.rho);
    const T nl3 = T(3) * static_cast<T>(P.nu_light), nh3 = T(3) * static_cast<T>(P.nu_heavy);
    const T tau = nl3 + phi * (nh3 - nl3);
    T N[3][3] = {};
    for (int k = 1; k < Q; ++k)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) N[a][b] = N[a][b] + C(k, a) * C(k, b) * c.g[static_cast<std::size_t>(k)];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) N[a][b] = N[a][b] - up[a] * up[b];
    for (int a = 0; a < D; ++a) N[a][a] = N[a][a] - r.p * third;
    const T om = T(1) / (tau + T(0.5));
    const T tr = (N[0][0] + N[1][1] + N[2][2]) / static_cast<T>(D);
    for (int a = 0; a < D; ++a) N[a][a] = N[a][a] - tr;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) N[a][b] = om * N[a][b];
    for (int a = 0; a < D; ++a) N[a][a] = N[a][a] + tr;
    for (int a = 0; a < 3; ++a) {
        const T Fmu = -tau * drho * ((N[a][0] * r.grad[0] + N[a][1] * r.grad[1]) + N[a][2] * r.grad[2]);
        r.F[static_cast<std::size_t>(a)] = T(0) + (no_mu ? Fa[a] : (Fa[a] + Fmu));
    }
    for (int a = 0; a < 3; ++a) r.u[static_cast<std::size_t>(a)] = r.j[static_cast<std::size_t>(a)] + r.F[static_cast<std::size_t>(a)] / (T(2) * r.rho);
    const T uu = r.u[0] * r.u[0] + r.u[1] * r.u[1] + r.u[2] * r.u[2];
    r.h_eq.resize(static_cast<std::size_t>(Q));
    r.g_eq.resize(static_cast<std::size_t>(Q));
    T rest = r.phi;
    for (int k = 0; k < Q; ++k) {
        const T cu = C(k, 0) * r.u[0] + C(k, 1) * r.u[1] + C(k, 2) * r.u[2];
        const T G = W(k) * ((T(3) * cu + T(4.5) * cu * cu) - T(1.5) * uu);
        r.g_eq[static_cast<std::size_t>(k)] = W(k) * r.p + G;
        if (k == 0) continue;
        r.h_eq[static_cast<std::size_t>(k)] = r.phi * (W(k) + G);
        rest = rest - r.h_eq[static_cast<std::size_t>(k)];
    }
    r.h_eq[0] = rest;
    r.omega_phi = T(1) / (T(3) * static_cast<T>(P.mobility) + T(0.5));
    r.omega = T(1) / ((nl3 + r.phi * (nh3 - nl3)) + T(0.5));
    const T g2 = r.grad[0] * r.grad[0] + r.grad[1] * r.grad[1] + r.grad[2] * r.grad[2];
    T n[3] = {0, 0, 0};
    if (g2 > static_cast<T>(1.0e-20f)) {
        const T inv = T(1) / std::sqrt(g2);
        for (int a = 0; a < 3; ++a) n[a] = r.grad[static_cast<std::size_t>(a)] * inv;
    }
    const T src = (T(1) - T(0.5) * r.omega_phi) * (T(4) * r.phi * (T(1) - r.phi) / xi);
    r.h.resize(static_cast<std::size_t>(Q));
    T dsum = 0;
    for (int k = 1; k < Q; ++k) {
        const T cn = C(k, 0) * n[0] + C(k, 1) * n[1] + C(k, 2) * n[2];
        const T hk = c.h[static_cast<std::size_t>(k)];
        r.h[static_cast<std::size_t>(k)] = (hk - r.omega_phi * (hk - r.h_eq[static_cast<std::size_t>(k)])) + src * (W(k) * cn);
        dsum = dsum + (hk - r.h[static_cast<std::size_t>(k)]);
    }
    r.h[0] = c.h[0] + dsum;
    T M[3][3] = {};
    for (int k = 0; k < Q; ++k) {
        const T d = c.g[static_cast<std::size_t>(k)] - r.g_eq[static_cast<std::size_t>(k)];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) M[a][b] = M[a][b] + C(k, a) * C(k, b) * d;
    }
    const T trm = (M[0][0] + M[1][1] + M[2][2]) / static_cast<T>(D);
    for (int a = 0; a < D; ++a) M[a][a] = M[a][a] - trm;
    const T keep = (T(1) - r.omega) * T(4.5);
    const T half = T(1.5) / r.rho;
    r.g.resize(static_cast<std::size_t>(Q));
    for (int k = 0; k < Q; ++k) {
        T cnc = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) cnc = cnc + C(k, a) * M[a][b] * C(k, b);
        const T cF = (C(k, 0) * r.F[0] + C(k, 1) * r.F[1]) + C(k, 2) * r.F[2];
        r.g[static_cast<std::size_t>(k)] = (r.g_eq[static_cast<std::size_t>(k)] + keep * (W(k) * cnc)) + half * (W(k) * cF);
    }
    return r;
}

}
