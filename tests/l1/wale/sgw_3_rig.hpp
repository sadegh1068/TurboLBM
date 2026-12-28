#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "jet_box.hpp"
#include "sgw_2_rig.hpp"

namespace turbolbm_sgw3 {

namespace ob = turbolbm::model::open_bc;
using namespace turbolbm_sgw2;
using turbolbm_obc2::cell_index;
using turbolbm_obc2::faces_of_cell;
using turbolbm_obc2::kFace;
using turbolbm_obc2::Mom;
using turbolbm_obc2::moments_in;
using turbolbm_obc2::Planes;
using turbolbm_obc2::planes_of;

inline int tidx(int a, int b) {
    if (a == b) return a;
    const int lo = std::min(a, b), hi = std::max(a, b);
    return lo == 0 ? (hi == 1 ? 3 : 4) : 5;
}

inline ob::State state_from(const Field& rho, const Field& u, std::array<std::uint32_t, 3> c) {
    ob::State s;
    s.rho = rho(0, c[0], c[1], c[2]);
    for (std::uint32_t a = 0; a < 3; ++a) s.u[a] = u(a, c[0], c[1], c[2]);
    return s;
}

inline ob::State state_from_moments(const Mom& m) {
    ob::State s;
    s.rho = m.rho;
    for (int a = 0; a < 3; ++a) s.u[a] = m.u[a];
    return s;
}

inline std::array<std::uint32_t, 3> inward(std::array<std::uint32_t, 3> c, const ob::Frame& fr, int m) {
    c[static_cast<std::size_t>(fr.axis)] = static_cast<std::uint32_t>(static_cast<int>(c[static_cast<std::size_t>(fr.axis)]) - m * fr.sign);
    return c;
}

inline void to_local(const ob::Frame& fr, const double g[3], double l[3]) {
    l[0] = fr.sign * g[fr.axis];
    l[1] = g[fr.t1];
    l[2] = g[fr.t2];
}

inline std::vector<double> expected_pops(const Raw& raw, const Field& rho, const Field& u, const std::array<std::uint32_t, 3>& shape, const Planes& planes, int f, std::array<std::uint32_t, 3> c, double tau_f) {
    const ob::Frame fr = ob::frame(kFace[f]);
    const ob::State b = state_from(rho, u, c);
    const ob::State l1 = state_from_moments(moments_in(raw, cell_index(shape, inward(c, fr, 1)[0], inward(c, fr, 1)[1], inward(c, fr, 1)[2])));
    const ob::State l2 = state_from_moments(moments_in(raw, cell_index(shape, inward(c, fr, 2)[0], inward(c, fr, 2)[1], inward(c, fr, 2)[2])));
    double bl[3], l1l[3], l2l[3];
    to_local(fr, b.u, bl);
    to_local(fr, l1.u, l1l);
    to_local(fr, l2.u, l2l);
    const int tax[2] = {fr.t1, fr.t2};
    const auto D = [&](int ta, int comp) {
        const int axis = tax[ta];
        const std::uint32_t E = shape[static_cast<std::size_t>(axis)];
        if (E == 1u) return 0.0;
        const auto q = [&](int off) {
            std::array<std::uint32_t, 3> p = c;
            p[static_cast<std::size_t>(axis)] = static_cast<std::uint32_t>((static_cast<int>(p[static_cast<std::size_t>(axis)]) + off + static_cast<int>(E)) % static_cast<int>(E));
            double v[3], l[3];
            const ob::State s = state_from(rho, u, p);
            for (int a = 0; a < 3; ++a) v[a] = s.u[a];
            to_local(fr, v, l);
            return l[comp];
        };
        const std::uint32_t x = c[static_cast<std::size_t>(axis)];
        if (!planes.open(axis)) return 0.5 * (q(+1) - q(-1));
        if (x == 1u) return 0.5 * (-3.0 * q(0) + 4.0 * q(+1) - q(+2));
        if (x == E - 2u) return 0.5 * (3.0 * q(0) - 4.0 * q(-1) + q(-2));
        return 0.5 * (q(+1) - q(-1));
    };
    double SL[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    SL[0][0] = ob::dn(bl[0], l1l[0], l2l[0]);
    SL[1][1] = D(0, 1);
    SL[2][2] = D(1, 2);
    SL[0][1] = SL[1][0] = 0.5 * (ob::dn(bl[1], l1l[1], l2l[1]) + D(0, 0));
    SL[0][2] = SL[2][0] = 0.5 * (ob::dn(bl[2], l1l[2], l2l[2]) + D(1, 0));
    SL[1][2] = SL[2][1] = 0.5 * (D(0, 2) + D(1, 1));
    const int ax[3] = {fr.axis, fr.t1, fr.t2};
    const double sg[3] = {static_cast<double>(fr.sign), 1.0, 1.0};
    double SG[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int L = 0; L < 3; ++L)
        for (int M = 0; M < 3; ++M) SG[ax[L]][ax[M]] += sg[L] * sg[M] * SL[L][M];
    double S[6];
    for (int a = 0; a < 3; ++a)
        for (int bb = a; bb < 3; ++bb) S[tidx(a, bb)] = SG[a][bb];
    double Pi[6];
    ob::pi_from_strain(b.rho, tau_f, S, Pi);
    std::vector<double> pop(static_cast<std::size_t>(raw.lat->q), 0.0);
    ob::reconstruct(*raw.lat, b, Pi, pop.data());
    return pop;
}

inline Setup twin_jet_like_box(bool wale) {
    Setup s;
    s.shape = {24, 16, 8};
    s.tau0 = 0.6;
    s.wale = wale ? std::optional<double>(0.5) : std::nullopt;
    s.faces = turbolbm_obc2::twin_jet_faces(turbolbm_obc2::open_face(0.4, 24.0));
    s.rho = turbolbm_obc2::kWavesRho;
    s.u = turbolbm_obc2::kWavesU;
    return s;
}

}
