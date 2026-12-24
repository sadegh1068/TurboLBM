#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

const double kTau0 = 0.6;
const double kSigma = 0.4, kLength = 24.0;

int tidx(int a, int b) {
    if (a == b) return a;
    const int lo = std::min(a, b), hi = std::max(a, b);
    return lo == 0 ? (hi == 1 ? 3 : 4) : 5;
}

ob::State state_from(const Field& rho, const Field& u, std::array<std::uint32_t, 3> c) {
    ob::State s;
    s.rho = rho(0, c[0], c[1], c[2]);
    for (std::uint32_t a = 0; a < 3; ++a) s.u[a] = u(a, c[0], c[1], c[2]);
    return s;
}

ob::State state_from_moments(const Mom& m) {
    ob::State s;
    s.rho = m.rho;
    for (int a = 0; a < 3; ++a) s.u[a] = m.u[a];
    return s;
}

std::array<std::uint32_t, 3> inward(std::array<std::uint32_t, 3> c, const ob::Frame& fr, int m) {
    c[static_cast<std::size_t>(fr.axis)] = static_cast<std::uint32_t>(static_cast<int>(c[static_cast<std::size_t>(fr.axis)]) - m * fr.sign);
    return c;
}

void to_local(const ob::Frame& fr, const double g[3], double l[3]) {
    l[0] = fr.sign * g[fr.axis];
    l[1] = g[fr.t1];
    l[2] = g[fr.t2];
}

struct Expected {
    std::vector<double> pop;
    double tau_f = 0.0;
};

Expected expected_pops(const Raw& raw, const Field& rho, const Field& u, const std::array<std::uint32_t, 3>& shape, const Planes& planes, int f, std::array<std::uint32_t, 3> c, double tau0, double cs_les) {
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
    Expected e;
    e.tau_f = ob::tau_face(tau0, cs_les, S);
    double Pi[6];
    ob::pi_from_strain(b.rho, e.tau_f, S, Pi);
    e.pop.assign(static_cast<std::size_t>(raw.lat->q), 0.0);
    ob::reconstruct(*raw.lat, b, Pi, e.pop.data());
    return e;
}

}

TEST_CASE("device against host twin: targets and rebuilt populations of every face cell after one step (C_S = 0 and C_S = 0.5)") {
    for (const double cs_les : {0.0, 0.5}) {
        INFO("C_S = " << cs_les);
        Box b;
        b.shape = {24, 16, 8};
        b.tau0 = kTau0;
        b.smagorinsky = cs_les;
        b.faces = twin_jet_faces(open_face(kSigma, kLength));
        b.rho = kWavesRho;
        b.u = kWavesU;
        ol::Simulation sim = make(b);
        const Field rho0 = read_field(sim, "rho"), u0 = read_field(sim, "u");
        sim.run(1);
        const Field rho1 = read_field(sim, "rho"), u1 = read_field(sim, "u");
        const Raw raw = read_raw(sim, "f32");
        REQUIRE(raw.step == 1u);
        const Planes planes = planes_of(b.faces);

        ob::FaceParams p;
        p.sigma = kSigma;
        p.length = kLength;
        const double k1 = ob::k1(p, kLength), kt = ob::kt(p, kLength);

        double worst_target = 0.0, worst_pop = 0.0, worst_pop_tau0 = 0.0, strain_max = 0.0;
        std::size_t face_cells = 0;
        for (std::uint32_t k = 0; k < b.shape[2]; ++k)
            for (std::uint32_t j = 0; j < b.shape[1]; ++j)
                for (std::uint32_t i = 0; i < b.shape[0]; ++i) {
                    const std::array<std::uint32_t, 3> c{i, j, k};
                    const std::vector<int> fs = faces_of_cell(planes, b.shape, c);
                    if (fs.size() != 1u) continue;
                    const int f = fs[0];
                    ++face_cells;
                    const ob::Frame fr = ob::frame(kFace[f]);
                    const ob::State t = ob::target(kFace[f], k1, kt, 1.0, state_from(rho0, u0, c), state_from(rho0, u0, inward(c, fr, 1)), state_from(rho0, u0, inward(c, fr, 2)));
                    worst_target = std::max(worst_target, std::fabs(t.rho - rho1(0, i, j, k)));
                    for (std::uint32_t a = 0; a < 3; ++a) worst_target = std::max(worst_target, std::fabs(t.u[a] - u1(a, i, j, k)));
                    const Expected e = expected_pops(raw, rho1, u1, b.shape, planes, f, c, kTau0, cs_les);
                    const Expected e0 = expected_pops(raw, rho1, u1, b.shape, planes, f, c, kTau0, 0.0);
                    const std::uint64_t n = cell_index(b.shape, i, j, k);
                    for (int q = 0; q < raw.lat->q; ++q) {
                        worst_pop = std::max(worst_pop, std::fabs(e.pop[static_cast<std::size_t>(q)] - raw.in(q, n)));
                        worst_pop_tau0 = std::max(worst_pop_tau0, std::fabs(e0.pop[static_cast<std::size_t>(q)] - raw.in(q, n)));
                    }
                    strain_max = std::max(strain_max, e.tau_f - kTau0);
                }
        MESSAGE("C_S " << cs_les << ": " << face_cells << " face cells; largest target difference " << worst_target << ", largest population difference " << worst_pop
                       << ", with tau_0 in place of tau_face " << worst_pop_tau0 << ", largest tau_f - tau_0 " << strain_max);
        CHECK(face_cells == 2u * 8u * (16u - 2u) + 2u * 8u * (24u - 2u));
        CHECK_MESSAGE(worst_target <= 2e-6, "(a) rho, u at the face cells against open_bc::target: " << worst_target);
        CHECK_MESSAGE(worst_pop <= 2e-6, "(b) incoming populations against open_bc::reconstruct: " << worst_pop);
        if (cs_les > 0.0) {
            CHECK_MESSAGE(worst_pop_tau0 > 2e-5, "negative control: with tau_0 in place of tau_face the comparison must exceed 2e-5, it is " << worst_pop_tau0);
            CHECK_MESSAGE(strain_max > 0.01, "the Smagorinsky part of tau_f is too small to be seen (" << strain_max << "): the row does not test OPEN-7");
        }
    }
}

TEST_SUITE_END();
