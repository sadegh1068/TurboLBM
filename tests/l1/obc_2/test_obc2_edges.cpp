#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

const double kCs = 0.57735026918962576;

const double kSigma[6] = {1.0, 1.5, 2.0, 2.5, 1.2, 1.8};
const double kLength = 8.0;
const double kRate[6] = {0.05, 0.02, 0.08, 0.03, 0.06, 0.04};
const double kDensity[6] = {1.0, 1.01, 0.99, 1.008, 0.992, 1.005};

Faces distinct_faces(int count) {
    Faces f;
    for (int i = 0; i < count; ++i) f.emplace_back(kFaceName[i], open_face(kSigma[i], kLength, 0.0, kDensity[i], kRate[i]));
    return f;
}

ob::State state_at(const Field& rho, const Field& u, std::array<std::uint32_t, 3> c) {
    ob::State s;
    s.rho = rho(0, c[0], c[1], c[2]);
    for (std::uint32_t a = 0; a < 3; ++a) s.u[a] = u(a, c[0], c[1], c[2]);
    return s;
}

double maxdiff(const ob::State& a, const ob::State& b) {
    double e = std::fabs(a.rho - b.rho);
    for (int k = 0; k < 3; ++k) e = std::max(e, std::fabs(a.u[k] - b.u[k]));
    return e;
}

double ulp16s(double g) {
    if (g == 0.0) return std::ldexp(1.0, -39);
    int e = 0;
    (void)std::frexp(std::fabs(g), &e);
    return std::max(std::ldexp(1.0, e - 11), std::ldexp(1.0, -39));
}

std::array<double, 2> moment_bound_f16s(const Raw& r, std::uint64_t n) {
    double er = 0.0, ej = 0.0;
    for (int k = 0; k < r.lat->q; ++k) {
        const double e = 2.0 * ulp16s(r.in(k, n));
        er += e;
        ej += e;
    }
    const Mom m = moments_in(r, n);
    double umax = 0.0;
    for (const double v : m.u) umax = std::max(umax, std::fabs(v));
    return {er, (ej + umax * er) / m.rho};
}

std::array<std::uint32_t, 3> layer(std::array<std::uint32_t, 3> c, int face, int m) {
    const std::size_t a = static_cast<std::size_t>(face / 2);
    c[a] = face % 2 == 0 ? c[a] + static_cast<std::uint32_t>(m) : c[a] - static_cast<std::uint32_t>(m);
    return c;
}

}

TEST_CASE("device against host twin: rho and u of every edge and corner cell after one step equal open_bc::edge_target of the device's own inputs (distinct face parameters; f32, f16s; edges and six faces)") {
    struct Row {
        const char* name;
        std::array<std::uint32_t, 3> shape;
        int faces;
        const char* rho;
        const char* u;
    };
    const Row rows[] = {{"24x16x8 twin-jet-like", {24, 16, 8}, 4, kWavesRho, kWavesU},
                        {"16^3 six faces", {16, 16, 16}, 6, "1 + 0.01*sin(2*pi*x/8)*cos(2*pi*y/8)*cos(2*pi*z/8)", "0.05 + 0.05*cos(2*pi*y/8), 0.05*sin(2*pi*x/8), 0.03*sin(2*pi*z/8)"}};
    for (const Row& row : rows)
        for (const char* storage : {"f32", "f16s"}) {
            INFO(std::string(row.name) << ", " << std::string(storage));
            const bool f16 = std::string(storage) == "f16s";
            Box b;
            b.shape = row.shape;
            b.storage = storage;
            b.faces = distinct_faces(row.faces);
            b.rho = row.rho;
            b.u = row.u;
            ol::Simulation sim = make(b);
            const Field rho0 = read_field(sim, "rho"), u0 = read_field(sim, "u");
            const Raw raw0 = read_raw(sim, storage);
            REQUIRE(raw0.step == 0u);
            sim.run(1);
            const Field rho1 = read_field(sim, "rho"), u1 = read_field(sim, "u");
            const Raw raw1 = read_raw(sim, storage);
            const Planes planes = planes_of(b.faces);
            double k1[6], kt[6];
            for (int f = 0; f < row.faces; ++f) {
                ob::FaceParams p;
                p.sigma = kSigma[f];
                p.length = kLength;
                p.density = kDensity[f];
                p.tangential_rate = kRate[f];
                k1[f] = ob::k1(p, kLength);
                kt[f] = ob::kt(p, kLength);
            }
            std::size_t edges = 0, corners = 0, bad = 0, bad_mom = 0;
            double worst_ratio = 0.0, worst_abs = 0.0, single_ratio = 0.0, shared_ratio = 0.0, single_abs = 0.0, shared_abs = 0.0, worst_mom = 0.0, neq = 0.0;
            std::vector<double> feq(static_cast<std::size_t>(raw1.lat->q));
            const double zero_pi[6] = {0, 0, 0, 0, 0, 0};
            for (std::uint32_t k = 0; k < b.shape[2]; ++k)
                for (std::uint32_t j = 0; j < b.shape[1]; ++j)
                    for (std::uint32_t i = 0; i < b.shape[0]; ++i) {
                        const std::array<std::uint32_t, 3> c{i, j, k};
                        const std::vector<int> fs = faces_of_cell(planes, b.shape, c);
                        if (fs.size() < 2u) continue;
                        (fs.size() == 2u ? edges : corners) += 1;
                        const int count = static_cast<int>(fs.size());
                        ob::Face F[3];
                        double K1[3], Kt[3], R[3], K1s[3], Kts[3], Rs[3];
                        ob::State s1[3], s2[3];
                        const ob::State s0 = state_at(rho0, u0, c);
                        double tol = 2e-6 * count;
                        for (int m = 0; m < count; ++m) {
                            const int f = fs[static_cast<std::size_t>(m)];
                            F[m] = kFace[f];
                            K1[m] = k1[f];
                            Kt[m] = kt[f];
                            R[m] = kDensity[f];
                            K1s[m] = k1[fs[0]];
                            Kts[m] = kt[fs[0]];
                            Rs[m] = kDensity[fs[0]];
                            const std::array<std::uint32_t, 3> c1 = layer(c, f, 1), c2 = layer(c, f, 2);
                            const std::uint64_t n1 = cell_index(b.shape, c1[0], c1[1], c1[2]), n2 = cell_index(b.shape, c2[0], c2[1], c2[2]);
                            const Mom m1 = moments_in(raw0, n1), m2 = moments_in(raw0, n2);
                            s1[m].rho = m1.rho;
                            s2[m].rho = m2.rho;
                            for (int a = 0; a < 3; ++a) {
                                s1[m].u[a] = m1.u[a];
                                s2[m].u[a] = m2.u[a];
                            }
                            if (f16) {
                                const std::array<double, 2> e1 = moment_bound_f16s(raw0, n1), e2 = moment_bound_f16s(raw0, n2);
                                const double dr = std::max(e1[0], e2[0]), du = std::max(e1[1], e2[1]);
                                const ob::Frame fr = ob::frame(F[m]);
                                const double un0 = std::fabs(s0.u[fr.axis]);
                                const double l5 = (un0 + kCs) * 2.5 * (kCs2 * dr + s0.rho * kCs * du);
                                tol += std::max({l5 / (2.0 * kCs2), l5 / (2.0 * s0.rho * kCs), un0 * 2.5 * du});
                            }
                        }
                        const ob::State twin = ob::edge_target(count, F, K1, Kt, R, s0, s1, s2);
                        const ob::State dev = state_at(rho1, u1, c);
                        const double err = maxdiff(twin, dev);
                        worst_abs = std::max(worst_abs, err);
                        worst_ratio = std::max(worst_ratio, err / tol);
                        if (err > tol) ++bad;
                        const double d_single = maxdiff(ob::target(F[0], K1[0], Kt[0], R[0], s0, s1[0], s2[0]), dev), d_shared = maxdiff(ob::edge_target(count, F, K1s, Kts, Rs, s0, s1, s2), dev);
                        single_ratio = std::max(single_ratio, d_single / tol);
                        shared_ratio = std::max(shared_ratio, d_shared / tol);
                        single_abs = std::max(single_abs, d_single);
                        shared_abs = std::max(shared_abs, d_shared);
                        const std::uint64_t n = cell_index(b.shape, i, j, k);
                        const Mom mm = moments_in(raw1, n);
                        double em = std::fabs(mm.rho - dev.rho);
                        for (int a = 0; a < 3; ++a) em = std::max(em, std::fabs(mm.u[a] - dev.u[a]));
                        const double tol_m = 2e-6 + (f16 ? 2.0 * moment_bound_f16s(raw1, n)[0] : 0.0);
                        worst_mom = std::max(worst_mom, em / tol_m);
                        if (em > tol_m) ++bad_mom;
                        ob::reconstruct(*raw1.lat, dev, zero_pi, feq.data());
                        for (int q = 0; q < raw1.lat->q; ++q) neq = std::max(neq, std::fabs(static_cast<double>(raw1.in(q, n)) - feq[static_cast<std::size_t>(q)]));
                    }
            MESSAGE(std::string(row.name) << ", " << std::string(storage) << ": " << edges << " edge and " << corners << " corner cells; largest |device - twin| " << worst_abs << ", largest ratio to the tolerance " << worst_ratio
                             << "; negative controls (ratio to the tolerance): first face alone " << single_ratio << ", shared parameters " << shared_ratio << "; moments of the rebuilt populations "
                             << worst_mom << " of their tolerance; largest |f - f_eq| " << neq);
            CHECK(edges == (row.faces == 6 ? 12u * 14u : 4u * 8u));
            CHECK(corners == (row.faces == 6 ? 8u : 0u));
            CHECK_MESSAGE(bad == 0u, bad << " edge or corner cells differ from open_bc::edge_target by more than the tolerance");
            const double margin = f16 ? 1.0 : 10.0;
            CHECK_MESSAGE(single_ratio > margin, "negative control: the first face alone must miss the device by more than " << margin << " tolerances");
            CHECK_MESSAGE(shared_ratio > margin, "negative control: shared face parameters must miss the device by more than " << margin << " tolerances");
            if (f16) {
                CHECK(single_abs > 10.0 * worst_abs);
                CHECK(shared_abs > 10.0 * worst_abs);
            }
            CHECK_MESSAGE(bad_mom == 0u, bad_mom << " edge or corner cells whose rebuilt populations do not carry the stored rho and u");
            if (!f16) CHECK_MESSAGE(neq > 1e-5, "the rebuilt populations are equilibrium populations (Pi dropped)");
        }
}

TEST_CASE("1-D limit on the device: a state varying only along x gives each edge cell the target of the x face cell next to it when the y faces have K1 = 0; with K1 > 0 on y it does not") {
    for (const double sigma_y : {0.0, 2.0}) {
        INFO("sigma on y = " << sigma_y);
        Box b;
        b.shape = {24, 16, 8};
        b.faces = {{"x-", open_face(2.0, 8.0)}, {"x+", open_face(2.0, 8.0)}, {"y-", open_face(sigma_y, 8.0)}, {"y+", open_face(sigma_y, 8.0)}};
        b.rho = "1 + 0.01*sin(2*pi*x/12)";
        b.u = "0.04 + 0.01*cos(2*pi*x/12), 0, 0.01*sin(2*pi*x/12)";
        ol::Simulation sim = make(b);
        const Field rho0 = read_field(sim, "rho");
        sim.run(1);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        double worst = 0.0, incr = 0.0;
        for (std::uint32_t k = 0; k < b.shape[2]; ++k)
            for (const std::uint32_t i : {0u, b.shape[0] - 1u})
                for (const std::uint32_t j : {0u, b.shape[1] - 1u}) {
                    const std::array<std::uint32_t, 3> e{i, j, k}, f{i, j == 0u ? 1u : b.shape[1] - 2u, k};
                    worst = std::max(worst, maxdiff(state_at(rho, u, e), state_at(rho, u, f)));
                    incr = std::max(incr, std::fabs(static_cast<double>(rho(0, i, j, k)) - rho0(0, i, j, k)));
                }
        MESSAGE("sigma_y " << sigma_y << ": largest |edge - x face cell| " << worst << ", largest density increment " << incr);
        CHECK(incr > 1e-4);
        if (sigma_y == 0.0) CHECK_MESSAGE(worst <= 1e-6, "1-D limit broken: " << worst);
        else CHECK_MESSAGE(worst > 1e-5, "with K1 > 0 on y the edge must add the y faces' own L1: " << worst);
    }
}

TEST_CASE("uniform outward flow is a fixed point at the edges and the corner whose open faces all take outflow (16^3, six faces, u = (0.05, 0.05, 0.05), 5 steps)") {
    Box b;
    b.shape = {16, 16, 16};
    b.faces = six_faces(open_face());
    b.u = "0.05, 0.05, 0.05";
    ol::Simulation sim = make(b);
    const Field rho0 = read_field(sim, "rho"), u0 = read_field(sim, "u");
    sim.run(5);
    const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
    const Planes planes = planes_of(b.faces);
    double edge = 0.0, face = 0.0;
    std::size_t cells = 0;
    for (std::uint32_t k = 8; k < 16; ++k)
        for (std::uint32_t j = 8; j < 16; ++j)
            for (std::uint32_t i = 8; i < 16; ++i) {
                const std::array<std::uint32_t, 3> c{i, j, k};
                const std::size_t nf = faces_of_cell(planes, b.shape, c).size();
                if (nf == 0u) continue;
                const double d = maxdiff(state_at(rho, u, c), state_at(rho0, u0, c));
                if (nf >= 2u) {
                    edge = std::max(edge, d);
                    ++cells;
                } else {
                    face = std::max(face, d);
                }
            }
    const double inflow_corner = maxdiff(state_at(rho, u, {0, 0, 0}), state_at(rho0, u0, {0, 0, 0}));
    MESSAGE(cells << " outflow edge and corner cells: largest change " << edge << " (face cells " << face << "); the inflow corner x-/y-/z- changes by " << inflow_corner);
    CHECK(cells == 3u * 7u + 1u);
    CHECK_MESSAGE(edge <= 1e-6, "uniform outward flow is not a fixed point at the edges: " << edge);
    CHECK_MESSAGE(inflow_corner > 1e-5, "negative control: the inflow corner must change (total pressure, tangential relaxation)");
}

TEST_CASE("rest state at rho_inf != 1 (six faces, 12 x 10 x 8, 200 steps): edge and corner cells deviate no more than the sum of the deviations of their faces") {
    for (const double r : {1.003, 0.987654321}) {
        INFO("rho_inf " << r);
        Box b;
        b.shape = {12, 10, 8};
        b.faces = six_faces(open_face(0.5, 20.0, 0.0, r));
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", r);
        b.rho = buf;
        ol::Simulation sim = make(b);
        const Field rho0 = read_field(sim, "rho");
        sim.run(200);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        const Planes planes = planes_of(b.faces);
        double dev[4] = {0, 0, 0, 0};
        for (std::uint32_t k = 0; k < b.shape[2]; ++k)
            for (std::uint32_t j = 0; j < b.shape[1]; ++j)
                for (std::uint32_t i = 0; i < b.shape[0]; ++i) {
                    const std::size_t nf = faces_of_cell(planes, b.shape, {i, j, k}).size();
                    double d = std::fabs(static_cast<double>(rho(0, i, j, k)) - rho0(0, i, j, k));
                    for (std::uint32_t a = 0; a < 3; ++a) d = std::max(d, std::fabs(static_cast<double>(u(a, i, j, k))));
                    dev[nf] = std::max(dev[nf], d);
                }
        MESSAGE("rho_inf " << r << ": largest deviation from rest, interior " << dev[0] << ", face " << dev[1] << ", edge " << dev[2] << ", corner " << dev[3]);
        const double ulp = 2.4e-7;
        CHECK_MESSAGE(dev[2] <= 2.0 * dev[1] + ulp, "edge cells deviate more than two face updates");
        CHECK_MESSAGE(dev[3] <= 3.0 * dev[1] + ulp, "corner cells deviate more than three face updates");
    }
}

TEST_CASE("stability at a three-face corner under outflow: u_n = 0.1 on x+, y+, z+ (24^3, six faces open, f32), the corner cell stays finite and bounded over 300 steps") {
    Box b;
    b.shape = {24, 24, 24};
    b.faces = six_faces(open_face());
    b.u = "0.1, 0.1, 0.1";
    ol::Simulation sim = make(b);
    double rho_dev = 0.0, speed = 0.0;
    int first_bad = -1;
    for (int s = 10; s <= 300; s += 10) {
        sim.run(10);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        const double r = rho(0, 23, 23, 23);
        const double v = std::sqrt(static_cast<double>(u(0, 23, 23, 23)) * u(0, 23, 23, 23) + static_cast<double>(u(1, 23, 23, 23)) * u(1, 23, 23, 23) + static_cast<double>(u(2, 23, 23, 23)) * u(2, 23, 23, 23));
        const bool ok = std::isfinite(r) && std::isfinite(v) && std::fabs(r - 1.0) < 0.05 && v < 0.25;
        if (std::isfinite(r)) rho_dev = std::max(rho_dev, std::fabs(r - 1.0));
        if (std::isfinite(v)) speed = std::max(speed, v);
        if (!ok && first_bad < 0) first_bad = s;
    }
    MESSAGE("corner x+/y+/z+: largest |rho - 1| " << rho_dev << ", largest |u| " << speed << " (initial |u| 0.173); first sample out of bounds: step " << first_bad);
    CHECK_MESSAGE(first_bad < 0, "the three-face corner left the bounds |rho - 1| < 0.05, |u| < 0.25 (or became non-finite) at step " << first_bad);
}

TEST_SUITE_END();
