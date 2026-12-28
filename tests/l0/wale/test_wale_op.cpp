#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>

#include "sgw_1_rig.hpp"

using namespace turbolbm_sgw1;

namespace {

double op_ref(const Mat& g) {
    double c[3][3];
    to_c(g, c);
    return wl::op_reference(c);
}
float op_dev(const Mat& g) {
    float c[3][3];
    to_f(g, c);
    return wl::op_device(c);
}

}

TEST_CASE("pure shear is exactly zero") {
    std::size_t cases = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            if (i == j) continue;
            for (const double s : {1e-6, 1e-3, 0.1, -0.05}) {
                const Mat g = unit(i, j, s);
                INFO("g = " << s << " e_" << i << " e_" << j << "^T");
                CHECK(op_ref(g) == 0.0);
                CHECK(op_dev(g) == 0.0f);
                const Mat bad = sd_misprinted(g);
                CHECK_MESSAGE(std::sqrt(contract(bad, bad)) > 0.1 * s * s, "the misprinted tensor of [We eq. (24)] is zero for pure shear: the control cannot fail");
                CHECK(contract(sd_eq10(g), sd_eq10(g)) == 0.0);
                ++cases;
            }
        }
    CHECK(cases == 24u);
}

TEST_CASE("pure rotation: OP = (2/3)^(1/4) |omega|, not 0") {
    const double c = std::pow(2.0 / 3.0, 0.25);
    for (int a = 0; a < 3; ++a)
        for (int b = a + 1; b < 3; ++b)
            for (const double w : {1e-4, 0.01, -0.03}) {
                Mat g;
                g[a][b] = -w;
                g[b][a] = w;
                INFO("axes " << a << "," << b << " omega " << w);
                const double ref = op_ref(g), want = c * std::fabs(w);
                CHECK(ref != 0.0);
                CHECK_MESSAGE(rel(ref, want) <= 1e-14, "op_reference " << ref << " against " << want);
                const float dev = op_dev(g);
                CHECK(dev != 0.0f);
                CHECK_MESSAGE(rel(static_cast<double>(dev), want) <= 1e-6, "op_device " << dev << " against " << want);
            }
}

TEST_CASE("eq. (10) against [ND eq. (12)] and eq. (11); the two-dimensional rule; hand values") {
    Rng rng(20261128);
    {
        double worst = 0.0;
        for (int n = 0; n < 1000; ++n) {
            const Mat g = remove_trace(random_matrix(rng, -1.0, 1.0));
            const Mat sd = sd_eq10(g);
            const double b = contract(sd, sd);
            worst = std::max(worst, rel(sd_sd_eq12(g), b));
        }
        CHECK_MESSAGE(worst <= 1e-12, "largest relative difference of eq. (12) and eq. (10): " << worst);
    }
    {
        double worst = 0.0;
        for (int n = 0; n < 1000; ++n) {
            const Mat g = random_matrix(rng, -1.0, 1.0);
            const Mat x = sd_eq10(g), y = sd_eq11(g);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) worst = std::max(worst, std::fabs(x[i][j] - y[i][j]));
        }
        CHECK_MESSAGE(worst <= 1e-15, "largest absolute difference of eq. (11) and eq. (10): " << worst);
    }
    {
        double worst = 0.0;
        for (int n = 0; n < 1000; ++n) {
            const Mat g = random_matrix(rng, -1.0, 1.0);
            worst = std::max(worst, rel(op_ref(g), op_literal(g)));
        }
        CHECK_MESSAGE(worst <= 1e-12, "largest relative difference of op_reference and the literal eq. (13): " << worst);
    }
    {
        double worst2d = 0.0, worst_lit = 0.0;
        bool all_positive = true;
        for (int n = 0; n < 200; ++n) {
            Mat g;
            const double a = rng.uni(-1.0, 1.0);
            g[0][0] = a;
            g[1][1] = -a;
            g[0][1] = rng.uni(-1.0, 1.0);
            g[1][0] = rng.uni(-1.0, 1.0);
            all_positive = all_positive && op_ref(g) > 0.0;
            worst_lit = std::max(worst_lit, rel(op_ref(g), op_literal(g)));
            const Mat sd2 = sd_eq10_trace2d(g);
            const double m4 = std::pow(max_abs(g), 4.0);
            worst2d = std::max(worst2d, contract(sd2, sd2) / m4);
        }
        CHECK_MESSAGE(all_positive, "op_reference of a plane gradient with the 3D trace is zero in at least one case");
        CHECK_MESSAGE(worst_lit <= 1e-12, "op_reference and the literal eq. (13) differ for plane gradients by " << worst_lit);
        CHECK_MESSAGE(worst2d <= 1e-15, "the 2D-trace operator is not zero (negative control): " << worst2d);
    }
    {
        Mat ax, pl;
        ax[0][0] = 1e-3;
        ax[1][1] = -0.5e-3;
        ax[2][2] = -0.5e-3;
        pl[0][0] = 1e-3;
        pl[1][1] = -1e-3;
        CHECK(rel(op_literal(ax), 7.5313e-5) <= 1e-4);
        CHECK(rel(op_literal(pl), 8.6964e-5) <= 1e-4);
        CHECK(rel(op_ref(ax), 7.5313e-5) <= 1e-4);
        CHECK(rel(op_ref(pl), 8.6964e-5) <= 1e-4);
    }
}

TEST_CASE("invariance under rotations and reflections") {
    Rng rng(4711);
    const auto random_orthogonal = [&]() {
        Mat q;
        for (int c = 0; c < 3; ++c) {
            double v[3] = {rng.gauss(), rng.gauss(), rng.gauss()};
            for (int p = 0; p < c; ++p) {
                double d = 0.0;
                for (int i = 0; i < 3; ++i) d += v[i] * q[i][p];
                for (int i = 0; i < 3; ++i) v[i] -= d * q[i][p];
            }
            const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (int i = 0; i < 3; ++i) q[i][c] = v[i] / n;
        }
        return q;
    };
    double worst = 0.0, largest_control = 0.0;
    int reflections = 0;
    for (int n = 0; n < 200; ++n) {
        const Mat g = random_matrix(rng, -0.05, 0.05);
        const Mat q = random_orthogonal();
        const double det = q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
        if (det < 0.0) ++reflections;
        const Mat h = mul(mul(q, g), tr(q));
        worst = std::max(worst, rel(op_ref(h), op_ref(g)));
        Mat p = q;
        for (int i = 0; i < 3; ++i) p[i][2] *= 1.1;
        const Mat k = mul(mul(p, g), tr(p));
        largest_control = std::max(largest_control, rel(op_ref(k), op_ref(g)));
    }
    CHECK_MESSAGE(worst <= 1e-12, "largest relative change under Q g Q^T: " << worst);
    CHECK_MESSAGE((reflections > 20 && reflections < 180), "the sample holds " << reflections << " reflections of 200");
    CHECK_MESSAGE(largest_control > 1e-3, "a non-orthogonal Q changed the operator by at most " << largest_control << ": the comparison cannot fail");
}

TEST_CASE("scaled float form: g = 0, ranges down to 1e-30, near-shear cases, the literal float form underflows") {
    Rng rng(777);
    {
        const float zero[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        const float v = wl::op_device(zero);
        CHECK(std::bit_cast<std::uint32_t>(v) == 0u);
        double zd[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        CHECK(wl::op_reference(zd) == 0.0);
        std::size_t exact = 0;
        for (int n = 0; n < 100; ++n) {
            const float w0 = static_cast<float>(rng.uni(1.0, 1.9996));
            if (std::bit_cast<std::uint32_t>(wl::omega(w0, 0.0f)) == std::bit_cast<std::uint32_t>(w0)) ++exact;
        }
        CHECK_MESSAGE(exact == 100u, "omega(w0, 0) differs from w0 in " << (100 - exact) << " of 100 cases");
    }
    std::size_t bad = 0, nonfinite = 0, negative = 0, literal_fail_k9 = 0, k9 = 0, total = 0;
    double worst_rel = 0.0, worst_abs = 0.0;
    for (int n = 0; n < 20000; ++n) {
        const int k = rng.index(31);
        const double scale = std::pow(10.0, -k);
        Mat g;
        if (n < 10000) {
            g = scaled(random_matrix(rng, -0.1, 0.1), scale);
        } else {
            int i = rng.index(3), j = rng.index(3);
            while (j == i) j = rng.index(3);
            const double s = rng.uni(0.01, 0.1) * (rng.index(2) ? 1.0 : -1.0) * scale;
            g = unit(i, j, s);
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) g[a][b] += 1e-4 * std::fabs(s) * rng.uni(-1.0, 1.0);
        }
        float gf[3][3];
        to_f(g, gf);
        const Mat gr = from_f(gf);
        const float dev = wl::op_device(gf);
        const double ref = op_ref(gr), gmax = max_abs(gr);
        ++total;
        if (!std::isfinite(dev)) {
            ++nonfinite;
            continue;
        }
        if (dev < 0.0f) ++negative;
        const double err = std::fabs(static_cast<double>(dev) - ref);
        if (ref > 0.0) worst_rel = std::max(worst_rel, err / ref);
        worst_abs = std::max(worst_abs, err / gmax);
        if (!(err <= 1e-5 * ref + 1e-6 * gmax)) ++bad;
        if (k >= 9) {
            ++k9;
            const float lit = op_literal_float(gf);
            if (!(std::fabs(static_cast<double>(lit) - ref) <= 1e-5 * ref)) ++literal_fail_k9;
        }
    }
    CHECK(total == 20000u);
    CHECK_MESSAGE(nonfinite == 0u, nonfinite << " non-finite values of op_device");
    CHECK_MESSAGE(negative == 0u, negative << " negative values of op_device");
    CHECK_MESSAGE(bad == 0u, bad << " cases outside |dev - ref| <= 1e-5 ref + 1e-6 max|g| (largest relative error " << worst_rel << ", largest error over max|g| " << worst_abs << ")");
    CHECK_MESSAGE(k9 > 1000u, "the sample has too few cases with k >= 9: " << k9);
    CHECK_MESSAGE(literal_fail_k9 > 0u, "the literal eq. (13) in float never failed for k >= 9: the negative control cannot fail");
}

TEST_CASE("near-wall scaling (plot): S^d:S^d ~ y^2, OP ~ y^3, S:S -> constant") {
    Rng rng(9);
    const fs::path dir = out_dir("wale_near_wall");
    std::ofstream data(dir / "near_wall.csv", std::ios::binary), slopes(dir / "slopes.csv", std::ios::binary);
    REQUIRE(data.good());
    REQUIRE(slopes.good());
    data << "set,y,SS,SdSd,OP\n";
    slopes << "set,slope_SdSd,slope_OP,reference_SdSd,reference_OP,SS_at_1e-6,SS_at_1e-3\n";
    for (int set = 0; set < 20; ++set) {
        double c[5];
        for (int q = 0; q < 5; ++q) c[q] = rng.uni(q == 0 || q == 3 ? 0.5 : 0.2, 1.0) * (rng.index(2) ? 1.0 : -1.0);
        std::vector<double> ly, lss, lsd, lop;
        double ss_small = 0.0, ss_mid = 0.0;
        for (int i = 0; i <= 10; ++i) {
            const double y = std::pow(10.0, -1.0 - 0.5 * i);
            Mat g;
            g[0][1] = c[0] + 2.0 * c[1] * y;
            g[1][1] = 2.0 * c[2] * y;
            g[2][1] = c[3] + 2.0 * c[4] * y;
            const Mat s = sym(g), sd = sd_eq10(g);
            const double ss = contract(s, s), sdsd = contract(sd, sd), op = op_ref(g);
            char row[256];
            std::snprintf(row, sizeof row, "%d,%.17g,%.17g,%.17g,%.17g\n", set, y, ss, sdsd, op);
            data << row;
            if (y <= 1.0000001e-3) {
                ly.push_back(std::log(y));
                lss.push_back(std::log(ss));
                lsd.push_back(std::log(sdsd));
                lop.push_back(std::log(op));
            }
            if (i == 10) ss_small = ss;
            if (i == 4) ss_mid = ss;
        }
        const auto slope = [&](const std::vector<double>& v) {
            double mx = 0.0, mv = 0.0;
            for (std::size_t k = 0; k < ly.size(); ++k) {
                mx += ly[k];
                mv += v[k];
            }
            mx /= static_cast<double>(ly.size());
            mv /= static_cast<double>(ly.size());
            double sxy = 0.0, sxx = 0.0;
            for (std::size_t k = 0; k < ly.size(); ++k) {
                sxy += (ly[k] - mx) * (v[k] - mv);
                sxx += (ly[k] - mx) * (ly[k] - mx);
            }
            return sxy / sxx;
        };
        const double e_sd = slope(lsd), e_op = slope(lop), e_ss = slope(lss);
        char row[256];
        std::snprintf(row, sizeof row, "%d,%.17g,%.17g,2,3,%.17g,%.17g\n", set, e_sd, e_op, ss_small, ss_mid);
        slopes << row;
        INFO("set " << set);
        CHECK_MESSAGE(std::fabs(e_sd - 2.0) <= 0.02, "exponent of S^d:S^d " << e_sd);
        CHECK_MESSAGE(std::fabs(e_op - 3.0) <= 0.02, "exponent of OP " << e_op);
        CHECK_MESSAGE(std::fabs(e_ss) <= 0.02, "S:S is not constant: exponent " << e_ss);
        CHECK(ss_small > 0.0);
        CHECK(rel(ss_small, ss_mid) <= 2e-2);
    }
}

TEST_CASE("nu_t = C_w^2 OP: the constant enters squared (not C_w), with Delta = 1") {
    Rng rng(1234);
    for (const double cw : {0.0, 0.325, 0.5, 1.0, 2.0}) {
        INFO("C_w " << cw);
        for (int n = 0; n < 50; ++n) {
            const Mat g = random_matrix(rng, -0.05, 0.05);
            double c[3][3];
            to_c(g, c);
            const double op = op_ref(g), v = wl::nu_t(cw, c);
            CHECK_MESSAGE(rel(v, cw * cw * op) <= 1e-14, "nu_t " << v << " against C_w^2 OP " << cw * cw * op);
            if (cw != 1.0 && cw != 0.0) CHECK_MESSAGE(rel(v, cw * op) > 1e-3, "nu_t equals C_w OP: the constant is not squared");
        }
    }
    double zero[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    CHECK(wl::nu_t(0.5, zero) == 0.0);
}
