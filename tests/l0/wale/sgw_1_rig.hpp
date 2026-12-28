#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../../common/test_devices.hpp"
#include "model/subgrid_wale/wale_ref.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm_sgw1 {

namespace wl = turbolbm::model::wale;
namespace ol = turbolbm;
namespace fs = std::filesystem;

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double uni(double a, double b) { return a + (b - a) * uniform(); }
    int index(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
    double gauss() {
        const double u1 = std::max(uniform(), 1e-300), u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

struct Mat {
    double a[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    double* operator[](int i) { return a[i]; }
    const double* operator[](int i) const { return a[i]; }
};

inline Mat mul(const Mat& x, const Mat& y) {
    Mat r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r[i][j] += x[i][k] * y[k][j];
    return r;
}
inline Mat tr(const Mat& x) {
    Mat r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = x[j][i];
    return r;
}
inline Mat add(const Mat& x, const Mat& y, double s = 1.0) {
    Mat r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = x[i][j] + s * y[i][j];
    return r;
}
inline Mat scaled(const Mat& x, double s) {
    Mat r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r[i][j] = s * x[i][j];
    return r;
}
inline double trace(const Mat& x) { return x[0][0] + x[1][1] + x[2][2]; }
inline double contract(const Mat& x, const Mat& y) {
    double s = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) s += x[i][j] * y[i][j];
    return s;
}
inline Mat sym(const Mat& g) { return scaled(add(g, tr(g)), 0.5); }
inline Mat skew(const Mat& g) { return scaled(add(g, tr(g), -1.0), 0.5); }
inline double max_abs(const Mat& g) {
    double m = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m = std::max(m, std::fabs(g[i][j]));
    return m;
}
inline Mat identity() {
    Mat r;
    for (int i = 0; i < 3; ++i) r[i][i] = 1.0;
    return r;
}
inline Mat unit(int i, int j, double s) {
    Mat r;
    r[i][j] = s;
    return r;
}
inline Mat remove_trace(const Mat& g) { return add(g, identity(), -trace(g) / 3.0); }
inline Mat random_matrix(Rng& rng, double lo, double hi) {
    Mat g;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) g[i][j] = rng.uni(lo, hi);
    return g;
}
inline void to_c(const Mat& m, double out[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out[i][j] = m[i][j];
}
inline void to_f(const Mat& m, float out[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out[i][j] = static_cast<float>(m[i][j]);
}
inline Mat from_f(const float g[3][3]) {
    Mat m;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m[i][j] = static_cast<double>(g[i][j]);
    return m;
}

inline Mat sd_eq10(const Mat& g) {
    const Mat g2 = mul(g, g);
    return add(scaled(add(g2, tr(g2)), 0.5), identity(), -trace(g2) / 3.0);
}
inline Mat sd_eq10_trace2d(const Mat& g) {
    const Mat g2 = mul(g, g);
    Mat r = scaled(add(g2, tr(g2)), 0.5);
    const double t = g2[0][0] + g2[1][1];
    r[0][0] -= 0.5 * t;
    r[1][1] -= 0.5 * t;
    return r;
}
inline Mat sd_eq11(const Mat& g) {
    const Mat s = sym(g), w = skew(g);
    return add(add(mul(s, s), mul(w, w)), identity(), -(contract(s, s) - contract(w, w)) / 3.0);
}
inline Mat sd_misprinted(const Mat& g) {
    const Mat s = sym(g), w = skew(g);
    return add(add(mul(s, s), mul(w, s)), identity(), -(contract(s, s) - contract(w, w)) / 3.0);
}
inline double sd_sd_eq12(const Mat& g) {
    const Mat s = sym(g), w = skew(g);
    const double s2 = contract(s, s), w2 = contract(w, w);
    const Mat ss = mul(s, s), ww = mul(w, w);
    const double iv = contract(ss, tr(ww));
    return (s2 * s2 + w2 * w2) / 6.0 + 2.0 * s2 * w2 / 3.0 + 2.0 * iv;
}
inline double op_literal(const Mat& g) {
    const Mat s = sym(g), sd = sd_eq10(g);
    const double a = contract(s, s), b = contract(sd, sd);
    if (a == 0.0 && b == 0.0) return 0.0;
    return std::pow(b, 1.5) / (std::pow(a, 2.5) + std::pow(b, 1.25));
}
inline float op_literal_float(const float g[3][3]) {
    float g2[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) s += g[i][k] * g[k][j];
            g2[i][j] = s;
        }
    const float tr3 = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0f;
    float a = 0.0f, b = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const float sij = 0.5f * (g[i][j] + g[j][i]);
            const float sd = 0.5f * (g2[i][j] + g2[j][i]) - (i == j ? tr3 : 0.0f);
            a += sij * sij;
            b += sd * sd;
        }
    return std::pow(b, 1.5f) / (std::pow(a, 2.5f) + std::pow(b, 1.25f));
}

inline double rel(double x, double ref) { return ref == 0.0 ? std::fabs(x) : std::fabs(x - ref) / std::fabs(ref); }

inline ol::Options options(std::array<std::uint32_t, 3> shape = {16, 12, 4}, const char* lattice = "D3Q19", const char* collision = "SRT") {
    ol::Options o;
    o.shape = shape;
    o.lattice = lattice;
    o.collision.kind = collision;
    o.collision.viscosity = 0.05;
    o.devices = turbolbm_test::test_devices();
    return o;
}

struct Outcome {
    bool thrown = false;
    std::string message;
    std::vector<std::string> warnings;
};

inline Outcome build(const ol::Options& o, const std::function<void(ol::Simulation&)>& declare) {
    Outcome r;
    try {
        ol::Simulation sim(o);
        declare(sim);
        sim.finalize();
        r.warnings = sim.warnings();
    } catch (const std::exception& e) {
        r.thrown = true;
        r.message = e.what();
    }
    return r;
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

inline void check_refused(const Outcome& r, const std::string& id, const std::string& what) {
    INFO(what);
    CHECK_MESSAGE(r.thrown, "accepted, a refusal naming " << id << " was expected");
    if (r.thrown) CHECK_MESSAGE(contains(r.message, id), "the message does not name " << id << ": " << r.message);
}
inline void check_accepted(const Outcome& r, const std::string& what) {
    INFO(what);
    CHECK_MESSAGE(!r.thrown, "refused: " << r.message);
}

inline fs::path out_dir(const std::string& test) {
    const fs::path p = fs::current_path() / "test-output" / test;
    std::error_code ec;
    fs::create_directories(p, ec);
    return p;
}

}
