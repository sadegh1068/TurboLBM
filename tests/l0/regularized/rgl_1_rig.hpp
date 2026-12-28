#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../../common/test_devices.hpp"
#include "model/collision_reg/reg_ref.hpp"
#include "model/lattice/lattice.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm_rgl1 {

namespace rg = turbolbm::model::reg;
namespace ol = turbolbm;
namespace fs = std::filesystem;
using Lat = turbolbm::Lattice;
using Vec3 = rg::Vec3;
using Sym6 = rg::Sym6;

constexpr double kCs2 = 1.0 / 3.0;
constexpr double kCs4 = kCs2 * kCs2;
constexpr double kCs6 = kCs2 * kCs2 * kCs2;
constexpr int kPa[6] = {0, 1, 2, 0, 0, 1};
constexpr int kPb[6] = {0, 1, 2, 1, 2, 2};

inline const Lat& d3q19() { return turbolbm::lattice("d3q19"); }
inline const Lat& d2q9() { return turbolbm::lattice("d2q9"); }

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

inline double cc(const Lat& l, int i, int a) { return static_cast<double>(l.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)]); }
inline double dl(int a, int b) { return a == b ? 1.0 : 0.0; }
inline double H2c(const Lat& l, int i, int a, int b) { return cc(l, i, a) * cc(l, i, b) - kCs2 * dl(a, b); }
inline double H3c(const Lat& l, int i, int a, int b, int g) {
    return cc(l, i, a) * cc(l, i, b) * cc(l, i, g) - kCs2 * (cc(l, i, a) * dl(b, g) + cc(l, i, b) * dl(a, g) + cc(l, i, g) * dl(a, b));
}
inline double W(const Lat& l, int i) { return l.w[static_cast<std::size_t>(i)]; }

struct Triple {
    int a, b, g;
};
constexpr Triple kPairP[3] = {{0, 0, 1}, {0, 2, 2}, {1, 1, 2}};
constexpr Triple kPairQ[3] = {{1, 2, 2}, {0, 1, 1}, {0, 0, 2}};

inline std::vector<double> feq_sh(const Lat& l, double rho, const Vec3& u) {
    std::vector<double> f(static_cast<std::size_t>(l.q));
    const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    for (int i = 0; i < l.q; ++i) {
        const double cu = cc(l, i, 0) * u[0] + cc(l, i, 1) * u[1] + cc(l, i, 2) * u[2];
        f[static_cast<std::size_t>(i)] = W(l, i) * (rho * (1.0 + cu / kCs2 + cu * cu / (2.0 * kCs4) - u2 / (2.0 * kCs2))) - W(l, i);
    }
    return f;
}

struct Mom {
    double rho = 1.0;
    Vec3 j{};
    Sym6 pi{};
};
inline Mom moments_of(const Lat& l, const std::vector<double>& f) {
    Mom m;
    double s = 0.0;
    for (int i = 0; i < l.q; ++i) {
        const double fi = f[static_cast<std::size_t>(i)];
        s += fi;
        for (int a = 0; a < 3; ++a) m.j[static_cast<std::size_t>(a)] += cc(l, i, a) * fi;
        for (int k = 0; k < 6; ++k) m.pi[static_cast<std::size_t>(k)] += cc(l, i, kPa[k]) * cc(l, i, kPb[k]) * fi;
    }
    m.rho = 1.0 + s;
    return m;
}

inline std::vector<float> to_float(const std::vector<double>& v) {
    std::vector<float> f(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
    return f;
}

inline double max_abs(const std::vector<double>& v) {
    double m = 0.0;
    for (const double x : v) m = std::max(m, std::fabs(x));
    return m;
}

struct Case {
    rg::State s;
    std::vector<double> pop;
    std::vector<double> fneq;
    double omega = 1.5;
};
inline Case random_case(Rng& rng, const Lat& l, bool forced, double omega_lo = 1.0, double omega_hi = 1.9997) {
    Case c;
    c.s.rho = rng.uni(0.98, 1.02);
    for (int a = 0; a < l.dim; ++a) c.s.u[static_cast<std::size_t>(a)] = rng.uni(-0.08, 0.08);
    if (forced) {
        c.s.forcing = true;
        for (int a = 0; a < l.dim; ++a) c.s.force[static_cast<std::size_t>(a)] = rng.uni(-1e-4, 1e-4);
    }
    std::vector<double> n(static_cast<std::size_t>(l.q));
    for (int i = 0; i < l.q; ++i) n[static_cast<std::size_t>(i)] = W(l, i) * 1e-3 * rng.gauss();
    double a0 = 0.0;
    Vec3 a1{};
    for (int i = 0; i < l.q; ++i) {
        a0 += n[static_cast<std::size_t>(i)];
        for (int a = 0; a < 3; ++a) a1[static_cast<std::size_t>(a)] += cc(l, i, a) * n[static_cast<std::size_t>(i)];
    }
    for (int i = 0; i < l.q; ++i) {
        double ca = 0.0;
        for (int a = 0; a < 3; ++a) ca += cc(l, i, a) * (a1[static_cast<std::size_t>(a)] + (forced ? 0.5 * c.s.force[static_cast<std::size_t>(a)] : 0.0));
        n[static_cast<std::size_t>(i)] -= W(l, i) * (a0 + ca / kCs2);
    }
    c.fneq = n;
    c.pop = feq_sh(l, c.s.rho, c.s.u);
    for (int i = 0; i < l.q; ++i) c.pop[static_cast<std::size_t>(i)] += n[static_cast<std::size_t>(i)];
    c.omega = rng.uni(omega_lo, omega_hi);
    return c;
}

inline double guo_term(const Lat& l, int i, const Vec3& u, const Vec3& F) {
    double cF = 0.0, cu = 0.0, uF = 0.0;
    for (int a = 0; a < 3; ++a) {
        cF += cc(l, i, a) * F[static_cast<std::size_t>(a)];
        cu += cc(l, i, a) * u[static_cast<std::size_t>(a)];
        uF += u[static_cast<std::size_t>(a)] * F[static_cast<std::size_t>(a)];
    }
    return W(l, i) * ((cF - uF) / kCs2 + cu * cF / kCs4);
}

inline std::vector<double> srt_guo(const Lat& l, const std::vector<double>& pop, const rg::State& s, double omega) {
    const std::vector<double> feq = feq_sh(l, s.rho, s.u);
    std::vector<double> out(static_cast<std::size_t>(l.q));
    for (int i = 0; i < l.q; ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        out[k] = pop[k] - omega * (pop[k] - feq[k]) + (s.forcing ? (1.0 - 0.5 * omega) * guo_term(l, i, s.u, s.force) : 0.0);
    }
    return out;
}

using Mat3 = std::array<std::array<double, 3>, 3>;
inline Mat3 to_matrix(const Sym6& s) {
    Mat3 m{};
    for (int k = 0; k < 6; ++k) m[static_cast<std::size_t>(kPa[k])][static_cast<std::size_t>(kPb[k])] = m[static_cast<std::size_t>(kPb[k])][static_cast<std::size_t>(kPa[k])] = s[static_cast<std::size_t>(k)];
    return m;
}
inline std::array<std::array<std::array<double, 3>, 3>, 3> a3_tensor(const Mat3& a2, const Vec3& u) {
    std::array<std::array<std::array<double, 3>, 3>, 3> t{};
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = 0; b < 3; ++b)
            for (std::size_t g = 0; g < 3; ++g) t[a][b][g] = u[a] * a2[b][g] + u[b] * a2[g][a] + u[g] * a2[a][b];
    return t;
}
inline std::vector<double> coefficients_d3q19(const Sym6& a2, const Vec3& u) {
    const auto t = a3_tensor(to_matrix(a2), u);
    std::vector<double> out;
    for (int p = 0; p < 3; ++p) {
        const double ap = t[static_cast<std::size_t>(kPairP[p].a)][static_cast<std::size_t>(kPairP[p].b)][static_cast<std::size_t>(kPairP[p].g)];
        const double aq = t[static_cast<std::size_t>(kPairQ[p].a)][static_cast<std::size_t>(kPairQ[p].b)][static_cast<std::size_t>(kPairQ[p].g)];
        out.push_back((ap + aq) / (2.0 * kCs6));
        out.push_back((ap - aq) / (6.0 * kCs6));
    }
    return out;
}
inline std::vector<double> coefficients_d2q9(const Sym6& a2, const Vec3& u) {
    const auto t = a3_tensor(to_matrix(a2), u);
    return {t[0][0][1] / (2.0 * kCs6), t[0][1][1] / (2.0 * kCs6)};
}

struct RefOptions {
    bool first_order = true;
    double sigma = 1.0;
    const Sym6* s_fd = nullptr;
    double tau_fd = 0.0;
};

inline std::vector<double> ref_collide(const Lat& l, const std::vector<double>& pop, const rg::State& s, double omega, const RefOptions& o = {}) {
    const std::size_t q = static_cast<std::size_t>(l.q);
    const std::vector<double> feq = feq_sh(l, s.rho, s.u);
    std::vector<double> fn(q);
    for (std::size_t i = 0; i < q; ++i) fn[i] = pop[i] - feq[i];
    Vec3 a1{};
    Sym6 pi{};
    for (int i = 0; i < l.q; ++i) {
        for (int a = 0; a < 3; ++a) a1[static_cast<std::size_t>(a)] += cc(l, i, a) * fn[static_cast<std::size_t>(i)];
        for (int k = 0; k < 6; ++k) pi[static_cast<std::size_t>(k)] += cc(l, i, kPa[k]) * cc(l, i, kPb[k]) * fn[static_cast<std::size_t>(i)];
    }
    Sym6 fu{};
    for (int k = 0; k < 6; ++k) fu[static_cast<std::size_t>(k)] = 0.5 * (s.force[static_cast<std::size_t>(kPa[k])] * s.u[static_cast<std::size_t>(kPb[k])] + s.u[static_cast<std::size_t>(kPa[k])] * s.force[static_cast<std::size_t>(kPb[k])]);
    Sym6 a2{}, b2{};
    const double tau = o.tau_fd > 0.0 ? o.tau_fd : 1.0 / omega;
    for (int k = 0; k < 6; ++k) {
        const std::size_t m = static_cast<std::size_t>(k);
        const double pt = pi[m] + (s.forcing ? fu[m] : 0.0);
        a2[m] = o.s_fd ? o.sigma * pt + (1.0 - o.sigma) * (-2.0 * s.rho * kCs2 * tau * (*o.s_fd)[m]) : pt;
        b2[m] = a2[m] - (s.forcing ? fu[m] : 0.0);
    }
    const Mat3 B = to_matrix(b2);
    const std::vector<double> coef = l.q == 19 ? coefficients_d3q19(a2, s.u) : coefficients_d2q9(a2, s.u);
    std::vector<double> out(q);
    for (int i = 0; i < l.q; ++i) {
        double br = 0.0;
        if (s.forcing && o.first_order)
            for (int a = 0; a < 3; ++a) br += cc(l, i, a) * a1[static_cast<std::size_t>(a)] / kCs2;
        double h2 = 0.0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) h2 += H2c(l, i, a, b) * B[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)];
        br += h2 / (2.0 * kCs4);
        if (l.q == 19) {
            for (int p = 0; p < 3; ++p) {
                const double hp = H3c(l, i, kPairP[p].a, kPairP[p].b, kPairP[p].g), hq = H3c(l, i, kPairQ[p].a, kPairQ[p].b, kPairQ[p].g);
                br += (hp + hq) * coef[static_cast<std::size_t>(2 * p)] + (hp - hq) * coef[static_cast<std::size_t>(2 * p + 1)];
            }
        } else {
            br += H3c(l, i, 0, 0, 1) * coef[0] + H3c(l, i, 0, 1, 1) * coef[1];
        }
        const std::size_t k = static_cast<std::size_t>(i);
        out[k] = feq[k] + (1.0 - omega) * (W(l, i) * br) + (s.forcing ? (1.0 - 0.5 * omega) * guo_term(l, i, s.u, s.force) : 0.0);
    }
    return out;
}

inline ol::Options options(std::array<std::uint32_t, 3> shape = {16, 12, 4}, const char* lattice = "D3Q19", const char* collision = "SRT") {
    ol::Options o;
    o.shape = shape;
    o.lattice = lattice;
    o.collision.kind = collision;
    o.collision.viscosity = 0.05;
    o.devices = turbolbm_test::test_devices();
    return o;
}

template <class C>
inline bool set_sigma(C& c, std::optional<double> v) {
    if constexpr (requires { c.sigma = v; }) {
        c.sigma = v;
        return true;
    } else {
        return false;
    }
}

struct Outcome {
    bool thrown = false;
    std::string message;
    std::vector<std::string> warnings;
};

inline Outcome build(const ol::Options& o, const std::function<void(ol::Simulation&)>& declare = {}) {
    Outcome r;
    try {
        ol::Simulation sim(o);
        if (declare) declare(sim);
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

inline turbolbm::model::ModelConfig config_of(ol::Simulation& sim) { return ol::SimulationTestAccess::impl(sim).build_config(); }
inline bool has_module(const turbolbm::model::ModelConfig& c, const std::string& m) { return std::find(c.modules.begin(), c.modules.end(), m) != c.modules.end(); }

inline fs::path out_dir(const std::string& test) {
    const fs::path p = fs::current_path() / "test-output" / test;
    std::error_code ec;
    fs::create_directories(p, ec);
    return p;
}

inline std::string fmt(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.12g", v);
    return b;
}

}
