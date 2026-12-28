#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <functional>

#include "model/collision_cum/cum_ref.hpp"
#include "regularized/rgl_1_rig.hpp"

namespace turbolbm_cum1 {

using namespace turbolbm_rgl1;
namespace cm = turbolbm::model::cum;
using CPop = cm::Pop;
using CVec = cm::Vec3;

inline double w1d(int c) { return c == 0 ? 2.0 / 3.0 : 1.0 / 6.0; }
inline double weight(int i, int j, int k) { return w1d(i) * w1d(j) * w1d(k); }

inline CPop weights() {
    CPop w{};
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) w[static_cast<std::size_t>(cm::direction(i, j, k))] = weight(i, j, k);
    return w;
}

inline CPop feq2(double rho, const CVec& u) {
    CPop f{};
    const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const double cu = i * u[0] + j * u[1] + k * u[2];
                f[static_cast<std::size_t>(cm::direction(i, j, k))] = weight(i, j, k) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
            }
    return f;
}

inline CPop random_g(Rng& rng) {
    const double rho = 1.0 + 0.05 * rng.gauss();
    const CVec u = {0.1 * rng.gauss(), 0.1 * rng.gauss(), 0.1 * rng.gauss()};
    CPop g = feq2(rho, u);
    for (double& x : g) x *= 1.0 + 0.02 * rng.gauss();
    return g;
}

inline CPop shifted(const CPop& g) {
    const CPop w = weights();
    CPop s{};
    for (std::size_t n = 0; n < 27; ++n) s[n] = g[n] - w[n];
    return s;
}

struct M42 {
    double rho = 0.0;
    CVec u{};
    CVec m{};
};
inline M42 moments42(const CPop& g, const CVec& F) {
    M42 r;
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const double f = g[static_cast<std::size_t>(cm::direction(i, j, k))];
                r.rho += f;
                r.m[0] += i * f;
                r.m[1] += j * f;
                r.m[2] += k * f;
            }
    for (int a = 0; a < 3; ++a) r.u[static_cast<std::size_t>(a)] = (r.m[static_cast<std::size_t>(a)] + F[static_cast<std::size_t>(a)] / 2) / r.rho;
    return r;
}

using AxisMap = std::function<std::array<int, 3>(int, int, int)>;
inline CPop carry(const CPop& g, const AxisMap& map) {
    CPop out{};
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const auto t = map(i, j, k);
                out[static_cast<std::size_t>(cm::direction(t[0], t[1], t[2]))] = g[static_cast<std::size_t>(cm::direction(i, j, k))];
            }
    return out;
}
inline CVec carry(const CVec& v, const AxisMap& map) {
    CVec out{};
    for (int a = 0; a < 3; ++a) {
        const auto e = map(a == 0, a == 1, a == 2);
        for (int b = 0; b < 3; ++b) out[static_cast<std::size_t>(b)] += e[static_cast<std::size_t>(b)] * v[static_cast<std::size_t>(a)];
    }
    return out;
}

inline double max_diff(const CPop& a, const CPop& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < 27; ++n) m = std::max(m, std::fabs(a[n] - b[n]));
    return m;
}

}
