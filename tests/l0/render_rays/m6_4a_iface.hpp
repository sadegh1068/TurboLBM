#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if __has_include("render/ray/traverse.h")
#include "render/ray/traverse.h"
#define M64A_HAVE_TRAVERSE 1
#else
#define M64A_HAVE_TRAVERSE 0
#endif
#if __has_include("render/ray/hits.h")
#include "render/ray/hits.h"
#define M64A_HAVE_HITS 1
#else
#define M64A_HAVE_HITS 0
#endif
#if __has_include("render/mc/mc_ownership.hpp")
#include "render/mc/mc_ownership.hpp"
#define M64A_HAVE_OWNERSHIP 1
#else
#define M64A_HAVE_OWNERSHIP 0
#endif

#define M64A_NEED(have, what) \
    do { if constexpr (!(have)) FAIL("interface missing: " what " (tests/l0/render_rays/m6_4a_iface.hpp)"); } while (0)

namespace m64a {

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return static_cast<int>((next() >> 11) % static_cast<std::uint64_t>(n)); }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
    double normal() {
        const double u = std::max(uniform(), 1e-300), v = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

struct Blk {
    std::array<int, 3> lo, hi;
};

inline std::vector<Blk> make_blocks(const std::array<std::vector<int>, 3>& cuts, int n) {
    std::array<std::vector<std::pair<int, int>>, 3> rng;
    for (int a = 0; a < 3; ++a) {
        int prev = 0;
        for (int c : cuts[static_cast<std::size_t>(a)]) {
            rng[static_cast<std::size_t>(a)].push_back({prev, c});
            prev = c;
        }
        rng[static_cast<std::size_t>(a)].push_back({prev, n});
    }
    std::vector<Blk> out;
    for (const auto& x : rng[0])
        for (const auto& y : rng[1])
            for (const auto& z : rng[2]) out.push_back({{x.first, y.first, z.first}, {x.second, y.second, z.second}});
    return out;
}

inline std::array<float, 3> unit_f(double x, double y, double z) {
    const double l = std::sqrt(x * x + y * y + z * z);
    return {static_cast<float>(x / l), static_cast<float>(y / l), static_cast<float>(z / l)};
}

}
