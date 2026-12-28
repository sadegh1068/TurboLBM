#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "base/error.hpp"

#if __has_include("render/raster/camera.h") && __has_include("render/raster/camera.hpp") && __has_include("render/raster/composite.hpp") && __has_include("render/core/frame.hpp")
#define M62_HAVE_RASTER 1
#include "render/core/frame.hpp"
#include "render/raster/camera.h"
#include "render/raster/camera.hpp"
#include "render/raster/composite.hpp"
#else
#define M62_HAVE_RASTER 0
#endif

#define M62_NEED_RASTER() \
    do { if (!M62_HAVE_RASTER) FAIL("interface missing: src/render/raster/{camera.h,camera.hpp,composite.hpp}"); } while (0)

namespace turbolbm_m62 {

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint32_t n) { return static_cast<std::uint32_t>(next() % n); }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double uniform(double a, double b) { return a + (b - a) * uniform(); }
    void shuffle(std::vector<std::uint32_t>& v) {
        for (std::size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(static_cast<std::uint32_t>(i))]);
    }
};

using V3 = std::array<double, 3>;
inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 mul(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline V3 unit(const V3& a) { return mul(a, 1.0 / norm(a)); }

struct Basis64 {
    V3 p{}, f{}, r{}, u{};
    double h = 0, aspect = 1, n = 1;
    std::uint32_t width = 0, height = 0;
};

inline Basis64 basis64(const V3& p, const V3& a, const V3& v, double fov_y, double n, std::uint32_t W, std::uint32_t H) {
    Basis64 b;
    b.p = p;
    b.f = unit(sub(a, p));
    b.r = unit(cross(b.f, v));
    b.u = cross(b.r, b.f);
    b.h = std::tan(0.5 * fov_y);
    b.aspect = static_cast<double>(W) / H;
    b.n = n;
    b.width = W;
    b.height = H;
    return b;
}

inline V3 ray64(const Basis64& b, std::uint32_t i, std::uint32_t j, double corner = 0.0) {
    const double sx = (2.0 * (i + 0.5 * (1.0 - corner)) / b.width - 1.0) * b.h * b.aspect;
    const double sy = (1.0 - 2.0 * (j + 0.5 * (1.0 - corner)) / b.height) * b.h;
    return unit(add(add(b.f, mul(b.r, sx)), mul(b.u, sy)));
}

inline bool project64(const Basis64& b, const V3& x, double xy[2], double* z) {
    const V3 q = sub(x, b.p);
    *z = dot(q, b.f);
    xy[0] = 0.5 * b.width * (1.0 + dot(q, b.r) / (*z * b.h * b.aspect));
    xy[1] = 0.5 * b.height * (1.0 - dot(q, b.u) / (*z * b.h));
    return *z >= b.n;
}

inline float float_of_key(std::uint32_t k) {
    float f;
    std::memcpy(&f, &k, 4);
    return f;
}
inline std::uint32_t key_of_float(float f) {
    std::uint32_t k;
    std::memcpy(&k, &f, 4);
    return k;
}

inline std::uint32_t pack64(const V3& c) {
    std::uint32_t out = 0;
    for (int k = 0; k < 3; ++k) {
        const double v = 255.0 * std::min(1.0, std::max(0.0, c[k]));
        out |= static_cast<std::uint32_t>(std::nearbyint(v)) << (8 * k);
    }
    return out;
}

#if M62_HAVE_RASTER
struct Twin {
    turbolbm::render::cam::Basis b;
    explicit Twin(const turbolbm::render::CameraSetup& s) : b(turbolbm::render::cam::make_basis(s)) {}
    std::array<float, 3> ray(std::uint32_t i, std::uint32_t j) const {
        std::array<float, 3> d{};
        turbolbm::render::cam::pixel_ray(b, i, j, d.data());
        return d;
    }
    float start(const std::array<float, 3>& d) const { return turbolbm::render::cam::ray_start(b, d.data()); }
    bool project(const std::array<float, 3>& x, float xy[2], float* z) const { return turbolbm::render::cam::project(b, x.data(), xy, z); }
    std::array<float, 3> sky(const std::array<float, 3>& d, const std::array<float, 3>& nadir, const std::array<float, 3>& zenith) const {
        std::array<float, 3> c{};
        turbolbm::render::cam::sky_colour(d.data(), nadir.data(), zenith.data(), c.data());
        return c;
    }
};
inline std::uint32_t twin_pack(const std::array<float, 3>& c) { return turbolbm::render::cam::pack_colour(c.data()); }
inline std::uint32_t twin_sky_pixel(const turbolbm::render::CameraSetup& cam, const turbolbm::render::SkySpec& sky, std::uint32_t i, std::uint32_t j) {
    const Twin t(cam);
    return twin_pack(t.sky(t.ray(i, j), sky.nadir, sky.zenith));
}
#endif

}
