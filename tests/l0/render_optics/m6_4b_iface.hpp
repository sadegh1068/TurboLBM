#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "m6_2_iface.hpp"
#include "m6_4a_iface.hpp"

#if __has_include("render/ray/optics.h")
#include "render/ray/optics.h"
#define M64B_HAVE_OPTICS 1
#else
#define M64B_HAVE_OPTICS 0
#endif
#if __has_include("render/ray/shade.h")
#include "render/ray/shade.h"
#define M64B_HAVE_SHADE 1
#else
#define M64B_HAVE_SHADE 0
#endif

#define M64B_NEED(have, what) \
    do { if constexpr (!(have)) FAIL("interface missing: " what " (tests/l0/render_optics/m6_4b_iface.hpp)"); } while (0)

namespace m64b {

using m64a::Rng;

#if M62_HAVE_RASTER
inline turbolbm::render::cam::Basis make_cam(const std::array<double, 3>& p, const std::array<double, 3>& at, const std::array<double, 3>& up, double fov_y, double near_d, std::uint32_t w, std::uint32_t h) {
    const turbolbm_m62::Basis64 b = turbolbm_m62::basis64(p, at, up, fov_y, near_d, w, h);
    turbolbm::render::cam::Basis o{};
    for (std::size_t k = 0; k < 3; ++k) {
        o.p[k] = static_cast<float>(b.p[k]);
        o.f[k] = static_cast<float>(b.f[k]);
        o.r[k] = static_cast<float>(b.r[k]);
        o.u[k] = static_cast<float>(b.u[k]);
    }
    o.h = static_cast<float>(b.h);
    o.aspect = static_cast<float>(b.aspect);
    o.near_d = static_cast<float>(near_d);
    o.width = w;
    o.height = h;
    return o;
}
#endif

#if M64B_HAVE_SHADE
inline turbolbm::render::ray::HostScene default_scene(int nx, int ny, int nz, const float* phi, const unsigned char* wall, int max_level) {
    turbolbm::render::ray::HostScene s{};
    s.n[0] = nx;
    s.n[1] = ny;
    s.n[2] = nz;
    s.phi = phi;
    s.wall = wall;
    s.isovalue = 0.5f;
    s.index = 1.333f;
    const float zen[3] = {1.0f, 1.0f, 1.0f}, wc[3] = {0.9f, 0.6f, 0.3f}, tc[3] = {0.3f, 0.6f, 0.9f};
    for (std::size_t k = 0; k < 3; ++k) {
        s.sky_nadir[k] = 0.0f;
        s.sky_zenith[k] = zen[k];
        s.wall_colour[k] = wc[k];
        s.terminal_colour[k] = tc[k];
    }
    s.max_level = max_level;
    return s;
}
#endif

template <class Opt>
void set_ray_shading(Opt& o, int depth, float index) {
    if constexpr (requires { o.ray_depth = depth; o.refractive_index = index; }) {
        o.ray_depth = depth;
        o.refractive_index = index;
    } else {
        FAIL("interface missing: ProbeFrameOptions::ray_depth (int) and ::refractive_index (float) (tests/l0/render_optics/m6_4b_iface.hpp (3))");
    }
}

template <class Scene>
void set_secondary_offset(Scene& s, bool on) {
    if constexpr (requires { s.secondary_offset = on; }) {
        s.secondary_offset = on;
    } else {
        FAIL("interface missing: HostScene::secondary_offset (bool, default true; the switch of the control of C-53; tests/l0/render_optics/m6_4b_iface.hpp (4))");
    }
}

template <class Opt>
void set_ray_tile(Opt& o, std::uint32_t w, std::uint32_t h) {
    if constexpr (requires { o.ray_tile_w = w; o.ray_tile_h = h; }) {
        o.ray_tile_w = w;
        o.ray_tile_h = h;
    } else {
        FAIL("interface missing: tiles: ProbeFrameOptions::ray_tile_w and ::ray_tile_h (std::uint32_t; tests/l0/render_optics/m6_4b_iface.hpp (4))");
    }
}

template <class Out>
std::vector<std::uint32_t> ray_launches(const Out& out) {
    if constexpr (requires { last_ray_launches(out); }) {
        return last_ray_launches(out);
    } else {
        FAIL("interface missing: tiles: sim::api::last_ray_launches(const ImageOutputs&) in images_test.hpp (tests/l0/render_optics/m6_4b_iface.hpp (4))");
        return {};
    }
}

}
