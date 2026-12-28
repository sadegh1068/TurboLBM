#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "../../l1/render_walls/m6_2_ref.hpp"
#include "render/mc/mc_tables.hpp"
#include "render/mc/mc_vertex.h"

namespace turbolbm_m63 {

using namespace turbolbm_m62;
namespace mc = turbolbm::render::mc;

constexpr float kIso = 0.5f;
constexpr std::array<float, 3> kSurfaceColour{0.3f, 0.6f, 0.9f};

template <class F>
std::vector<float> make_field(const U3& s, F&& f) {
    std::vector<float> v(static_cast<std::size_t>(s[0]) * s[1] * s[2]);
    for (std::uint32_t z = 0; z < s[2]; ++z)
        for (std::uint32_t y = 0; y < s[1]; ++y)
            for (std::uint32_t x = 0; x < s[0]; ++x) v[x + static_cast<std::size_t>(s[0]) * (y + static_cast<std::size_t>(s[1]) * z)] = static_cast<float>(f(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)));
    return v;
}
inline double clamp01(double a) { return std::min(1.0, std::max(0.0, a)); }
inline std::vector<float> field_plane(const U3& s) { return make_field(s, [](double, double, double z) { return clamp01(0.5 - (z - 15.37) / 8.0); }); }
constexpr double kSphereC[3] = {24.4, 20.1, 16.2}, kSphereR = 12.3;
inline std::vector<float> field_sphere(const U3& s) {
    return make_field(s, [](double x, double y, double z) {
        const double r = std::sqrt((x - kSphereC[0]) * (x - kSphereC[0]) + (y - kSphereC[1]) * (y - kSphereC[1]) + (z - kSphereC[2]) * (z - kSphereC[2]));
        return 0.5 * (1.0 - std::tanh((r - kSphereR) / 2.0));
    });
}
inline std::vector<float> field_tilted_plane(const U3& s) {
    const double nx = 0.3, ny = 0.5, nz = std::sqrt(1.0 - nx * nx - ny * ny);
    return make_field(s, [=](double x, double y, double z) { return clamp01(0.5 - ((x - 23.7) * nx + (y - 19.4) * ny + (z - 15.6) * nz) / 8.0); });
}
inline std::vector<float> field_saddle(const U3& s) {
    const double q = 1.5707963267948966;
    return make_field(s, [=](double x, double y, double z) { return 0.5 + 0.08 * std::sin(q * (x + 0.5)) * std::sin(q * (y + 0.5)) + 0.01 * std::sin(q * (z + 0.3)); });
}
inline std::vector<float> field_random(const U3& s, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> v(static_cast<std::size_t>(s[0]) * s[1] * s[2]);
    for (float& a : v) {
        const std::uint32_t m = rng.below(100);
        a = m == 0 ? 0.0f : m == 1 ? 1.0f : m == 2 ? kIso : static_cast<float>(rng.uniform());
    }
    return v;
}

struct HostTri {
    std::uint32_t cell = 0;
    std::uint32_t index = 0;
    std::array<float, 9> v{};
    bool near_wall = false;
};

inline std::vector<HostTri> host_mesh(const U3& shape, const std::array<bool, 3>& periodic, const std::vector<float>& field, const std::vector<std::uint8_t>& kind, float iso, bool wall_substitute = true,
                                      std::array<std::uint32_t, 256>* hist = nullptr, bool unrevised = false, bool reverse_sum = false) {
    std::vector<HostTri> out;
    if (hist) hist->fill(0);
    std::array<std::uint32_t, 3> nd{};
    for (int a = 0; a < 3; ++a) nd[a] = (periodic[a] || unrevised) ? shape[a] : shape[a] - 1;
    for (std::uint32_t z = 0; z < nd[2]; ++z)
        for (std::uint32_t y = 0; y < nd[1]; ++y)
            for (std::uint32_t x = 0; x < nd[0]; ++x) {
                float v[8];
                bool wall[8];
                int nonwall = 0;
                bool any_wall = false;
                for (int c = 0; c < 8; ++c) {
                    const std::uint32_t cx = (x + (c & 1)) % shape[0], cy = (y + ((c >> 1) & 1)) % shape[1], cz = (z + ((c >> 2) & 1)) % shape[2];
                    const std::size_t g = cx + static_cast<std::size_t>(shape[0]) * (cy + static_cast<std::size_t>(shape[1]) * cz);
                    wall[c] = is_wall_kind(kind[g]);
                    v[c] = kind[g] == k_equilibrium ? 1.0f : field[g];
                    if (wall[c]) any_wall = true;
                    else ++nonwall;
                }
                if (any_wall && wall_substitute) {
                    float sum = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        const int c = reverse_sum ? 7 - k : k;
                        if (!wall[c]) sum += v[c];
                    }
                    const float sub = nonwall > 0 ? sum / static_cast<float>(nonwall) : 1.0f;
                    for (int c = 0; c < 8; ++c)
                        if (wall[c]) v[c] = sub;
                }
                const unsigned cfg = mc::mc_cube_index(v, iso);
                if (hist) ++(*hist)[cfg];
                const int n = mc::mc_triangle_count(cfg);
                for (int i = 0; i < n; ++i) {
                    HostTri t;
                    t.cell = static_cast<std::uint32_t>(x + static_cast<std::size_t>(shape[0]) * (y + static_cast<std::size_t>(shape[1]) * z));
                    t.index = static_cast<std::uint32_t>(i);
                    t.near_wall = any_wall;
                    for (int k = 0; k < 3; ++k) {
                        const int e = mc::mc_triangle_edge(cfg, i, k);
                        const int ca = mc::kMcEdgeCorner[e][0], cb = mc::kMcEdgeCorner[e][1];
                        const int ax = static_cast<int>(x) + (ca & 1), ay = static_cast<int>(y) + ((ca >> 1) & 1), az = static_cast<int>(z) + ((ca >> 2) & 1);
                        const int bx = static_cast<int>(x) + (cb & 1), by = static_cast<int>(y) + ((cb >> 1) & 1), bz = static_cast<int>(z) + ((cb >> 2) & 1);
                        const mc::McVertex p = mc::mc_vertex(ax, ay, az, v[ca], bx, by, bz, v[cb], iso);
                        t.v[3 * k] = p.x;
                        t.v[3 * k + 1] = p.y;
                        t.v[3 * k + 2] = p.z;
                    }
                    out.push_back(t);
                }
            }
    return out;
}

struct BoxSpec {
    bool on = false;
    U3 lo{}, hi{};
};
struct RefImage {
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> exempt;
    std::vector<double> depth;
    std::vector<std::uint32_t> colour;
    std::vector<std::int32_t> tri;
};

inline std::uint32_t sky_pixel64(const rd::RasterScene& rs, const V3& d) {
    const double g = 0.5 * (1.0 + d[2]);
    const V3 ns{rs.sky.nadir[0], rs.sky.nadir[1], rs.sky.nadir[2]}, zs{rs.sky.zenith[0], rs.sky.zenith[1], rs.sky.zenith[2]};
    return pack64({ns[0] + g * (zs[0] - ns[0]), ns[1] + g * (zs[1] - ns[1]), ns[2] + g * (zs[2] - ns[2])});
}

inline RefImage reference_image(const rd::RasterScene& rs, const std::vector<HostTri>& mesh, const std::array<float, 3>& surface_colour, const std::vector<BoxSpec>& boxes = {}) {
    const Basis64 b = camera_basis(rs);
    RefImage r;
    r.w = rs.camera.width;
    r.h = rs.camera.height;
    const std::size_t np = static_cast<std::size_t>(r.w) * r.h;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<V3> ray(np);
    std::vector<double> tnear(np), best(np, inf), exempt_t(np, inf);
    r.tri.assign(np, -1);
    for (std::uint32_t j = 0; j < r.h; ++j)
        for (std::uint32_t i = 0; i < r.w; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * r.w + i;
            ray[k] = ray64(b, i, j);
            tnear[k] = b.n / dot(ray[k], b.f);
        }
    const double tol = 1e-3;
    for (std::size_t m = 0; m < mesh.size(); ++m) {
        const HostTri& t = mesh[m];
        const V3 p[3] = {{t.v[0], t.v[1], t.v[2]}, {t.v[3], t.v[4], t.v[5]}, {t.v[6], t.v[7], t.v[8]}};
        V3 n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        const double nl = norm(n);
        if (nl == 0.0) continue;
        n = mul(n, 1.0 / nl);
        V3 in[3];
        for (int e = 0; e < 3; ++e) in[e] = unit(cross(n, sub(p[(e + 1) % 3], p[e])));
        double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
        bool all_front = true;
        for (int e = 0; e < 3; ++e) {
            double xy[2], z;
            project64(b, p[e], xy, &z);
            if (z < 0.5) { all_front = false; break; }
            x0 = std::min(x0, xy[0]); x1 = std::max(x1, xy[0]); y0 = std::min(y0, xy[1]); y1 = std::max(y1, xy[1]);
        }
        std::int64_t ia = 0, ib = r.w - 1, ja = 0, jb = r.h - 1;
        if (all_front) {
            ia = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::floor(x0)) - 3);
            ib = std::min<std::int64_t>(r.w - 1, static_cast<std::int64_t>(std::ceil(x1)) + 3);
            ja = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::floor(y0)) - 3);
            jb = std::min<std::int64_t>(r.h - 1, static_cast<std::int64_t>(std::ceil(y1)) + 3);
        }
        for (std::int64_t j = ja; j <= jb; ++j)
            for (std::int64_t i = ia; i <= ib; ++i) {
                const std::size_t k = static_cast<std::size_t>(j) * r.w + static_cast<std::size_t>(i);
                const V3& d = ray[k];
                const double dn = dot(n, d);
                if (std::abs(dn) < 1e-9) continue;
                const double tt = dot(sub(p[0], b.p), n) / dn;
                if (tt <= tnear[k]) continue;
                const V3 q = add(b.p, mul(d, tt));
                double s[3];
                for (int e = 0; e < 3; ++e) s[e] = dot(sub(q, p[e]), in[e]);
                const double slack = tol / std::abs(dn);
                if (s[0] >= 0 && s[1] >= 0 && s[2] >= 0 && tt < best[k]) {
                    best[k] = tt;
                    r.tri[k] = static_cast<std::int32_t>(m);
                }
                for (int e = 0; e < 3; ++e)
                    if (std::abs(s[e]) <= slack && s[(e + 1) % 3] >= -slack && s[(e + 2) % 3] >= -slack) exempt_t[k] = std::min(exempt_t[k], tt);
            }
    }
    r.kind.assign(np, 0);
    r.exempt.assign(np, 0);
    r.depth.assign(np, 0.0);
    r.colour.assign(np, 0);
    std::vector<std::pair<V3, V3>> edges;
    std::vector<std::pair<V3, V3>> bounds;
    for (const BoxSpec& box : boxes) {
        const V3 bmin{box.lo[0] - 0.5, box.lo[1] - 0.5, box.lo[2] - 0.5}, bmax{box.hi[0] + 0.5, box.hi[1] + 0.5, box.hi[2] + 0.5};
        bounds.emplace_back(bmin, bmax);
        box_edges(bmin, bmax, edges);
    }
    const V3 c0{surface_colour[0], surface_colour[1], surface_colour[2]}, w0{rs.wall_colour[0], rs.wall_colour[1], rs.wall_colour[2]};
    for (std::size_t k = 0; k < np; ++k) {
        const V3& d = ray[k];
        double t = best[k];
        int kind = best[k] < inf ? 1 : 0, axis = 0;
        double tbox = inf;
        for (const auto& bd : bounds) {
            const Slab sl = slab(b.p, d, bd.first, bd.second);
            if (!sl.hit || sl.t0 <= tnear[k]) continue;
            tbox = std::min(tbox, sl.t0);
            if (sl.t0 < t) {
                t = sl.t0;
                kind = 2;
                axis = sl.axis0;
            }
        }
        r.kind[k] = static_cast<std::uint8_t>(kind);
        r.depth[k] = kind != 0 ? t : 0.0;
        bool ex = exempt_t[k] <= t + 1e-3 && exempt_t[k] < inf;
        if (best[k] < inf && tbox < inf && std::abs(best[k] - tbox) < 1e-3) ex = true;
        for (const auto& e : edges) {
            const EdgeDist ed = dist_ray_segment(b.p, d, e.first, e.second);
            if (ed.dist < tol && (kind == 0 || ed.t <= t + 1e-3)) { ex = true; break; }
        }
        r.exempt[k] = ex ? 1 : 0;
        if (kind == 1) {
            const HostTri& tr = mesh[static_cast<std::size_t>(r.tri[k])];
            const V3 p0{tr.v[0], tr.v[1], tr.v[2]}, p1{tr.v[3], tr.v[4], tr.v[5]}, p2{tr.v[6], tr.v[7], tr.v[8]};
            const V3 n = unit(cross(sub(p1, p0), sub(p2, p0)));
            const double shade = 0.2 + 0.8 * std::abs(dot(n, b.f));
            r.colour[k] = pack64({c0[0] * shade, c0[1] * shade, c0[2] * shade});
        } else if (kind == 2) {
            const double shade = 0.2 + 0.8 * std::abs(b.f[axis]);
            r.colour[k] = pack64({w0[0] * shade, w0[1] * shade, w0[2] * shade});
        } else {
            r.colour[k] = sky_pixel64(rs, d);
        }
    }
    return r;
}

inline RefImage reference_plane(const rd::RasterScene& rs, const U3& shape, double zp, const std::array<float, 3>& surface_colour) {
    const Basis64 b = camera_basis(rs);
    RefImage r;
    r.w = rs.camera.width;
    r.h = rs.camera.height;
    const std::size_t np = static_cast<std::size_t>(r.w) * r.h;
    r.kind.assign(np, 0);
    r.exempt.assign(np, 0);
    r.depth.assign(np, 0.0);
    r.colour.assign(np, 0);
    r.tri.assign(np, -1);
    const V3 lo{0.0, 0.0, zp}, hi{shape[0] - 1.0, shape[1] - 1.0, zp};
    std::vector<std::pair<V3, V3>> edges = {{{lo[0], lo[1], zp}, {hi[0], lo[1], zp}}, {{hi[0], lo[1], zp}, {hi[0], hi[1], zp}}, {{hi[0], hi[1], zp}, {lo[0], hi[1], zp}}, {{lo[0], hi[1], zp}, {lo[0], lo[1], zp}}};
    const double shade = 0.2 + 0.8 * std::abs(b.f[2]);
    for (std::uint32_t j = 0; j < r.h; ++j)
        for (std::uint32_t i = 0; i < r.w; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * r.w + i;
            const V3 d = ray64(b, i, j);
            const double dz = d[2];
            double t = -1.0;
            if (dz != 0.0) t = (zp - b.p[2]) / dz;
            bool hit = t > b.n / dot(d, b.f);
            if (hit) {
                const V3 q = add(b.p, mul(d, t));
                hit = q[0] >= lo[0] && q[0] <= hi[0] && q[1] >= lo[1] && q[1] <= hi[1];
            }
            for (const auto& e : edges)
                if (dist_ray_segment(b.p, d, e.first, e.second).dist < 1e-3) { r.exempt[k] = 1; break; }
            if (hit) {
                r.kind[k] = 1;
                r.depth[k] = t;
                r.colour[k] = pack64({surface_colour[0] * shade, surface_colour[1] * shade, surface_colour[2] * shade});
            } else {
                r.colour[k] = sky_pixel64(rs, d);
            }
        }
    return r;
}

struct Verdict {
    std::size_t pixels = 0, covered = 0, exempt = 0, mask_bad = 0, depth_bad = 0, colour_bad = 0, judged_colour = 0, surface_pixels = 0, box_pixels = 0, sky_pixels = 0;
    double worst_depth = 0, exempt_share = 0;
    int worst_colour = 0;
    std::set<std::uint32_t> colours;
};
inline Verdict judge(const rd::Composite& f, const RefImage& ref, double depth_rel, int colour_lsb) {
    Verdict v;
    v.pixels = f.colour.size();
    for (std::size_t k = 0; k < f.colour.size(); ++k) {
        const bool cov = f.depth[k] != 0xFFFFFFFFu;
        v.covered += cov;
        v.exempt += ref.exempt[k];
        if (ref.exempt[k]) continue;
        if (cov != (ref.kind[k] != 0)) { ++v.mask_bad; continue; }
        if (cov) {
            const double rel = std::abs(static_cast<double>(float_of_key(f.depth[k])) - ref.depth[k]) / ref.depth[k];
            v.worst_depth = std::max(v.worst_depth, rel);
            v.depth_bad += rel > depth_rel;
            v.surface_pixels += ref.kind[k] == 1;
            v.box_pixels += ref.kind[k] == 2;
            v.colours.insert(ref.colour[k]);
        } else {
            ++v.sky_pixels;
        }
        const int diff = channel_diff(f.colour[k], ref.colour[k]);
        v.worst_colour = std::max(v.worst_colour, diff);
        v.colour_bad += diff > colour_lsb;
        ++v.judged_colour;
    }
    v.exempt_share = static_cast<double>(v.exempt) / static_cast<double>(std::max<std::size_t>(1, v.pixels));
    return v;
}

inline Scene random_scene(const U3& s) {
    Scene sc = empty_scene(s);
    sc.fill(k_wall, {12, 8, 6}, {13, 9, 7});
    sc.fill(k_moving_wall, {20, 25, 20}, {20, 26, 21});
    sc.fill(k_equilibrium, {30, 20, 10}, {31, 21, 11});
    sc.fill(k_pressure, {40, 10, 25}, {40, 10, 25});
    return sc;
}

inline const U3 kWsLo{10, 14, 19}, kWsHi{16, 26, 27};
inline const U3 kPlateLo{20, 3, 12}, kPlateHi{28, 5, 20};
inline Scene wall_sphere_scene() {
    Scene s = empty_scene({48, 40, 32});
    s.fill(k_wall, kWsLo, kWsHi);
    s.fill(k_wall, kPlateLo, kPlateHi);
    return s;
}
inline std::vector<float> wall_sphere_field(const Scene& s) {
    std::vector<float> f = field_sphere(s.shape);
    for (std::size_t i = 0; i < f.size(); ++i)
        if (is_wall_kind(s.kind[i])) f[i] = 7.0f;
    return f;
}
inline std::vector<BoxSpec> wall_sphere_boxes() { return {BoxSpec{true, kWsLo, kWsHi}, BoxSpec{true, kPlateLo, kPlateHi}}; }

inline rd::Composite frame_of_ref(const RefImage& r) {
    rd::Composite f;
    f.w = r.w;
    f.h = r.h;
    f.colour = r.colour;
    f.depth.assign(r.colour.size(), 0xFFFFFFFFu);
    for (std::size_t k = 0; k < r.colour.size(); ++k)
        if (r.kind[k] != 0) f.depth[k] = key_of_float(static_cast<float>(r.depth[k]));
    return f;
}

inline rd::RasterScene iso_raster() {
    rd::RasterScene s = wall_box_raster();
    s.camera.name = "m6_3";
    return s;
}

inline void write_frame_csv(const std::string& path, const rd::Composite* f, const RefImage& ref) {
    std::ofstream csv(path);
    csv << "i,j,depth_key,colour,ref_kind,ref_depth,ref_colour,exempt\n";
    for (std::uint32_t y = 0; y < ref.h; ++y)
        for (std::uint32_t x = 0; x < ref.w; ++x) {
            const std::size_t k = static_cast<std::size_t>(y) * ref.w + x;
            csv << x << "," << y << "," << (f ? f->depth[k] : 0xFFFFFFFFu) << "," << (f ? f->colour[k] : 0u) << "," << int(ref.kind[k]) << "," << ref.depth[k] << "," << ref.colour[k] << "," << int(ref.exempt[k]) << "\n";
        }
}

}
