#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

#include "../../l0/render_walls/m6_2_iface.hpp"

namespace turbolbm_m62 {

using U3 = std::array<std::uint32_t, 3>;

enum Kind : std::uint8_t { k_fluid = 0, k_wall = 1, k_moving_wall = 2, k_pressure = 3, k_equilibrium = 4 };
inline const char* kind_name(Kind k) {
    switch (k) {
        case k_wall: return "wall";
        case k_moving_wall: return "moving_wall";
        case k_pressure: return "pressure";
        case k_equilibrium: return "equilibrium";
        default: return "fluid";
    }
}
inline bool is_wall_kind(std::uint8_t k) { return k == k_wall || k == k_moving_wall; }

struct Scene {
    U3 shape{};
    std::vector<std::uint8_t> kind;
    std::size_t index(std::uint32_t x, std::uint32_t y, std::uint32_t z) const { return x + static_cast<std::size_t>(shape[0]) * (y + static_cast<std::size_t>(shape[1]) * z); }
    std::size_t cells() const { return static_cast<std::size_t>(shape[0]) * shape[1] * shape[2]; }
    void fill(Kind k, const U3& lo, const U3& hi) {
        for (std::uint32_t z = lo[2]; z <= hi[2]; ++z)
            for (std::uint32_t y = lo[1]; y <= hi[1]; ++y)
                for (std::uint32_t x = lo[0]; x <= hi[0]; ++x) kind[index(x, y, z)] = k;
    }
};
inline Scene empty_scene(const U3& shape) {
    Scene s;
    s.shape = shape;
    s.kind.assign(s.cells(), k_fluid);
    return s;
}

inline const U3 kBoxLo{10, 10, 8}, kBoxHi{29, 25, 21};
inline Scene wall_box_scene() {
    Scene s = empty_scene({48, 40, 32});
    s.fill(k_wall, {0, 0, 0}, {0, 39, 31});
    s.fill(k_wall, {47, 0, 0}, {47, 39, 31});
    s.fill(k_wall, {0, 0, 0}, {47, 0, 31});
    s.fill(k_wall, {0, 39, 0}, {47, 39, 31});
    s.fill(k_wall, {0, 0, 0}, {47, 39, 0});
    s.fill(k_wall, {0, 0, 31}, {47, 39, 31});
    s.fill(k_wall, kBoxLo, kBoxHi);
    return s;
}

inline Scene wall_face_scene() {
    Scene s = empty_scene({24, 20, 16});
    s.fill(k_wall, {23, 0, 0}, {23, 19, 15});
    s.fill(k_wall, {0, 0, 0}, {23, 0, 15});
    s.fill(k_wall, {0, 0, 0}, {23, 19, 0});
    s.fill(k_wall, {11, 4, 3}, {11, 14, 12});
    s.fill(k_moving_wall, {14, 9, 5}, {20, 9, 11});
    s.fill(k_wall, {2, 2, 7}, {9, 8, 7});
    s.fill(k_wall, {16, 14, 10}, {18, 16, 12});
    s.fill(k_moving_wall, {4, 13, 9}, {6, 15, 12});
    s.fill(k_pressure, {12, 8, 6}, {12, 8, 6});
    s.fill(k_equilibrium, {12, 8, 7}, {12, 8, 7});
    s.fill(k_pressure, {22, 5, 5}, {22, 5, 5});
    s.fill(k_equilibrium, {22, 6, 5}, {22, 6, 5});
    s.fill(k_pressure, {20, 3, 12}, {21, 4, 13});
    s.fill(k_equilibrium, {3, 15, 13}, {4, 16, 14});
    return s;
}

struct BlockBox {
    U3 offset{}, owned{};
};

inline int owner_of(const std::vector<BlockBox>& blocks, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    for (std::size_t k = 0; k < blocks.size(); ++k) {
        const BlockBox& bb = blocks[k];
        if (x >= bb.offset[0] && x < bb.offset[0] + bb.owned[0] && y >= bb.offset[1] && y < bb.offset[1] + bb.owned[1] && z >= bb.offset[2] && z < bb.offset[2] + bb.owned[2]) return static_cast<int>(k);
    }
    return -1;
}

#if M62_HAVE_RASTER

namespace rd = turbolbm::render;

constexpr std::uint32_t kImgW = 160, kImgH = 120;

inline rd::RasterScene wall_box_raster() {
    rd::RasterScene s;
    s.camera.name = "i1";
    s.camera.position = {-30.3f, 20.7f, 50.2f};
    s.camera.look_at = {19.6f, 17.4f, 14.8f};
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = 0.872664626f;
    s.camera.near_distance = 1.0f;
    s.camera.width = kImgW;
    s.camera.height = kImgH;
    s.wall_colour = {0.9f, 0.6f, 0.3f};
    s.sky.nadir = {0.0f, 0.0f, 0.0f};
    s.sky.zenith = {1.0f, 1.0f, 1.0f};
    return s;
}

inline Basis64 camera_basis(const rd::RasterScene& rs) {
    return basis64({rs.camera.position[0], rs.camera.position[1], rs.camera.position[2]}, {rs.camera.look_at[0], rs.camera.look_at[1], rs.camera.look_at[2]}, {rs.camera.up[0], rs.camera.up[1], rs.camera.up[2]},
                   rs.camera.fov_y, rs.camera.near_distance, rs.camera.width, rs.camera.height);
}

struct EdgeDist {
    double dist, t;
};
inline EdgeDist dist_ray_segment(const V3& o, const V3& d, const V3& a, const V3& b) {
    const auto f = [&](double s) {
        const V3 p = add(a, mul(sub(b, a), s));
        const V3 q = sub(p, o);
        const double t = std::max(0.0, dot(q, d));
        return EdgeDist{norm(sub(q, mul(d, t))), t};
    };
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 60; ++it) {
        const double m1 = lo + (hi - lo) / 3.0, m2 = hi - (hi - lo) / 3.0;
        if (f(m1).dist < f(m2).dist) hi = m2;
        else lo = m1;
    }
    return f(0.5 * (lo + hi));
}

struct Slab {
    bool hit = false;
    double t0 = 0, t1 = 0;
    int axis0 = 0, axis1 = 0;
};
inline Slab slab(const V3& o, const V3& d, const V3& lo, const V3& hi) {
    Slab r;
    double tmin = -1e300, tmax = 1e300;
    for (int ax = 0; ax < 3; ++ax) {
        if (d[ax] == 0.0) {
            if (o[ax] < lo[ax] || o[ax] > hi[ax]) return r;
            continue;
        }
        double t1 = (lo[ax] - o[ax]) / d[ax], t2 = (hi[ax] - o[ax]) / d[ax];
        if (t1 > t2) std::swap(t1, t2);
        if (t1 > tmin) {
            tmin = t1;
            r.axis0 = ax;
        }
        if (t2 < tmax) {
            tmax = t2;
            r.axis1 = ax;
        }
    }
    r.t0 = tmin;
    r.t1 = tmax;
    r.hit = tmin <= tmax && tmax > 0;
    return r;
}

inline void box_edges(const V3& bmin, const V3& bmax, std::vector<std::pair<V3, V3>>& edges) {
    for (int ax = 0; ax < 3; ++ax) {
        const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
        for (int s1 = 0; s1 < 2; ++s1)
            for (int s2 = 0; s2 < 2; ++s2) {
                V3 p0{}, p1{};
                p0[ax] = bmin[ax];
                p1[ax] = bmax[ax];
                p0[a1] = p1[a1] = s1 ? bmax[a1] : bmin[a1];
                p0[a2] = p1[a2] = s2 ? bmax[a2] : bmin[a2];
                edges.emplace_back(p0, p1);
            }
    }
}

struct BoxReference {
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> exempt;
    std::vector<double> depth;
    std::vector<std::uint32_t> colour;
};

inline BoxReference box_reference(const rd::RasterScene& rs, const U3& shape, const U3& lo, const U3& hi) {
    const rd::CameraSetup& c = rs.camera;
    const Basis64 b = camera_basis(rs);
    const V3 bmin{lo[0] - 0.5, lo[1] - 0.5, lo[2] - 0.5}, bmax{hi[0] + 0.5, hi[1] + 0.5, hi[2] + 0.5};
    const V3 cmin{0.5, 0.5, 0.5}, cmax{shape[0] - 1.5, shape[1] - 1.5, shape[2] - 1.5};
    const V3 c0{rs.wall_colour[0], rs.wall_colour[1], rs.wall_colour[2]};
    BoxReference r;
    r.w = c.width;
    r.h = c.height;
    const std::size_t n = static_cast<std::size_t>(r.w) * r.h;
    r.kind.assign(n, 0);
    r.exempt.assign(n, 0);
    r.depth.assign(n, 0.0);
    r.colour.assign(n, 0);
    std::vector<std::pair<V3, V3>> edges;
    box_edges(bmin, bmax, edges);
    box_edges(cmin, cmax, edges);
    for (std::uint32_t j = 0; j < r.h; ++j)
        for (std::uint32_t i = 0; i < r.w; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * r.w + i;
            const V3 d = ray64(b, i, j);
            const Slab cav = slab(b.p, d, cmin, cmax);
            int axis = 0;
            if (cav.hit && cav.t0 > 0) {
                const Slab bx = slab(b.p, d, bmin, bmax);
                if (bx.hit && bx.t0 > 0) {
                    r.kind[k] = 1;
                    r.depth[k] = bx.t0;
                    axis = bx.axis0;
                } else {
                    r.kind[k] = 2;
                    r.depth[k] = cav.t1;
                    axis = cav.axis1;
                }
            }
            for (const auto& e : edges) {
                const EdgeDist ed = dist_ray_segment(b.p, d, e.first, e.second);
                if (ed.dist < 1e-3 && (r.kind[k] == 0 || ed.t <= r.depth[k] + 1e-3)) {
                    r.exempt[k] = 1;
                    break;
                }
            }
            if (r.kind[k] != 0) {
                const double shade = 0.2 + 0.8 * std::abs(b.f[axis]);
                r.colour[k] = pack64({c0[0] * shade, c0[1] * shade, c0[2] * shade});
            } else {
                const double g = 0.5 * (1.0 + d[2]);
                const V3 ns{rs.sky.nadir[0], rs.sky.nadir[1], rs.sky.nadir[2]}, zs{rs.sky.zenith[0], rs.sky.zenith[1], rs.sky.zenith[2]};
                r.colour[k] = pack64({ns[0] + g * (zs[0] - ns[0]), ns[1] + g * (zs[1] - ns[1]), ns[2] + g * (zs[2] - ns[2])});
            }
        }
    return r;
}

inline int channel_diff(std::uint32_t a, std::uint32_t b) {
    int worst = 0;
    for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(static_cast<int>((a >> (8 * k)) & 0xFF) - static_cast<int>((b >> (8 * k)) & 0xFF)));
    return worst;
}

struct Judge {
    std::size_t covered = 0, exempt = 0, mask_bad = 0, depth_bad = 0, colour_bad = 0, judged_colour = 0, sky_pixels = 0, box_pixels = 0, cavity_pixels = 0;
    double worst_depth = 0, exempt_share = 0;
    int worst_colour = 0;
    std::set<std::uint32_t> face_colours;
};

inline Judge judge_frame(const rd::Composite& f, const BoxReference& ref, double depth_rel, int colour_lsb) {
    Judge j;
    for (std::size_t k = 0; k < f.colour.size(); ++k) {
        const bool cov = f.depth[k] != 0xFFFFFFFFu;
        j.covered += cov;
        j.exempt += ref.exempt[k];
        if (ref.exempt[k]) continue;
        if (cov != (ref.kind[k] != 0)) {
            ++j.mask_bad;
            continue;
        }
        if (cov) {
            const double t = static_cast<double>(float_of_key(f.depth[k]));
            const double rel = std::abs(t - ref.depth[k]) / ref.depth[k];
            j.worst_depth = std::max(j.worst_depth, rel);
            j.depth_bad += rel > depth_rel;
            j.face_colours.insert(ref.colour[k]);
            j.box_pixels += ref.kind[k] == 1;
            j.cavity_pixels += ref.kind[k] == 2;
        } else {
            ++j.sky_pixels;
        }
        const int diff = channel_diff(f.colour[k], ref.colour[k]);
        j.worst_colour = std::max(j.worst_colour, diff);
        j.colour_bad += diff > colour_lsb;
        ++j.judged_colour;
    }
    j.exempt_share = static_cast<double>(j.exempt) / static_cast<double>(f.colour.size());
    return j;
}

struct Bounds {
    std::uint32_t lo = 0, hi = 0;
};

constexpr double kBand = 0.003;

inline Bounds face_bounds(const Basis64& b, const U3& cell, int d) {
    const int axis = d / 2;
    const double side = (d & 1) ? 0.5 : -0.5;
    const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
    V3 corner[4];
    const double s1[4] = {-0.5, 0.5, 0.5, -0.5}, s2[4] = {-0.5, -0.5, 0.5, 0.5};
    for (int k = 0; k < 4; ++k) {
        corner[k][axis] = cell[axis] + side;
        corner[k][a1] = cell[a1] + s1[k];
        corner[k][a2] = cell[a2] + s2[k];
    }
    double sx[4], sy[4];
    for (int k = 0; k < 4; ++k) {
        double xy[2], z = 0;
        const bool ok = project64(b, corner[k], xy, &z);
        REQUIRE_MESSAGE(ok, "a face of the scene reaches the near plane: the camera of the test is wrong");
        sx[k] = xy[0];
        sy[k] = xy[1];
    }
    double area2 = 0;
    for (int k = 0; k < 4; ++k) area2 += sx[k] * sy[(k + 1) % 4] - sx[(k + 1) % 4] * sy[k];
    Bounds r;
    if (std::abs(area2) < 1e-9) return r;
    const double orient = area2 > 0 ? 1.0 : -1.0;
    const int x0 = std::max(0, static_cast<int>(std::floor(*std::min_element(sx, sx + 4))) - 1), x1 = std::min<int>(static_cast<int>(b.width) - 1, static_cast<int>(std::ceil(*std::max_element(sx, sx + 4))) + 1);
    const int y0 = std::max(0, static_cast<int>(std::floor(*std::min_element(sy, sy + 4))) - 1), y1 = std::min<int>(static_cast<int>(b.height) - 1, static_cast<int>(std::ceil(*std::max_element(sy, sy + 4))) + 1);
    std::uint32_t sure = 0, maybe = 0, near_diag = 0;
    for (int py = y0; py <= y1; ++py)
        for (int px = x0; px <= x1; ++px) {
            const double cx = px + 0.5, cy = py + 0.5;
            double dmin = 1e300;
            for (int k = 0; k < 4; ++k) {
                const int k2 = (k + 1) % 4;
                const double ex = sx[k2] - sx[k], ey = sy[k2] - sy[k];
                dmin = std::min(dmin, orient * (ex * (cy - sy[k]) - ey * (cx - sx[k])) / std::hypot(ex, ey));
            }
            if (dmin >= kBand) ++sure;
            if (dmin >= -kBand) {
                ++maybe;
                for (int diag = 0; diag < 2; ++diag) {
                    const int ka = diag, kb = diag + 2;
                    const double ex = sx[kb] - sx[ka], ey = sy[kb] - sy[ka];
                    if (std::abs(ex * (cy - sy[ka]) - ey * (cx - sx[ka])) / std::hypot(ex, ey) < kBand) {
                        ++near_diag;
                        break;
                    }
                }
            }
        }
    r.lo = sure > near_diag ? sure - near_diag : 0;
    r.hi = maybe + near_diag;
    return r;
}

inline bool face_drawn(const std::array<float, 3>& cam, const U3& cell, int d) {
    const int axis = d / 2;
    const float sgn = (d & 1) ? 1.0f : -1.0f;
    const float p = static_cast<float>(cell[axis]) + 0.5f * sgn;
    return sgn * (cam[axis] - p) > 0.0f;
}

struct Analysis {
    std::vector<std::uint8_t> expect;
    std::vector<std::uint8_t> culled;
    std::vector<Bounds> bounds;
    std::size_t outward = 0, to_open = 0, to_open_culled = 0, expected = 0, n_culled = 0;
};

inline Analysis analyse(const Scene& sc, const rd::RasterScene& rs, const std::array<bool, 3>& periodic = {false, false, false}) {
    const Basis64 b = camera_basis(rs);
    const U3& n = sc.shape;
    Analysis a;
    a.expect.assign(6 * sc.cells(), 0);
    a.culled.assign(6 * sc.cells(), 0);
    a.bounds.resize(6 * sc.cells());
    for (std::uint32_t z = 0; z < n[2]; ++z)
        for (std::uint32_t y = 0; y < n[1]; ++y)
            for (std::uint32_t x = 0; x < n[0]; ++x) {
                const std::size_t g = sc.index(x, y, z);
                if (!is_wall_kind(sc.kind[g])) continue;
                for (int d = 0; d < 6; ++d) {
                    const int axis = d / 2, sgn = (d & 1) ? 1 : -1;
                    std::array<long long, 3> nb{x, y, z};
                    nb[axis] += sgn;
                    if (nb[axis] < 0 || nb[axis] >= static_cast<long long>(n[axis])) {
                        if (!periodic[static_cast<std::size_t>(axis)]) {
                            ++a.outward;
                            continue;
                        }
                        nb[axis] = (nb[axis] + n[axis]) % n[axis];
                    }
                    const std::uint8_t nk = sc.kind[sc.index(static_cast<std::uint32_t>(nb[0]), static_cast<std::uint32_t>(nb[1]), static_cast<std::uint32_t>(nb[2]))];
                    if (is_wall_kind(nk)) continue;
                    if (!face_drawn(rs.camera.position, {x, y, z}, d)) {
                        a.culled[6 * g + d] = 1;
                        ++a.n_culled;
                        a.to_open_culled += nk == k_pressure || nk == k_equilibrium;
                        continue;
                    }
                    a.expect[6 * g + d] = 1;
                    ++a.expected;
                    a.to_open += nk == k_pressure || nk == k_equilibrium;
                    a.bounds[6 * g + d] = face_bounds(b, {x, y, z}, d);
                }
            }
    return a;
}

struct CutStats {
    std::size_t seen = 0, across_cut = 0, across_cut_seen = 0;
};

inline CutStats cut_stats(const Scene& sc, const Analysis& an, const std::vector<BlockBox>& blocks) {
    CutStats cs;
    const U3& n = sc.shape;
    for (std::uint32_t z = 0; z < n[2]; ++z)
        for (std::uint32_t y = 0; y < n[1]; ++y)
            for (std::uint32_t x = 0; x < n[0]; ++x)
                for (int d = 0; d < 6; ++d) {
                    const std::size_t s = 6 * sc.index(x, y, z) + d;
                    if (!an.expect[s]) continue;
                    const int axis = d / 2, sgn = (d & 1) ? 1 : -1;
                    std::array<long long, 3> nb{x, y, z};
                    nb[axis] += sgn;
                    const bool cut = owner_of(blocks, x, y, z) != owner_of(blocks, static_cast<std::uint32_t>(nb[0]), static_cast<std::uint32_t>(nb[1]), static_cast<std::uint32_t>(nb[2]));
                    cs.seen += an.bounds[s].lo >= 3;
                    cs.across_cut += cut;
                    cs.across_cut_seen += cut && an.bounds[s].lo >= 3;
                }
    return cs;
}

struct TriReference {
    std::vector<std::uint8_t> covered, exempt;
    std::vector<double> depth;
    std::size_t n_covered = 0, n_exempt = 0;
};

inline TriReference triangle_reference(const Basis64& b, const std::array<V3, 3>& v) {
    std::vector<V3> poly(v.begin(), v.end()), out;
    const auto zq = [&](const V3& x) { return dot(sub(x, b.p), b.f); };
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const V3 &p0 = poly[i], &p1 = poly[(i + 1) % poly.size()];
        const double z0 = zq(p0), z1 = zq(p1);
        const bool in0 = z0 >= b.n, in1 = z1 >= b.n;
        if (in0) out.push_back(p0);
        if (in0 != in1) {
            const double t = (b.n - z0) / (z1 - z0);
            out.push_back(add(p0, mul(sub(p1, p0), t)));
        }
    }
    TriReference r;
    const std::size_t npx = static_cast<std::size_t>(b.width) * b.height;
    r.covered.assign(npx, 0);
    r.exempt.assign(npx, 0);
    r.depth.assign(npx, 0.0);
    if (out.size() < 3) return r;
    std::vector<std::array<double, 2>> s(out.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        double xy[2], z;
        project64(b, out[i], xy, &z);
        s[i] = {xy[0], xy[1]};
    }
    double area2 = 0;
    for (std::size_t i = 0; i < s.size(); ++i) area2 += s[i][0] * s[(i + 1) % s.size()][1] - s[(i + 1) % s.size()][0] * s[i][1];
    const double orient = area2 > 0 ? 1.0 : -1.0;
    const V3 nrm = cross(sub(v[1], v[0]), sub(v[2], v[0]));
    for (std::uint32_t j = 0; j < b.height; ++j)
        for (std::uint32_t i = 0; i < b.width; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * b.width + i;
            const double cx = i + 0.5, cy = j + 0.5;
            bool inside = true;
            for (std::size_t e = 0; e < s.size(); ++e) {
                const auto& a0 = s[e];
                const auto& a1 = s[(e + 1) % s.size()];
                if (orient * ((a1[0] - a0[0]) * (cy - a0[1]) - (a1[1] - a0[1]) * (cx - a0[0])) < 0) inside = false;
            }
            const V3 d = ray64(b, i, j);
            for (std::size_t e = 0; e < out.size(); ++e)
                if (dist_ray_segment(b.p, d, out[e], out[(e + 1) % out.size()]).dist < 1e-3) r.exempt[k] = 1;
            if (!inside) continue;
            r.covered[k] = 1;
            r.depth[k] = dot(nrm, sub(v[0], b.p)) / dot(nrm, d);
        }
    for (std::size_t k = 0; k < npx; ++k) {
        r.n_covered += r.covered[k];
        r.n_exempt += r.exempt[k];
    }
    return r;
}

inline std::size_t bad_depth_keys(const rd::Composite& f, float near_distance) {
    std::size_t bad = 0;
    const std::uint32_t kn = key_of_float(near_distance);
    for (std::uint32_t k : f.depth) {
        if (k == 0xFFFFFFFFu) continue;
        bad += (k <= kn) || (k >> 31) != 0 || k >= 0x7F800000u;
    }
    return bad;
}

#endif

}
