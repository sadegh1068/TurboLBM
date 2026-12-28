#include "m6_4b_rig.hpp"
#include <set>
#include <sstream>
#include "render/ray/trace.h"

namespace {

using namespace turbolbm_m64b;
namespace rr = turbolbm::render::ray;

#if M62_HAVE_ENGINE && M64B_HAVE_SHADE && M62_HAVE_RASTER

const U3 kShape{48, 40, 32};

struct HdScene {
    Scene sc;
    std::vector<float> iso;
};

bool is_wall_cell(const Scene& sc, int x, int y, int z) { return is_wall_kind(sc.kind[sc.index(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z))]); }

std::array<int, 3> on_surface(double dx, double dy, double dz) {
    const double l = std::sqrt(dx * dx + dy * dy + dz * dz);
    return {static_cast<int>(std::lround(kSphereC[0] + kSphereR * dx / l)), static_cast<int>(std::lround(kSphereC[1] + kSphereR * dy / l)), static_cast<int>(std::lround(kSphereC[2] + kSphereR * dz / l))};
}

HdScene make_scene() {
    HdScene s;
    s.sc = empty_scene(kShape);
    s.iso = field_sphere(kShape);
    auto put = [&](int x, int y, int z) { s.sc.kind[s.sc.index(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z))] = k_wall; };
    s.sc.fill(k_wall, {24, 10, 6}, {24, 30, 26});
    const double pins[10][3] = {{-0.85, 0.0, 0.53}, {-0.6, 0.5, 0.62}, {-0.6, -0.5, 0.62}, {-0.3, 0.8, 0.5}, {-0.3, -0.8, 0.5}, {-0.9, 0.3, 0.3}, {-0.9, -0.3, 0.3}, {0.0, 0.0, 1.0}, {0.3, 0.5, 0.8}, {0.3, -0.5, 0.8}};
    for (const auto& p : pins) {
        const auto q = on_surface(p[0], p[1], p[2]);
        put(q[0], q[1], q[2]);
    }
    const double pairs[4][3] = {{-0.7, 0.2, 0.7}, {-0.45, -0.3, 0.84}, {-0.95, 0.0, -0.3}, {0.6, 0.6, 0.5}};
    for (const auto& p : pairs) {
        const auto q = on_surface(p[0], p[1], p[2]);
        put(q[0], q[1], q[2]);
        put(q[0], q[1] + 1, q[2]);
    }
    const double squares[3][3] = {{0.1, 0.1, 1.0}, {-0.5, 0.75, 0.43}, {-0.5, -0.75, 0.43}};
    for (const auto& p : squares) {
        const auto q = on_surface(p[0], p[1], p[2]);
        for (int dy = 0; dy < 2; ++dy)
            for (int dz = 0; dz < 2; ++dz) put(q[0], q[1] + dy, q[2] + dz);
    }
    const double nans[3][3] = {{-0.5, 0.0, 0.87}, {-0.75, 0.4, 0.5}, {-0.75, -0.4, 0.5}};
    const double infs[3][3] = {{-0.2, 0.6, 0.77}, {-0.2, -0.6, 0.77}, {0.5, 0.0, 0.87}};
    for (const auto& p : nans) {
        const auto q = on_surface(p[0], p[1], p[2]);
        s.iso[s.sc.index(static_cast<std::uint32_t>(q[0]), static_cast<std::uint32_t>(q[1]), static_cast<std::uint32_t>(q[2]))] = std::numeric_limits<float>::quiet_NaN();
    }
    for (const auto& p : infs) {
        const auto q = on_surface(p[0], p[1], p[2]);
        s.iso[s.sc.index(static_cast<std::uint32_t>(q[0]), static_cast<std::uint32_t>(q[1]), static_cast<std::uint32_t>(q[2]))] = std::numeric_limits<float>::infinity();
    }
    for (std::size_t i = 0; i < s.sc.kind.size(); ++i)
        if (is_wall_kind(s.sc.kind[i])) s.iso[i] = 7.0f;
    return s;
}

struct CellCounts {
    std::size_t wall[9] = {0};
    std::size_t nan_cells = 0, inf_cells = 0;
};
CellCounts count_cells(const Scene& sc, const std::vector<float>& iso) {
    CellCounts c;
    for (int z = 0; z + 1 < static_cast<int>(kShape[2]); ++z)
        for (int y = 0; y + 1 < static_cast<int>(kShape[1]); ++y)
            for (int x = 0; x + 1 < static_cast<int>(kShape[0]); ++x) {
                float v[8], sum = 0.0f;
                int wc = 0, nonwall = 0;
                bool nan = false, inf = false;
                for (int k = 0; k < 8; ++k) {
                    const int cx = x + (k & 1), cy = y + ((k >> 1) & 1), cz = z + ((k >> 2) & 1);
                    if (is_wall_cell(sc, cx, cy, cz)) {
                        ++wc;
                        v[k] = 0.0f;
                    } else {
                        v[k] = iso[sc.index(static_cast<std::uint32_t>(cx), static_cast<std::uint32_t>(cy), static_cast<std::uint32_t>(cz))];
                        sum += v[k];
                        ++nonwall;
                        nan = nan || std::isnan(v[k]);
                        inf = inf || std::isinf(v[k]);
                    }
                }
                if (wc > 0)
                    for (int k = 0; k < 8; ++k) {
                        const int cx = x + (k & 1), cy = y + ((k >> 1) & 1), cz = z + ((k >> 2) & 1);
                        if (is_wall_cell(sc, cx, cy, cz)) v[k] = nonwall > 0 ? sum / static_cast<float>(nonwall) : 1.0f;
                    }
                int inside = 0;
                for (int k = 0; k < 8; ++k) inside += v[k] >= 0.5f;
                if (inside == 0 || inside == 8) continue;
                ++c.wall[wc];
                c.nan_cells += nan;
                c.inf_cells += inf;
            }
    return c;
}

std::uint32_t host_pixel(const rr::HostScene& s, const float* o, const float* d, float t_start, float* rgb) {
    rr::RayCtx c{};
    c.scene.wm.flag = s.wall;
    for (int a = 0; a < 3; ++a) {
        c.scene.wm.lo[a] = 0;
        c.scene.wm.n[a] = s.n[a];
        c.scene.n[a] = s.n[a];
    }
    c.scene.phi = s.phi;
    c.iso = s.isovalue;
    c.index = s.index;
    c.max_level = s.max_level;
    c.offset_on = 1;
    const int own_lo[3] = {0, 0, 0}, per[3] = {0, 0, 0};
    rr::ray_region(own_lo, s.n, s.n, per, 0, c.ilo, c.ihi);
    rr::ray_region(own_lo, s.n, s.n, per, 1, c.wlo, c.whi);
    c.cells = 1;
    for (int a = 0; a < 3; ++a) {
        c.clo[a] = 0;
        c.chi[a] = s.n[a] - 1;
        c.cells = c.cells != 0 && c.chi[a] > c.clo[a];
        c.nadir[a] = s.sky_nadir[a];
        c.zenith[a] = s.sky_zenith[a];
        c.wall_colour[a] = s.wall_colour[a];
        c.liquid[a] = s.terminal_colour[a];
        c.fwd[a] = s.forward[a];
    }
    c.stats = nullptr;
    float p[3];
    for (int a = 0; a < 3; ++a) p[a] = o[a] + d[a] * t_start;
    const std::uint32_t key = rr::ray_trace_primary(&c, p, d, t_start, rgb);
    if (key == 0xFFFFFFFFu) turbolbm::render::cam::sky_colour(d, c.nadir, c.zenith, rgb);
    return key;
}

struct HostFrame {
    std::vector<std::uint32_t> key, packed;
};
HostFrame host_frame(const rd::RasterScene& rs, const std::vector<float>& phi, const std::vector<unsigned char>& wall, int depth) {
    const turbolbm::render::cam::Basis cam = m64b::make_cam({rs.camera.position[0], rs.camera.position[1], rs.camera.position[2]}, {rs.camera.look_at[0], rs.camera.look_at[1], rs.camera.look_at[2]}, {rs.camera.up[0], rs.camera.up[1], rs.camera.up[2]},
                                                        rs.camera.fov_y, rs.camera.near_distance, rs.camera.width, rs.camera.height);
    rr::HostScene sc = m64b::default_scene(static_cast<int>(kShape[0]), static_cast<int>(kShape[1]), static_cast<int>(kShape[2]), phi.data(), wall.data(), depth);
    sc.index = 1.33f;
    for (std::size_t k = 0; k < 3; ++k) {
        sc.sky_nadir[k] = rs.sky.nadir[k];
        sc.sky_zenith[k] = rs.sky.zenith[k];
        sc.wall_colour[k] = rs.wall_colour[k];
        sc.terminal_colour[k] = kSurfaceColour[k];
        sc.forward[k] = cam.f[k];
    }
    HostFrame f;
    f.key.resize(static_cast<std::size_t>(cam.width) * cam.height);
    f.packed.resize(f.key.size());
    for (std::uint32_t j = 0; j < cam.height; ++j)
        for (std::uint32_t i = 0; i < cam.width; ++i) {
            float d[3], rgb[3] = {0, 0, 0};
            turbolbm::render::cam::pixel_ray(cam, i, j, d);
            const std::size_t k = static_cast<std::size_t>(j) * cam.width + i;
            f.key[k] = host_pixel(sc, cam.p, d, turbolbm::render::cam::ray_start(cam, d), rgb);
            f.packed[k] = turbolbm::render::cam::pack_colour(rgb);
        }
    return f;
}

std::size_t key_differences(const HostFrame& h, const rd::Composite& dev) {
    std::size_t n = 0;
    for (std::size_t k = 0; k < h.key.size(); ++k) n += h.key[k] != dev.depth[k];
    return n;
}

int channel_worst(std::uint32_t a, std::uint32_t b) {
    int w = 0;
    for (int k = 0; k < 3; ++k) w = std::max(w, std::abs(static_cast<int>((a >> (8 * k)) & 255u) - static_cast<int>((b >> (8 * k)) & 255u)));
    return w;
}

#endif

}

TEST_CASE("Host cell functions against the device text, frames: a drop with a wall plate, wall pins and NaN and Inf values: hit mask and depth key equal at depth 0, colour within 1 LSB on 99 % of the hit pixels at depth 1; controls: a host without walls and a host without the non-finite values differ") {
#if M62_HAVE_ENGINE
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/host_trace.hpp (host_trace, HostScene, TraceStats)");
    M62_NEED_RASTER();
#if M64B_HAVE_SHADE && M62_HAVE_RASTER
    const HdScene hs = make_scene();
    const CellCounts cc = count_cells(hs.sc, hs.iso);
    MESSAGE("crossed dual cells by wall corners: 1: " << cc.wall[1] << ", 2: " << cc.wall[2] << ", 3: " << cc.wall[3] << ", 4: " << cc.wall[4] << ", 5 or more: " << cc.wall[5] + cc.wall[6] + cc.wall[7] << "; with a NaN corner " << cc.nan_cells << ", with an Inf corner " << cc.inf_cells);
    REQUIRE_MESSAGE(cc.wall[1] >= 10, "only " << cc.wall[1] << " crossed dual cells have 1 wall corner");
    REQUIRE_MESSAGE(cc.wall[2] >= 10, "only " << cc.wall[2] << " crossed dual cells have 2 wall corners");
    REQUIRE_MESSAGE(cc.wall[4] >= 20, "only " << cc.wall[4] << " crossed dual cells have 4 wall corners");
    REQUIRE_MESSAGE(cc.nan_cells >= 4, "only " << cc.nan_cells << " crossed dual cells have a NaN corner");
    REQUIRE_MESSAGE(cc.inf_cells >= 4, "only " << cc.inf_cells << " crossed dual cells have an Inf corner");

    const rd::RasterScene rs = iso_raster();
    std::vector<unsigned char> wall(hs.sc.kind.size());
    for (std::size_t i = 0; i < wall.size(); ++i) wall[i] = is_wall_kind(hs.sc.kind[i]);
    const std::vector<unsigned char> no_walls(wall.size(), 0);
    std::vector<float> finite_iso = hs.iso;
    for (float& v : finite_iso)
        if (!std::isfinite(v)) v = 0.0f;

    const RayRun dev0 = run_shaded_frame(hs.sc, hs.iso, {1, 1, 1}, rs, kIso, 0, 1.33f);
    const RayRun dev1 = run_shaded_frame(hs.sc, hs.iso, {1, 1, 1}, rs, kIso, 1, 1.33f);
    const std::size_t hits = covered_pixels(dev0.frame);
    REQUIRE_MESSAGE(hits >= 1500, "the device frame hits only " << hits << " pixels");

    const HostFrame h0 = host_frame(rs, hs.iso, wall, 0);
    const std::size_t key_diff = key_differences(h0, dev0.frame);
    std::size_t mask_diff = 0;
    for (std::size_t k = 0; k < h0.key.size(); ++k) mask_diff += (h0.key[k] != 0xFFFFFFFFu) != (dev0.frame.depth[k] != 0xFFFFFFFFu);
    const HostFrame h1 = host_frame(rs, hs.iso, wall, 1);
    std::size_t hits1 = 0, bad1 = 0;
    int worst1 = 0;
    for (std::size_t k = 0; k < h1.packed.size(); ++k)
        if (dev1.frame.depth[k] != 0xFFFFFFFFu) {
            ++hits1;
            const int w = channel_worst(h1.packed[k], dev1.frame.colour[k]);
            bad1 += w > 1;
            worst1 = std::max(worst1, w);
        }
    const std::size_t ctl_walls = key_differences(host_frame(rs, hs.iso, no_walls, 0), dev0.frame);
    const std::size_t ctl_finite = key_differences(host_frame(rs, finite_iso, wall, 0), dev0.frame);
    MESSAGE("host against device: " << hits << " device hit pixels at depth 0; hit mask differs in " << mask_diff << ", depth key in " << key_diff << "; depth 1 (index 1.33): " << bad1 << " of " << hits1 << " hit pixels above 1 LSB (worst " << worst1 << "); controls: host without walls "
                                    << ctl_walls << " depth keys differ, host without NaN and Inf " << ctl_finite);
    write_frame_png(output_dir("img_hostdev_cells") / "device_depth1.png", dev1.frame);
    CHECK_MESSAGE(mask_diff == 0, mask_diff << " pixels differ in the hit mask between the host tracer and the device at depth 0");
    CHECK_MESSAGE(key_diff == 0, key_diff << " depth keys differ between the host tracer and the device at depth 0");
    CHECK_MESSAGE(static_cast<double>(bad1) <= 0.01 * static_cast<double>(hits1), bad1 << " of " << hits1 << " hit pixels differ by more than 1 LSB at depth 1 (limit 1 %, worst " << worst1 << ")");
    CHECK_MESSAGE(ctl_walls >= 100, "the comparison does not see the walls (" << ctl_walls << " depth keys differ from a host without walls): the control is too weak");
    CHECK_MESSAGE(ctl_finite >= 3, "the comparison does not see the non-finite values (" << ctl_finite << " depth keys differ from a host without them): the control is too weak");
#endif
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("Host cell functions against the device text, triangles: the 256 corner sign cases give the same triangles, as ordered vertex triples bit for bit, on the host and on the device raster path") {
#if M62_HAVE_ENGINE
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/host_trace.hpp (host_trace, HostScene, TraceStats)");
    M62_NEED_RASTER();
#if M64B_HAVE_SHADE && M62_HAVE_RASTER
    const U3 shape{48, 48, 6};
    const Scene sc = empty_scene(shape);
    std::vector<float> iso(sc.cells(), 0.0f);
    m64b::Rng rng(256);
    std::size_t cases_with_triangles = 0;
    for (unsigned m = 0; m < 256; ++m) {
        const std::uint32_t bx = 3 * (m % 16), by = 3 * (m / 16);
        for (unsigned k = 0; k < 8; ++k) {
            const bool in = (m >> k) & 1u;
            const float u = static_cast<float>(rng.uniform());
            iso[sc.index(bx + (k & 1), by + ((k >> 1) & 1), 2 + ((k >> 2) & 1))] = in ? 0.55f + 0.4f * u : 0.05f + 0.4f * u;
        }
        cases_with_triangles += (m != 0 && m != 255);
    }
    REQUIRE(cases_with_triangles == 254);

    std::vector<unsigned char> wall(sc.cells(), 0);
    rr::RayCtx c{};
    c.scene.wm.flag = wall.data();
    for (int a = 0; a < 3; ++a) {
        c.scene.wm.lo[a] = 0;
        c.scene.wm.n[a] = static_cast<int>(shape[static_cast<std::size_t>(a)]);
        c.scene.n[a] = static_cast<int>(shape[static_cast<std::size_t>(a)]);
    }
    c.scene.phi = iso.data();
    c.iso = kIso;
    struct HostT {
        std::uint32_t cell, index;
        float v[9];
    };
    std::vector<HostT> host;
    std::size_t case_triangles = 0;
    for (int z = 0; z + 1 < static_cast<int>(shape[2]); ++z)
        for (int y = 0; y + 1 < static_cast<int>(shape[1]); ++y)
            for (int x = 0; x + 1 < static_cast<int>(shape[0]); ++x) {
                float v[8];
                unsigned cfg, cnt;
                rr::sh_corners(&c, x, y, z, v, &cfg, &cnt);
                for (unsigned i = 0; i < cnt; ++i) {
                    HostT t{};
                    t.cell = static_cast<std::uint32_t>(x) + shape[0] * (static_cast<std::uint32_t>(y) + shape[1] * static_cast<std::uint32_t>(z));
                    t.index = i;
                    rr::sh_triangle(&c, x, y, z, v, cfg, i, t.v);
                    host.push_back(t);
                    case_triangles += (z == 2 && x % 3 == 0 && y % 3 == 0);
                }
            }
    MESSAGE("triangles of the host functions: " << host.size() << " in all, " << case_triangles << " in the 256 case cells");
    REQUIRE_MESSAGE(host.size() >= 500, "only " << host.size() << " triangles");
    REQUIRE_MESSAGE(case_triangles >= 500, "only " << case_triangles << " triangles in the case cells");

    const IsoRun dev = run_iso_scene(sc, iso, {1, 1, 1}, iso_raster(), kIso, true);
    std::map<std::pair<std::uint32_t, std::uint32_t>, const TriRec*> by_key;
    std::size_t dev_n = 0, duplicates = 0;
    for (const auto& blk : dev.records)
        for (const TriRec& t : blk) {
            ++dev_n;
            duplicates += !by_key.emplace(std::make_pair(t.cell, t.index), &t).second;
        }
    std::size_t missing = 0, extra = 0, differ = 0, case_differ = 0;
    std::set<std::pair<std::uint32_t, std::uint32_t>> seen;
    const HostT* first_bad = nullptr;
    for (const HostT& h : host) {
        const auto key = std::make_pair(h.cell, h.index);
        seen.insert(key);
        const auto it = by_key.find(key);
        if (it == by_key.end()) {
            ++missing;
            continue;
        }
        bool same = true;
        for (int k = 0; k < 9; ++k) same = same && std::memcmp(&h.v[k], &it->second->v[static_cast<std::size_t>(k)], 4) == 0;
        if (!same) {
            ++differ;
            if (first_bad == nullptr) first_bad = &h;
        }
    }
    for (const auto& kv : by_key) extra += seen.count(kv.first) == 0;
    MESSAGE("device " << dev_n << " triangles (" << duplicates << " duplicate keys), host " << host.size() << ": missing on the device " << missing << ", extra on the device " << extra << ", vertex triples differing " << differ);
    if (first_bad != nullptr) {
        const TriRec& d = *by_key.at(std::make_pair(first_bad->cell, first_bad->index));
        std::ostringstream os;
        os << "first difference: cell " << first_bad->cell << " triangle " << first_bad->index << ", host";
        for (int k = 0; k < 9; ++k) os << " " << first_bad->v[k];
        os << ", device";
        for (int k = 0; k < 9; ++k) os << " " << d.v[static_cast<std::size_t>(k)];
        MESSAGE(os.str());
    }
    (void)case_differ;
    CHECK(duplicates == 0);
    CHECK_MESSAGE(missing == 0, missing << " host triangles are missing on the device");
    CHECK_MESSAGE(extra == 0, extra << " device triangles are not in the host set");
    CHECK_MESSAGE(differ == 0, differ << " triangles differ in their ordered vertex triple (the vertex order sets the sign of the geometric normal)");
#endif
#else
    M62_NEED_ENGINE();
#endif
}
