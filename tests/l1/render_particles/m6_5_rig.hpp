#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../../l0/render_particles/m6_5_iface.hpp"
#include "../render_walls/m6_2_rig.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm_m65 {

namespace m62 = turbolbm_m62;
namespace md = turbolbm::model;
namespace be = turbolbm::backend;
namespace sa = turbolbm::sim::api;
namespace lag = turbolbm::sim::lagrangian;
using U3 = std::array<std::uint32_t, 3>;
using V3 = m62::V3;

inline constexpr std::uint8_t kTracer = 0, kForceCarrying = 1;
inline constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;

struct P {
    V3 x{};
    bool force_carrying = false;
    bool active = true;
};

inline lag::ParticleRecord record_of(const P& p) {
    lag::ParticleRecord r{};
    for (int a = 0; a < 3; ++a) {
        const double f = std::floor(p.x[static_cast<std::size_t>(a)]);
        r.index[static_cast<std::size_t>(a)] = static_cast<std::int32_t>(f);
        r.offset[static_cast<std::size_t>(a)] = static_cast<float>(p.x[static_cast<std::size_t>(a)] - f);
    }
    r.active = p.active ? 1 : 0;
    r.kind = p.force_carrying ? kForceCarrying : kTracer;
    return r;
}
inline V3 xi_of(const lag::ParticleRecord& r) { return {r.index[0] + static_cast<double>(r.offset[0]), r.index[1] + static_cast<double>(r.offset[1]), r.index[2] + static_cast<double>(r.offset[2])}; }

struct Ref {
    bool in_view = false;
    bool edge = false;
    double px = 0, py = 0, z = 0, dist = 0;
    std::uint32_t ix = 0, iy = 0;
};

inline Ref reference_of(const m62::Basis64& b, const V3& xi) {
    Ref r;
    double xy[2];
    const bool in_front = m62::project64(b, xi, xy, &r.z);
    r.px = xy[0];
    r.py = xy[1];
    r.dist = m62::norm(m62::sub(xi, b.p));
    r.in_view = in_front && xy[0] >= 0.0 && xy[0] < b.width && xy[1] >= 0.0 && xy[1] < b.height;
    r.edge = std::abs(xy[0] - std::nearbyint(xy[0])) < 1e-3 || std::abs(xy[1] - std::nearbyint(xy[1])) < 1e-3;
    if (r.in_view) {
        r.ix = static_cast<std::uint32_t>(std::floor(xy[0]));
        r.iy = static_cast<std::uint32_t>(std::floor(xy[1]));
    }
    return r;
}

inline V3 ray_at(const m62::Basis64& b, double px, double py) {
    const double sx = (2.0 * px / b.width - 1.0) * b.h * b.aspect;
    const double sy = (1.0 - 2.0 * py / b.height) * b.h;
    return m62::unit(m62::add(m62::add(b.f, m62::mul(b.r, sx)), m62::mul(b.u, sy)));
}
inline V3 point_on_ray(const m62::Basis64& b, double px, double py, double t) { return m62::add(b.p, m62::mul(ray_at(b, px, py), t)); }

inline std::uint32_t grey_packed(double s, double lo, double hi) {
    const double g = std::min(1.0, std::max(0.0, (s - lo) / (hi - lo)));
    return m62::pack64({g, g, g});
}
inline std::uint32_t colour_packed(const std::array<float, 3>& c) { return m62::pack64({c[0], c[1], c[2]}); }

inline double speed_at(const std::vector<float>& u, const U3& shape, const std::array<bool, 3>& periodic, const std::array<std::int32_t, 3>& idx) {
    std::array<std::int64_t, 3> c{};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::int64_t L = shape[a], i = idx[a];
        c[a] = periodic[a] ? ((i % L) + L) % L : std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1);
    }
    const std::size_t N = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2];
    const std::size_t n = static_cast<std::size_t>(c[0]) + static_cast<std::size_t>(shape[0]) * (static_cast<std::size_t>(c[1]) + static_cast<std::size_t>(shape[1]) * static_cast<std::size_t>(c[2]));
    const double ux = u[n], uy = u[N + n], uz = u[2 * N + n];
    return std::sqrt(ux * ux + uy * uy + uz * uz);
}

inline std::vector<float> shear_u(const U3& shape) {
    const std::size_t N = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2];
    std::vector<float> u(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < shape[2]; ++z)
        for (std::uint32_t y = 0; y < shape[1]; ++y)
            for (std::uint32_t x = 0; x < shape[0]; ++x) u[x + static_cast<std::size_t>(shape[0]) * (y + static_cast<std::size_t>(shape[1]) * z)] = static_cast<float>(0.002 * y);
    return u;
}

struct Expected {
    std::uint32_t w = 0, h = 0;
    std::vector<int> owner;
    std::vector<std::uint8_t> exempt;
};
inline Expected expected_frame(const std::vector<Ref>& refs, std::uint32_t w, std::uint32_t h) {
    Expected e;
    e.w = w;
    e.h = h;
    e.owner.assign(static_cast<std::size_t>(w) * h, -1);
    e.exempt.assign(static_cast<std::size_t>(w) * h, 0);
    for (std::size_t k = 0; k < refs.size(); ++k) {
        const Ref& r = refs[k];
        if (!r.in_view) continue;
        const std::size_t at = static_cast<std::size_t>(r.iy) * w + r.ix;
        if (e.owner[at] < 0 || r.dist < refs[static_cast<std::size_t>(e.owner[at])].dist) e.owner[at] = static_cast<int>(k);
        if (r.edge)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const long x = static_cast<long>(r.ix) + dx, y = static_cast<long>(r.iy) + dy;
                    if (x >= 0 && y >= 0 && x < static_cast<long>(w) && y < static_cast<long>(h)) e.exempt[static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x)] = 1;
                }
    }
    return e;
}

#if M62_HAVE_ENGINE

namespace rd = turbolbm::render;

struct Setup {
    U3 blocks{1, 1, 1};
    std::array<bool, 3> periodic{false, false, false};
    m62::Scene scene;
    std::vector<float> u;
    bool two_way = false;
    std::vector<std::string> modules;
    bool graphics = true;
    std::vector<P> particles;
    rd::RasterScene raster;
    std::string colour_by;
    TracerCfg tracer;
    unsigned steps = 0;
};

inline md::ModelConfig tracer_config(const U3& shape, bool two_way, bool graphics, const std::vector<std::string>& extra = {}) {
    md::ModelConfig cfg = turbolbm_m61b::plain_config(shape);
    for (const std::string& m : extra) cfg.modules.push_back(m);
    if (two_way) cfg.modules.push_back("observe.sums");
    cfg.modules.push_back("particles");
    if (two_way) cfg.modules.push_back("particles.two_way");
    cfg.params["capacity"] = md::ParamValue{{2048.0}, false};
    cfg.params["kernel"] = md::ParamValue{{0.0}, false};
    cfg.params["integrator"] = md::ParamValue{{0.0}, false};
    if (graphics) M61B_NEED_HALO_REQUESTS(cfg);
    return cfg;
}

inline std::vector<float> floats_of(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

struct Prepared {
    std::unique_ptr<sa::Engine> eng;
    lag::ParticleImage image;
    std::vector<float> u_host;
    std::vector<m62::BlockBox> boxes;
};

inline Prepared prepare(const Setup& s) {
    be::Device* dev = &be::test_device();
    turbolbm::sim::DriverOptions dopt;
    dopt.allow_lagrangian = true;
    Prepared p;
    p.eng = sa::make_engine(s.blocks, s.periodic, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), tracer_config(s.scene.shape, s.two_way, s.graphics, s.modules), dopt);
    sa::Engine& eng = *p.eng;
    REQUIRE(eng.has_particles());
    const md::BitGroup* kind = eng.celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng.celltypes().elem());
    std::uint32_t code[5];
    for (int k = 0; k < 5; ++k) code[k] = kind->code(m62::kind_name(static_cast<m62::Kind>(k)));
    const std::size_t cells = s.scene.cells();
    std::vector<std::byte> ct(cells * width, std::byte{0});
    for (std::size_t i = 0; i < cells; ++i) std::memcpy(&ct[i * width], &code[s.scene.kind[i]], width);
    const std::vector<float> rho(cells, 1.0f), iso(cells, 0.5f);
    const std::vector<float> u = s.u.empty() ? std::vector<float>(3 * cells, 0.0f) : s.u;
    REQUIRE(u.size() == 3 * cells);
    eng.upload_initial("celltype", ct);
    eng.upload_initial("rho", turbolbm_m61b::bytes_of(rho));
    eng.upload_initial("u", turbolbm_m61b::bytes_of(u));
    eng.upload_initial("iso", turbolbm_m61b::bytes_of(iso));
    eng.setup();
    std::vector<lag::ParticleRecord> recs;
    for (const P& q : s.particles) recs.push_back(record_of(q));
    if (!recs.empty()) {
        const std::vector<std::uint64_t> ids = eng.particle_create(recs);
        REQUIRE(ids.size() == recs.size());
    }
    if (s.steps > 0) {
        eng.run(s.steps);
        eng.finish();
    }
    p.image = eng.particle_image();
    p.u_host = floats_of(eng.host("u").bytes);
    for (const auto& b : eng.partition()) p.boxes.push_back({b.offset, b.owned});
    return p;
}

struct Judge {
    std::size_t drawn_expected = 0, covered = 0, exempt = 0, mask_bad = 0, depth_bad = 0, colour_bad = 0;
    double worst_depth = 0;
    int worst_colour = 0;
};
inline Judge judge_tracers(const rd::Composite& f, const Expected& e, const std::vector<Ref>& refs, const std::vector<std::uint32_t>& colour, double depth_rel, int colour_lsb) {
    Judge j;
    for (std::size_t k = 0; k < f.colour.size(); ++k) {
        const bool cov = f.depth[k] != kEmpty;
        j.covered += cov;
        j.exempt += e.exempt[k];
        j.drawn_expected += e.owner[k] >= 0;
        if (e.exempt[k]) continue;
        if (cov != (e.owner[k] >= 0)) {
            ++j.mask_bad;
            continue;
        }
        if (!cov) continue;
        const std::size_t t = static_cast<std::size_t>(e.owner[k]);
        const double d = static_cast<double>(m62::float_of_key(f.depth[k]));
        const double rel = std::abs(d - refs[t].dist) / refs[t].dist;
        j.worst_depth = std::max(j.worst_depth, rel);
        j.depth_bad += rel > depth_rel;
        const int diff = m62::channel_diff(f.colour[k], colour[t]);
        j.worst_colour = std::max(j.worst_colour, diff);
        j.colour_bad += diff > colour_lsb;
    }
    return j;
}

struct Frames {
    rd::Composite frame;
    std::vector<std::uint32_t> counts;
};

inline Frames render_frame(Prepared& p, const Setup& s) {
    sa::ProbeFrameOptions opt;
    opt.width = s.raster.camera.width;
    opt.height = s.raster.camera.height;
    opt.every = 1;
    opt.colour_by = s.colour_by;
    m62::set_raster(opt, s.raster);
    M65_SET_TRACERS(opt, s.tracer);
    sa::ImageOutputs out(*p.eng, opt);
    Frames f;
    f.frame = m62::composite_of(out);
    if (s.tracer.count_points) f.counts = tracer_counts(out);
    return f;
}

inline rd::RasterScene outside_camera() { return m62::wall_box_raster(); }

inline rd::RasterScene inside_camera() {
    rd::RasterScene s = m62::wall_box_raster();
    s.camera.name = "inside";
    s.camera.position = {24.3f, 20.7f, 16.2f};
    s.camera.look_at = {40.1f, 22.2f, 17.9f};
    s.camera.fov_y = 1.04719755f;
    return s;
}

inline std::vector<V3> image_positions(const lag::ParticleImage& im) {
    std::vector<V3> v;
    for (const lag::ParticleRecord& r : im.owned) v.push_back(xi_of(r));
    return v;
}

inline std::filesystem::path output_dir(const std::string& test) { return m62::output_dir(test); }

inline void write_frame_csv(const std::filesystem::path& path, const rd::Composite& f) {
    std::ofstream csv(path);
    csv << "i,j,depth_key,colour\n";
    for (std::uint32_t y = 0; y < f.h; ++y)
        for (std::uint32_t x = 0; x < f.w; ++x) {
            const std::size_t k = static_cast<std::size_t>(y) * f.w + x;
            csv << x << "," << y << "," << f.depth[k] << "," << f.colour[k] << "\n";
        }
}

inline void write_reference_csv(const std::filesystem::path& path, const std::vector<Ref>& refs, const std::vector<std::uint32_t>& colour, const Expected& e) {
    std::ofstream csv(path);
    csv << "id,in_view,edge,px,py,ix,iy,dist,ref_colour,wins\n";
    for (std::size_t k = 0; k < refs.size(); ++k) {
        const bool wins = refs[k].in_view && e.owner[static_cast<std::size_t>(refs[k].iy) * e.w + refs[k].ix] == static_cast<int>(k);
        csv << k << "," << refs[k].in_view << "," << refs[k].edge << "," << refs[k].px << "," << refs[k].py << "," << refs[k].ix << "," << refs[k].iy << "," << refs[k].dist << "," << colour[k] << "," << wins << "\n";
    }
}

#endif

}
