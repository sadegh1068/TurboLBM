#pragma once

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>

#include "../../l1/render_rays/m6_4a_rig.hpp"
#include "../../l0/render_optics/m6_4b_iface.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm_m64b {

using namespace turbolbm_m64a;

#if M62_HAVE_ENGINE

inline RayRun run_shaded_frame(const Scene& sc, const std::vector<float>& iso, const U3& blocks, rd::RasterScene rs, float isovalue, int depth, float index) {
    enable_iso(rs, isovalue, kSurfaceColour, false);
    std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, iso, blocks);
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    opt.iso_field = "iso";
    set_raster(opt, rs);
    set_raytrace_option(opt);
    m64b::set_ray_shading(opt, depth, index);
    sa::ImageOutputs out(*eng, opt);
    RayRun r;
    r.frame = composite_of(out);
    r.block_frames = last_block_frames(out);
    for (const auto& p : eng->partition()) r.blocks.push_back({p.offset, p.owned});
    return r;
}

using turbolbm_m61b::bytes_of;

constexpr U3 kFs{24, 24, 24};

template <class Cfg>
bool request_fs_halos(Cfg& c) {
    if constexpr (requires { c.component_halos; }) {
        using R = typename std::decay_t<decltype(c.component_halos)>::value_type;
        c.component_halos.push_back(R{"celltype", 2, md::HaloShape::full});
        c.component_halos.push_back(R{"fill_level", 2, md::HaloShape::full});
        return true;
    } else {
        return false;
    }
}

inline md::ModelConfig fs_model(bool halo_requests) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "free_surface"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{kFs, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.6}, false};
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, -2.0e-5}, false};
    cfg.params["sigma"] = md::ParamValue{{0.0}, false};
    cfg.params["velocity_clamp"] = md::ParamValue{{0.57735027}, false};
    cfg.params["mark_epsilon"] = md::ParamValue{{0.0}, false};
    if (halo_requests && !request_fs_halos(cfg)) FAIL("interface missing: ModelConfig::component_halos");
    return cfg;
}

inline bool fs_is_wall(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x == 0 || y == 0 || z == 0 || x + 1 == kFs[0] || y + 1 == kFs[1] || z + 1 == kFs[2]; }

struct FsScene {
    std::function<bool(std::uint32_t, std::uint32_t, std::uint32_t)> wall;
    std::function<double(std::uint32_t, std::uint32_t, std::uint32_t)> fill;
};
inline FsScene fs_drop_scene(const std::array<double, 4>& drop) {
    return {[](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return fs_is_wall(x, y, z); },
            [drop](std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const double r = std::sqrt((x - drop[0]) * (x - drop[0]) + (y - drop[1]) * (y - drop[1]) + (z - drop[2]) * (z - drop[2]));
                return std::fmin(std::fmax(0.5 - (r - drop[3]), 0.0), 1.0);
            }};
}
inline FsScene fs_pool_scene() {
    return {[](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return fs_is_wall(x, y, z) || (x >= 12 && x <= 22 && y >= 12 && y <= 22 && z >= 13 && z <= 14); },
            [](std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const double m = std::fmin(std::fmin(std::fmin(17.0 - z, z - 14.0), std::fmin(x - 12.5, 21.5 - x)), std::fmin(y - 12.5, 21.5 - y));
                return std::fmin(std::fmax(0.5 + m, 0.0), 1.0);
            }};
}

inline std::unique_ptr<sa::Engine> fs_engine_scene(const U3& blocks, bool halo_requests, const FsScene& fs) {
    be::Device* dev = &be::test_device();
    std::unique_ptr<sa::Engine> eng = sa::make_engine(blocks, {false, false, false}, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), fs_model(halo_requests), turbolbm::sim::DriverOptions{});
    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng->celltypes().elem());
    const std::uint32_t fluid = kind->code("fluid"), wall = kind->code("wall");
    const std::size_t n = static_cast<std::size_t>(kFs[0]) * kFs[1] * kFs[2];
    std::vector<std::byte> ct(n * width, std::byte{0});
    std::vector<float> phi(n, 0.0f);
    for (std::uint32_t z = 0; z < kFs[2]; ++z)
        for (std::uint32_t y = 0; y < kFs[1]; ++y)
            for (std::uint32_t x = 0; x < kFs[0]; ++x) {
                const std::size_t i = x + static_cast<std::size_t>(kFs[0]) * (y + static_cast<std::size_t>(kFs[1]) * z);
                const bool is_wall = fs.wall(x, y, z);
                std::memcpy(&ct[i * width], is_wall ? &wall : &fluid, width);
                if (!is_wall) phi[i] = static_cast<float>(fs.fill(x, y, z));
            }
    const std::vector<float> rho(n, 1.0f), u(3 * n, 0.0f);
    eng->upload_initial("celltype", ct);
    eng->upload_initial("rho", bytes_of(rho));
    eng->upload_initial("u", bytes_of(u));
    eng->upload_initial("fill_level", bytes_of(phi));
    eng->setup();
    return eng;
}
inline std::unique_ptr<sa::Engine> fs_engine(const U3& blocks, bool halo_requests) { return fs_engine_scene(blocks, halo_requests, fs_drop_scene({12.0, 12.0, 15.0, 6.0})); }

inline rd::RasterScene fs_raster(std::uint32_t w, std::uint32_t h) {
    rd::RasterScene s;
    s.camera.name = "fs";
    s.camera.position = {-20.3f, -15.7f, 30.2f};
    s.camera.look_at = {11.6f, 11.9f, 10.3f};
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = 0.872664626f;
    s.camera.near_distance = 1.0f;
    s.camera.width = w;
    s.camera.height = h;
    s.wall_colour = {0.9f, 0.6f, 0.3f};
    s.sky.nadir = {0.0f, 0.0f, 0.0f};
    s.sky.zenith = {1.0f, 1.0f, 1.0f};
    return s;
}

constexpr U3 kPlain{48, 40, 32};
inline std::unique_ptr<sa::Engine> plain_engine(const U3& blocks, bool graphics) {
    md::ModelConfig cfg = turbolbm_m61b::plain_config(kPlain);
    if (graphics) M61B_NEED_HALO_REQUESTS(cfg);
    return turbolbm_m61b::make_plain_engine(kPlain, blocks, cfg);
}
inline rd::RasterScene plain_raster(std::uint32_t w, std::uint32_t h) {
    rd::RasterScene s = wall_box_raster();
    s.camera.name = "plain";
    s.camera.width = w;
    s.camera.height = h;
    return s;
}

constexpr U3 kThermal{32, 32, 32};
inline md::ModelConfig thermal_config(bool graphics) {
    md::ModelConfig cfg = turbolbm_m61b::plain_config(kThermal);
    cfg.modules.erase(std::remove(cfg.modules.begin(), cfg.modules.end(), std::string("force.uniform")), cfg.modules.end());
    cfg.params.erase("body_force");
    cfg.modules.push_back("thermal.d3q7");
    cfg.modules.push_back("particles");
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{1.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, -2.0e-5}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    cfg.params["capacity"] = md::ParamValue{{1024.0}, false};
    cfg.params["kernel"] = md::ParamValue{{0.0}, false};
    cfg.params["integrator"] = md::ParamValue{{0.0}, false};
    if (graphics) M61B_NEED_HALO_REQUESTS(cfg);
    return cfg;
}
inline std::unique_ptr<sa::Engine> thermal_engine(const U3& blocks, bool graphics) {
    be::Device* dev = &be::test_device();
    turbolbm::sim::DriverOptions dopt;
    dopt.allow_lagrangian = true;
    std::unique_ptr<sa::Engine> eng = sa::make_engine(blocks, {true, true, true}, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), thermal_config(graphics), dopt);
    const turbolbm_m61b::Initial s = turbolbm_m61b::initial_state(kThermal, eng->celltypes());
    const std::size_t n = static_cast<std::size_t>(kThermal[0]) * kThermal[1] * kThermal[2];
    std::vector<float> T(n);
    for (std::uint32_t z = 0; z < kThermal[2]; ++z)
        for (std::uint32_t y = 0; y < kThermal[1]; ++y)
            for (std::uint32_t x = 0; x < kThermal[0]; ++x)
                T[x + static_cast<std::size_t>(kThermal[0]) * (y + static_cast<std::size_t>(kThermal[1]) * z)] = static_cast<float>(1.0 + 0.2 * std::sin(6.283185307179586 * x / kThermal[0]) * std::cos(6.283185307179586 * y / kThermal[1]) * std::sin(3.141592653589793 * z / kThermal[2]));
    eng->upload_initial("celltype", s.celltype);
    eng->upload_initial("rho", s.rho);
    eng->upload_initial("u", s.u);
    eng->upload_initial("iso", s.iso);
    eng->upload_initial("T", bytes_of(T));
    eng->setup();
    Rng rng(64);
    std::vector<turbolbm::sim::lagrangian::ParticleRecord> recs;
    for (int k = 0; k < 64; ++k) {
        turbolbm::sim::lagrangian::ParticleRecord r{};
        const double p[3] = {rng.uniform(3.0, 28.0), rng.uniform(3.0, 28.0), rng.uniform(3.0, 28.0)};
        for (int a = 0; a < 3; ++a) {
            const int c = static_cast<int>(std::floor(p[a] + 0.5));
            r.index[static_cast<std::size_t>(a)] = c;
            r.offset[static_cast<std::size_t>(a)] = static_cast<float>(p[a] - c);
        }
        r.active = 1;
        r.kind = 0;
        recs.push_back(r);
    }
    eng->particle_create(std::move(recs));
    return eng;
}
inline rd::RasterScene thermal_raster(std::uint32_t w, std::uint32_t h) {
    rd::RasterScene s = wall_box_raster();
    s.camera.name = "thermal";
    s.camera.position = {-24.3f, 16.7f, 40.2f};
    s.camera.look_at = {15.6f, 15.4f, 12.8f};
    s.camera.width = w;
    s.camera.height = h;
    return s;
}

inline std::vector<std::byte> particle_bytes(sa::Engine& eng) {
    std::vector<std::byte> out;
    if (!eng.has_particles()) return out;
    const turbolbm::sim::lagrangian::ParticleImage img = eng.particle_image();
    auto put = [&out](const void* p, std::size_t n) {
        const std::byte* b = static_cast<const std::byte*>(p);
        out.insert(out.end(), b, b + n);
    };
    for (const auto& r : img.owned) {
        put(&r.id, sizeof r.id);
        put(r.index.data(), sizeof r.index);
        put(r.offset.data(), sizeof r.offset);
        put(&r.active, 1);
        put(&r.kind, 1);
        put(r.force.data(), sizeof r.force);
        put(r.u_prev.data(), sizeof r.u_prev);
        put(&r.u_prev_valid, 1);
    }
    return out;
}

inline double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

#endif

}
