#pragma once

#include "../render_isosurface/m6_3_rig.hpp"
#include "../../l0/render_rays/m6_4a_iface.hpp"

namespace turbolbm_m64a {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

template <class S>
void set_raytrace_settings(S& st) {
    if constexpr (requires { st.raytrace = true; }) {
        st.raytrace = true;
    } else {
        FAIL("interface missing: RenderSettings::raytrace (bool; tests/l0/render_rays/m6_4a_iface.hpp (3))");
    }
}

template <class Opt>
void set_raytrace_option(Opt& o) {
    if constexpr (requires { o.raytrace = true; }) {
        o.raytrace = true;
    } else {
        FAIL("interface missing: ProbeFrameOptions::raytrace (bool; tests/l0/render_rays/m6_4a_iface.hpp (3))");
    }
}

struct RayRun {
    rd::Composite frame;
    std::vector<rd::Frame> block_frames;
    std::vector<BlockBox> blocks;
};

using CutSet = std::array<std::vector<std::uint32_t>, 3>;

inline std::unique_ptr<sa::Engine> make_cut_engine(const Scene& sc, const std::vector<float>& iso, const CutSet& cuts, const std::array<bool, 3>& periodic) {
    be::Device* dev = &be::test_device();
    md::ModelConfig cfg = turbolbm_m61b::plain_config(sc.shape);
    M61B_NEED_HALO_REQUESTS(cfg);
    turbolbm::sim::BlockGroupConfig g;
    g.partition.global = cfg.block.owned;
    g.partition.cuts = cuts;
    g.partition.periodic = periodic;
    g.partition.devices = 1;
    g.model = cfg;
    std::unique_ptr<sa::Engine> eng = sa::make_group_engine(std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), std::move(g));
    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng->celltypes().elem());
    std::uint32_t code[5];
    for (int k = 0; k < 5; ++k) code[k] = kind->code(kind_name(static_cast<Kind>(k)));
    std::vector<std::byte> ct(sc.cells() * width, std::byte{0});
    for (std::size_t i = 0; i < sc.cells(); ++i) std::memcpy(&ct[i * width], &code[sc.kind[i]], width);
    const std::vector<float> rho(sc.cells(), 1.0f), u(3 * sc.cells(), 0.0f);
    REQUIRE(iso.size() == sc.cells());
    eng->upload_initial("celltype", ct);
    eng->upload_initial("rho", turbolbm_m61b::bytes_of(rho));
    eng->upload_initial("u", turbolbm_m61b::bytes_of(u));
    eng->upload_initial("iso", turbolbm_m61b::bytes_of(iso));
    eng->setup();
    return eng;
}

inline RayRun run_scene_frame(const Scene& sc, const std::vector<float>& iso, const U3& blocks, rd::RasterScene rs, float isovalue, bool raytrace, const std::array<bool, 3>& periodic = {false, false, false}, const CutSet* cuts = nullptr) {
    enable_iso(rs, isovalue, kSurfaceColour, false);
    std::unique_ptr<sa::Engine> eng = cuts ? make_cut_engine(sc, iso, *cuts, periodic) : make_iso_engine(sc, iso, blocks, periodic);
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    opt.iso_field = "iso";
    set_raster(opt, rs);
    if (raytrace) set_raytrace_option(opt);
    sa::ImageOutputs out(*eng, opt);
    RayRun r;
    r.frame = composite_of(out);
    r.block_frames = last_block_frames(out);
    for (const auto& p : eng->partition()) r.blocks.push_back({p.offset, p.owned});
    return r;
}

constexpr double kI4DepthTol = 0.00023;
constexpr double kI4MaskShare = 1.1e-4;
struct RayVerdict {
    std::size_t covered_ray = 0, covered_raster = 0, both = 0, mask_diff = 0, depth_bad = 0;
    double worst = 0.0;
};
inline RayVerdict compare_frames(const rd::Composite& ray, const rd::Composite& raster) {
    RayVerdict v;
    for (std::size_t k = 0; k < ray.depth.size(); ++k) {
        const bool a = ray.depth[k] != 0xFFFFFFFFu, b = raster.depth[k] != 0xFFFFFFFFu;
        v.covered_ray += a;
        v.covered_raster += b;
        v.mask_diff += a != b;
        if (a && b) {
            ++v.both;
            const double d = std::fabs(static_cast<double>(turbolbm_m62::float_of_key(ray.depth[k])) - static_cast<double>(turbolbm_m62::float_of_key(raster.depth[k])));
            v.worst = std::max(v.worst, d);
            v.depth_bad += d > kI4DepthTol;
        }
    }
    return v;
}
inline std::size_t depth_differs(const rd::Composite& a, const rd::Composite& b) {
    std::size_t n = 0;
    for (std::size_t k = 0; k < a.depth.size(); ++k) n += a.depth[k] != b.depth[k];
    return n;
}

inline std::size_t covered_pixels(const rd::Composite& f) {
    std::size_t n = 0;
    for (std::uint32_t d : f.depth) n += d != 0xFFFFFFFFu;
    return n;
}

#endif

}
