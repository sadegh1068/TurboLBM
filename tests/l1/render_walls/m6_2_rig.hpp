#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "m6_2_ref.hpp"
#include "../render_read_only/m61b_rig.hpp"

#if __has_include("render/image/image.hpp")
#include "render/image/image.hpp"
#define M62_HAVE_IMAGE_WRITER 1
#else
#define M62_HAVE_IMAGE_WRITER 0
#endif

#if M62_HAVE_RASTER && M61B_HAVE_IMAGES
#define M62_HAVE_ENGINE 1
#else
#define M62_HAVE_ENGINE 0
#endif
#define M62_NEED_ENGINE() \
    do { if (!M62_HAVE_ENGINE) FAIL("interface missing: src/render/raster/*.hpp and src/render/core, src/sim/api/images*.hpp"); } while (0)

namespace turbolbm_m62 {

namespace md = turbolbm::model;
namespace be = turbolbm::backend;
namespace sa = turbolbm::sim::api;
using U3 = std::array<std::uint32_t, 3>;

#if M62_HAVE_ENGINE

namespace rd = turbolbm::render;

inline md::ModelConfig scene_config(const U3& shape) {
    md::ModelConfig cfg = turbolbm_m61b::plain_config(shape);
    M61B_NEED_HALO_REQUESTS(cfg);
    return cfg;
}

inline std::unique_ptr<sa::Engine> make_scene_engine(const Scene& sc, const U3& blocks, const std::array<bool, 3>& periodic = {false, false, false}, const turbolbm::sim::DriverOptions& dopt = turbolbm::sim::DriverOptions{}) {
    be::Device* dev = &be::test_device();
    std::unique_ptr<sa::Engine> eng =
        sa::make_engine(blocks, periodic, std::span<be::Device* const>(&dev, 1), turbolbm_m61b::modules(), scene_config(sc.shape), dopt);
    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(eng->celltypes().elem());
    std::uint32_t code[5];
    for (int k = 0; k < 5; ++k) code[k] = kind->code(kind_name(static_cast<Kind>(k)));
    std::vector<std::byte> ct(sc.cells() * width, std::byte{0});
    for (std::size_t i = 0; i < sc.cells(); ++i) std::memcpy(&ct[i * width], &code[sc.kind[i]], width);
    const std::vector<float> rho(sc.cells(), 1.0f), u(3 * sc.cells(), 0.0f), iso(sc.cells(), 0.5f);
    eng->upload_initial("celltype", ct);
    eng->upload_initial("rho", turbolbm_m61b::bytes_of(rho));
    eng->upload_initial("u", turbolbm_m61b::bytes_of(u));
    eng->upload_initial("iso", turbolbm_m61b::bytes_of(iso));
    eng->setup();
    return eng;
}

struct Run {
    rd::Composite frame;
    std::vector<std::vector<std::uint32_t>> counts;
    std::vector<BlockBox> blocks;
    std::vector<std::uint32_t> triangle_counts;
    std::vector<rd::Frame> block_frames;
};

template <class Out>
rd::Composite composite_of(Out& out) {
    if constexpr (requires { composite_now(out); }) {
        return composite_now(out);
    } else {
        FAIL("interface missing: sim::api::composite_now(ImageOutputs&) in images_test.hpp");
        return {};
    }
}
template <class Out>
std::vector<std::vector<std::uint32_t>> counts_of(Out& out) {
    if constexpr (requires { last_fragment_counts(out); }) {
        return last_fragment_counts(out);
    } else {
        FAIL("interface missing: sim::api::last_fragment_counts(const ImageOutputs&) in images_test.hpp");
        return {};
    }
}
template <class Out>
std::vector<std::uint32_t> triangle_counts_of(Out& out) {
    if constexpr (requires { last_triangle_fragments(out); }) {
        return last_triangle_fragments(out);
    } else {
        FAIL("interface missing: sim::api::last_triangle_fragments(const ImageOutputs&) in images_test.hpp (tests/l0/render_walls/m6_2_iface.hpp (7))");
        return {};
    }
}
template <class Opt>
void set_raster(Opt& o, const rd::RasterScene& s) {
    if constexpr (requires { o.raster = s; }) {
        o.raster = s;
    } else {
        FAIL("interface missing: ProbeFrameOptions::raster (std::optional<render::RasterScene>)");
    }
}

template <class Scn>
void add_test_triangle(Scn& rs, const std::array<std::array<float, 3>, 3>& v, const std::array<float, 3>& colour) {
    if constexpr (requires { rs.test_triangles; }) {
        typename std::decay_t<decltype(rs.test_triangles)>::value_type t{};
        t.v = v;
        t.colour = colour;
        rs.test_triangles.push_back(t);
    } else {
        FAIL("interface missing: RasterScene::test_triangles (test-only submission of free triangles, I9; tests/l0/render_walls/m6_2_iface.hpp (6))");
    }
}

inline Run render_scene(const Scene& sc, const U3& blocks, const rd::RasterScene& rs, const std::array<bool, 3>& periodic = {false, false, false}, bool want_triangle_counts = false) {
    std::unique_ptr<sa::Engine> eng = make_scene_engine(sc, blocks, periodic);
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    set_raster(opt, rs);
    sa::ImageOutputs out(*eng, opt);
    Run r;
    r.frame = composite_of(out);
    if (rs.count_fragments) r.counts = counts_of(out);
    if (want_triangle_counts) r.triangle_counts = triangle_counts_of(out);
    for (const auto& p : eng->partition()) r.blocks.push_back({p.offset, p.owned});
    return r;
}

inline std::filesystem::path output_dir(const std::string& test) {
    const std::filesystem::path dir = std::filesystem::current_path() / "test-output" / test;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir;
}

inline void write_frame_png(const std::filesystem::path& path, const rd::Composite& f) {
#if M62_HAVE_IMAGE_WRITER
    std::vector<std::uint8_t> rgba(4 * f.colour.size());
    for (std::size_t i = 0; i < f.colour.size(); ++i) {
        rgba[4 * i + 0] = static_cast<std::uint8_t>(f.colour[i] & 0xFF);
        rgba[4 * i + 1] = static_cast<std::uint8_t>((f.colour[i] >> 8) & 0xFF);
        rgba[4 * i + 2] = static_cast<std::uint8_t>((f.colour[i] >> 16) & 0xFF);
        rgba[4 * i + 3] = 255;
    }
    turbolbm::render::write_png(path, f.w, f.h, rgba.data(), turbolbm::render::PngMode::stored);
#else
    (void)path;
    (void)f;
#endif
}

#endif

}
