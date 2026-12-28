#include "m6_4b_rig.hpp"

namespace {

using namespace turbolbm_m64b;

#if M62_HAVE_ENGINE

struct FsRun {
    rd::Composite frame0, frame;
    std::vector<rd::Frame> block_frames;
    std::vector<float> phi;
    std::vector<BlockBox> blocks;
    double seconds = 0;
};

rd::RasterScene fs_scene() {
    rd::RasterScene rs = fs_raster(kImgW, kImgH);
    enable_iso(rs, kIso, kSurfaceColour, false);
    return rs;
}
sa::ProbeFrameOptions fs_options(const rd::RasterScene& rs, std::uint64_t every) {
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = every;
    opt.iso_field = "fill_level";
    set_raster(opt, rs);
    set_raytrace_option(opt);
    m64b::set_ray_shading(opt, 1, 1.333f);
    return opt;
}

FsRun run_fs(const U3& blocks, unsigned steps, bool keep_extra, const FsScene& fs, bool controls) {
    const auto t0 = std::chrono::steady_clock::now();
    FsRun r;
    std::unique_ptr<sa::Engine> eng = fs_engine_scene(blocks, true, fs);
    const rd::RasterScene rs = fs_scene();
    {
        sa::ImageOutputs out(*eng, fs_options(rs, steps));
        if (controls) r.frame0 = composite_of(out);
        eng->run(steps);
        REQUIRE(eng->step() == steps);
        CHECK_MESSAGE(sa::last_frame_time(out) == steps, "the frame has time " << sa::last_frame_time(out));
        r.frame = out.composite();
        r.block_frames = last_block_frames(out);
    }
    for (const auto& p : eng->partition()) r.blocks.push_back({p.offset, p.owned});
    if (keep_extra) {
        const std::vector<std::byte> b = eng->host("fill_level").bytes;
        r.phi.resize(b.size() / 4);
        std::memcpy(r.phi.data(), b.data(), b.size());
    }
    if (controls) {
        rd::RasterScene rs2 = rs;
        rs2.isosurface->isovalue = kIso + 0x1p-20f;
        sa::ImageOutputs out2(*eng, fs_options(rs2, 1000000));
        const rd::Composite moved = composite_of(out2);
        std::size_t differ = 0;
        for (std::size_t k = 0; k < moved.depth.size(); ++k) differ += moved.depth[k] != r.frame.depth[k];
        MESSAGE("control: isovalue + 2^-20: " << differ << " of " << moved.depth.size() << " depth keys differ");
        CHECK_MESSAGE(differ >= 20, "the comparison does not see a vertex moved by a few ulp (" << differ << " depth keys differ): the control is too weak");
    }
    eng->finish();
    r.seconds = seconds_since(t0);
    return r;
}

struct Counts {
    std::size_t hits = 0, stay_surface = 0, stay_wall = 0, cross = 0, ambiguous = 0, stay_diff = 0, cross_diff = 0, stay_touch = 0;
    int cross_worst = 0;
};

#if M64B_HAVE_SHADE && M62_HAVE_RASTER
Counts classify(const FsRun& one, const FsRun& eight, const rd::RasterScene& rs, const FsScene& fs) {
    constexpr int N = 24;
    std::vector<unsigned char> wall(static_cast<std::size_t>(N) * N * N, 0);
    for (int z = 0; z < N; ++z)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) wall[static_cast<std::size_t>(x + N * (y + N * z))] = fs.wall(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z));
    const turbolbm::render::ray::HostScene sc = m64b::default_scene(N, N, N, one.phi.data(), wall.data(), 1);
    const turbolbm::render::cam::Basis cam = m64b::make_cam({rs.camera.position[0], rs.camera.position[1], rs.camera.position[2]}, {rs.camera.look_at[0], rs.camera.look_at[1], rs.camera.look_at[2]}, {rs.camera.up[0], rs.camera.up[1], rs.camera.up[2]},
                                                        rs.camera.fov_y, rs.camera.near_distance, rs.camera.width, rs.camera.height);
    const float cut = 12.0f, margin = 1e-3f;
    auto inside = [&](const float* p, const int* bit) {
        for (int a = 0; a < 3; ++a) {
            const float lo = bit[a] ? cut + margin : -0.5f, hi = bit[a] ? N - 0.5f : cut - margin;
            if (p[a] < lo || p[a] > hi) return false;
        }
        return true;
    };
    Counts c;
    for (std::uint32_t j = 0; j < cam.height; ++j)
        for (std::uint32_t i = 0; i < cam.width; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * cam.width + i;
            if (one.frame.depth[k] == 0xFFFFFFFFu) continue;
            ++c.hits;
            float d[3], rgb[3];
            turbolbm::render::cam::pixel_ray(cam, i, j, d);
            const float t = turbolbm_m62::float_of_key(one.frame.depth[k]);
            const float x[3] = {cam.p[0] + t * d[0], cam.p[1] + t * d[1], cam.p[2] + t * d[2]};
            turbolbm::render::ray::TraceStats st;
            st.record = true;
            turbolbm::render::ray::host_trace(sc, cam.p, d, turbolbm::render::cam::ray_start(cam, d), rgb, &st);
            bool ambiguous = false;
            int bit[3];
            for (int a = 0; a < 3; ++a) {
                bit[a] = x[a] >= cut ? 1 : 0;
                ambiguous = ambiguous || std::fabs(x[a] - cut) < margin;
            }
            bool stays = !ambiguous;
            for (const auto& seg : st.secondary) stays = stays && inside(seg.data(), bit) && inside(seg.data() + 3, bit);
            int w = 0;
            for (int q = 0; q < 3; ++q) w = std::max(w, std::abs(static_cast<int>((one.frame.colour[k] >> (8 * q)) & 255u) - static_cast<int>((eight.frame.colour[k] >> (8 * q)) & 255u)));
            if (ambiguous) {
                ++c.ambiguous;
            } else if (stays) {
                (st.secondary.empty() ? c.stay_wall : c.stay_surface) += 1;
                c.stay_diff += w != 0;
                if (!st.secondary.empty()) {
                    bool touch = false;
                    for (int a = 0; a < 3; ++a) {
                        const int cc = std::min(std::max(static_cast<int>(std::floor(x[a])), 0), N - 2);
                        touch = touch || (bit[a] ? cc - 1 < static_cast<int>(cut) : cc + 2 >= static_cast<int>(cut));
                    }
                    c.stay_touch += touch;
                }
            } else {
                ++c.cross;
                c.cross_diff += w != 0;
                c.cross_worst = std::max(c.cross_worst, w);
            }
        }
    return c;
}
#endif

struct SceneDef {
    const char* name;
    FsScene fs;
    bool cut_through;
};

void i8_scene(const SceneDef& sd, unsigned steps) {
    const std::string tag = std::string("img_i8_free_surface_ray_") + std::to_string(steps) + (sd.cut_through ? "" : "_octant");
    const rd::RasterScene rs = fs_scene();
    const FsRun one = run_fs({1, 1, 1}, steps, true, sd.fs, sd.cut_through);
    const FsRun eight = run_fs({2, 2, 2}, steps, false, sd.fs, false);
    MESSAGE(std::string(sd.name) << ": free surface 24^3, " << steps << " steps, raytraced frame (depth 1): 1 block " << one.seconds << " s, 2 x 2 x 2 blocks " << eight.seconds << " s (other processes on the machine are not controlled)");
    REQUIRE(one.frame.depth.size() == eight.frame.depth.size());
    REQUIRE(eight.blocks.size() == 8);
    for (const BlockBox& b : eight.blocks) CHECK_MESSAGE((b.owned[0] == 12 && b.owned[1] == 12 && b.owned[2] == 12), "a block owns " << b.owned[0] << " x " << b.owned[1] << " x " << b.owned[2] << " cells, the test assumes the cuts at 12");
    std::size_t depth_diff = 0, mask_diff = 0, colour_diff = 0, covered = 0;
    std::vector<std::string> first;
    for (std::size_t k = 0; k < one.frame.depth.size(); ++k) {
        const bool a = one.frame.depth[k] != 0xFFFFFFFFu, b = eight.frame.depth[k] != 0xFFFFFFFFu;
        covered += a;
        depth_diff += one.frame.depth[k] != eight.frame.depth[k];
        mask_diff += a != b;
        colour_diff += one.frame.colour[k] != eight.frame.colour[k];
        if (one.frame.depth[k] != eight.frame.depth[k] && first.size() < 20) first.push_back(std::to_string(k % one.frame.w) + "," + std::to_string(k / one.frame.w) + "," + std::to_string(one.frame.depth[k]) + "," + std::to_string(eight.frame.depth[k]));
    }
    if (!first.empty()) {
        std::ofstream csv(output_dir(tag) / "first_differences.csv");
        csv << "i,j,depth_one,depth_eight\n";
        for (const std::string& l : first) csv << l << "\n";
    }
    write_frame_png(output_dir(tag) / "frame_one_block.png", one.frame);
    MESSAGE(std::string(sd.name) << ": the frame covers " << covered << " pixels; depth keys differ in " << depth_diff << ", the hit mask in " << mask_diff << ", the colour in " << colour_diff << " pixels (1 block against 2 x 2 x 2 blocks)");
    CHECK_MESSAGE(covered >= 300, "the frame covers only " << covered << " pixels");
    CHECK_MESSAGE(depth_diff == 0, depth_diff << " depth keys of the 8-block frame differ from the 1-block frame");
    CHECK_MESSAGE(mask_diff == 0, mask_diff << " hit-mask pixels of the 8-block frame differ from the 1-block frame");
    if (sd.cut_through) {
        std::size_t moved = 0;
        for (std::size_t k = 0; k < one.frame.depth.size(); ++k) moved += one.frame.depth[k] != one.frame0.depth[k];
        CHECK_MESSAGE(moved >= 50, "the depth buffer of step " << steps << " differs from that of step 0 in only " << moved << " pixels: the comparison is made on a frame that does not change");
    }
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/shade.h (host_trace, HostScene, TraceStats)");
    M62_NEED_RASTER();
#if M64B_HAVE_SHADE && M62_HAVE_RASTER
    const Counts c = classify(one, eight, rs, sd.fs);
    MESSAGE(std::string(sd.name) << " colours: " << c.hits << " hit pixels; " << c.stay_surface << " surface hits keep their secondary rays in the block of the primary hit (" << c.stay_touch << " of them have a normal stencil that reads a point of another block; " << c.stay_diff << " pixels differ, wall pixels included), " << c.cross
                    << " have a secondary ray that crosses a cut (" << c.cross_diff << " differ between 1 and 8 blocks, largest channel difference " << c.cross_worst << " LSB), " << c.ambiguous << " have a primary hit within 1e-3 cells of a cut (not classified); "
                    << c.stay_wall << " wall hits have no secondary ray");
    {
        std::ofstream csv(output_dir(tag) / "summary.csv");
        csv << "hits,stay_surface,stay_touch,stay_wall,stay_differ,cross,cross_differ,cross_worst_lsb,ambiguous\n";
        csv << c.hits << "," << c.stay_surface << "," << c.stay_touch << "," << c.stay_wall << "," << c.stay_diff << "," << c.cross << "," << c.cross_diff << "," << c.cross_worst << "," << c.ambiguous << "\n";
    }
    if (sd.cut_through) CHECK_MESSAGE(c.cross >= 10, "only " << c.cross << " hit pixels have a secondary ray that crosses a cut: the scene does not exercise the crossing");
    else {
        CHECK_MESSAGE(c.stay_surface >= 30, "only " << c.stay_surface << " surface hits keep their secondary rays in one block: the colour guarantee is not exercised");
        CHECK_MESSAGE(c.stay_touch >= 30, "only " << c.stay_touch << " of the compared pixels have a normal stencil that reads a point of another block: GFX-14 is not exercised in colour");
    }
    CHECK_MESSAGE(c.stay_diff == 0, c.stay_diff << " pixels whose secondary rays stay in the block of the primary hit (wall hits included) differ in colour between 1 and 8 blocks");
#endif
}

void i8(unsigned steps) {
    i8_scene({"scene of I7 (drop of radius 6 on the cuts)", fs_drop_scene({12.0, 12.0, 15.0, 6.0}), true}, steps);
    i8_scene({"pool on a wall plate in the far octant (block 7)", fs_pool_scene(), false}, steps);
}

#endif

}

TEST_CASE("I8 free surface, raytraced: depth buffer and hit mask bit-identical on 1 and 2 x 2 x 2 blocks at step 20, colours of pixels whose secondary rays stay in a block bit-identical, crossing pixels counted and reported") {
#if M62_HAVE_ENGINE
    i8(20);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I8 free surface, raytraced, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M62_HAVE_ENGINE
    i8(200);
#else
    M62_NEED_ENGINE();
#endif
}
