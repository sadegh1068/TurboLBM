#include "m6_4b_rig.hpp"

namespace {

using namespace turbolbm_m64b;

#if M62_HAVE_ENGINE && M64B_HAVE_SHADE && M62_HAVE_RASTER

struct Cam {
    const char* name;
    std::array<float, 3> position, look_at;
};

struct HostFrame {
    std::vector<std::uint32_t> packed;
    std::size_t exit_hits = 0, tir = 0;
};

HostFrame host_frame(const rd::RasterScene& rs, const std::vector<float>& field, const U3& shape, int depth) {
    const turbolbm::render::cam::Basis cam = m64b::make_cam({rs.camera.position[0], rs.camera.position[1], rs.camera.position[2]}, {rs.camera.look_at[0], rs.camera.look_at[1], rs.camera.look_at[2]}, {rs.camera.up[0], rs.camera.up[1], rs.camera.up[2]},
                                                        rs.camera.fov_y, rs.camera.near_distance, rs.camera.width, rs.camera.height);
    std::vector<unsigned char> wall(field.size(), 0);
    turbolbm::render::ray::HostScene sc = m64b::default_scene(static_cast<int>(shape[0]), static_cast<int>(shape[1]), static_cast<int>(shape[2]), field.data(), wall.data(), depth);
    for (std::size_t k = 0; k < 3; ++k) {
        sc.sky_nadir[k] = rs.sky.nadir[k];
        sc.sky_zenith[k] = rs.sky.zenith[k];
        sc.wall_colour[k] = rs.wall_colour[k];
        sc.terminal_colour[k] = kSurfaceColour[k];
    }
    HostFrame f;
    f.packed.resize(static_cast<std::size_t>(cam.width) * cam.height);
    for (std::uint32_t j = 0; j < cam.height; ++j)
        for (std::uint32_t i = 0; i < cam.width; ++i) {
            float d[3], rgb[3] = {0, 0, 0};
            turbolbm::render::cam::pixel_ray(cam, i, j, d);
            turbolbm::render::ray::TraceStats st;
            turbolbm::render::ray::host_trace(sc, cam.p, d, turbolbm::render::cam::ray_start(cam, d), rgb, &st);
            f.packed[static_cast<std::size_t>(j) * cam.width + i] = turbolbm::render::cam::pack_colour(rgb);
            f.exit_hits += st.surface_hits == 2;
            f.tir += st.surface_hits == 1 && st.traversals == 2;
        }
    return f;
}

std::vector<float> field_two_drops(const U3& shape) {
    std::vector<float> f(static_cast<std::size_t>(shape[0]) * shape[1] * shape[2]);
    for (std::uint32_t z = 0; z < shape[2]; ++z)
        for (std::uint32_t y = 0; y < shape[1]; ++y)
            for (std::uint32_t x = 0; x < shape[0]; ++x) {
                double v = 0.0;
                for (double cx : {16.0, 34.0}) {
                    const double r = std::sqrt((x - cx) * (x - cx) + (y - 20.0) * (y - 20.0) + (z - 16.0) * (z - 16.0));
                    v = std::max(v, 0.5 * (1.0 - std::tanh((r - 7.0) / 2.0)));
                }
                f[x + static_cast<std::size_t>(shape[0]) * (y + static_cast<std::size_t>(shape[1]) * z)] = static_cast<float>(v);
            }
    return f;
}

int channel_worst(std::uint32_t a, std::uint32_t b) {
    int w = 0;
    for (int k = 0; k < 3; ++k) w = std::max(w, std::abs(static_cast<int>((a >> (8 * k)) & 255u) - static_cast<int>((b >> (8 * k)) & 255u)));
    return w;
}

void scene_case(const Cam& cm, const std::vector<float>& field, bool want_exit, bool want_tir) {
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    rd::RasterScene rs = iso_raster();
    rs.camera.name = "i11";
    rs.camera.position = cm.position;
    rs.camera.look_at = cm.look_at;
    if (!want_exit) rs.camera.fov_y = 1.047197551f;
    const std::string tag = std::string("i11_") + cm.name;
    if (want_exit) rs.camera.fov_y = 0.6981317f;

    const HostFrame h0 = host_frame(rs, field, shape, 0);
    const HostFrame h4 = host_frame(rs, field, shape, 4);
    MESSAGE("I11 " << std::string(cm.name) << ": host tracer at depth 0: " << h0.exit_hits << " pixels with an exit hit, " << h0.tir << " with total internal reflection at the primary hit");
    if (want_exit) REQUIRE_MESSAGE(h0.exit_hits >= 100, "only " << h0.exit_hits << " pixels have an exit hit: the scene does not exercise it");
    if (want_tir) REQUIRE_MESSAGE(h0.tir >= 20, "only " << h0.tir << " pixels have total internal reflection: the scene does not exercise it");

    const RayRun dev = run_shaded_frame(sc, field, {1, 1, 1}, rs, kIso, 4, 1.333f);
    std::size_t hits = 0, bad4 = 0, bad0 = 0;
    int worst4 = 0;
    {
        std::ofstream csv(output_dir("img_i11_host_device") / (tag + ".csv"));
        csv << "i,j,ref_hit,ref_r,ref_g,ref_b,dev_hit,dev_r,dev_g,dev_b,exempt,diff_lsb\n";
        for (std::size_t k = 0; k < h4.packed.size(); ++k) {
            const bool hit = dev.frame.depth[k] != 0xFFFFFFFFu;
            const std::uint32_t pr = h4.packed[k], pd = dev.frame.colour[k];
            const int w4 = channel_worst(pr, pd), w0 = channel_worst(h0.packed[k], pd);
            if (hit) {
                ++hits;
                bad4 += w4 > 1;
                bad0 += w0 > 1;
                worst4 = std::max(worst4, w4);
            }
            csv << k % dev.frame.w << "," << k / dev.frame.w << "," << hit << "," << (pr & 255u) << "," << ((pr >> 8) & 255u) << "," << ((pr >> 16) & 255u) << "," << hit << "," << (pd & 255u) << "," << ((pd >> 8) & 255u) << "," << ((pd >> 16) & 255u)
                << ",0," << w4 << "\n";
        }
    }
    {
        rd::Composite img;
        img.w = dev.frame.w;
        img.h = dev.frame.h;
        img.colour = h4.packed;
        img.depth.assign(h4.packed.size(), 0xFFFFFFFFu);
        write_frame_png(output_dir("img_i11_host_device") / (tag + "_host.png"), img);
        write_frame_png(output_dir("img_i11_host_device") / (tag + "_device.png"), dev.frame);
    }
    MESSAGE("I11 " << std::string(cm.name) << ": " << hits << " hit pixels; host depth 4 against device depth 4: " << bad4 << " above 1 LSB (worst " << worst4 << "); host depth 0 against device depth 4 (control): " << bad0);
    REQUIRE_MESSAGE(hits >= 1500, "the device frame hits only " << hits << " pixels");
    CHECK_MESSAGE(static_cast<double>(bad4) <= 0.01 * static_cast<double>(hits), bad4 << " of " << hits << " hit pixels differ from the host tracer by more than 1 LSB (the limit is 1 %, worst " << worst4 << ")");
    CHECK_MESSAGE(static_cast<double>(bad0) > 0.05 * static_cast<double>(hits), "the host frame at depth 0 differs from the device frame at depth 4 in only " << bad0 << " of " << hits << " hit pixels: the comparison does not see the deeper levels");
}

#endif

}

TEST_CASE("I11 device against host tracer: the frame at depth 4 with exit hits (the drop seen from outside) and with total internal reflection (the camera inside the drop) agrees with the host tracer within 1 LSB on 99 % of the hit pixels; control: the host frame at depth 0 does not") {
#if M62_HAVE_ENGINE
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/host_trace.hpp (host_trace, HostScene, TraceStats)");
    M62_NEED_RASTER();
#if M64B_HAVE_SHADE && M62_HAVE_RASTER
    const U3 shape{48, 40, 32};
    scene_case({"a_outside", {-22.3f, 20.4f, 16.6f}, {25.0f, 20.0f, 16.0f}}, field_two_drops(shape), true, false);
    scene_case({"b_inside", {34.0f, 21.5f, 17.0f}, {32.6f, 31.1f, 17.0f}}, field_sphere(shape), false, true);
#endif
#else
    M62_NEED_ENGINE();
#endif
}
