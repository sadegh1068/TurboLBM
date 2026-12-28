#include "../../l1/render_particles/m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 2e-07;
constexpr int kColourLsb = 1;
constexpr std::size_t kMaxExempt = 5;

#endif

}

TEST_CASE("I6 tracers: pixel, depth and colour of 100 tracers against the float64 projection, the distance and the grey map at the index cell") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    Setup s;
    s.scene = m62::empty_scene(shape);
    s.u = shear_u(shape);
    s.raster = outside_camera();
    s.colour_by = "u";
    s.tracer.range_min = 0.0f;
    s.tracer.range_max = 0.08f;
    m62::Rng rng(0x66600Dull);
    for (int k = 0; k < 100; ++k) s.particles.push_back(P{{rng.uniform(1.0, 46.0), rng.uniform(1.0, 38.0), rng.uniform(1.0, 30.0)}, false, true});
    const m62::Basis64 b = m62::camera_basis(s.raster);
    Prepared prep = prepare(s);
    REQUIRE(prep.image.owned.size() == 100);
    std::vector<Ref> refs;
    std::vector<std::uint32_t> colour;
    std::set<std::uint32_t> distinct;
    std::size_t edge = 0, in_view = 0;
    for (const lag::ParticleRecord& r : prep.image.owned) {
        const Ref ref = reference_of(b, xi_of(r));
        refs.push_back(ref);
        colour.push_back(grey_packed(speed_at(prep.u_host, shape, s.periodic, r.index), 0.0, 0.08));
        edge += ref.in_view && ref.edge;
        in_view += ref.in_view;
        if (ref.in_view) distinct.insert(colour.back());
    }
    const Expected e = expected_frame(refs, s.raster.camera.width, s.raster.camera.height);
    const std::filesystem::path dir = output_dir("img_tracers");
    write_reference_csv(dir / "tracers.csv", refs, colour, e);
    {
        std::ofstream csv(dir / "reference_frame.csv");
        csv << "i,j,ref_depth,ref_colour\n";
        for (std::uint32_t y = 0; y < e.h; ++y)
            for (std::uint32_t x = 0; x < e.w; ++x) {
                const int t = e.owner[static_cast<std::size_t>(y) * e.w + x];
                csv << x << "," << y << "," << (t >= 0 ? refs[static_cast<std::size_t>(t)].dist : 0.0) << "," << (t >= 0 ? colour[static_cast<std::size_t>(t)] : m62::twin_sky_pixel(s.raster.camera, s.raster.sky, x, y)) << "\n";
            }
    }
    CHECK_MESSAGE(in_view >= 85, "only " << in_view << " tracers are in view");
    CHECK_MESSAGE(edge <= kMaxExempt, edge << " tracers project within 1e-3 px of a pixel edge, at most " << kMaxExempt << " are exempt");
    CHECK_MESSAGE(distinct.size() >= 25, "only " << distinct.size() << " different tracer colours: the index cell does not matter in this scene");
    std::size_t drawn_pixels = 0;
    for (int o : e.owner) drawn_pixels += o >= 0;
    CHECK_MESSAGE(drawn_pixels >= 80, "only " << drawn_pixels << " pixels are covered in the reference");
    const Frames fr = render_frame(prep, s);
    const Judge j = judge_tracers(fr.frame, e, refs, colour, kDepthRel, kColourLsb);
    write_frame_csv(dir / "frame.csv", fr.frame);
    {
        std::ofstream sum(dir / "summary.csv");
        sum << "quantity,value,threshold\n";
        sum << "tracers_in_view," << in_view << ",\n";
        sum << "covered_pixels," << j.covered << ",\n";
        sum << "expected_pixels," << j.drawn_expected << ",\n";
        sum << "exempt_tracers," << edge << "," << kMaxExempt << "\n";
        sum << "mask_mismatches," << j.mask_bad << ",0\n";
        sum << "worst_relative_depth_error," << j.worst_depth << "," << kDepthRel << "\n";
        sum << "worst_colour_difference_lsb," << j.worst_colour << "," << kColourLsb << "\n";
    }
    m62::write_frame_png(dir / "frame.png", fr.frame);
    MESSAGE("I6: covered " << j.covered << " pixels, expected " << j.drawn_expected << ", exempt pixels " << j.exempt << ", mask mismatches " << j.mask_bad << ", worst relative depth error " << j.worst_depth << " (estimate "
                           << kDepthRel << "), worst colour difference " << j.worst_colour << " LSB (threshold " << kColourLsb << ")");
    CHECK(m62::bad_depth_keys(fr.frame, s.raster.camera.near_distance) == 0);
    CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels differ in coverage from the reference (outside the exempt pixels)");
    CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " tracers have a depth key outside relative " << kDepthRel << " of |x - p| (worst " << j.worst_depth << ")");
    CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " tracers differ from the grey map of |u| at the index cell by more than " << kColourLsb << " LSB (worst " << j.worst_colour << ")");
#else
    M62_NEED_ENGINE();
#endif
}
