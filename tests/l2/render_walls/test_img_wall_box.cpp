#include "../../l1/render_walls/m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 6.6e-07;
constexpr int kColourLsb = 1;
constexpr double kExemptShare = 0.00073;

#endif

}

TEST_CASE("I1 wall box: depth, coverage and colour of the raster frame against the float64 box and cavity") {
#if M62_HAVE_ENGINE
    const rd::RasterScene rs = wall_box_raster();
    const Scene sc = wall_box_scene();
    const Run run = render_scene(sc, {1, 1, 1}, rs);
    const rd::Composite& f = run.frame;
    REQUIRE(f.w == kImgW);
    REQUIRE(f.h == kImgH);
    REQUIRE(f.colour.size() == static_cast<std::size_t>(kImgW) * kImgH);
    REQUIRE(f.depth.size() == f.colour.size());
    const BoxReference ref = box_reference(rs, sc.shape, kBoxLo, kBoxHi);
    const Judge j = judge_frame(f, ref, kDepthRel, kColourLsb);

    const std::filesystem::path dir = output_dir("img_wall_box");
    {
        std::ofstream csv(dir / "frame.csv");
        csv << "i,j,depth_key,colour,ref_kind,ref_depth,ref_colour,exempt\n";
        for (std::uint32_t y = 0; y < kImgH; ++y)
            for (std::uint32_t x = 0; x < kImgW; ++x) {
                const std::size_t k = static_cast<std::size_t>(y) * kImgW + x;
                csv << x << "," << y << "," << f.depth[k] << "," << f.colour[k] << "," << int(ref.kind[k]) << "," << ref.depth[k] << "," << ref.colour[k] << "," << int(ref.exempt[k]) << "\n";
            }
        std::ofstream sum(dir / "summary.csv");
        sum << "quantity,value,threshold\n";
        sum << "covered_pixels," << j.covered << ",\n";
        sum << "exempt_pixels," << j.exempt << ",\n";
        sum << "exempt_share," << j.exempt_share << "," << kExemptShare << "\n";
        sum << "mask_mismatches," << j.mask_bad << ",0\n";
        sum << "worst_relative_depth_error," << j.worst_depth << "," << kDepthRel << "\n";
        sum << "worst_colour_difference_lsb," << j.worst_colour << "," << kColourLsb << "\n";
    }
    write_frame_png(dir / "frame.png", f);
    MESSAGE("I1: covered " << j.covered << " of " << f.colour.size() << " pixels, exempt " << j.exempt << " (share " << j.exempt_share << ", bound " << kExemptShare << "), mask mismatches " << j.mask_bad
                           << ", worst relative depth error " << j.worst_depth << " (estimate " << kDepthRel << "), worst colour difference " << j.worst_colour << " LSB (threshold " << kColourLsb
                           << "), box pixels " << j.box_pixels << ", cavity pixels " << j.cavity_pixels << ", sky pixels " << j.sky_pixels);
    CHECK_MESSAGE(j.exempt_share <= kExemptShare, "the edge exemption covers " << j.exempt_share << " of the frame, above the bound " << kExemptShare);
    CHECK(bad_depth_keys(f, rs.camera.near_distance) == 0);
    CHECK(j.box_pixels >= 300);
    CHECK(j.cavity_pixels >= 300);
    CHECK(j.face_colours.size() >= 3);
    CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels differ in coverage from the reference (outside the exemption of the edges)");
    CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " covered pixels have a depth key outside relative " << kDepthRel << " of the distance to the reference point (worst " << j.worst_depth << ")");
    CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " pixels differ from the flat shading or the sky by more than " << kColourLsb << " LSB (worst " << j.worst_colour << ")");
#else
    M62_NEED_ENGINE();
#endif
}
