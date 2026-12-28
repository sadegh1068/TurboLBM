#include "../../l1/render_isosurface/m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

constexpr double kDepthRel = 1e-5;
constexpr int kColourLsb = 1;
constexpr double kExemptShare = 0.06;

}

TEST_CASE("walls and the isosurface in one frame: the depth test orders the wall boxes and the sphere; the wall substitute is used") {
#if M62_HAVE_ENGINE
    const Scene sc = wall_sphere_scene();
    const std::vector<float> field = wall_sphere_field(sc);
    rd::RasterScene rs = iso_raster();
    const IsoRun run = run_iso_scene(sc, field, {1, 1, 1}, rs, kIso, false);
    const rd::Composite& f = run.frame;
    const std::vector<HostTri> mesh = host_mesh(sc.shape, {false, false, false}, field, sc.kind, kIso, true);
    const RefImage ref = reference_image(rs, mesh, kSurfaceColour, wall_sphere_boxes());
    const Verdict v = judge(f, ref, kDepthRel, kColourLsb);
    write_frame_outputs("img_wall_sphere", "wall_sphere", f, ref);
    {
        std::ofstream sum(output_dir("img_wall_sphere") / "summary.csv");
        sum << "quantity,value,threshold\ncovered_pixels," << v.covered << ",\nexempt_share," << v.exempt_share << "," << kExemptShare << "\nmask_mismatches," << v.mask_bad << ",0\nworst_relative_depth_error,"
            << v.worst_depth << "," << kDepthRel << "\nworst_colour_difference_lsb," << v.worst_colour << "," << kColourLsb << "\n";
    }
    const RefImage open = reference_image(rs, mesh, kSurfaceColour);
    std::size_t hidden = 0, hidden_ok = 0;
    for (std::size_t k = 0; k < ref.kind.size(); ++k)
        if (open.kind[k] == 1 && ref.kind[k] == 2 && !ref.exempt[k]) {
            ++hidden;
            hidden_ok += (f.depth[k] != 0xFFFFFFFFu && channel_diff(f.colour[k], ref.colour[k]) <= kColourLsb);
        }
    MESSAGE("walls and sphere: covered " << v.covered << ", surface pixels " << v.surface_pixels << ", box pixels " << v.box_pixels << ", exempt share " << v.exempt_share << ", mask " << v.mask_bad << ", worst relative depth "
                                         << v.worst_depth << ", worst colour " << v.worst_colour << " LSB; pixels where the box hides the sphere " << hidden << ", of them showing the box " << hidden_ok);
    CHECK(v.surface_pixels >= 800);
    CHECK(v.box_pixels >= 800);
    CHECK(hidden >= 800);
    CHECK_MESSAGE(hidden_ok == hidden, (hidden - hidden_ok) << " pixels behind a box face show the sphere (the depth test does not order the box before the sphere)");
    CHECK(bad_keys(f, rs) == 0);
    CHECK_MESSAGE(v.exempt_share <= kExemptShare, "the edge exemption covers " << v.exempt_share << " of the frame");
    CHECK_MESSAGE(v.mask_bad == 0, v.mask_bad << " pixels differ in coverage from the reference");
    CHECK_MESSAGE(v.depth_bad == 0, v.depth_bad << " covered pixels have a depth outside relative " << kDepthRel << " of the reference (worst " << v.worst_depth << ")");
    CHECK_MESSAGE(v.colour_bad == 0, v.colour_bad << " pixels differ by more than " << kColourLsb << " LSB (worst " << v.worst_colour << ")");
    const Verdict a = judge(f, open, kDepthRel, kColourLsb);
    CHECK_MESSAGE(a.depth_bad + a.colour_bad + a.mask_bad >= 200, "the judge does not see the boxes (" << a.depth_bad + a.colour_bad + a.mask_bad << " bad pixels against the reference without them)");
    const RefImage raw = reference_image(rs, host_mesh(sc.shape, {false, false, false}, field, sc.kind, kIso, false), kSurfaceColour, wall_sphere_boxes());
    const Verdict b = judge(f, raw, kDepthRel, kColourLsb);
    CHECK_MESSAGE(b.depth_bad + b.colour_bad + b.mask_bad >= 50, "the judge does not see the wall substitute (" << b.depth_bad + b.colour_bad + b.mask_bad << " bad pixels against the mesh with the stored 7)");
#else
    M62_NEED_ENGINE();
#endif
}
