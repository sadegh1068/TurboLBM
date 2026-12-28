#include "../../l1/render_rays/m6_4a_rig.hpp"

namespace {

using namespace turbolbm_m64a;

constexpr double kDepthTol = kI4DepthTol;
constexpr double kMaskShare = kI4MaskShare;

}

TEST_CASE("I4 primary ray: the raytraced frame of the sphere of I3 (depth 0, primary rays) agrees with the raster frame of I3 within 0.02 cells in depth and 0.5 % in coverage; control: a surface 0.2 cells off is seen") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_sphere(shape);
    const rd::RasterScene rs = iso_raster();

    const std::vector<HostTri> mesh = host_mesh(shape, {false, false, false}, field, sc.kind, kIso, true);
    const RefImage ref = reference_image(rs, mesh, kSurfaceColour);
    std::size_t ref_covered = 0;
    for (std::uint8_t k : ref.kind) ref_covered += k != 0;
    write_frame_png(output_dir("img_i4_primary_ray") / "reference.png", frame_of_ref(ref));
    MESSAGE("I4: the float64 reference mesh covers " << ref_covered << " of " << ref.kind.size() << " pixels");
    REQUIRE_MESSAGE(ref_covered >= 1500, "the reference of I4 covers only " << ref_covered << " pixels: the scene is not seen");

    const RayRun raster = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso, false);
    const RayRun ray = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso, true);
    const std::size_t total = ray.frame.depth.size();
    const RayVerdict v = compare_frames(ray.frame, raster.frame);

    {
        const std::filesystem::path dir = output_dir("img_i4_primary_ray");
        std::ofstream csv(dir / "i4.csv");
        csv << "i,j,depth_ray,depth_raster,ref_kind,ref_depth,mask_ray,mask_raster,diff\n";
        for (std::size_t k = 0; k < total; ++k) {
            const bool a = ray.frame.depth[k] != 0xFFFFFFFFu, b = raster.frame.depth[k] != 0xFFFFFFFFu;
            const double dr = a ? turbolbm_m62::float_of_key(ray.frame.depth[k]) : -1.0, ds = b ? turbolbm_m62::float_of_key(raster.frame.depth[k]) : -1.0;
            csv << k % ray.frame.w << "," << k / ray.frame.w << "," << dr << "," << ds << "," << int(ref.kind[k]) << "," << ref.depth[k] << "," << a << "," << b << "," << ((a && b) ? dr - ds : 0.0) << "\n";
        }
        write_frame_png(dir / "ray.png", ray.frame);
        write_frame_png(dir / "raster.png", raster.frame);
    }
    MESSAGE("I4: covered by rays " << v.covered_ray << ", by the rasteriser " << v.covered_raster << ", mask differs in " << v.mask_diff << " pixels (" << 100.0 * static_cast<double>(v.mask_diff) / static_cast<double>(total)
                                   << " %), worst depth difference " << v.worst << " cells over " << v.both << " common pixels, " << v.depth_bad << " above " << kDepthTol);
    CHECK(v.covered_raster >= 1500);
    CHECK_MESSAGE(v.covered_ray >= 1500, "the rays hit only " << v.covered_ray << " pixels");
    CHECK(bad_keys(ray.frame, rs) == 0);
    CHECK_MESSAGE(static_cast<double>(v.mask_diff) <= kMaskShare * static_cast<double>(total), "the coverage masks differ in " << v.mask_diff << " pixels, above " << kMaskShare * 100.0 << " % of " << total);
    CHECK_MESSAGE(v.depth_bad == 0, v.depth_bad << " common pixels differ in depth by more than " << kDepthTol << " cells (worst " << v.worst << ")");

    const RayRun off = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso + 0.05f, false);
    const RayVerdict c = compare_frames(ray.frame, off.frame);
    MESSAGE("I4 control: raster frame at isovalue 0.55: " << c.depth_bad << " common pixels above the depth threshold (worst " << c.worst << "), mask differs in " << c.mask_diff);
    CHECK_MESSAGE(c.depth_bad >= 500, "the comparison does not see a surface about 0.2 cells off (" << c.depth_bad << " pixels above the threshold): the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
