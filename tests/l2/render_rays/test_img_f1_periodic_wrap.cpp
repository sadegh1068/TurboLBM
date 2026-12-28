#include "../../l1/render_rays/m6_4a_rig.hpp"

namespace {

using namespace turbolbm_m64a;

#if M62_HAVE_ENGINE

constexpr double kCx = 47.5, kCy = 20.1, kCz = 16.2, kR = 12.3;

double periodic_phi(double x, double y, double z, double n) {
    double dx = x - kCx;
    dx -= n * std::round(dx / n);
    const double r = std::sqrt(dx * dx + (y - kCy) * (y - kCy) + (z - kCz) * (z - kCz));
    return 0.5 * (1.0 - std::tanh((r - kR) / 2.0));
}

#endif

}

TEST_CASE("F1 periodic wrap: the ray frame equals the raster frame of a sphere across a periodic face (I4 thresholds), on 1 and 2 blocks, and the two partitions are bit-identical") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const std::array<bool, 3> periodic{true, false, false};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = make_field(shape, [&](double x, double y, double z) { return periodic_phi(x, y, z, 48.0); });
    REQUIRE(std::fabs(periodic_phi(0.0, 20.0, 16.0, 48.0) - periodic_phi(48.0, 20.0, 16.0, 48.0)) < 1e-6);

    rd::RasterScene rs = iso_raster();
    rs.camera.name = "f1";
    rs.camera.position = {31.3f, -22.7f, 36.2f};
    rs.camera.look_at = {47.5f, 20.1f, 16.2f};

    const std::vector<HostTri> mesh = host_mesh(shape, periodic, field, sc.kind, kIso, true);
    std::size_t wrap_tris = 0;
    for (const HostTri& t : mesh) wrap_tris += (t.cell % shape[0]) == 47;
    const RefImage ref = reference_image(rs, mesh, kSurfaceColour);
    const Basis64 basis = camera_basis(rs);
    std::vector<std::uint8_t> wrap_pixel(ref.kind.size(), 0);
    std::size_t ref_covered = 0, wrap_pixels = 0;
    for (std::size_t k = 0; k < ref.kind.size(); ++k) {
        ref_covered += ref.kind[k] != 0;
        if (ref.kind[k] == 0) continue;
        const V3 d = ray64(basis, static_cast<std::uint32_t>(k % ref.w), static_cast<std::uint32_t>(k / ref.w));
        const double x = basis.p[0] + ref.depth[k] * d[0];
        wrap_pixel[k] = x > 47.05 && x < 47.95;
        wrap_pixels += wrap_pixel[k];
    }
    write_frame_png(output_dir("img_f1_periodic_wrap") / "reference.png", frame_of_ref(ref));
    MESSAGE("F1: host mesh " << mesh.size() << " triangles, " << wrap_tris << " in dual cells with lowest corner x = 47; the reference covers " << ref_covered << " pixels, " << wrap_pixels << " of them see the wrap dual cell");
    REQUIRE(wrap_tris >= 50);
    REQUIRE(ref_covered >= 1500);
    REQUIRE(wrap_pixels >= 20);

    const RayRun raster1 = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso, false, periodic);
    const RayRun ray1 = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso, true, periodic);
    const RayRun raster2 = run_scene_frame(sc, field, {2, 1, 1}, rs, kIso, false, periodic);
    const RayRun ray2 = run_scene_frame(sc, field, {2, 1, 1}, rs, kIso, true, periodic);
    write_frame_png(output_dir("img_f1_periodic_wrap") / "ray_1.png", ray1.frame);
    write_frame_png(output_dir("img_f1_periodic_wrap") / "raster_1.png", raster1.frame);
    write_frame_png(output_dir("img_f1_periodic_wrap") / "ray_2.png", ray2.frame);
    const std::size_t total = ray1.frame.depth.size();

    auto missing = [&](const rd::Composite& f) {
        std::size_t n = 0;
        for (std::size_t k = 0; k < wrap_pixel.size(); ++k) n += wrap_pixel[k] && f.depth[k] == 0xFFFFFFFFu;
        return n;
    };
    struct Case { const char* name; const rd::Composite& ray; const rd::Composite& raster; };
    const Case cases[2] = {{"1 block", ray1.frame, raster1.frame}, {"2 blocks (x split at 24)", ray2.frame, raster2.frame}};
    for (const Case& c : cases) {
        const RayVerdict v = compare_frames(c.ray, c.raster);
        MESSAGE("F1 " << std::string(c.name) << ": rays cover " << v.covered_ray << ", raster " << v.covered_raster << ", masks differ in " << v.mask_diff << ", worst depth difference " << v.worst << " over " << v.both << " common pixels, "
                      << v.depth_bad << " above " << kI4DepthTol << "; wrap pixels missing: rays " << missing(c.ray) << ", raster " << missing(c.raster));
        CHECK_MESSAGE(v.covered_raster >= 1500, std::string(c.name) << ": the raster frame covers only " << v.covered_raster << " pixels");
        CHECK_MESSAGE(v.covered_ray >= 1500, std::string(c.name) << ": the ray frame covers only " << v.covered_ray << " pixels");
        CHECK_MESSAGE(static_cast<double>(v.mask_diff) <= kI4MaskShare * static_cast<double>(total), std::string(c.name) << ": the masks of the ray and the raster frame differ in " << v.mask_diff << " pixels");
        CHECK_MESSAGE(v.depth_bad == 0, std::string(c.name) << ": " << v.depth_bad << " common pixels differ in depth by more than " << kI4DepthTol << " cells (worst " << v.worst << ")");
        CHECK_MESSAGE(missing(c.raster) == 0, std::string(c.name) << ": the RASTER frame misses " << missing(c.raster) << " pixels that see the wrap dual cell (finding: the raster path does not draw it as stated)");
        CHECK_MESSAGE(missing(c.ray) == 0, std::string(c.name) << ": the RAY frame misses " << missing(c.ray) << " pixels that see the wrap dual cell (the ray region of a periodic axis must reach x = N)");
    }
    const std::size_t d = depth_differs(ray1.frame, ray2.frame);
    CHECK_MESSAGE(d == 0, d << " depth keys (or hit-mask pixels) of the 2-block ray frame differ from the 1-block ray frame");
#else
    M62_NEED_ENGINE();
#endif
}
