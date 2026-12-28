#include "../../l1/render_isosurface/m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 2.4e-06;
constexpr int kColourLsb = 1;
constexpr double kExemptShare = 0.0044;
constexpr double kSilhouetteShare = 0.0021;

void write_summary(const std::string& test, const Verdict& v, const std::vector<std::pair<std::string, double>>& extra) {
    std::ofstream sum(output_dir(test) / "summary.csv");
    sum << "quantity,value,threshold\n";
    sum << "covered_pixels," << v.covered << ",\n";
    sum << "exempt_share," << v.exempt_share << "," << kExemptShare << "\n";
    sum << "mask_mismatches," << v.mask_bad << ",0\n";
    sum << "worst_relative_depth_error," << v.worst_depth << "," << kDepthRel << "\n";
    sum << "worst_colour_difference_lsb," << v.worst_colour << "," << kColourLsb << "\n";
    for (const auto& e : extra) sum << e.first << "," << e.second << ",\n";
}

#endif

}

TEST_CASE("I2 plane: depth, coverage and colour of the isosurface frame against the plane z = 15.37 clipped by the box of the dual cells") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const rd::RasterScene rs = iso_raster();
    const IsoRun run = run_iso_scene(sc, field_plane(shape), {1, 1, 1}, rs, kIso, false);
    const rd::Composite& f = run.frame;
    REQUIRE(f.w == kImgW);
    REQUIRE(f.h == kImgH);
    const RefImage ref = reference_plane(rs, shape, 15.37, kSurfaceColour);
    const Verdict v = judge(f, ref, kDepthRel, kColourLsb);
    write_frame_outputs("img_i2", "plane", f, ref);
    write_summary("img_i2", v, {});
    MESSAGE("I2: covered " << v.covered << " of " << v.pixels << ", exempt " << v.exempt << " (share " << v.exempt_share << ", bound " << kExemptShare << "), mask mismatches " << v.mask_bad << ", worst relative depth error "
                           << v.worst_depth << " (estimate " << kDepthRel << "), worst colour difference " << v.worst_colour << " LSB");
    CHECK(v.covered >= 3000);
    CHECK(v.sky_pixels >= 3000);
    CHECK(bad_keys(f, rs) == 0);
    CHECK_MESSAGE(v.exempt_share <= kExemptShare, "the edge exemption covers " << v.exempt_share << " of the frame");
    CHECK_MESSAGE(v.mask_bad == 0, v.mask_bad << " pixels differ in coverage from the plane clipped by the box of the dual cells");
    CHECK_MESSAGE(v.depth_bad == 0, v.depth_bad << " covered pixels have a depth outside relative " << kDepthRel << " of the plane (worst " << v.worst_depth << ")");
    CHECK_MESSAGE(v.colour_bad == 0, v.colour_bad << " pixels differ by more than " << kColourLsb << " LSB (worst " << v.worst_colour << ")");
    const RefImage wrong = reference_plane(rs, shape, 15.38, kSurfaceColour);
    const Verdict w = judge(f, wrong, kDepthRel, kColourLsb);
    CHECK_MESSAGE(w.depth_bad + w.mask_bad >= 500, "the judge does not see a plane moved by 0.01 cells (" << w.depth_bad << " depth, " << w.mask_bad << " mask)");
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("I3 sphere: depth, silhouette and colour of the isosurface frame against the float64 mesh and the analytic sphere") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_sphere(shape);
    const rd::RasterScene rs = iso_raster();
    const IsoRun run = run_iso_scene(sc, field, {1, 1, 1}, rs, kIso, false);
    const rd::Composite& f = run.frame;
    REQUIRE(f.w == kImgW);
    const std::vector<HostTri> mesh = host_mesh(shape, {false, false, false}, field, sc.kind, kIso);
    const RefImage ref = reference_image(rs, mesh, kSurfaceColour);
    const Verdict v = judge(f, ref, kDepthRel, kColourLsb);
    write_frame_outputs("img_i3", "sphere", f, ref);

    const Basis64 b = camera_basis(rs);
    const V3 c{kSphereC[0], kSphereC[1], kSphereC[2]};
    std::size_t covered = 0, mask_diff = 0, inside = 0, above = 0;
    double worst_dev = 0, worst_ref = 0;
    for (std::uint32_t j = 0; j < rs.camera.height; ++j)
        for (std::uint32_t i = 0; i < rs.camera.width; ++i) {
            const std::size_t k = static_cast<std::size_t>(j) * rs.camera.width + i;
            const V3 d = ray64(b, i, j);
            const V3 oc = sub(b.p, c);
            const double bq = dot(oc, d), disc = bq * bq - (dot(oc, oc) - kSphereR * kSphereR);
            const bool analytic = disc >= 0;
            const bool dev = f.depth[k] != 0xFFFFFFFFu;
            covered += dev;
            if (!ref.exempt[k]) mask_diff += analytic != dev;
            if (analytic && dev && ref.kind[k] == 1) {
                const double t = -bq - std::sqrt(disc);
                const double axis_dist = std::sqrt(std::max(0.0, dot(oc, oc) - bq * bq));
                const double px = 2.0 * b.h * std::max(t, 1.0) / rs.camera.height;
                if (kSphereR - axis_dist > px) {
                    ++inside;
                    const double e = std::abs(static_cast<double>(float_of_key(f.depth[k])) - t);
                    worst_dev = std::max(worst_dev, e);
                    worst_ref = std::max(worst_ref, std::abs(ref.depth[k] - t));
                    above += e > 0.05;
                }
            }
        }
    write_summary("img_i3", v, {{"pixels_more_than_1px_inside", static_cast<double>(inside)}, {"worst_depth_against_sphere", worst_dev}, {"worst_depth_of_reference_mesh_against_sphere", worst_ref},
                                {"share_above_0.05", inside ? static_cast<double>(above) / static_cast<double>(inside) : 0.0}, {"silhouette_mask_differences", static_cast<double>(mask_diff)}});
    MESSAGE("I3: covered " << v.covered << ", exempt share " << v.exempt_share << ", mesh reference: mask " << v.mask_bad << ", worst relative depth " << v.worst_depth << ", worst colour " << v.worst_colour << " LSB, surface pixels "
                           << v.surface_pixels << ", colours " << v.colours.size() << "; analytic sphere: pixels more than 1 px inside " << inside << ", worst depth deviation " << worst_dev << " (the reference mesh: " << worst_ref
                           << "), pixels above 0.05: " << above << ", silhouette differences " << mask_diff << " of " << covered);
    CHECK(v.covered >= 1500);
    CHECK(inside >= 1000);
    CHECK(v.colours.size() >= 50);
    CHECK(bad_keys(f, rs) == 0);
    CHECK_MESSAGE(v.exempt_share <= kExemptShare, "the edge exemption covers " << v.exempt_share << " of the frame");
    CHECK_MESSAGE(v.mask_bad == 0, v.mask_bad << " pixels differ in coverage from the float64 mesh");
    CHECK_MESSAGE(v.depth_bad == 0, v.depth_bad << " covered pixels have a depth outside relative " << kDepthRel << " of the float64 mesh (worst " << v.worst_depth << ")");
    CHECK_MESSAGE(v.colour_bad == 0, v.colour_bad << " pixels differ from the flat shading of the triangle normal by more than " << kColourLsb << " LSB (worst " << v.worst_colour << ")");
    MESSAGE("I3: depth against the analytic sphere (bound 0.15): frame " << worst_dev << ", reference mesh " << worst_ref);
    CHECK_MESSAGE(worst_dev <= 0.15, "the depth against the analytic sphere is " << worst_dev << " cells, above the bound 0.15");
    CHECK_MESSAGE(worst_ref <= 0.15, "the reference mesh itself is " << worst_ref << " cells from the sphere, above the bound 0.15");
    CHECK_MESSAGE(worst_dev <= worst_ref + 2e-3, "the depth against the analytic sphere (" << worst_dev << ") is worse than that of the float64 mesh (" << worst_ref << ")");
    CHECK_MESSAGE(static_cast<double>(mask_diff) <= kSilhouetteShare * static_cast<double>(covered), "the silhouette differs from the analytic sphere in " << mask_diff << " of " << covered << " covered pixels");
    const RefImage other = reference_image(rs, host_mesh(shape, {false, false, false}, field, sc.kind, 0.52f), kSurfaceColour);
    const Verdict w = judge(f, other, kDepthRel, kColourLsb);
    CHECK_MESSAGE(w.depth_bad + w.mask_bad >= 500, "the judge does not see a surface moved by 0.1 cells (" << w.depth_bad << " depth, " << w.mask_bad << " mask)");
#else
    M62_NEED_ENGINE();
#endif
}
