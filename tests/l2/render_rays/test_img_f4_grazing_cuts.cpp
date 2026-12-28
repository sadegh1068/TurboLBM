#include "../../l1/render_rays/m6_4a_rig.hpp"

namespace {

using namespace turbolbm_m64a;

#if M62_HAVE_ENGINE

struct Limb {
    std::array<double, 3> lo, hi;
};

Limb limb_extremes(const rd::RasterScene& rs) {
    double u[3], d2 = 0.0;
    for (std::size_t a = 0; a < 3; ++a) {
        u[a] = static_cast<double>(rs.camera.position[a]) - kSphereC[a];
        d2 += u[a] * u[a];
    }
    const double D = std::sqrt(d2);
    for (double& x : u) x /= D;
    const double rho = kSphereR * std::sqrt(1.0 - kSphereR * kSphereR / d2);
    Limb l{};
    for (std::size_t a = 0; a < 3; ++a) {
        const double c0 = kSphereC[a] + kSphereR * kSphereR / D * u[a], half = rho * std::sqrt(1.0 - u[a] * u[a]);
        l.lo[a] = c0 - half;
        l.hi[a] = c0 + half;
    }
    return l;
}

#endif

}

TEST_CASE("F4 grazing cuts: the depth key and the hit mask of primary rays are bit-identical on 1 block and on 2 x 2 x 2 unequal blocks whose cuts are tangent to the silhouette; control: a few ulp are detected") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_sphere(shape);
    const rd::RasterScene rs = iso_raster();
    const Limb limb = limb_extremes(rs);

    const RayRun one = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso, true);
    const std::size_t covered = covered_pixels(one.frame);
    std::size_t silhouette = 0;
    const std::uint32_t w = one.frame.w, h = one.frame.h;
    for (std::uint32_t y = 0; y < h; ++y)
        for (std::uint32_t x = 0; x < w; ++x) {
            if (one.frame.depth[x + w * y] == 0xFFFFFFFFu) continue;
            const bool edge = x == 0 || y == 0 || x + 1 == w || y + 1 == h || one.frame.depth[x - 1 + w * y] == 0xFFFFFFFFu || one.frame.depth[x + 1 + w * y] == 0xFFFFFFFFu ||
                              one.frame.depth[x + w * (y - 1)] == 0xFFFFFFFFu || one.frame.depth[x + w * (y + 1)] == 0xFFFFFFFFu;
            silhouette += edge;
        }
    MESSAGE("F4: limb extremes x " << limb.lo[0] << " .. " << limb.hi[0] << ", y " << limb.lo[1] << " .. " << limb.hi[1] << ", z " << limb.lo[2] << " .. " << limb.hi[2] << "; the frame covers " << covered << " pixels, silhouette " << silhouette);
    REQUIRE(covered >= 1500);
    REQUIRE(silhouette >= 100);

    std::ofstream diff_csv(output_dir("img_f4_grazing_cuts") / "first_differences.csv");
    diff_csv << "partition,i,j,depth_one,depth_other\n";
    for (const int which : {0, 1}) {
        const char* name = which == 0 ? "A (lower extremes)" : "B (upper extremes)";
        CutSet cuts;
        std::array<std::uint32_t, 3> cut{};
        for (std::size_t a = 0; a < 3; ++a) {
            const double ext = which == 0 ? limb.lo[a] : limb.hi[a];
            REQUIRE_MESSAGE((ext > 0.0 && ext < shape[a]), "the limb extreme " << ext << " on axis " << a << " is outside the lattice");
            cut[a] = static_cast<std::uint32_t>(std::lround(ext));
            CHECK_MESSAGE(std::fabs(static_cast<double>(cut[a]) - ext) <= 0.5, name << ": the cut " << cut[a] << " is not within 0.5 cells of the limb extreme " << ext);
            REQUIRE_MESSAGE((cut[a] >= 2 && cut[a] + 2 <= shape[a]), name << ": the cut " << cut[a] << " leaves a block thinner than the halo");
            cuts[a] = {cut[a]};
        }
        const RayRun r = run_scene_frame(sc, field, {2, 2, 2}, rs, kIso, true, {false, false, false}, &cuts);
        REQUIRE(r.blocks.size() == 8);
        for (std::size_t a = 0; a < 3; ++a) {
            std::set<std::uint32_t> got;
            for (const BlockBox& bb : r.blocks)
                if (bb.offset[a] != 0) got.insert(bb.offset[a]);
            CHECK_MESSAGE((got.size() == 1 && *got.begin() == cut[a]), name << ": the partition is not cut at " << cut[a] << " on axis " << a);
        }
        std::size_t differ = 0;
        for (std::size_t k = 0; k < one.frame.depth.size(); ++k)
            if (one.frame.depth[k] != r.frame.depth[k]) {
                if (differ < 20) diff_csv << name << "," << k % w << "," << k / w << "," << one.frame.depth[k] << "," << r.frame.depth[k] << "\n";
                ++differ;
            }
        MESSAGE("F4 " << std::string(name) << ": cuts (" << cut[0] << ", " << cut[1] << ", " << cut[2] << "), " << differ << " depth keys or hit-mask pixels differ from the 1-block frame");
        CHECK_MESSAGE(differ == 0, name << ": " << differ << " pixels differ in depth key or hit mask from the 1-block frame");
    }
    const RayRun moved = run_scene_frame(sc, field, {1, 1, 1}, rs, kIso + 0x1p-20f, true);
    const std::size_t cd = depth_differs(one.frame, moved.frame);
    MESSAGE("F4 control: isovalue + 2^-20: " << cd << " of " << one.frame.depth.size() << " depth keys differ");
    CHECK_MESSAGE(cd >= 20, "the comparison does not detect a vertex moved by a few ulp (" << cd << " depth keys differ): the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
