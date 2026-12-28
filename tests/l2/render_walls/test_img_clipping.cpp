#include "../../l1/render_walls/m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 8.7e-06;
constexpr double kExemptShare = 0.0096;

struct Tri {
    const char* name;
    double q[3][3];
    bool expect_covered;
};

#endif

}

TEST_CASE("I9 near-plane clipping: mask and depth of triangles with one and two vertices behind the near plane against the clipped float64 polygon") {
#if M62_HAVE_ENGINE
    const Tri tris[] = {
        {"A", {{-5, 2, -1}, {8, -3, 2}, {12, 4, -2}}, true},
        {"B", {{-4, -5, 4}, {-2, 3, -3}, {10, 0, 0}}, true},
        {"C", {{-3, 1, 1}, {0.5, -2, 2}, {0, 3, -1}}, false},
    };
    const rd::RasterScene base = wall_box_raster();
    const Basis64 b = camera_basis(base);
    const Scene sc = empty_scene({16, 16, 16});
    const std::filesystem::path dir = output_dir("img_clipping");
    std::ofstream sum(dir / "summary.csv");
    sum << "triangle,ref_covered,device_covered,exempt_share,mask_mismatches,depth_mismatches,worst_relative_depth_error\n";
    for (const Tri& t : tris) {
        INFO("triangle " << t.name);
        std::array<std::array<float, 3>, 3> vf{};
        std::array<V3, 3> vd{};
        for (int k = 0; k < 3; ++k) {
            const V3 x = add(add(add(b.p, mul(b.f, t.q[k][0])), mul(b.r, t.q[k][1])), mul(b.u, t.q[k][2]));
            for (int a = 0; a < 3; ++a) vf[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] = static_cast<float>(x[static_cast<std::size_t>(a)]);
            vd[static_cast<std::size_t>(k)] = {vf[static_cast<std::size_t>(k)][0], vf[static_cast<std::size_t>(k)][1], vf[static_cast<std::size_t>(k)][2]};
        }
        rd::RasterScene rs = base;
        add_test_triangle(rs, vf, {0.8f, 0.2f, 0.2f});
        const Run run = render_scene(sc, {1, 1, 1}, rs);
        const rd::Composite& f = run.frame;
        REQUIRE(f.colour.size() == static_cast<std::size_t>(kImgW) * kImgH);
        const TriReference ref = triangle_reference(b, vd);

        std::size_t dev_covered = 0, mask_bad = 0, depth_bad = 0;
        double worst = 0;
        {
            std::ofstream csv(dir / (std::string("triangle_") + t.name + ".csv"));
            csv << "i,j,depth_key,ref_covered,ref_depth,exempt\n";
            for (std::uint32_t y = 0; y < kImgH; ++y)
                for (std::uint32_t x = 0; x < kImgW; ++x) {
                    const std::size_t k = static_cast<std::size_t>(y) * kImgW + x;
                    const bool cov = f.depth[k] != 0xFFFFFFFFu;
                    dev_covered += cov;
                    csv << x << "," << y << "," << f.depth[k] << "," << int(ref.covered[k]) << "," << ref.depth[k] << "," << int(ref.exempt[k]) << "\n";
                    if (ref.exempt[k]) continue;
                    if (cov != static_cast<bool>(ref.covered[k])) {
                        ++mask_bad;
                        continue;
                    }
                    if (cov) {
                        const double rel = std::abs(static_cast<double>(float_of_key(f.depth[k])) - ref.depth[k]) / ref.depth[k];
                        worst = std::max(worst, rel);
                        depth_bad += rel > kDepthRel;
                    }
                }
        }
        const double share = static_cast<double>(ref.n_exempt) / static_cast<double>(f.colour.size());
        sum << t.name << "," << ref.n_covered << "," << dev_covered << "," << share << "," << mask_bad << "," << depth_bad << "," << worst << "\n";
        MESSAGE("I9 " << t.name << ": reference covers " << ref.n_covered << " pixels, frame " << dev_covered << ", exempt share " << share << " (bound " << kExemptShare << "), mask mismatches " << mask_bad
                      << ", depth mismatches " << depth_bad << " (worst relative " << worst << ", estimate " << kDepthRel << ")");
        if (t.expect_covered) CHECK(ref.n_covered >= 1000);
        else CHECK(ref.n_covered == 0);
        CHECK_MESSAGE(share <= kExemptShare, "the edge exemption covers " << share << " of the frame, above the bound " << kExemptShare);
        if (!t.expect_covered) CHECK_MESSAGE(dev_covered == 0, dev_covered << " pixels are covered by a triangle wholly behind the near plane (no fragment expected)");
        CHECK_MESSAGE(mask_bad == 0, mask_bad << " pixels differ in coverage from the clipped polygon");
        CHECK_MESSAGE(depth_bad == 0, depth_bad << " covered pixels differ in depth by more than " << kDepthRel << " (worst " << worst << ")");
    }
#else
    M62_NEED_ENGINE();
#endif
}
