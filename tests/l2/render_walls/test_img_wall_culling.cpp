#include "../../l1/render_walls/m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 1e-5;
constexpr int kColourLsb = 1;

#endif

}

TEST_CASE("I10 wall culling: faces that point away give no fragment, the far inner faces are seen, the same on 1 and 8 blocks") {
#if M62_HAVE_ENGINE
    rd::RasterScene rs = wall_box_raster();
    rs.count_fragments = true;
    const Scene sc = wall_box_scene();
    const std::size_t slots = 6 * sc.cells();
    const Analysis an = analyse(sc, rs);
    MESSAGE("I10: host enumeration: " << an.expected << " drawn faces, " << an.n_culled << " culled faces");
    REQUIRE(an.n_culled >= 3000);
    REQUIRE(an.expected >= 1000);

    const Run one = render_scene(sc, {1, 1, 1}, rs);
    const Run eight = render_scene(sc, {2, 2, 2}, rs);
    REQUIRE(one.counts.size() == 1);
    REQUIRE(eight.counts.size() == 8);
    for (const auto& c : one.counts) REQUIRE(c.size() == slots);
    for (const auto& c : eight.counts) REQUIRE(c.size() == slots);

    const BoxReference ref = box_reference(rs, sc.shape, kBoxLo, kBoxHi);
    const Judge j = judge_frame(one.frame, ref, kDepthRel, kColourLsb);
    MESSAGE("I10 (a): box pixels " << j.box_pixels << ", cavity pixels " << j.cavity_pixels << ", mask mismatches " << j.mask_bad << ", depth mismatches " << j.depth_bad << ", colour mismatches " << j.colour_bad
                                   << ", exempt share " << j.exempt_share);
    CHECK(j.box_pixels >= 300);
    CHECK(j.cavity_pixels >= 300);
    CHECK(j.mask_bad == 0);
    CHECK(j.depth_bad == 0);
    CHECK(j.colour_bad == 0);

    std::size_t culled_nonzero = 0, other_nonzero = 0, drawn_out_of_bounds = 0, drawn_nonzero = 0, drawn_zero_with_footprint = 0;
    for (std::size_t s = 0; s < slots; ++s) {
        const std::uint32_t c = one.counts[0][s];
        if (an.culled[s]) culled_nonzero += c != 0;
        else if (!an.expect[s]) other_nonzero += c != 0;
        else {
            drawn_out_of_bounds += c < an.bounds[s].lo || c > an.bounds[s].hi;
            drawn_nonzero += c != 0;
            drawn_zero_with_footprint += c == 0 && an.bounds[s].lo >= 3;
        }
    }
    {
        const std::filesystem::path dir = output_dir("img_wall_culling");
        std::ofstream sum(dir / "summary.csv");
        sum << "quantity,value\n";
        sum << "host_drawn_faces," << an.expected << "\n";
        sum << "host_culled_faces," << an.n_culled << "\n";
        sum << "device_drawn_faces_with_fragments," << drawn_nonzero << "\n";
        sum << "device_culled_faces_with_fragments," << culled_nonzero << "\n";
    }
    MESSAGE("I10 (b): device: drawn faces with fragments " << drawn_nonzero << " of " << an.expected << ", culled faces with fragments " << culled_nonzero << " of " << an.n_culled);
    CHECK_MESSAGE(culled_nonzero == 0, culled_nonzero << " of " << an.n_culled << " culled faces (n . (c - p) <= 0) emitted fragments: culling is missing or reversed");
    CHECK_MESSAGE(other_nonzero == 0, other_nonzero << " slots that are no face (wall toward wall, toward the outside, or no wall cell) hold fragments");
    CHECK_MESSAGE(drawn_out_of_bounds == 0, drawn_out_of_bounds << " drawn faces hold a fragment count outside the analytic bounds");
    CHECK_MESSAGE(drawn_zero_with_footprint == 0, drawn_zero_with_footprint << " drawn faces with a footprint of at least 3 pixel centres emitted no fragment");
    CHECK(drawn_nonzero < an.expected + an.n_culled);

    std::size_t bad_sum = 0, culled_nonzero_blocks = 0;
    for (std::size_t s = 0; s < slots; ++s) {
        std::uint64_t sum = 0;
        for (const auto& c : eight.counts) {
            sum += c[s];
            culled_nonzero_blocks += an.culled[s] && c[s] != 0;
        }
        bad_sum += sum != one.counts[0][s];
    }
    CHECK_MESSAGE(bad_sum == 0, bad_sum << " slots: the fragments of the 8 blocks do not add up to the 1-block count");
    CHECK_MESSAGE(culled_nonzero_blocks == 0, culled_nonzero_blocks << " (block, culled face) pairs emitted fragments on 8 blocks");
    CHECK(one.frame.colour == eight.frame.colour);
    CHECK(one.frame.depth == eight.frame.depth);
#else
    M62_NEED_ENGINE();
#endif
}
