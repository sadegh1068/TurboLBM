#include "../../l1/render_walls/m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

using Vf = std::array<float, 3>;
using Tf = std::array<Vf, 3>;

rd::RasterScene camera_scene(const char* name, const Vf& p, const Vf& a, std::uint32_t w, std::uint32_t h, float fov = 0.872664626f) {
    rd::RasterScene s = wall_box_raster();
    s.camera.name = name;
    s.camera.position = p;
    s.camera.look_at = a;
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = fov;
    s.camera.near_distance = 1.0f;
    s.camera.width = w;
    s.camera.height = h;
    s.count_fragments = true;
    return s;
}

std::size_t covered_pixels(const rd::Composite& f) {
    std::size_t n = 0;
    for (std::uint32_t d : f.depth) n += d != 0xFFFFFFFFu;
    return n;
}

V3 to_v3(const Vf& v) { return {v[0], v[1], v[2]}; }

Vf from_camera(const Basis64& b, double zf, double rr, double uu) {
    const V3 x = add(add(add(b.p, mul(b.f, zf)), mul(b.r, rr)), mul(b.u, uu));
    return {static_cast<float>(x[0]), static_cast<float>(x[1]), static_cast<float>(x[2])};
}

#endif

}

TEST_CASE("F1 degenerate depth: a triangle whose plane holds the camera gives no fragment, no bad depth key") {
#if M62_HAVE_ENGINE
    const Scene sc = empty_scene({16, 16, 16});
    const Vf cam{-20.0f, 0.0f, 10.0f};
    const Tf degenerate[2] = {{{{0, -8, 10}, {10, 8, 10}, {5, 0, 10}}}, {{{0, 0, 10}, {5, 5, 5}, {10, -5, 15}}}};
    rd::RasterScene rs = camera_scene("f1_triangle", cam, {0.0f, 0.0f, 10.0f}, kImgW, kImgH);
    for (const Tf& t : degenerate) add_test_triangle(rs, t, {0.8f, 0.2f, 0.2f});
    const Run run = render_scene(sc, {1, 1, 1}, rs, {false, false, false}, true);
    const std::size_t cov = covered_pixels(run.frame);
    const std::size_t bad = bad_depth_keys(run.frame, rs.camera.near_distance);
    MESSAGE("F1 triangles through the camera: covered pixels " << cov << ", bad depth keys " << bad << ", counters " << run.triangle_counts.size());
    REQUIRE(run.triangle_counts.size() == 2);
    CHECK_MESSAGE(cov == 0, cov << " pixels are covered by triangles whose plane holds the camera (no fragment expected)");
    CHECK(run.triangle_counts[0] == 0);
    CHECK(run.triangle_counts[1] == 0);
    CHECK_MESSAGE(bad == 0, bad << " stored depth keys are at or before the near key, negative or non-finite");

    rd::RasterScene rc = camera_scene("f1_control", cam, {0.0f, 0.0f, 10.0f}, kImgW, kImgH);
    add_test_triangle(rc, Tf{{{0, -8, 10}, {10, 8, 12}, {5, 0, 2}}}, {0.8f, 0.2f, 0.2f});
    const Run ctl = render_scene(sc, {1, 1, 1}, rc, {false, false, false}, true);
    CHECK(covered_pixels(ctl.frame) >= 100);
    CHECK(bad_depth_keys(ctl.frame, rc.camera.near_distance) == 0);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("F1 degenerate depth: a wall face whose plane holds the camera gives no fragment, no bad depth key") {
#if M62_HAVE_ENGINE
    const Scene sc = wall_box_scene();
    rd::RasterScene rs = wall_box_raster();
    rs.camera.position[0] = 9.5f;
    rs.count_fragments = true;
    const Analysis an = analyse(sc, rs);
    const Run run = render_scene(sc, {1, 1, 1}, rs);
    REQUIRE(run.counts.size() == 1);
    std::size_t plane_faces = 0, plane_nonzero = 0, culled_nonzero = 0, drawn_nonzero = 0;
    for (std::uint32_t z = kBoxLo[2]; z <= kBoxHi[2]; ++z)
        for (std::uint32_t y = kBoxLo[1]; y <= kBoxHi[1]; ++y) {
            const std::size_t s = 6 * sc.index(kBoxLo[0], y, z) + 0;
            ++plane_faces;
            plane_nonzero += run.counts[0][s] != 0;
            CHECK(an.culled[s] == 1);
        }
    for (std::size_t s = 0; s < run.counts[0].size(); ++s) {
        culled_nonzero += an.culled[s] && run.counts[0][s] != 0;
        drawn_nonzero += an.expect[s] && run.counts[0][s] != 0;
    }
    const std::size_t bad = bad_depth_keys(run.frame, rs.camera.near_distance);
    MESSAGE("F1 wall faces in the plane of the camera: " << plane_faces << " faces, " << plane_nonzero << " with fragments; culled faces with fragments " << culled_nonzero << "; drawn faces with fragments " << drawn_nonzero
                                                         << "; bad depth keys " << bad);
    CHECK(plane_faces == 224);
    CHECK_MESSAGE(plane_nonzero == 0, plane_nonzero << " faces in the plane of the camera emitted fragments");
    CHECK_MESSAGE(culled_nonzero == 0, culled_nonzero << " culled faces emitted fragments");
    CHECK_MESSAGE(bad == 0, bad << " stored depth keys are at or before the near key, negative or non-finite");
    CHECK(drawn_nonzero >= 100);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("F3 the fragment counter counts drawn fragments only: triangles with vertices behind the near plane") {
#if M62_HAVE_ENGINE
    struct Tri {
        const char* name;
        double q[3][3];
    };
    const Tri tris[] = {{"A", {{-5, 2, -1}, {8, -3, 2}, {12, 4, -2}}}, {"B", {{-4, -5, 4}, {-2, 3, -3}, {10, 0, 0}}}};
    const Scene sc = empty_scene({16, 16, 16});
    const rd::RasterScene base = wall_box_raster();
    const Basis64 b = camera_basis(base);
    for (const Tri& t : tris) {
        INFO("triangle " << t.name);
        Tf vf{};
        std::array<V3, 3> vd{};
        for (std::size_t k = 0; k < 3; ++k) {
            vf[k] = from_camera(b, t.q[k][0], t.q[k][1], t.q[k][2]);
            vd[k] = to_v3(vf[k]);
        }
        rd::RasterScene rs = base;
        rs.count_fragments = true;
        add_test_triangle(rs, vf, {0.8f, 0.2f, 0.2f});
        const Run run = render_scene(sc, {1, 1, 1}, rs, {false, false, false}, true);
        REQUIRE(run.triangle_counts.size() == 1);
        const TriReference ref = triangle_reference(b, vd);
        std::size_t lo = 0, hi = 0, x0 = kImgW, x1 = 0, y0 = kImgH, y1 = 0;
        for (std::uint32_t y = 0; y < kImgH; ++y)
            for (std::uint32_t x = 0; x < kImgW; ++x) {
                const std::size_t k = static_cast<std::size_t>(y) * kImgW + x;
                lo += ref.covered[k] && !ref.exempt[k];
                hi += ref.covered[k] || ref.exempt[k];
                if (ref.covered[k]) {
                    x0 = std::min<std::size_t>(x0, x);
                    x1 = std::max<std::size_t>(x1, x);
                    y0 = std::min<std::size_t>(y0, y);
                    y1 = std::max<std::size_t>(y1, y);
                }
            }
        const std::size_t bbox = (x1 - x0 + 1) * (y1 - y0 + 1);
        const std::uint32_t count = run.triangle_counts[0];
        const std::size_t cov = covered_pixels(run.frame);
        MESSAGE("F3 " << t.name << ": counter " << count << ", covered pixels of the frame " << cov << ", reference " << lo << " to " << hi << ", bounding box of the clipped polygon " << bbox);
        CHECK_MESSAGE(count == cov, "the counter (" << count << ") differs from the covered pixels of the frame (" << cov << "): fragments are counted that are not drawn");
        CHECK(count >= lo);
        CHECK(count <= hi);
        CHECK(hi - lo <= hi / 20 + 2);
        CHECK(bbox > hi + hi / 5);
        CHECK(bad_depth_keys(run.frame, rs.camera.near_distance) == 0);
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("Shared edge: two triangles with a common edge, pixel centres on the edge, draw each pixel exactly once, also cut by the near plane") {
#if M62_HAVE_ENGINE
    const Scene sc = empty_scene({16, 16, 16});
    const auto P = [](float px, float py) { return Vf{32.0f, 32.0f - px, 32.0f - py}; };
    rd::RasterScene rs = camera_scene("shared_edge", {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 64, 64, 1.5707964f);
    const auto run_pair = [&](const Tf& t1, const Tf& t2, std::size_t& covered, std::size_t& sum, std::size_t& bad_keys) {
        rd::RasterScene r = rs;
        add_test_triangle(r, t1, {0.8f, 0.2f, 0.2f});
        add_test_triangle(r, t2, {0.2f, 0.2f, 0.8f});
        const Run run = render_scene(sc, {1, 1, 1}, r, {false, false, false}, true);
        REQUIRE(run.triangle_counts.size() == 2);
        covered = covered_pixels(run.frame);
        sum = static_cast<std::size_t>(run.triangle_counts[0]) + run.triangle_counts[1];
        bad_keys = bad_depth_keys(run.frame, r.camera.near_distance);
        CHECK(run.triangle_counts[0] > 100);
        CHECK(run.triangle_counts[1] > 100);
    };
    {
        std::size_t covered = 0, sum = 0, bad = 0;
        run_pair({P(4, 4), P(28, 28), P(28, 4)}, {P(4, 4), P(28, 28), P(4, 28)}, covered, sum, bad);
        MESSAGE("shared edge (exact): covered " << covered << " (expected 576), counters add up to " << sum << ", bad depth keys " << bad);
        CHECK_MESSAGE(covered == 576, covered << " pixels covered; the union square holds 576 pixel centres (a hole along the shared edge, or a pixel outside)");
        CHECK_MESSAGE(sum == 576, "the counters add up to " << sum << ", not 576: a pixel on the shared edge is drawn twice or not at all");
        CHECK(bad == 0);
        std::size_t covered_o = 0, sum_o = 0, bad_o = 0;
        run_pair({P(4, 4), P(28, 28), P(28, 4)}, {P(6, 4), P(28, 26), P(4, 28)}, covered_o, sum_o, bad_o);
        MESSAGE("shared edge (overlap control): covered " << covered_o << ", counters add up to " << sum_o);
        CHECK_MESSAGE(sum_o > covered_o, "the control pair with an overlap shows no double draw: the test cannot see one");
    }
    {
        rd::RasterScene r2 = wall_box_raster();
        r2.count_fragments = true;
        const Basis64 b = camera_basis(r2);
        const Vf A = from_camera(b, -4, -6, -2), B = from_camera(b, 16, 8, 3);
        const Vf C = from_camera(b, 12, -8, 12.5), D = from_camera(b, 2, 12, -8.5);
        const Tf t1{A, B, C}, t2{A, B, D};
        add_test_triangle(r2, t1, {0.8f, 0.2f, 0.2f});
        add_test_triangle(r2, t2, {0.2f, 0.2f, 0.8f});
        const Run run = render_scene(sc, {1, 1, 1}, r2, {false, false, false}, true);
        REQUIRE(run.triangle_counts.size() == 2);
        const TriReference r1 = triangle_reference(b, {to_v3(t1[0]), to_v3(t1[1]), to_v3(t1[2])});
        const TriReference rr = triangle_reference(b, {to_v3(t2[0]), to_v3(t2[1]), to_v3(t2[2])});
        const std::size_t covered = covered_pixels(run.frame);
        const std::size_t sum = static_cast<std::size_t>(run.triangle_counts[0]) + run.triangle_counts[1];
        std::size_t mask_bad = 0, holes = 0, shared = 0;
        const auto ref_cov = [&](std::int64_t x, std::int64_t y) { return x >= 0 && y >= 0 && x < kImgW && y < kImgH && (r1.covered[y * kImgW + x] || rr.covered[y * kImgW + x]); };
        for (std::int64_t y = 0; y < kImgH; ++y)
            for (std::int64_t x = 0; x < kImgW; ++x) {
                const std::size_t k = static_cast<std::size_t>(y * kImgW + x);
                const bool cov = run.frame.depth[k] != 0xFFFFFFFFu;
                if (r1.exempt[k] && rr.exempt[k]) {
                    if (ref_cov(x - 1, y) && ref_cov(x + 1, y) && ref_cov(x, y - 1) && ref_cov(x, y + 1)) {
                        ++shared;
                        holes += !cov;
                    }
                    continue;
                }
                if (r1.exempt[k] || rr.exempt[k]) continue;
                mask_bad += cov != static_cast<bool>(r1.covered[k] || rr.covered[k]);
            }
        MESSAGE("shared edge cut by the near plane: reference covers " << r1.n_covered << " + " << rr.n_covered << " pixels, frame covers " << covered << ", counters add up to " << sum << ", shared-edge pixels " << shared
                                                                       << ", holes " << holes << ", mask mismatches " << mask_bad);
        CHECK(r1.n_covered >= 300);
        CHECK(rr.n_covered >= 300);
        CHECK(shared >= 4);
        CHECK_MESSAGE(holes == 0, holes << " pixels along the shared edge are not drawn");
        CHECK_MESSAGE(sum == covered, "the counters add up to " << sum << ", the frame has " << covered << " covered pixels: a pixel is drawn twice");
        CHECK_MESSAGE(mask_bad == 0, mask_bad << " pixels differ from the clipped union outside the edge tolerance");
        CHECK(bad_depth_keys(run.frame, r2.camera.near_distance) == 0);
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("Periodic wrap: a wall face across the wrap is drawn once, by the owner of the wall cell; the frame on 1 block equals that on 2 blocks") {
#if M62_HAVE_ENGINE
    Scene sc = empty_scene({24, 20, 16});
    sc.fill(k_wall, {0, 0, 0}, {23, 0, 15});
    sc.fill(k_wall, {0, 19, 0}, {23, 19, 15});
    sc.fill(k_wall, {0, 0, 0}, {23, 19, 0});
    sc.fill(k_wall, {0, 0, 15}, {23, 19, 15});
    sc.fill(k_wall, {0, 8, 6}, {0, 9, 7});
    sc.fill(k_wall, {23, 12, 6}, {23, 13, 7});
    const std::array<bool, 3> per{true, false, false};
    struct View {
        const char* name;
        Vf pos, at;
        std::uint32_t wall_x, wall_y;
        int d;
        std::uint32_t other_x, other_y;
        int other_d;
    };
    const View views[] = {{"wrap_minus", {-20.0f, 9.0f, 6.5f}, {-0.5f, 8.5f, 6.5f}, 0, 8, 0, 23, 12, 1}, {"wrap_plus", {44.0f, 13.0f, 6.5f}, {23.5f, 12.5f, 6.5f}, 23, 12, 1, 0, 8, 0}};
    for (const View& v : views) {
        INFO("view " << std::string(v.name));
        rd::RasterScene rs = camera_scene(v.name, v.pos, v.at, kImgW, kImgH);
        const Analysis an = analyse(sc, rs, per);
        const Run one = render_scene(sc, {1, 1, 1}, rs, per);
        const Run two = render_scene(sc, {2, 1, 1}, rs, per);
        REQUIRE(one.counts.size() == 1);
        REQUIRE(two.counts.size() == 2);
        const std::size_t slots = 6 * sc.cells();
        std::size_t bad_zero = 0, bad_range = 0, bad_sum = 0, bad_owner = 0;
        for (std::size_t s = 0; s < slots; ++s) {
            const std::uint32_t c = one.counts[0][s];
            if (!an.expect[s]) bad_zero += c != 0;
            else bad_range += c < an.bounds[s].lo || c > an.bounds[s].hi;
            const std::uint64_t sum = static_cast<std::uint64_t>(two.counts[0][s]) + two.counts[1][s];
            bad_sum += sum != c;
            const int reporting = (two.counts[0][s] != 0) + (two.counts[1][s] != 0);
            const std::uint32_t g = static_cast<std::uint32_t>(s / 6), x = g % sc.shape[0];
            const int own = owner_of(two.blocks, x, (g / sc.shape[0]) % sc.shape[1], g / (sc.shape[0] * sc.shape[1]));
            if (reporting > 1 || (reporting == 1 && (two.counts[static_cast<std::size_t>(own)][s] == 0))) ++bad_owner;
        }
        std::size_t seen_wrap = 0, other_zero = 0;
        for (std::uint32_t y = v.wall_y; y < v.wall_y + 2; ++y)
            for (std::uint32_t z = 6; z < 8; ++z) {
                const std::size_t s = 6 * sc.index(v.wall_x, y, z) + static_cast<std::size_t>(v.d);
                CHECK(an.expect[s] == 1);
                seen_wrap += an.bounds[s].lo >= 3 && one.counts[0][s] >= 3;
            }
        for (std::uint32_t y = v.other_y; y < v.other_y + 2; ++y)
            for (std::uint32_t z = 6; z < 8; ++z) {
                const std::size_t s = 6 * sc.index(v.other_x, y, z) + static_cast<std::size_t>(v.other_d);
                CHECK(an.culled[s] == 1);
                other_zero += one.counts[0][s] == 0;
            }
        std::size_t diff = 0;
        for (std::size_t k = 0; k < one.frame.colour.size(); ++k) diff += one.frame.colour[k] != two.frame.colour[k] || one.frame.depth[k] != two.frame.depth[k];
        MESSAGE("wrap " << std::string(v.name) << ": wrap faces seen " << seen_wrap << " of 4, culled wrap faces silent " << other_zero << " of 4, slots outside the drawn faces with fragments " << bad_zero << ", outside bounds " << bad_range
                        << ", 2-block sums differ " << bad_sum << ", owner violations " << bad_owner << ", frame pixels differing 1 vs 2 blocks " << diff);
        CHECK(seen_wrap == 4);
        CHECK(other_zero == 4);
        CHECK_MESSAGE(bad_zero == 0, bad_zero << " slots that are not drawn faces hold fragments");
        CHECK_MESSAGE(bad_range == 0, bad_range << " drawn faces (the wrap faces included, placed beside their wall cell) are outside the analytic bounds");
        CHECK_MESSAGE(bad_sum == 0, bad_sum << " slots: the counters of 2 blocks do not add up to the 1-block count");
        CHECK_MESSAGE(bad_owner == 0, bad_owner << " faces are reported by two blocks or not by the owner of the wall cell");
        CHECK_MESSAGE(diff == 0, diff << " pixels differ between the frame of 1 block and of 2 blocks split along x");
    }
#else
    M62_NEED_ENGINE();
#endif
}
