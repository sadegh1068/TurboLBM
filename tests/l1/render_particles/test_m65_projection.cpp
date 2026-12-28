#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

constexpr double kDepthRel = 1e-6;
constexpr int kColourLsb = 1;

struct Item {
    P p;
    std::string cls;
    double px = 0, py = 0;
};

P on_ray(const m62::Basis64& b, double px, double py, double z_target, bool behind = false) {
    const V3 d = ray_at(b, px, py);
    const double t = z_target / m62::dot(d, b.f);
    return P{m62::add(b.p, m62::mul(d, behind ? -t : t)), false, true};
}

std::vector<Item> items(const m62::Basis64& b, bool control) {
    std::vector<Item> v;
    for (int k = 0; k < 12; ++k) {
        const double px = 10.5 + 12.0 * k, py = 12.5 + 9.0 * ((k * 5) % 12);
        v.push_back({on_ray(b, px, py, 5.0 + 1.2 * k), "positive", px, py});
    }
    v.push_back({on_ray(b, 80.5, 60.5, 1.01), "positive", 80.5, 60.5});
    v.push_back({on_ray(b, 159.5, 0.5, 8.0), "positive", 159.5, 0.5});
    v.push_back({on_ray(b, 0.5, 119.5, 8.0), "positive", 0.5, 119.5});
    v.push_back({on_ray(b, 40.5, 30.5, control ? 3.0 : 0.5), "near", 40.5, 30.5});
    v.push_back({on_ray(b, 100.5, 90.5, control ? 3.5 : 0.99), "near", 100.5, 90.5});
    v.push_back({on_ray(b, 60.5, 70.5, 6.0, !control), "behind", 60.5, 70.5});
    v.push_back({on_ray(b, 120.5, 20.5, 9.0, !control), "behind", 120.5, 20.5});
    v.push_back({on_ray(b, 30.5, 100.5, 12.0, !control), "behind", 30.5, 100.5});
    const double out[4][2] = {{-0.6, 50.5}, {160.6, 70.5}, {90.5, -0.6}, {70.5, 120.6}};
    const double in[4][2] = {{0.5, 50.5}, {159.5, 70.5}, {90.5, 0.5}, {70.5, 119.5}};
    for (int k = 0; k < 4; ++k) {
        const double* q = control ? in[k] : out[k];
        v.push_back({on_ray(b, q[0], q[1], 10.0), "outside", q[0], q[1]});
    }
    const double ip[4][2] = {{50.5, 40.5}, {110.5, 50.5}, {20.5, 80.5}, {140.5, 100.5}};
    for (const auto& q : ip) {
        Item it{on_ray(b, q[0], q[1], 7.0), "inactive", q[0], q[1]};
        it.p.active = control;
        v.push_back(it);
    }
    return v;
}

struct Outcome {
    std::vector<Item> list;
    std::vector<Ref> refs;
    Judge judge;
    Frames frames;
    std::size_t expected_points = 0;
    std::map<std::string, std::size_t> class_pixels_covered;
};

Outcome run_frame(bool control) {
    Setup s;
    s.scene = m62::empty_scene({48, 40, 32});
    s.raster = inside_camera();
    s.tracer.colour = {1.0f, 0.5f, 0.25f};
    s.tracer.count_points = true;
    const m62::Basis64 b = m62::camera_basis(s.raster);
    Outcome o;
    o.list = items(b, control);
    for (const Item& it : o.list) s.particles.push_back(it.p);
    Prepared prep = prepare(s);
    REQUIRE(prep.image.owned.size() == o.list.size());
    std::vector<std::uint32_t> colour;
    for (std::size_t k = 0; k < o.list.size(); ++k) {
        Ref r = reference_of(b, xi_of(prep.image.owned[k]));
        r.in_view = r.in_view && prep.image.owned[k].active != 0;
        o.refs.push_back(r);
        o.expected_points += r.in_view ? 1 : 0;
        colour.push_back(colour_packed(s.tracer.colour));
    }
    const Expected e = expected_frame(o.refs, s.raster.camera.width, s.raster.camera.height);
    o.frames = render_frame(prep, s);
    o.judge = judge_tracers(o.frames.frame, e, o.refs, colour, kDepthRel, kColourLsb);
    for (const Item& it : o.list) {
        if (it.px < 0 || it.py < 0 || it.px >= s.raster.camera.width || it.py >= s.raster.camera.height) continue;
        const std::size_t at = static_cast<std::size_t>(std::floor(it.py)) * s.raster.camera.width + static_cast<std::size_t>(std::floor(it.px));
        o.class_pixels_covered[it.cls] += o.frames.frame.depth[at] != kEmpty;
    }
    return o;
}

#endif

}

TEST_CASE("projection reference: the 28 particles of the case project to distinct pixels, away from pixel edges, and their distance differs from z") {
#if M62_HAVE_ENGINE
    Setup s;
    s.raster = inside_camera();
    const m62::Basis64 b = m62::camera_basis(s.raster);
    const std::vector<Item> ctl = items(b, true);
    const std::vector<Item> neg = items(b, false);
    REQUIRE(ctl.size() == 28);
    REQUIRE(neg.size() == 28);
    std::set<std::uint32_t> pixels;
    std::size_t far_from_z = 0, in_view = 0, in_view_neg = 0;
    std::map<std::string, std::size_t> classes;
    for (std::size_t k = 0; k < ctl.size(); ++k) {
        const lag::ParticleRecord rec = record_of(ctl[k].p);
        const Ref r = reference_of(b, xi_of(rec));
        INFO("item " << k << " " << ctl[k].cls);
        CHECK(r.in_view);
        CHECK_FALSE(r.edge);
        if (r.in_view) {
            pixels.insert(r.iy * 1000u + r.ix);
            in_view += 1;
            far_from_z += std::abs(r.dist - r.z) / r.dist > 1e-3 ? 1 : 0;
        }
        for (int a = 0; a < 3; ++a) CHECK((rec.index[static_cast<std::size_t>(a)] >= 0 && rec.index[static_cast<std::size_t>(a)] < static_cast<int>(std::array<int, 3>{48, 40, 32}[static_cast<std::size_t>(a)])));
        classes[ctl[k].cls] += 1;
    }
    CHECK(in_view == 28);
    CHECK(pixels.size() == 28);
    CHECK(far_from_z >= 10);
    for (std::size_t k = 0; k < neg.size(); ++k) {
        const Ref r = reference_of(b, xi_of(record_of(neg[k].p)));
        const bool active = neg[k].p.active;
        INFO("negative item " << k << " " << neg[k].cls);
        if (neg[k].cls == "positive") CHECK((r.in_view && active));
        else if (neg[k].cls == "inactive") CHECK((r.in_view && !active));
        else CHECK_FALSE(r.in_view);
        in_view_neg += (r.in_view && active) ? 1 : 0;
    }
    CHECK(in_view_neg == 15);
    CHECK(classes["positive"] == 15);
    CHECK(classes["near"] == 2);
    CHECK(classes["behind"] == 3);
    CHECK(classes["outside"] == 4);
    CHECK(classes["inactive"] == 4);
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("projection: a tracer is one pixel at the float64 projection with depth |x - p|; none for z < n, behind the camera, outside the frame or with the active flag 0") {
#if M62_HAVE_ENGINE
    const Outcome o = run_frame(false);
    const Judge& j = o.judge;
    MESSAGE("projection: covered " << j.covered << " expected " << j.drawn_expected << ", mask mismatches " << j.mask_bad << ", worst relative depth error " << j.worst_depth << ", worst colour difference " << j.worst_colour << " LSB");
    CHECK(o.expected_points == 15);
    CHECK_MESSAGE(j.covered == 15, "the composite has " << j.covered << " covered pixels, expected 15");
    CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels differ in coverage from the reference");
    CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " depth keys are outside relative " << kDepthRel << " of |x - p| (worst " << j.worst_depth << ")");
    CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " pixels differ from the tracer colour by more than " << kColourLsb << " LSB");
    for (const char* cls : {"near", "behind", "outside", "inactive"}) {
        const auto it = o.class_pixels_covered.find(cls);
        CHECK_MESSAGE((it == o.class_pixels_covered.end() || it->second == 0), (it == o.class_pixels_covered.end() ? 0 : it->second) << " particles of the class '" << cls << "' are drawn where a draw without the test would put them");
    }
    REQUIRE_MESSAGE(o.frames.counts.size() == 1, "the counter has " << o.frames.counts.size() << " entries, expected one per block");
    CHECK_MESSAGE(o.frames.counts[0] == 15, "the point counter of the block is " << o.frames.counts[0] << ", expected 15 (the particles that pass the tests)");
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("projection control: the 13 negatives moved to valid places are drawn, 28 points and 28 pixels") {
#if M62_HAVE_ENGINE
    const Outcome o = run_frame(true);
    const Judge& j = o.judge;
    CHECK(o.expected_points == 28);
    CHECK_MESSAGE(j.covered == 28, "the composite has " << j.covered << " covered pixels, expected 28: the frame or the counter is blind to the moved particles");
    CHECK(j.mask_bad == 0);
    CHECK(j.depth_bad == 0);
    CHECK(j.colour_bad == 0);
    for (const char* cls : {"near", "behind", "outside", "inactive"}) {
        const auto it = o.class_pixels_covered.find(cls);
        CHECK_MESSAGE((it != o.class_pixels_covered.end() && it->second > 0), "no particle of the class '" << cls << "' is drawn after the move");
    }
    REQUIRE(o.frames.counts.size() == 1);
    CHECK_MESSAGE(o.frames.counts[0] == 28, "the point counter of the block is " << o.frames.counts[0] << ", expected 28");
#else
    M62_NEED_ENGINE();
#endif
}
