#include "m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

std::size_t covered_pixels(const rd::Composite& f) {
    std::size_t n = 0;
    for (std::uint32_t d : f.depth) n += d != 0xFFFFFFFFu;
    return n;
}
std::size_t records_total(const IsoRun& r) {
    std::size_t n = 0;
    for (const auto& b : r.records) n += b.size();
    return n;
}

#endif

}

TEST_CASE("the isosurface without the halo request of its scalar is refused at the first frame; with the request it is drawn") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_sphere(shape);
    rd::RasterScene rs = iso_raster();
    enable_iso(rs, kIso, kSurfaceColour, true);
    {
        std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, field, {2, 1, 1}, {false, false, false}, false);
        bool refused = false;
        std::string message;
        try {
            (void)render_iso(*eng, rs, "iso", false);
        } catch (const turbolbm::Error& e) {
            refused = true;
            message = e.what();
        }
        CHECK_MESSAGE(refused, "a frame with the isosurface of a scalar with halo width 1 on a split partition was not refused");
        CHECK_MESSAGE(message.find("GFX-26") != std::string::npos, "the refusal does not name GFX-26: " << message);
    }
    {
        std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, field, {2, 1, 1}, {false, false, false}, true);
        const IsoRun r = render_iso(*eng, rs, "iso", true);
        CHECK(covered_pixels(r.frame) >= 1500);
        CHECK(records_total(r) >= 3000);
    }
    {
        std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, field, {2, 1, 1}, {false, false, false}, false);
        sa::ProbeFrameOptions opt;
        opt.width = rs.camera.width;
        opt.height = rs.camera.height;
        opt.every = 1;
        opt.iso_field = "iso";
        set_raster(opt, rs);
        sa::ImageOutputs out(*eng, opt);
        sa::ImageOutputsTestAccess::allow_unrequested_halo(out);
        const rd::Composite f = composite_of(out);
        CHECK(covered_pixels(f) >= 1000);
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("an isovalue outside the range of the field gives an empty frame without error") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    const std::vector<float> field = field_sphere(shape);
    const rd::RasterScene rs = iso_raster();
    {
        const IsoRun r = run_iso_scene(sc, field, {1, 1, 1}, rs, kIso, true);
        CHECK(covered_pixels(r.frame) >= 1500);
        CHECK(records_total(r) >= 3000);
    }
    for (const float iso : {1.5f, -0.5f}) {
        INFO("isovalue " << iso);
        IsoRun r;
        bool threw = false;
        try {
            r = run_iso_scene(sc, field, {1, 1, 1}, rs, iso, true);
        } catch (const turbolbm::Error& e) {
            threw = true;
            MESSAGE("error: " << e.what());
        }
        REQUIRE_MESSAGE(!threw, "an isovalue outside the range of the field is not an error");
        CHECK(covered_pixels(r.frame) == 0);
        CHECK(records_total(r) == 0);
        std::size_t not_sky = 0;
        for (std::uint32_t j = 0; j < rs.camera.height; ++j)
            for (std::uint32_t i = 0; i < rs.camera.width; ++i)
                not_sky += r.frame.colour[static_cast<std::size_t>(j) * rs.camera.width + i] != twin_sky_pixel(rs.camera, rs.sky, i, j);
        CHECK_MESSAGE(not_sky == 0, not_sky << " pixels of the empty frame are not the sky of their ray");
    }
#else
    M62_NEED_ENGINE();
#endif
}
