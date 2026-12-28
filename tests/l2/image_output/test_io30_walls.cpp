#include "../../l1/image_output/m6_6b_rig.hpp"
#include "m6_6b_decode.hpp"

using namespace turbolbm_m66b;

TEST_CASE("walls = false: the frame shows no wall fragment; walls = true shows them (control)") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("walls_flag");
    const auto frame = [&](bool walls, const std::string& sub) {
        ol::Images i = images((dir / sub).string(), 1000, {camera("front")});
        i.wall_colour = {1.0, 0.0, 1.0};
        i.walls = walls;
        ol::Simulation s = drop_with_images(drop(), {i});
        s.finalize();
        return turbolbm::sim::api::composite_camera_now(s, 0, "front");
    };
    const auto magenta = [](const turbolbm::render::Composite& c) {
        std::size_t n = 0;
        for (std::uint32_t px : c.colour) {
            const std::uint32_t r = px & 0xFFu, g = (px >> 8) & 0xFFu, b = (px >> 16) & 0xFFu;
            n += (g == 0 && r == b && r > 0);
        }
        return n;
    };
    const auto drawn = [](const turbolbm::render::Composite& c) {
        std::size_t n = 0;
        for (std::uint32_t k : c.depth) n += (k != 0xFFFFFFFFu);
        return n;
    };
    const turbolbm::render::Composite on = frame(true, "on"), off = frame(false, "off");
    REQUIRE(on.colour.size() == 64u * 48u);
    CHECK_MESSAGE(magenta(on) > 0, "control: walls = true shows no wall pixel (the camera looks at the box floor)");
    CHECK_MESSAGE(drawn(on) > 0, "control: walls = true draws no content");
    CHECK_MESSAGE(magenta(off) == 0, "walls = false: " << magenta(off) << " wall pixels in the frame");
    CHECK_MESSAGE(drawn(off) < drawn(on), "walls = false draws as much content as walls = true: " << drawn(off) << " against " << drawn(on) << " pixels");
#endif
}
