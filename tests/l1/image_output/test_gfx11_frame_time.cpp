#include "m6_6b_rig.hpp"

using namespace turbolbm_m66b;

TEST_CASE("the run manifest lists a frame time per mode with the frame size, the lattice and the partition") {
    M66B_NEED_B();
#if M66B_HAVE_DECL
    const fs::path dir = out("frame_time");
    ol::Images i = images((dir / "img").string(), 2, {camera("front")});
    ol::Simulation s = drop_with_images(drop({2, 2, 2}), {i}, dir / "ck");
    s.run(4);
    const toml::table m = manifest(dir / "ck");
    const toml::array* ft = m.get_as<toml::array>("frame_time");
    REQUIRE_MESSAGE(ft != nullptr, "the manifest has no [[frame_time]] array");
    REQUIRE(ft->size() == 1);
    const toml::table& e = *ft->get(0)->as_table();
    CHECK(e.get("mode")->value_or(std::string()) == "raster");
    CHECK(e.get("width")->value_or<std::int64_t>(-1) == 64);
    CHECK(e.get("height")->value_or<std::int64_t>(-1) == 48);
    CHECK(e.get("lattice")->value_or(std::string()) == "D3Q19");
    const toml::array* bl = e.get_as<toml::array>("blocks");
    REQUIRE(bl != nullptr);
    REQUIRE(bl->size() == 3);
    for (std::size_t a = 0; a < 3; ++a) CHECK(bl->get(a)->value_or<std::int64_t>(-1) == 2);
    CHECK_MESSAGE(e.get("frames")->value_or<std::int64_t>(-1) == 2, "frames: " << e.get("frames")->value_or<std::int64_t>(-1));
    CHECK_MESSAGE(e.get("ms_per_frame")->value_or(-1.0) >= 0.0, "ms_per_frame is missing or negative");
    const std::string d = s.describe();
    CHECK_MESSAGE(has(lower(d), "frame time"), "describe() does not report the frame time");
    CHECK_MESSAGE(has(d, "raster"), "describe() does not name the mode of the frame time");
    const fs::path dir0 = out("frame_time_none");
    ol::Simulation s0 = drop_with_images(drop({2, 2, 2}), {}, dir0 / "ck");
    s0.run(4);
    CHECK_FALSE(manifest_has(manifest(dir0 / "ck"), "frame_time"));
#endif
}
