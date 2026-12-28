#include <cctype>
#include <set>

#include "m6_6b_iface.hpp"
#include "sim/case/case.hpp"

#if TURBOLBM_GRAPHICS

using namespace turbolbm_m66b;

TEST_CASE("the schema of the case file lists every key of Images and Camera") {
    const auto& keys = turbolbm::sim::cases::schema_keys();
    const std::set<std::string> have(keys.begin(), keys.end());
    for (const char* k : {"output.path", "output.every", "output.name", "output.size", "output.mode", "output.scalar", "output.iso", "output.walls", "output.tracers", "output.colour_by", "output.range", "output.depth",
                          "output.refractive_index", "output.surface_colour", "output.wall_colour", "output.tracer_colour", "output.terminal_colour", "output.sky", "output.format", "output.cameras",
                          "output.cameras.name", "output.cameras.position", "output.cameras.look_at", "output.cameras.up", "output.cameras.fov", "output.cameras.near"})
        CHECK_MESSAGE(have.count(k) == 1, "schema key " << k << " is missing");
    CHECK(have.count("output.cameras.near_distance") == 0);
    CHECK(have.count("output.cameras.near_plane") == 0);
    CHECK(have.count("output.bogus") == 0);
}

TEST_CASE("the C++ declarations carry the defaults of the reference") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const turbolbm::Images i;
    CHECK(i.name == "frame");
    CHECK(i.size == std::array<std::uint32_t, 2>{640, 480});
    CHECK(i.mode == "raster");
    CHECK_FALSE(i.scalar.has_value());
    CHECK(i.iso == 0.5);
    CHECK(i.walls == true);
    CHECK_FALSE(i.tracers.has_value());
    CHECK_FALSE(i.colour_by.has_value());
    CHECK(i.range == std::array<double, 2>{0.0, 1.0});
    CHECK(i.depth == 1u);
    CHECK(i.refractive_index == 1.333);
    CHECK(i.surface_colour == std::array<double, 3>{0.3, 0.5, 0.9});
    CHECK(i.wall_colour == std::array<double, 3>{0.6, 0.6, 0.6});
    CHECK(i.tracer_colour == std::array<double, 3>{1.0, 1.0, 1.0});
    CHECK(i.terminal_colour == std::array<double, 3>{0.1, 0.2, 0.5});
    CHECK(i.sky == std::array<std::array<double, 3>, 2>{{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}});
    CHECK(i.format == "png");
    const turbolbm::Camera c;
    CHECK(c.up == std::array<double, 3>{0.0, 0.0, 1.0});
    CHECK(c.fov == 60.0);
    CHECK(c.near_distance == 0.5);
#endif
}

#endif
