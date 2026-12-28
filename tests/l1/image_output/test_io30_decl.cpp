#include <functional>
#include <limits>

#include "m6_6b_rig.hpp"

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL
namespace {

Thrown try_world(const std::function<void(ol::Images&)>& mutate, const std::string& tag) {
    const fs::path dir = out(tag);
    return catch_error([&] {
        ol::Images img = images((dir / "img").string(), 1000);
        mutate(img);
        ol::Simulation s = drop_sim(drop());
        declare_images(s, img);
        s.finalize();
    });
}

struct Row {
    std::string what;
    std::function<void(ol::Images&)> bad, control;
    std::vector<std::string> all;
    std::vector<const char*> any_of;
    bool section7 = false;
};

std::vector<Row> rows() {
    std::vector<Row> r;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    r.push_back({"depth 5", [](ol::Images& i) { i.depth = 5; }, [](ol::Images& i) { i.depth = 4; }, {"GFX-5", "depth"}, {}, false});
    r.push_back({"mode streamlines", [](ol::Images& i) { i.mode = "streamlines"; }, [](ol::Images& i) { i.mode = "raster"; }, {"mode", "GFX-33"}, {"streamlines"}, true});
    r.push_back({"mode unknown", [](ol::Images& i) { i.mode = "bogus"; }, [](ol::Images& i) { i.mode = "raytrace"; }, {"mode"}, {}, false});
    r.push_back({"colour_by force", [](ol::Images& i) { i.colour_by = "force"; }, [](ol::Images& i) { i.colour_by = "u"; }, {"colour_by", "GFX-33"}, {"force"}, true});
    r.push_back({"colour_by a field the model lacks (T without Thermal)", [](ol::Images& i) { i.colour_by = "T"; }, [](ol::Images& i) { i.colour_by = "rho"; }, {"colour_by"}, {"T"}, false});
    r.push_back({"colour_by unknown name", [](ol::Images& i) { i.colour_by = "nonsense"; }, [](ol::Images& i) { i.colour_by = "u"; }, {"colour_by"}, {}, false});
    r.push_back({"scalar a derived field (rho): section 2.6 and section 7", [](ol::Images& i) { i.scalar = "rho"; }, [](ol::Images& i) { i.scalar = "fill_level"; }, {"scalar", "derived"}, {}, true});
    r.push_back({"scalar a derived field (u)", [](ol::Images& i) { i.scalar = "u"; }, [](ol::Images& i) { i.scalar = "fill_level"; }, {"scalar"}, {"derived"}, true});
    r.push_back({"scalar without a read halo (mass)", [](ol::Images& i) { i.scalar = "mass"; }, [](ol::Images& i) { i.scalar = "excess_mass"; }, {"scalar"}, {"halo"}, false});
    r.push_back({"scalar a field the model lacks", [](ol::Images& i) { i.scalar = "no_such_field"; }, [](ol::Images& i) { i.scalar = "fill_level"; }, {"scalar", "no_such_field"}, {}, false});
    r.push_back({"tracers naming no particle set", [](ol::Images& i) { i.tracers = "ghost"; }, [](ol::Images& i) { i.tracers.reset(); }, {"tracers", "ghost"}, {}, false});
    r.push_back({"iso not finite", [nan](ol::Images& i) { i.iso = nan; }, [](ol::Images& i) { i.iso = 0.3; }, {"iso"}, {}, false});
    r.push_back({"every 0 (IO-16)", [](ol::Images& i) { i.every = 0; }, [](ol::Images& i) { i.every = 1; }, {"every"}, {}, false});
    r.push_back({"format unknown", [](ol::Images& i) { i.format = "jpg"; }, [](ol::Images& i) { i.format = "qoi"; }, {"format"}, {}, false});
    r.push_back({"surface_colour above 1", [](ol::Images& i) { i.surface_colour = {1.5, 0.0, 0.0}; }, [](ol::Images& i) { i.surface_colour = {1.0, 0.0, 0.0}; }, {"surface_colour"}, {}, false});
    r.push_back({"sky below 0", [](ol::Images& i) { i.sky = {{{0.0, -0.1, 0.0}, {1.0, 1.0, 1.0}}}; }, [](ol::Images& i) { i.sky = {{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}}; }, {"sky"}, {}, false});
    r.push_back({"camera: up parallel to the view direction", [](ol::Images& i) { i.cameras[0].up = {-32.0, 36.0, -19.0}; }, [](ol::Images& i) { i.cameras[0].up = {0.0, 0.0, 1.0}; }, {"front"}, {"parallel", "up"}, false});
    r.push_back({"camera: look_at equal to position", [](ol::Images& i) { i.cameras[0].look_at = i.cameras[0].position; }, [](ol::Images& i) { i.cameras[0].look_at = {8.0, 6.0, 6.0}; }, {"front"}, {"look_at", "position"}, false});
    r.push_back({"camera: fov 0", [](ol::Images& i) { i.cameras[0].fov = 0.0; }, [](ol::Images& i) { i.cameras[0].fov = 30.0; }, {"front", "fov"}, {}, false});
    r.push_back({"camera: fov 180", [](ol::Images& i) { i.cameras[0].fov = 180.0; }, [](ol::Images& i) { i.cameras[0].fov = 120.0; }, {"front", "fov"}, {}, false});
    r.push_back({"camera: near 0", [](ol::Images& i) { i.cameras[0].near_distance = 0.0; }, [](ol::Images& i) { i.cameras[0].near_distance = 0.1; }, {"front", "near"}, {}, false});
    r.push_back({"camera: near negative", [](ol::Images& i) { i.cameras[0].near_distance = -1.0; }, [](ol::Images& i) { i.cameras[0].near_distance = 0.1; }, {"front", "near"}, {}, false});
    r.push_back({"size with a zero width (names the Images declaration and the key size)", [](ol::Images& i) { i.name = "shots"; i.size = {0, 48}; }, [](ol::Images& i) { i.name = "shots"; i.size = {1, 48}; }, {"shots", "size"}, {}, false});
    r.push_back({"size with a zero height", [](ol::Images& i) { i.name = "shots"; i.size = {64, 0}; }, [](ol::Images& i) { i.name = "shots"; i.size = {64, 1}; }, {"shots", "size"}, {}, false});
    r.push_back({"duplicate camera names", [](ol::Images& i) { i.cameras[1].name = "front"; }, [](ol::Images& i) { i.cameras[1].name = "side"; }, {"front"}, {"unique", "duplicate", "twice", "more than once"}, false});
    return r;
}

}
#endif

TEST_CASE("every refusal names the key and its requirement, and its control is accepted") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    int n = 0;
    for (const Row& row : rows()) {
        INFO(row.what);
        const Thrown t = try_world(row.bad, "decl_bad_" + std::to_string(n));
        REQUIRE_MESSAGE(t.thrown, "accepted: " << row.what);
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::Configuration, row.what << ": kind " << static_cast<int>(t.kind) << ": " << t.message);
        for (const std::string& f : row.all) CHECK_MESSAGE(has(t.message, f), row.what << ": the message lacks '" << f << "': " << t.message);
        if (!row.any_of.empty()) CHECK_MESSAGE(has_any(t.message, row.any_of), row.what << ": the message names none of the expected words: " << t.message);
        if (row.section7) CHECK_MESSAGE(names_section7(t.message), row.what << ": the message does not name the deferral clause GFX-33: " << t.message);
        const Thrown c = try_world(row.control, "decl_ctl_" + std::to_string(n));
        CHECK_MESSAGE(!c.thrown, row.what << ": the control (nearest accepted declaration) is refused: " << c.message);
        ++n;
    }
#endif
}

TEST_CASE("every key of Images and Camera at a valid non-default value is accepted and finalises") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("decl_all_keys");
    ol::Images i = images((dir / "img").string(), 2);
    i.name = "snap";
    i.size = {80, 60};
    i.mode = "raytrace";
    i.scalar = "fill_level";
    i.iso = 0.3;
    i.walls = false;
    i.range = {0.1, 2.0};
    i.depth = 4;
    i.refractive_index = 1.5;
    i.surface_colour = {0.1, 0.2, 0.3};
    i.wall_colour = {0.4, 0.5, 0.6};
    i.tracer_colour = {0.7, 0.8, 0.9};
    i.terminal_colour = {0.0, 0.1, 0.2};
    i.sky = {{{0.2, 0.2, 0.2}, {0.9, 0.9, 1.0}}};
    i.format = "qoi";
    ol::Simulation s = drop_sim(drop());
    CHECK_FALSE(catch_error([&] { declare_images(s, i); }).thrown);
    const Thrown f = catch_error([&] { s.finalize(); });
    CHECK_MESSAGE(!f.thrown, f.message);
    const std::string d = s.describe();
    for (const char* cam : {"front", "top"}) CHECK_MESSAGE(has(d, cam), "describe() names the camera " << cam);
    const Thrown late = catch_error([&] { declare_images(s, images((dir / "late").string())); });
    CHECK_MESSAGE(late.thrown, "an image output declared after finalisation was accepted");
    CHECK_MESSAGE(has(late.message, "IO-1"), late.message);
#endif
}

TEST_CASE("colour_by T and tracers are accepted where the model has them (controls of the refusals)") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("decl_plain_thermal");
    {
        ol::Simulation s = plain_sim();
        ol::Images i = images((dir / "a").string());
        i.colour_by = "T";
        i.tracers = "particles";
        CHECK_FALSE(catch_error([&] { declare_images(s, i); s.finalize(); }).thrown);
    }
    {
        ol::Simulation s = plain_sim();
        ol::Images i = images((dir / "b").string());
        i.tracers = "ghost";
        const Thrown t = catch_error([&] { declare_images(s, i); s.finalize(); });
        REQUIRE(t.thrown);
        CHECK_MESSAGE((has(t.message, "tracers") && has(t.message, "ghost")), t.message);
    }
    {
        ol::Simulation s = plain_sim();
        ol::Images i = images((dir / "c").string());
        i.scalar = "fill_level";
        const Thrown t = catch_error([&] { declare_images(s, i); s.finalize(); });
        REQUIRE(t.thrown);
        CHECK_MESSAGE(has(t.message, "scalar"), t.message);
    }
#endif
}
