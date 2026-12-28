#include <algorithm>
#include <functional>

#include "m6_6b_rig.hpp"
#include "sim/case/case.hpp"

using namespace turbolbm_m66b;
namespace cs = turbolbm::sim::cases;

namespace {

std::size_t line_of(const std::string& text, const std::string& probe) {
    const std::size_t at = text.find(probe + "\n");
    REQUIRE_MESSAGE(at != std::string::npos, "test error: no line '" << probe << "' in the case text");
    return 1 + static_cast<std::size_t>(std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(at), '\n'));
}

Thrown load_text(const std::string& tag, const std::string& text, bool finalise, std::unique_ptr<ol::Simulation>* keep = nullptr) {
    const fs::path dir = out(tag);
    write_text(dir / "mut.toml", text);
    return catch_error([&] {
        auto loaded = cs::load_case(dir / "mut.toml");
        auto sim = std::make_unique<ol::Simulation>(std::move(loaded.first));
        if (finalise) sim->finalize();
        if (keep) *keep = std::move(sim);
    });
}

struct Row {
    std::string what;
    std::string extra, cams;
    std::string control_extra, control_cams;
    std::string probe;
    std::vector<std::string> all;
    std::vector<const char*> any_of;
    bool section7 = false, at_finalize = false;
};

std::vector<Row> rows() {
    std::vector<Row> r;
    const auto key = [&](const std::string& what, const std::string& bad, const std::string& good, std::vector<std::string> all, std::vector<const char*> any = {}, bool sec7 = false) {
        Row w;
        w.what = what;
        w.extra = bad + "\n";
        w.control_extra = good + "\n";
        w.probe = bad;
        w.all = std::move(all);
        w.any_of = std::move(any);
        w.section7 = sec7;
        r.push_back(std::move(w));
    };
    key("depth 5", "depth = 5", "depth = 4", {"output.depth", "GFX-5"});
    key("depth negative", "depth = -1", "depth = 0", {"output.depth"});
    key("depth not integral", "depth = 1.5", "depth = 1", {"output.depth"});
    key("every 0", "every = 0", "every = 2", {"output.every"});
    key("every a string", "every = \"x\"", "every = 2", {"output.every"});
    key("size with one number", "size = [64]", "size = [64, 48]", {"output.size"});
    key("size negative", "size = [-64, 48]", "size = [64, 48]", {"output.size"});
    key("mode not a string", "mode = 3", "mode = \"raster\"", {"output.mode"});
    key("mode unknown", "mode = \"bogus\"", "mode = \"raytrace\"", {"output.mode"});
    key("mode streamlines", "mode = \"streamlines\"", "mode = \"raster\"", {"output.mode", "GFX-33"}, {}, true);
    key("colour_by force", "colour_by = \"force\"", "colour_by = \"u\"", {"output.colour_by", "GFX-33"}, {}, true);
    key("sky as an image path", "sky = \"clouds.hdr\"", "sky = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]", {"output.sky", "GFX-33"}, {}, true);
    key("reserved key outline", "outline = true", "walls = true", {"output.outline"}, {}, true);
    key("reserved key slices", "slices = true", "walls = true", {"output.slices", "GFX-33"}, {}, true);
    key("walls a string", "walls = \"yes\"", "walls = true", {"output.walls"});
    key("iso not finite", "iso = nan", "iso = 0.25", {"output.iso"});
    key("range with one number", "range = [0.0]", "range = [0.0, 2.0]", {"output.range"});
    key("surface_colour above 1", "surface_colour = [1.5, 0.0, 0.0]", "surface_colour = [1.0, 0.0, 0.0]", {"output.surface_colour"});
    key("wall_colour with two numbers", "wall_colour = [0.1, 0.2]", "wall_colour = [0.1, 0.2, 0.3]", {"output.wall_colour"});
    key("tracer_colour negative", "tracer_colour = [0.0, -0.5, 0.0]", "tracer_colour = [0.0, 0.5, 0.0]", {"output.tracer_colour"});
    key("terminal_colour above 1", "terminal_colour = [0.0, 0.0, 2.0]", "terminal_colour = [0.0, 0.0, 1.0]", {"output.terminal_colour"});
    key("sky with one colour", "sky = [[0.0, 0.0, 0.0]]", "sky = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]", {"output.sky"});
    key("sky above 1", "sky = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]", "sky = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]", {"output.sky"});
    key("format unknown", "format = \"jpg\"", "format = \"qoi\"", {"output.format"});
    key("refractive_index below 1", "refractive_index = 0.9", "refractive_index = 1.0", {"output.refractive_index", "IO-30"});
    key("range with lo equal to hi", "range = [1.0, 1.0]", "range = [0.0, 1.0]", {"output.range", "IO-30"});
    key("range with lo above hi", "range = [2.0, 1.0]", "range = [0.0, 1.0]", {"output.range", "IO-30"});
    key("name empty", "name = \"\"", "name = \"shots\"", {"output.name", "IO-30"});
    key("name with a slash", "name = \"a/b\"", "name = \"shots\"", {"output.name", "IO-30"});
    key("name with a backslash", "name = \"a\\\\b\"", "name = \"shots\"", {"output.name", "IO-30"});
    key("name with a drive colon", "name = \"a:b\"", "name = \"shots\"", {"output.name", "IO-30"});
    key("unknown key", "bogus = 1", "walls = true", {"output.bogus"});
    key("a key of Fields output: fields", "fields = [\"rho\"]", "walls = true", {"output.fields"});
    key("a key of Fields output: box", "box = [[0, 0, 0], [3, 3, 3]]", "walls = true", {"output.box"});
    const auto cam = [&](const std::string& what, const std::string& bad_extra, const std::string& good_extra, std::vector<std::string> all, std::vector<const char*> any = {}, bool semantic = false) {
        Row w;
        w.what = "camera: " + what;
        w.cams = cam_table("front", bad_extra);
        w.control_cams = cam_table("front", good_extra);
        w.probe = semantic ? "" : bad_extra.substr(0, bad_extra.find('\n'));
        w.all = std::move(all);
        w.any_of = std::move(any);
        r.push_back(std::move(w));
    };
    cam("unknown key near_plane", "near_plane = 1.0", "near = 1.0", {"output.cameras.near_plane"});
    {
        Row w;
        w.what = "camera: position with two numbers";
        w.cams = cam_table("front", "", "position = [1.0, 2.0]\n");
        w.control_cams = cam_table("front");
        w.probe = "position = [1.0, 2.0]";
        w.all = {"output.cameras.position"};
        r.push_back(std::move(w));
    }
    cam("up not numbers", "up = \"z\"", "up = [0.0, 0.0, 1.0]", {"output.cameras.up"});
    cam("fov a string", "fov = \"wide\"", "fov = 50.0", {"output.cameras.fov"});
    cam("fov 0", "fov = 0.0", "fov = 30.0", {"front", "fov"}, {}, true);
    cam("fov 180", "fov = 180.0", "fov = 120.0", {"front", "fov"}, {}, true);
    cam("near 0", "near = 0.0", "near = 0.1", {"front", "near"}, {}, true);
    cam("up parallel to the view direction", "up = [-32.0, 36.0, -19.0]", "up = [0.0, 0.0, 1.0]", {"front"}, {"parallel", "up"}, true);
    {
        Row w;
        w.what = "camera: look_at equal to position";
        w.cams = "[[output.cameras]]\nname = \"front\"\nposition = [8.0, 6.0, 6.0]\nlook_at = [8.0, 6.0, 6.0]\n\n";
        w.control_cams = "[[output.cameras]]\nname = \"front\"\nposition = [8.0, 6.0, 6.0]\nlook_at = [9.0, 6.0, 6.0]\n\n";
        w.all = {"front"};
        w.any_of = {"look_at", "position"};
        w.at_finalize = true;
        r.push_back(std::move(w));
    }
    {
        Row w;
        w.what = "size with a zero width";
        w.extra = "name = \"shots\"\nsize = [0, 48]\n";
        w.control_extra = "name = \"shots\"\nsize = [1, 48]\n";
        w.all = {"shots", "size"};
        w.at_finalize = true;
        r.push_back(std::move(w));
    }
    {
        Row w;
        w.what = "duplicate camera names";
        w.cams = cam_table("front") + cam_table("front");
        w.control_cams = cam_table("front") + cam_table("side");
        w.all = {"front"};
        w.any_of = {"unique", "duplicate", "twice", "more than once"};
        w.at_finalize = true;
        r.push_back(std::move(w));
    }
    for (const char* missing : {"name", "position", "look_at"}) {
        Row w;
        w.what = std::string("camera without ") + missing;
        std::string t = "[[output.cameras]]\n";
        if (std::string(missing) != "name") t += "name = \"front\"\n";
        if (std::string(missing) != "position") t += "position = [40.0, -30.0, 25.0]\n";
        if (std::string(missing) != "look_at") t += "look_at = [8.0, 6.0, 6.0]\n";
        w.cams = t + "\n";
        w.control_cams = cam_table("front");
        w.all = {std::string("output.cameras.") + missing};
        r.push_back(std::move(w));
    }
    {
        Row w;
        w.what = "no camera";
        w.cams = " ";
        w.control_cams = cam_table("front");
        w.all = {"output.cameras", "IO-30"};
        r.push_back(std::move(w));
    }
    const auto sem = [&](const std::string& what, const std::string& bad, const std::string& good, std::vector<std::string> all, std::vector<const char*> any = {}, bool sec7 = false) {
        Row w;
        w.what = what;
        w.extra = bad + "\n";
        w.control_extra = good + "\n";
        w.all = std::move(all);
        w.any_of = std::move(any);
        w.section7 = sec7;
        w.at_finalize = true;
        r.push_back(std::move(w));
    };
    sem("scalar a derived field", "scalar = \"rho\"", "scalar = \"fill_level\"", {"scalar", "derived"}, {}, true);
    sem("scalar without a read halo", "scalar = \"mass\"", "scalar = \"excess_mass\"", {"scalar"}, {"halo"});
    sem("colour_by a field the model lacks", "colour_by = \"T\"", "colour_by = \"rho\"", {"colour_by"}, {"T"});
    sem("tracers naming no particle set", "tracers = \"ghost\"", "walls = true", {"tracers", "ghost"});
    return r;
}

[[maybe_unused]] std::vector<std::string> image_lines(const std::string& describe) {
    std::vector<std::string> v;
    std::string cur;
    const auto flush = [&] {
        const std::string l = lower(cur);
        if (l.find("image") != std::string::npos || l.find("camera") != std::string::npos || l.find("front") != std::string::npos || l.find("halo") != std::string::npos) v.push_back(replace_all(cur, "\\", "/"));
        cur.clear();
    };
    for (char c : describe) {
        if (c == '\n') flush();
        else cur += c;
    }
    flush();
    return v;
}

}

TEST_CASE("every refusal of the case file names the file, the key path and the line, and its control loads") {
    M66B_NEED_DECL();
    int n = 0;
    for (const Row& row : rows()) {
        INFO(row.what);
        const std::string bad = case_text(row.extra, row.cams);
        const Thrown t = load_text("case_bad_" + std::to_string(n), bad, row.at_finalize);
        REQUIRE_MESSAGE(t.thrown, "accepted: " << row.what);
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::Configuration, row.what << ": kind: " << t.message);
        for (const std::string& f : row.all) CHECK_MESSAGE(has(t.message, f), row.what << ": the message lacks '" << f << "': " << t.message);
        if (!row.any_of.empty()) CHECK_MESSAGE(has_any(t.message, row.any_of), row.what << ": none of the expected words: " << t.message);
        if (row.section7) CHECK_MESSAGE(names_section7(t.message), row.what << ": does not name the deferral clause GFX-33: " << t.message);
        if (!row.at_finalize) CHECK_MESSAGE(has(t.message, "mut.toml"), row.what << ": the message does not name the file: " << t.message);
        if (!row.probe.empty()) CHECK_MESSAGE(has(t.message, "line " + std::to_string(line_of(bad, row.probe))), row.what << ": the message does not name line " << line_of(bad, row.probe) << ": " << t.message);
        const Thrown c = load_text("case_ctl_" + std::to_string(n), case_text(row.control_extra, row.control_cams), row.at_finalize);
        CHECK_MESSAGE(!c.thrown, row.what << ": the control file is refused: " << c.message);
        ++n;
    }
}

TEST_CASE("the keys of Fields output are refused on an Images output and the keys of Images on a Fields output") {
    M66B_NEED_DECL();
    const std::string base = case_text();
    const std::size_t at = base.find("[[output]]");
    REQUIRE(at != std::string::npos);
    const std::string head = base.substr(0, at);
    const std::string fields = "[[output]]\npath = \"out\"\nfields = [\"rho\"]\nevery = 1\n";
    CHECK_FALSE(load_text("case_fields_ok", head + fields, false).thrown);
    for (const char* k : {"size = [64, 48]", "mode = \"raster\"", "depth = 1", "sky = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]"}) {
        const Thrown t = load_text("case_fields_bad", head + fields + k + "\n", false);
        REQUIRE_MESSAGE(t.thrown, "accepted on a Fields output: " << k);
        const std::string key = std::string(k).substr(0, std::string(k).find(' '));
        CHECK_MESSAGE(has(t.message, "output." + key), t.message);
    }
}

TEST_CASE("every key of the case file at a valid non-default value loads and finalises") {
    M66B_NEED_DECL();
    const std::vector<std::string> extras = {"name = \"snap\"", "size = [32, 24]", "mode = \"raytrace\"", "scalar = \"fill_level\"", "iso = 0.25", "walls = false", "range = [0.0, 2.0]", "depth = 0", "depth = 4",
                                             "refractive_index = 1.2", "surface_colour = [0.1, 0.2, 0.3]", "wall_colour = [0.4, 0.5, 0.6]", "tracer_colour = [0.7, 0.8, 0.9]", "terminal_colour = [0.0, 0.1, 0.2]",
                                             "sky = [[0.2, 0.2, 0.2], [0.9, 0.9, 1.0]]", "format = \"qoi\"", "colour_by = \"u\"", "colour_by = \"rho\""};
    int n = 0;
    for (const std::string& e : extras) {
        INFO(e);
        const Thrown t = load_text("case_ok_" + std::to_string(n++), case_text(e + "\n"), true);
        CHECK_MESSAGE(!t.thrown, e << ": " << t.message);
    }
    const std::string cams = "[[output.cameras]]\nname = \"all\"\nposition = [40.0, -30.0, 25.0]\nlook_at = [8.0, 6.0, 6.0]\nup = [0.0, 1.0, 0.0]\nfov = 90.0\nnear = 2.0\n\n";
    const Thrown t = load_text("case_ok_cam", case_text("", cams), true);
    CHECK_MESSAGE(!t.thrown, t.message);
}

TEST_CASE("case file to declaration to describe(): the case file and the C++ declaration describe the same image output") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("case_roundtrip");
    write_text(dir / "case.toml", case_text());
    auto loaded = cs::load_case(dir / "case.toml");
    ol::Simulation from_case = std::move(loaded.first);
    from_case.finalize();
    turbolbm_m59::World w;
    w.gravity = false;
    w.sigma = 0.0;
    ol::Simulation from_api = drop_sim(w);
    declare_images(from_api, images((dir / "img").string(), 1000));
    from_api.finalize();
    const std::vector<std::string> a = image_lines(from_case.describe()), b = image_lines(from_api.describe());
    CHECK_MESSAGE(!a.empty(), "describe() of the case file run says nothing about the image output");
    CHECK_MESSAGE(a.size() == b.size(), "describe(): " << a.size() << " image lines from the case file, " << b.size() << " from the declaration");
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) CHECK_MESSAGE(a[i] == b[i], "describe() line " << i << ":\n  case file:   " << a[i] << "\n  declaration: " << b[i]);
    const std::string d = from_case.describe();
    for (const char* cam : {"front", "top"}) CHECK_MESSAGE(has(d, cam), "describe() names the camera " << cam);
    ol::Simulation other = drop_sim(w);
    ol::Images i = images((dir / "img").string(), 1000);
    i.size = {32, 24};
    declare_images(other, i);
    other.finalize();
    CHECK_MESSAGE(image_lines(other.describe()) != a, "describe() does not depend on the frame size");
#endif
}
