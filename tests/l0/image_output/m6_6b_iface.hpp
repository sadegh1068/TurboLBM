#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "../../common/text_util.hpp"
#include "base/error.hpp"
#include "turbolbm/turbolbm.hpp"

#if __has_include("turbolbm/images.hpp")
#include "turbolbm/images.hpp"
#define M66B_HAVE_DECL 1
#else
#define M66B_HAVE_DECL 0
#endif

#if TURBOLBM_GRAPHICS && __has_include("render/raster/composite.hpp")
#define M66B_HAVE_RASTER 1
#else
#define M66B_HAVE_RASTER 0
#endif

#define M66B_NEED_DECL() \
    do { if (!M66B_HAVE_DECL) FAIL("interface missing: include/turbolbm/images.hpp (turbolbm::Camera, turbolbm::Images)"); } while (0)

#if M66B_HAVE_RASTER
#include "render/raster/composite.hpp"
#endif
#if TURBOLBM_GRAPHICS && __has_include("sim/api/images_test.hpp")
#include "sim/api/images_test.hpp"
#endif

#ifdef TURBOLBM_M66B_HOOKS
#define M66B_HAVE_HOOKS 1
#else
#define M66B_HAVE_HOOKS 0
#endif

#define M66B_NEED_B() \
    do { \
        if (!M66B_HAVE_DECL) FAIL("interface missing: include/turbolbm/images.hpp (turbolbm::Camera, turbolbm::Images)"); \
        if (!M66B_HAVE_RASTER) FAIL("interface missing: (src/render/raster/composite.hpp)"); \
        if (!M66B_HAVE_HOOKS) FAIL("interface missing: hooks (TURBOLBM_M66B_HOOKS in sim/api/images_test.hpp: composite_camera_now, transfer_stats_of)"); \
    } while (0)

namespace turbolbm_m66b {

namespace fs = std::filesystem;

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string message;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.message = e.what();
    }
    return t;
}
inline bool has(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }
using turbolbm::test::lower;

inline bool has_any(const std::string& s, const std::vector<const char*>& needles) {
    const std::string l = lower(s);
    for (const char* n : needles)
        if (l.find(lower(n)) != std::string::npos) return true;
    return false;
}
inline bool names_section7(const std::string& s) { return has(s, "GFX-33"); }

inline std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
inline void write_text(const fs::path& p, const std::string& text) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary);
    out << text;
}
inline std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
    return s;
}
inline std::string generic(const fs::path& p) { return p.generic_string(); }

inline std::string cam_table(const std::string& name, const std::string& extra = "", const std::string& position = "position = [40.0, -30.0, 25.0]\n") {
    return "[[output.cameras]]\nname = \"" + name + "\"\n" + position + "look_at = [8.0, 6.0, 6.0]\n" + extra + "\n";
}
inline std::string case_text(const std::string& extra = "", const std::string& cams = "") {
    const std::string c = cams.empty() ? cam_table("front") + cam_table("top", "up = [0.0, 1.0, 0.0]\nfov = 45.0\nnear = 0.25\n") : cams;
    std::string keys = "kind = \"Images\"\npath = \"img\"\nevery = 1000\n";
    if (!has(extra, "size =")) keys += "size = [64, 48]\n";
    if (!has(extra, "format =")) keys += "format = \"png\"\n";
    if (has(extra, "every =")) keys = replace_all(keys, "every = 1000\n", "");
    return "[simulation]\nshape = [16, 12, 12]\nlattice = \"D3Q19\"\nstorage = \"f32\"\ndevices = \"auto\"\nsteps = 4\nmodules_dir = \"" + generic(fs::path(TURBOLBM_SOURCE_DIR) / "modules") + "\"\n\n"
           "[simulation.collision]\nkind = \"TRT\"\nviscosity = 0.1\n\n[[simulation.modules]]\nkind = \"FreeSurface\"\nsigma = 0.0\n\n"
           "[[fill]]\nshape = \"Sphere\"\ncenter = [7.5, 5.5, 5.0]\nradius = 3.5\n\n"
           "[[boundary]]\nface = \"x-\"\ncondition = \"Periodic\"\n\n[[boundary]]\nface = \"x+\"\ncondition = \"Periodic\"\n\n[[boundary]]\nface = \"y-\"\ncondition = \"Periodic\"\n\n[[boundary]]\nface = \"y+\"\ncondition = \"Periodic\"\n\n"
           "[[boundary]]\nface = \"z-\"\ncondition = \"Wall\"\n\n[[boundary]]\nface = \"z+\"\ncondition = \"Wall\"\n\n"
           "[[output]]\n" + keys + extra + "\n" + c;
}

#if M66B_HAVE_DECL
inline turbolbm::Camera camera(const std::string& name, std::array<double, 3> position = {40.0, -30.0, 25.0}, std::array<double, 3> look_at = {8.0, 6.0, 6.0}) {
    turbolbm::Camera c;
    c.name = name;
    c.position = position;
    c.look_at = look_at;
    return c;
}
inline std::vector<turbolbm::Camera> two_cameras() {
    turbolbm::Camera top = camera("top");
    top.up = {0.0, 1.0, 0.0};
    top.fov = 45.0;
    top.near_distance = 0.25;
    return {camera("front"), top};
}
inline turbolbm::Images images(const std::string& path, std::uint64_t every = 1000, std::vector<turbolbm::Camera> cams = two_cameras()) {
    turbolbm::Images i;
    i.path = path;
    i.every = every;
    i.cameras = std::move(cams);
    i.size = {64, 48};
    i.format = "png";
    return i;
}
#endif

template <class S, class I>
void declare_images(S& s, const I& i) {
    if constexpr (requires { s.output_images(i); }) s.output_images(i);
    else FAIL("interface missing: turbolbm::Simulation::output_images(const Images&)");
}

template <class O, class V>
void set_restart_images(O& o, const V& v) {
    if constexpr (requires { o.images = v; }) o.images = v;
    else FAIL("interface missing: turbolbm::RestartOptions::images (std::optional<std::vector<Images>>)");
}

}
