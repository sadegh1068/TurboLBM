#include <filesystem>
#include <fstream>
#include <sstream>

#include "m6_4a_rig.hpp"

#if __has_include("render/mc/mc_section.hpp")
#include "render/mc/mc_section.hpp"
#endif

namespace {

#if M62_HAVE_ENGINE

[[maybe_unused]] std::size_t count_of(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0;
    std::size_t n = 0;
    for (std::size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + needle.size())) ++n;
    return n;
}

#endif

}

#if M62_HAVE_ENGINE
static void f2_body() {
    using namespace turbolbm_m64a;
#ifdef TURBOLBM_MC_SHARED_CELL_TEXT
    {
        const std::string corner = turbolbm::render::mc_corner_text(), triangle = turbolbm::render::mc_triangle_text();
        REQUIRE(!corner.empty());
        REQUIRE(!triangle.empty());
        std::unique_ptr<sa::Engine> eng = make_scene_engine(empty_scene({16, 16, 16}), {1, 1, 1});
        const rd::BlockInputs in = eng->render_block(0);
        rd::RenderSettings iso;
        iso.width = 64;
        iso.height = 48;
        iso.iso_field = "iso";
        iso.isosurface = true;
        rd::RenderSettings ray = iso;
        set_raytrace_settings(ray);
        const std::string raster_text = rd::make_render_program(in, iso).text, ray_text = rd::make_render_program(in, ray).text;
        CHECK_MESSAGE(count_of(raster_text, corner) == 1, "the isosurface raster program contains the corner text " << count_of(raster_text, corner) << " times, expected once");
        CHECK_MESSAGE(count_of(raster_text, triangle) == 1, "the isosurface raster program contains the triangle text " << count_of(raster_text, triangle) << " times, expected once");
        CHECK_MESSAGE(count_of(ray_text, corner) == 1, "the raytrace program contains the corner text " << count_of(ray_text, corner) << " times, expected once");
        CHECK_MESSAGE(count_of(ray_text, triangle) == 1, "the raytrace program contains the triangle text " << count_of(ray_text, triangle) << " times, expected once");
        const std::string line = "const uint ct = rd_ct_at(cx, cy, cz);";
        REQUIRE_MESSAGE(corner.find(line) != std::string::npos, "the corner text does not contain the line the source scan looks for");
        std::size_t files = 0, copies = 0;
        std::string where;
        for (const auto& e : std::filesystem::recursive_directory_iterator(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "src" / "render")) {
            if (!e.is_regular_file()) continue;
            const std::string ext = e.path().extension().string();
            if (ext != ".cpp" && ext != ".h" && ext != ".hpp" && ext != ".in" && ext != ".inc") continue;
            std::ifstream f(e.path(), std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            ++files;
            const std::size_t k = count_of(ss.str(), line);
            copies += k;
            if (k > 0) where += " " + e.path().filename().string();
        }
        MESSAGE("F2: " << files << " source files scanned; the corner line occurs " << copies << " time(s) in:" << where);
        CHECK(files >= 20);
        CHECK_MESSAGE(copies == 1, "the corner text exists in " << copies << " places under src/render (" << where << "), expected one");
    }
#else
    {
        FAIL("interface missing: mc_corner_text() and mc_triangle_text() in src/render/mc/mc_section.hpp (tests/l0/render_rays/m6_4a_iface.hpp (4) F2)");
    }
#endif
}
#endif

TEST_CASE("F2 shared text: the corner values and the triangle vertices of a dual cell come from one source for the isosurface raster program and the raytrace program") {
#if M62_HAVE_ENGINE
    f2_body();
#else
    M62_NEED_ENGINE();
#endif
}
