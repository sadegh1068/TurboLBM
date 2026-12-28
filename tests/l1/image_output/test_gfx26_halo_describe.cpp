#include <regex>

#include "m6_6b_rig.hpp"
#if TURBOLBM_GRAPHICS
#include "render/image/image.hpp"
#endif

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL
namespace {

std::vector<std::int64_t> block_halos(const toml::table& m) {
    std::vector<std::int64_t> h;
    if (const toml::array* a = m.get_as<toml::array>("block"))
        for (const toml::node& n : *a) h.push_back(n.as_table()->get("halo")->value_or<std::int64_t>(-1));
    return h;
}

toml::table finalised(const std::string& tag, Shape blocks, const std::vector<ol::Images>& outs, std::unique_ptr<ol::Simulation>& keep) {
    const fs::path dir = out(tag);
    std::vector<ol::Images> o = outs;
    for (std::size_t k = 0; k < o.size(); ++k) o[k].path = (dir / ("img" + std::to_string(k))).string();
    keep = std::make_unique<ol::Simulation>(drop_with_images(drop(blocks), o, dir / "ck"));
    keep->finalize();
    return manifest(dir / "ck");
}

}
#endif

TEST_CASE("an Images declaration raises the halo of every split block to 2; without it the halo is 1") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const Shape blocks{2, 2, 2};
    std::unique_ptr<ol::Simulation> on, off;
    const toml::table with = finalised("halo_on_split", blocks, {images("x")}, on);
    const toml::table without = finalised("halo_off_split", blocks, {}, off);
    const std::vector<std::int64_t> hw = block_halos(with), ho = block_halos(without);
    REQUIRE(hw.size() == 8);
    REQUIRE(ho.size() == 8);
    for (std::size_t b = 0; b < 8; ++b) {
        CHECK_MESSAGE(hw[b] == 2, "block " << b << " with an image output: halo " << hw[b]);
        CHECK_MESSAGE(ho[b] == 1, "block " << b << " without an image output: halo " << ho[b]);
    }
#endif
}

TEST_CASE("a single block reports the halo request of the image output in describe(); without images there is none") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    std::unique_ptr<ol::Simulation> on, off, scal;
    (void)finalised("halo_single_on", {1, 1, 1}, {images("x")}, on);
    (void)finalised("halo_single_off", {1, 1, 1}, {}, off);
    ol::Images asked = images("x");
    asked.scalar = "excess_mass";
    (void)finalised("halo_single_scalar", {1, 1, 1}, {asked}, scal);
    const auto image_halo = [](const std::string& text) {
        std::string joined;
        std::size_t from = 0;
        while (from < text.size()) {
            std::size_t e = text.find('\n', from);
            if (e == std::string::npos) e = text.size();
            const std::string line = text.substr(from, e - from);
            if (lower(line).find("image halo") != std::string::npos) joined += line + "\n";
            from = e + 1;
        }
        return joined;
    };
    const std::string h = image_halo(on->describe()), h0 = image_halo(off->describe()), hs = image_halo(scal->describe());
    CHECK_MESSAGE((has(h, "celltype") && has(h, "fill_level") && has(h, "2")), "describe() of a single block does not report the halo request (cell types, fill level, width 2):\n" << h);
    CHECK_MESSAGE((has(hs, "excess_mass") && has(hs, "celltype")), "the request names the scalar that was asked for:\n" << hs);
    CHECK_MESSAGE(h0.empty(), "control: describe() without an image output reports a halo request:\n" << h0);
#endif
}

TEST_CASE("describe() reports the raised halo (the scalar and the cell types), the cameras and the form of the PNG writer") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    std::unique_ptr<ol::Simulation> on, off, scal;
    (void)finalised("describe_on", {2, 1, 1}, {images("x")}, on);
    (void)finalised("describe_off", {2, 1, 1}, {}, off);
    ol::Images asked = images("x");
    asked.scalar = "excess_mass";
    (void)finalised("describe_scalar", {2, 1, 1}, {asked}, scal);
    const std::string d = on->describe(), d0 = off->describe(), ds = scal->describe();
    const auto halo_lines = [](const std::string& text) {
        std::string joined;
        std::size_t from = 0;
        while (from < text.size()) {
            std::size_t e = text.find('\n', from);
            if (e == std::string::npos) e = text.size();
            const std::string line = text.substr(from, e - from);
            if (lower(line).find("halo") != std::string::npos) joined += line + "\n";
            from = e + 1;
        }
        return joined;
    };
    const std::string h = halo_lines(d), h0 = halo_lines(d0), hs = halo_lines(ds);
    const auto width2 = [](const std::string& text, const std::string& field) {
        static const std::regex w2("(^|[^0-9.])2([^0-9.]|$)");
        std::size_t from = 0;
        while (from < text.size()) {
            std::size_t e = text.find('\n', from);
            if (e == std::string::npos) e = text.size();
            const std::string line = text.substr(from, e - from);
            if (line.find(field) != std::string::npos && line.find("block ") == std::string::npos && std::regex_search(line, w2)) return true;
            from = e + 1;
        }
        return false;
    };
    CHECK_MESSAGE(width2(h, "celltype"), "no halo line of describe() names celltype with the width 2:\n" << h);
    CHECK_MESSAGE(width2(h, "fill_level"), "no halo line names the default scalar (the fill level) with the width 2:\n" << h);
    CHECK_MESSAGE(width2(hs, "excess_mass"), "no halo line names the scalar that was asked for with the width 2:\n" << hs);
    CHECK_MESSAGE(width2(hs, "celltype"), "the halo lines do not name celltype when a scalar was asked for:\n" << hs);
    CHECK_FALSE_MESSAGE(width2(h0, "celltype"), "control: describe() without an image output raises celltype to 2:\n" << h0);
    CHECK_MESSAGE(h != h0, "describe() states the same halo with and without an image output");
    CHECK_MESSAGE(has_any(d, {"extra bytes", "bytes per exchange", "extra"}), "describe() does not state the cost of the raised halo (GFX-26)");
    for (const char* cam : {"front", "top"}) CHECK_MESSAGE(has(d, cam), "describe() names the camera " << cam);
    CHECK_MESSAGE(!has(d0, "front"), "control: describe() of a run without an image output names a camera");
#if TURBOLBM_GRAPHICS
    const char* form = turbolbm::render::png_zlib_available() ? "zlib" : "stored";
    const char* other = turbolbm::render::png_zlib_available() ? "stored" : "zlib";
    CHECK_MESSAGE(has(d, form), "describe() does not state the PNG form of this build: " << form);
    CHECK_MESSAGE((!has(d, other) || has(d, form)), "describe() states the wrong PNG form");
#endif
#endif
}

TEST_CASE("the run manifest states the PNG form of the build, and a block-free manifest of a run without images does not") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    std::unique_ptr<ol::Simulation> on, off;
    const toml::table m = finalised("manifest_png_on", {1, 1, 1}, {images("x")}, on);
    const toml::table m0 = finalised("manifest_png_off", {1, 1, 1}, {}, off);
#if TURBOLBM_GRAPHICS
    const std::string want = turbolbm::render::png_zlib_available() ? "zlib" : "stored";
    CHECK_MESSAGE(manifest_str(m, "images.png") == want, "[images] png = '" << manifest_str(m, "images.png") << "', expected '" << want << "'");
#endif
    CHECK_FALSE_MESSAGE(manifest_has(m0, "images"), "control: a run without an image output has an [images] table");
    CHECK_FALSE_MESSAGE(manifest_has(m, "restore"), "a first run has a [restore] table");
#endif
}

TEST_CASE("a split axis with fewer than 2 owned cells per block is refused naming their requirement codes when images are declared") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("thin_axis");
    const auto run = [&](std::uint32_t nz) {
        return catch_error([&] {
            ol::Simulation s = drop_with_images(drop({1, 1, nz}), {images((dir / "img").string())});
            s.finalize();
        });
    };
    const Thrown thin = run(12);
    REQUIRE_MESSAGE(thin.thrown, "one owned cell per block along a split axis was accepted with an image output");
    CHECK_MESSAGE((has(thin.message, "DEV-15") && has(thin.message, "GFX-14")), thin.message);
    const Thrown ok = run(6);
    CHECK_MESSAGE(!ok.thrown, "control (two owned cells per block): " << ok.message);
#endif
}
