#include <cctype>

#include "m6_6b_iface.hpp"
#include "sim/case/case.hpp"

using namespace turbolbm_m66b;

TEST_CASE("the build configuration of this executable is stated") {
#if TURBOLBM_GRAPHICS
    CHECK(TURBOLBM_GRAPHICS == 1);
#else
    CHECK(TURBOLBM_GRAPHICS == 0);
#endif
}

#if !TURBOLBM_GRAPHICS

namespace {
void check_not_built(const Thrown& t, const std::string& what) {
    INFO(what);
    REQUIRE_MESSAGE(t.thrown, "accepted: " << what);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "IO-30"), t.message);
    CHECK_MESSAGE(has_any(t.message, {"not built", "TURBOLBM_GRAPHICS"}), t.message);
}
}

TEST_CASE("the C++ declaration of an image output in a build without graphics is one clear error") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    turbolbm::Options o;
    o.shape = {8, 8, 8};
    o.devices = "auto";
    turbolbm::Simulation sim(o);
    turbolbm::Images img = images("img_never_written", 5, {camera("front")});
    check_not_built(catch_error([&] { declare_images(sim, img); }), "output_images");
    check_not_built(catch_error([&] { declare_images(sim, img); }), "output_images, second time");
    CHECK_FALSE(fs::exists("img_never_written"));
    CHECK_FALSE(catch_error([&] { sim.output_fields((fs::temp_directory_path() / "m6_6b_ng_fields").string(), {"rho"}, 5); }).thrown);
#endif
}

TEST_CASE("a case file with an image output in a build without graphics is refused naming its requirement code, the file and the line") {
    const fs::path dir = fs::temp_directory_path() / "m6_6b_l0_nographics";
    fs::remove_all(dir);
    const std::string with = case_text();
    write_text(dir / "images.toml", with);
    const Thrown t = catch_error([&] { (void)turbolbm::sim::cases::load_case(dir / "images.toml"); });
    REQUIRE_MESSAGE(t.thrown, "a case file with kind = \"Images\" was accepted without graphics");
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "IO-30"), t.message);
    CHECK_MESSAGE(has_any(t.message, {"not built", "TURBOLBM_GRAPHICS"}), t.message);
    CHECK_MESSAGE(has(t.message, "images.toml"), "the message names the file: " << t.message);
    CHECK_MESSAGE(has_any(t.message, {"line "}), "the message names the line: " << t.message);
    const std::size_t at = with.find("[[output]]");
    REQUIRE(at != std::string::npos);
    write_text(dir / "plain.toml", with.substr(0, at));
    CHECK_FALSE(catch_error([&] { (void)turbolbm::sim::cases::load_case(dir / "plain.toml"); }).thrown);
}

#endif
