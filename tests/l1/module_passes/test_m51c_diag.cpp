#include <ostream>

#include <doctest/doctest.h>

#include <fstream>
#include <random>
#include <string>

#include "m51c_rig.hpp"

using namespace turbolbm_m51c_l1;

namespace {

std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string build_error_with(const std::string& inject) {
    const fs::path src = fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "l1" / "module_passes" / "modules" / "m51c_gather";
    std::random_device rd;
    const fs::path dir = fs::temp_directory_path() / ("turbolbm-m51c-diag-" + std::to_string(rd()) + std::to_string(rd()));
    fs::create_directories(dir);
    for (const char* f : {"module.toml", "fill.clh", "gather.clh"}) {
        std::string t = read_all(src / f);
        if (std::string(f) == "gather.clh") t += inject + "\n";
        std::ofstream(dir / f, std::ios::binary) << t;
    }
    md::Module bad = md::parse_manifest(dir / "module.toml");
    std::error_code ec;
    fs::remove_all(dir, ec);
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(bad);

    std::string what;
    try {
        Rig r(reg, core_config(kGlobal, md::WallMode::one_step, {"m51c.gather"}));
    } catch (const std::exception& e) {
        what = e.what();
    }
    return what;
}

}

TEST_CASE("F7 a device compile error in pass text is reported with module, file and line of the pass file") {
    const std::string what = build_error_with("float m51c_x = m51c_no_such_variable + 1.0f;");
    REQUIRE_MESSAGE(!what.empty(), "the program with an undeclared identifier built");
    CHECK_MESSAGE(what.find("m51c.gather") != std::string::npos, what);
    CHECK_MESSAGE(what.find("gather.clh:8") != std::string::npos, what);
    CHECK_MESSAGE(what.find("m51c_no_such_variable") != std::string::npos, what);
}

TEST_CASE("F7 a call of an unresolved function fails the build with the compiler message") {
    const std::string what = build_error_with("acc += m51c_no_such_function(acc);");
    REQUIRE_MESSAGE(!what.empty(), "the program with an unresolved function built");
    CHECK_MESSAGE(what.find("m51c_no_such_function") != std::string::npos, what);
}
