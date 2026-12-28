#include "m51c_support.hpp"

using namespace turbolbm_m51c;

namespace {

struct Load {
    bool refused = false;
    md::ErrorCode code = md::ErrorCode::E_MANIFEST;
    std::string module, what, file;
    std::uint32_t line = 0;
    std::optional<md::Module> module_value;
};

Load try_load(const std::string& toml, const Files& files) {
    Load r;
    try {
        ParsedModule p(toml, files);
        md::ModuleRegistry reg;
        reg.add(p.module);
        r.module_value = p.module;
    } catch (const md::AssemblyError& e) {
        r.refused = true;
        r.code = e.code();
        r.module = e.module();
        r.what = e.what();
        r.file = e.pos().file;
        r.line = e.pos().line;
    }
    return r;
}

const char* kHead = "[module]\nname = \"m51c.libm\"\n\n";

}

TEST_CASE("[[library]]: a table with the key file is parsed and its file is loaded") {
    const std::string toml = std::string(kHead) + "[[library]]\nfile = \"x.clh\"\n\n[[library]]\nfile = \"y.clh\"\n";
    const Load l = try_load(toml, {{"x.clh", "static inline float lx(float a) { return a; }\n"}, {"y.clh", "static inline float ly(float a) { return a; }\n"}});
    REQUIRE_FALSE(l.refused);
    REQUIRE(l.module_value.has_value());
    const md::Module& m = *l.module_value;
    CHECK(m.fragment_text.count("x.clh") == 1);
    CHECK(m.fragment_text.count("y.clh") == 1);
    [](const auto& mm) {
        if constexpr (requires { mm.libraries; }) {
            REQUIRE(mm.libraries.size() == 2);
            CHECK(mm.libraries[0].file == "x.clh");
            CHECK(mm.libraries[1].file == "y.clh");
            CHECK(mm.libraries[0].pos.line == 4);
            CHECK(mm.libraries[1].pos.line == 7);
        } else {
            FAIL("Module has no member `libraries` (tests/l0/module_passes/m51c_support.hpp item 1)");
        }
    }(m);
}

TEST_CASE("[[library]]: a key other than file is refused, naming the module and the line") {
    const std::string toml = std::string(kHead) + "[[library]]\nfile = \"x.clh\"\nafter = [\"m51c.other\"]\n";
    const Load l = try_load(toml, {{"x.clh", "static inline float lx(float a) { return a; }\n"}});
    REQUIRE(l.refused);
    CHECK((l.code == md::ErrorCode::E_MANIFEST));
    CHECK(l.module == "m51c.libm");
    CHECK(l.line == 6);
    CHECK(has(l.what, "after"));

    SUBCASE("twin: the same table without the extra key is accepted") {
        const std::string ok = std::string(kHead) + "[[library]]\nfile = \"x.clh\"\n";
        CHECK_FALSE(try_load(ok, {{"x.clh", "static inline float lx(float a) { return a; }\n"}}).refused);
    }
}

TEST_CASE("[[library]]: a table without file is refused") {
    const std::string toml = std::string(kHead) + "[[library]]\n";
    const Load l = try_load(toml, {});
    REQUIRE(l.refused);
    CHECK((l.code == md::ErrorCode::E_MANIFEST));
    CHECK(l.module == "m51c.libm");
    CHECK(l.line == 4);

    SUBCASE("twin: the same table with its file is accepted") {
        const std::string ok = std::string(kHead) + "[[library]]\nfile = \"x.clh\"\n";
        CHECK_FALSE(try_load(ok, {{"x.clh", "static inline float lx(float a) { return a; }\n"}}).refused);
    }
}

TEST_CASE("[[library]]: a file that does not exist is refused naming the module and the file") {
    const std::string toml = std::string(kHead) + "[[library]]\nfile = \"absent.clh\"\n";
    const Load l = try_load(toml, {});
    REQUIRE(l.refused);
    CHECK((l.code == md::ErrorCode::E_FILE_MISSING));
    CHECK(l.module == "m51c.libm");
    CHECK(has(l.what, "absent.clh"));
    CHECK(l.line == 5);

    SUBCASE("twin: with the file present the manifest is accepted") {
        CHECK_FALSE(try_load(toml, {{"absent.clh", "static inline float lx(float a) { return a; }\n"}}).refused);
    }
}

TEST_CASE("[[pass]] with file: the mock modules of the package parse and register (rows pass, library, fragment, uses together)") {
    for (const char* dir : {"m51c_gather", "m51c_lib", "m51c_pops", "m51c_cell"}) {
        INFO(dir);
        const Src s = load(dir);
        const Load l = try_load(s.toml, s.files);
        CHECK_MESSAGE(!l.refused, l.what);
    }
}
