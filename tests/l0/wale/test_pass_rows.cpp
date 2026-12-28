#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

namespace {

namespace md = turbolbm::model;

md::PassDecl row(const std::string& name, const std::string& when) {
    md::PassDecl p;
    p.name = name;
    if (!when.empty()) p.when = when;
    return p;
}

md::Module module_of(const std::string& name, std::vector<std::string> provides, std::vector<md::PassDecl> passes) {
    md::Module m;
    m.name = name;
    m.provides = std::move(provides);
    m.passes = std::move(passes);
    return m;
}

md::ModuleRegistry registry(std::vector<md::PassDecl> rows) {
    md::ModuleRegistry reg;
    reg.add(module_of("t.host", {}, std::move(rows)));
    reg.add(module_of("t.a", {"cap.a"}, {}));
    reg.add(module_of("t.b", {"cap.b"}, {}));
    return reg;
}

std::string write_manifest(const std::string& dir_name, const std::string& body) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "turbolbm_sgw_pass_rows" / dir_name;
    std::filesystem::create_directories(dir);
    const std::filesystem::path f = dir / "module.toml";
    std::ofstream(f, std::ios::binary) << "[module]\nname = \"t.host\"\n\n" << body;
    return f.string();
}

}

TEST_CASE("same-name pass rows: resolving a model where two rows are both selected is refused, where only one is selected it works") {
    const std::vector<md::PassDecl> rows = {row("p", "cap.a"), row("p", "cap.b"), row("p", "!cap.a")};
    const md::ModuleRegistry reg = registry(rows);
    const auto resolve_with = [&](std::vector<std::string> enabled) { return md::resolve(reg, enabled); };

    SUBCASE("cap.a only: the first row is selected, the others are not") {
        const md::ActiveSet a = resolve_with({"t.host", "t.a"});
        const std::vector<md::PassDecl>& p = a.modules.front()->passes;
        REQUIRE(p.size() == 3);
        CHECK(md::pass_selected(a, p[0]));
        CHECK_FALSE(md::pass_selected(a, p[1]));
        CHECK_FALSE(md::pass_selected(a, p[2]));
    }
    SUBCASE("cap.b only: the second and the third row are both selected, refused") {
        try {
            (void)resolve_with({"t.host", "t.b"});
            FAIL("two selected rows of the pass 'p' were accepted");
        } catch (const md::AssemblyError& e) {
            CHECK(e.requirement() == "ARCH-12");
            CHECK(e.code() == md::ErrorCode::E_MANIFEST);
            CHECK(std::string(e.what()).find("'p'") != std::string::npos);
        }
    }
    SUBCASE("cap.a and cap.b: the first and the second row are both selected, refused") {
        CHECK_THROWS_AS((void)resolve_with({"t.host", "t.a", "t.b"}), md::AssemblyError);
    }
    SUBCASE("two rows X and !X: exactly one is selected in either case") {
        md::ModuleRegistry r2 = registry({row("q", "cap.a"), row("q", "!cap.a")});
        CHECK_NOTHROW((void)md::resolve(r2, std::vector<std::string>{"t.host"}));
        CHECK_NOTHROW((void)md::resolve(r2, std::vector<std::string>{"t.host", "t.a"}));
    }
}

TEST_CASE("same-name pass rows in a manifest: distinct `when` are accepted, equal or missing `when` are refused") {
    const std::string head = "[[pass]]\nname = \"p\"\ngenerator = \"g\"\ndomain = \"cells\"\n";
    const auto row_text = [&](const std::string& when) { return head + (when.empty() ? "" : "when = \"" + when + "\"\n") + "\n"; };
    CHECK_NOTHROW((void)md::parse_manifest(write_manifest("ok3", row_text("cap.a") + row_text("cap.b") + row_text("!cap.c"))));
    CHECK_THROWS_AS((void)md::parse_manifest(write_manifest("same_when", row_text("cap.a") + row_text("cap.a"))), md::AssemblyError);
    CHECK_THROWS_AS((void)md::parse_manifest(write_manifest("no_when", row_text("cap.a") + row_text(""))), md::AssemblyError);
    CHECK_THROWS_AS((void)md::parse_manifest(write_manifest("none_at_all", row_text("") + row_text(""))), md::AssemblyError);
}
