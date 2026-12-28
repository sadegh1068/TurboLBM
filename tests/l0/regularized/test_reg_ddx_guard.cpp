#include <ostream>

#include <doctest/doctest.h>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string slurp(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot read " << p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

std::string function_text(const std::string& src, const std::string& name) {
    const std::size_t at = src.find(name + "(");
    REQUIRE_MESSAGE(at != std::string::npos, "no function " << name);
    std::size_t begin = src.rfind("static inline", at);
    REQUIRE_MESSAGE(begin != std::string::npos, "no 'static inline' before " << name);
    const std::size_t open = src.find('{', at);
    REQUIRE(open != std::string::npos);
    int depth = 0;
    std::size_t end = open;
    for (; end < src.size(); ++end) {
        if (src[end] == '{') ++depth;
        if (src[end] == '}' && --depth == 0) break;
    }
    REQUIRE_MESSAGE(end < src.size(), "unbalanced braces in " << name);
    std::string out;
    bool blank = false;
    for (std::size_t i = begin; i <= end; ++i) {
        if (std::isspace(static_cast<unsigned char>(src[i]))) {
            blank = !out.empty();
            continue;
        }
        if (blank) out += ' ';
        blank = false;
        out += src[i];
    }
    return out;
}

std::string renamed(std::string text, const std::string& from, const std::string& to) {
    for (std::size_t p = text.find(from); p != std::string::npos; p = text.find(from, p + to.size())) text.replace(p, from.size(), to);
    return text;
}

}

TEST_CASE("guard: turbolbm_reg_ddx of collision.hrr is the text of turbolbm_wale_ddx of subgrid.wale under another name") {
    const std::filesystem::path root(TURBOLBM_SOURCE_DIR);
    const std::string reg = renamed(function_text(slurp(root / "modules" / "collision" / "hrr" / "reg_ddx.clh"), "turbolbm_reg_ddx"), "turbolbm_reg_ddx", "turbolbm_wale_ddx");
    const std::string wale = function_text(slurp(root / "modules" / "subgrid" / "wale" / "wale_lib.clh"), "turbolbm_wale_ddx");
    CHECK_MESSAGE(reg.size() > 200u, "the extracted body is suspiciously short: " << reg);
    CHECK_MESSAGE(reg == wale, "turbolbm_reg_ddx differs from turbolbm_wale_ddx:\n" << reg << "\n" << wale);
    std::string changed = reg;
    const std::size_t p = changed.find("0.5f");
    REQUIRE(p != std::string::npos);
    changed[p + 2] = '6';
    CHECK(changed != wale);
}
