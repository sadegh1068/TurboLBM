#include <regex>

#include "m56_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m56l0;

namespace {

const md::ProgramSource& program() {
    static const Outcome o = assemble_reg(real_registry(), fs_config(kThree));
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    return o.ps;
}

std::string fragment_file(const char* name) {
    const md::Module& m = fs_module();
    const auto it = m.fragment_text.find(name);
    REQUIRE_MESSAGE(it != m.fragment_text.end(), std::string(name) << " is not a file of the module");
    return it->second;
}

using turbolbm::test::strip_comments;

bool matches(const std::string& t, const char* re) { return std::regex_search(t, std::regex(re)); }

std::size_t close_of(const std::string& t, std::size_t open) {
    const char o = t[open], c = o == '(' ? ')' : '}';
    int depth = 0;
    for (std::size_t i = open; i < t.size(); ++i) {
        if (t[i] == o) ++depth;
        if (t[i] == c && --depth == 0) return i;
    }
    return std::string::npos;
}

std::size_t statement_end(const std::string& t, std::size_t b) {
    int depth = 0;
    std::size_t e = b;
    for (; e < t.size(); ++e) {
        if (t[e] == '(' || t[e] == '[') ++depth;
        if (t[e] == ')' || t[e] == ']') --depth;
        if (t[e] == ';' && depth <= 0) break;
    }
    return e;
}

std::vector<std::string> branch_regions(const std::string& t) {
    std::vector<std::string> regions;
    static const std::regex re_if(R"(\bif\s*\()");
    for (std::sregex_iterator it(t.begin(), t.end(), re_if), end; it != end; ++it) {
        const std::size_t open = static_cast<std::size_t>(it->position(0) + it->length(0)) - 1;
        const std::size_t cl = close_of(t, open);
        if (cl == std::string::npos) continue;
        regions.push_back(t.substr(open, cl - open + 1));
        std::size_t b = cl + 1;
        while (b < t.size() && (t[b] == ' ' || t[b] == '\n' || t[b] == '\t')) ++b;
        if (b >= t.size()) continue;
        if (t[b] == '{') {
            const std::size_t e = close_of(t, b);
            regions.push_back(e == std::string::npos ? t.substr(b) : t.substr(b, e - b + 1));
        } else {
            regions.push_back(t.substr(b, statement_end(t, b) - b));
        }
    }
    for (std::size_t q = t.find('?'); q != std::string::npos; q = t.find('?', q + 1)) regions.push_back(t.substr(q, statement_end(t, q) - q));
    return regions;
}

bool has_table_read(const std::string& s) {
    static const std::regex re(R"(\b\w+\s*\[\s*(OPP|CX|CY|CZ|W)\s*\[)");
    return std::regex_search(s, re);
}
bool branch_read_found(const std::string& commentless_text) {
    for (const std::string& r : branch_regions(commentless_text))
        if (has_table_read(r)) return true;
    return false;
}

const char* const kNewFiles[] = {"fs_p2.clh", "fs_p3.clh", "fs_p4.clh"};

}

TEST_CASE("the new pass files (fs_p2.clh, fs_p3.clh, fs_p4.clh) are ASCII and use no native_, half_ math, approximation pragma, include or define") {
    for (const char* f : kNewFiles) {
        INFO(std::string(f));
        const std::string t = fragment_file(f);
        REQUIRE_FALSE(t.empty());
        bool ascii = true;
        for (const char c : t) ascii = ascii && static_cast<unsigned char>(c) < 0x80;
        CHECK(ascii);
        CHECK(t.find("native_") == std::string::npos);
        CHECK(t.find("half_") == std::string::npos);
        CHECK(t.find("FP_CONTRACT ON") == std::string::npos);
        CHECK(t.find("#include") == std::string::npos);
        CHECK(t.find("#define") == std::string::npos);
    }
}

TEST_CASE("P2' and P4': neighbours read per group, groups written with CELL_SET, no population primitive in P2', no store in P4'") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* k2 = turbolbm_m51c::find_kernel(ps, "mp_free_surface_p2");
    const md::KernelInfo* k4 = turbolbm_m51c::find_kernel(ps, "mp_free_surface_p4");
    REQUIRE(k2 != nullptr);
    REQUIRE(k4 != nullptr);
    CHECK((k2->role == md::KernelRole::pass));
    CHECK((k4->role == md::KernelRole::pass));
    CHECK(k2->instance == "p2");
    CHECK(k4->instance == "p4");
    const std::string t2 = kernel_text(ps, "mp_free_surface_p2"), t4 = kernel_text(ps, "mp_free_surface_p4");
    REQUIRE_FALSE(t2.empty());
    REQUIRE_FALSE(t4.empty());
    CHECK(has(t2, "CELL_GROUP_AT("));
    CHECK_MESSAGE(matches(t2, R"(CELL_SET\(\s*celltype_out\s*,\s*mark)"), "P2' does not write the group mark with CELL_SET(celltype_out, mark, ...)");
    CHECK_MESSAGE(!matches(t2, R"(CELL_SET\(\s*celltype_out\s*,\s*(phase|kind))"), "P2' writes a group other than mark");
    CHECK_MESSAGE(!matches(t2, R"(CELL_SET\(\s*celltype\s*,)"), "P2' spells CELL_SET with celltype instead of celltype_out");
    CHECK(has(t4, "CELL_GROUP_AT("));
    CHECK_MESSAGE(matches(t4, R"(CELL_SET\(\s*celltype_out\s*,\s*phase)"), "P4' does not write the group phase with CELL_SET(celltype_out, phase, ...)");
    CHECK_MESSAGE(matches(t4, R"(CELL_SET\(\s*celltype_out\s*,\s*mark)"), "P4' does not write the group mark with CELL_SET(celltype_out, mark, ...)");
    CHECK_MESSAGE(!matches(t4, R"(CELL_SET\(\s*celltype\s*,)"), "P4' spells CELL_SET with celltype instead of celltype_out");
    CHECK(matches("CELL_SET(celltype_out, phase, 1u);", R"(CELL_SET\(\s*celltype_out\s*,\s*(phase|kind))"));
    CHECK(matches("CELL_SET( celltype , mark, 1u);", R"(CELL_SET\(\s*celltype\s*,)"));
    CHECK_FALSE(matches("CELL_SET(celltype_out, mark, 1u);", R"(CELL_SET\(\s*celltype\s*,)"));
    for (const std::string* t : {&t2, &t4}) {
        CHECK_FALSE(has(*t, "f_LOAD_IN("));
        CHECK_FALSE(has(*t, "f_LOAD_OUT("));
        CHECK_FALSE(has(*t, "f_WRITE_IN("));
        CHECK_FALSE(has(*t, "f_STORE_OUT("));
    }
    for (const char* f : {"mass", "fill_level", "excess_mass"}) CHECK_MESSAGE(matches(t4, (std::string(R"(FIELD_WRITE\w*\(\s*)") + f + R"(\b)").c_str()), "P4' does not write " << f);
    CHECK_MESSAGE(matches(t4, R"(FIELD_WRITE\w*\(\s*u\b)"), "P4' does not write u (u := 0 for final type G)");
    CHECK_MESSAGE(!matches(t4, R"(FIELD_WRITE\w*\(\s*rho\b)"), "P4' writes rho");
}

TEST_CASE("P3': stores populations with f_STORE_OUT only, no load and no write_in, writes rho and u, no cell-type bit, no slot arithmetic") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* k3 = turbolbm_m51c::find_kernel(ps, "mp_free_surface_p3");
    REQUIRE(k3 != nullptr);
    CHECK((k3->role == md::KernelRole::pass));
    CHECK(k3->instance == "p3");
    bool parity = false;
    for (const md::KernelArg& a : k3->args) parity = parity || (a.src.kind == md::ArgSource::Kind::parity && a.src.name == "f");
    CHECK_MESSAGE(parity, "P3' has no parity argument for f");
    const std::string t = kernel_text(ps, "mp_free_surface_p3");
    REQUIRE_FALSE(t.empty());
    CHECK(has(t, "f_STORE_OUT("));
    CHECK_FALSE(has(t, "f_LOAD_IN("));
    CHECK_FALSE(has(t, "f_LOAD_OUT("));
    CHECK_FALSE(has(t, "f_WRITE_IN("));
    CHECK_FALSE(has(t, "f["));
    CHECK_FALSE(has(t, "f_buf"));
    CHECK(count_of(t, "CELL_SET(") == 0);
    CHECK(has(t, "CELL_GROUP_AT("));
    CHECK_MESSAGE(matches(t, R"(FIELD_WRITE\w*\(\s*rho\b)"), "P3' does not write rho (FS-39)");
    CHECK_MESSAGE(matches(t, R"(FIELD_WRITE\w*\(\s*u\b)"), "P3' does not write u (FS-39)");
    CHECK_FALSE(has(squeeze(t), "+w["));
}

TEST_CASE("the new pass files: no table-indexed read of a private array (<array>[OPP[, <array>[CX[, ...) inside an `if` (condition or body) or after `?`; nested reads through a private index array under a branch are reported") {
    for (const char* f : kNewFiles) {
        INFO(std::string(f));
        const std::string t = strip_comments(fragment_file(f));
        REQUIRE_FALSE(t.empty());
        for (const std::string& r : branch_regions(t)) CHECK_MESSAGE(!has_table_read(r), f << ": a table-indexed read of a private array under a branch: " << r);
    }
    for (const char* f : kNewFiles) {
        const std::string t = strip_comments(fragment_file(f));
        static const std::regex nested(R"(\b\w+\s*\[\s*\w+\s*\[[^;]*)");
        std::set<std::string> seen;
        for (const std::string& r : branch_regions(t))
            for (std::sregex_iterator it(r.begin(), r.end(), nested), end; it != end; ++it) seen.insert(it->str());
        for (const std::string& m : seen) MESSAGE(std::string(f) << ": nested array read under a branch: " << m);
        MESSAGE(std::string(f) << ": " << seen.size() << " distinct nested array reads under a branch");
    }
    CHECK(branch_read_found(strip_comments("if (a != 0.0f) sum += a * (pin[OPP[k]] - pout[k]);\n")));
    CHECK(branch_read_found(strip_comments("x = (a != 0.0f) ? eq[OPP[k]] : 0.0f;\n")));
    CHECK(branch_read_found(strip_comments("if (own == 2u) {\n    const float d = rho_loc[CX[k]];\n}\n")));
    CHECK(branch_read_found(strip_comments("for (int k = 1; k < Q; k++)\n    if (g) acc += v[OPP[k]];\n")));
    CHECK_FALSE(branch_read_found(strip_comments("const float dl = pin[OPP[k]] - pout[k];\nsum += (a != 0.0f) ? a * dl : 0.0f;\n")));
    CHECK_FALSE(branch_read_found(strip_comments("/* if (a) pin[OPP[k]] */\nconst float e = eq[OPP[k]];\nif (g) w = e;\n")));
}
