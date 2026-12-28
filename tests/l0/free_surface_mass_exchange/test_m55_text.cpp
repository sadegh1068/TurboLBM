#include <regex>

#include "m55_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m55l0;

namespace {

const md::ProgramSource& program() {
    static const Outcome o = assemble_reg(real_registry(), fs_config(kThree));
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    return o.ps;
}

std::string fragment_file(const char* name) {
    const md::Module& m = fs_module();
    const auto it = m.fragment_text.find(name);
    REQUIRE_MESSAGE(it != m.fragment_text.end(), name << " is not a file of the module");
    return it->second;
}

}

TEST_CASE("the new files of the module (fs_p0.clh, fs_p0_static.clh, fs_mark.clh, fs_clamp.clh, fs_recon.clh) are ASCII and use no native_, half_ math, approximation pragma or include") {
    for (const char* f : {"fs_p0.clh", "fs_p0_static.clh", "fs_mark.clh", "fs_clamp.clh", "fs_recon.clh"}) {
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

TEST_CASE("the kernel mp_free_surface_p0: parity argument of the set f, population primitives only, no slot arithmetic, no store_out") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* k = turbolbm_m51c::find_kernel(ps, "mp_free_surface_p0");
    REQUIRE(k != nullptr);
    CHECK((k->role == md::KernelRole::pass));
    CHECK(k->instance == "p0");
    bool parity = false;
    for (const md::KernelArg& a : k->args) parity = parity || (a.src.kind == md::ArgSource::Kind::parity && a.src.name == "f");
    CHECK_MESSAGE(parity, "the pass has no parity argument for f: P0 runs at the parity of the fused pass");
    const std::string t = kernel_text(ps, "mp_free_surface_p0");
    REQUIRE_FALSE(t.empty());
    CHECK(has(t, "f_LOAD_IN("));
    CHECK(has(t, "f_LOAD_OUT("));
    CHECK(has(t, "f_WRITE_IN("));
    CHECK_FALSE(has(t, "f_STORE_OUT("));
    CHECK_FALSE(has(t, "f[") );
    CHECK_FALSE(has(t, "f_buf"));
    CHECK(has(t, "CELL_GROUP_AT("));
    CHECK(count_of(t, "CELL_SET(") == 0);
}

TEST_CASE("the curvature library function is called only behind a test of sigma: the text half of the proof that sigma = 0 does not evaluate it") {
    const md::ProgramSource& ps = program();
    const std::string t = kernel_text(ps, "mp_free_surface_p0");
    REQUIRE_FALSE(t.empty());
    CHECK_MESSAGE(count_of(t, "fs_kappa(") == 0, "P0 calls the curvature library itself (the pass kappa evaluates it)");
    const std::size_t read = t.find("FIELD_READ(surface_curvature");
    REQUIRE_MESSAGE(read != std::string::npos, "P0 never reads the curvature of the pass kappa (sigma > 0 needs it, FS-9)");
    const std::size_t rfrom = read > 240 ? read - 240 : 0;
    CHECK_MESSAGE(has(t.substr(rfrom, read - rfrom), "sigma"), "no test of P.sigma within 240 characters before the read of surface_curvature in P0: " << t.substr(rfrom, read - rfrom));
    const std::string k = kernel_text(ps, "mp_free_surface_kappa");
    REQUIRE_FALSE(k.empty());
    REQUIRE_MESSAGE(count_of(k, "fs_kappa(") >= 1, "the pass kappa never calls the curvature library");
    const std::size_t call = k.find("fs_kappa(");
    const std::size_t ret = k.find("sigma == 0.0f) return;");
    CHECK_MESSAGE((ret != std::string::npos && ret < call), "the pass kappa does not return for sigma = 0 before the first call of fs_kappa");
    CHECK_MESSAGE(has(t, "fs_rho_gas("), "the pass P0 does not call fs_rho_gas");
    CHECK_FALSE(has(t, "fs_gas_pressure("));
    CHECK_FALSE(has(squeeze(t), "6.0f*P.sigma"));
    CHECK_FALSE(has(squeeze(t), "+w["));
}

TEST_CASE("the fragments in the fused kernels: fs_mark only in the writing flavour, fs_clamp in all three, the marking through celltype_out") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* lean = fused_kernel(ps, md::Flavour::lean);
    const md::KernelInfo* writing = fused_kernel(ps, md::Flavour::writing);
    const md::KernelInfo* mom = fused_kernel(ps, md::Flavour::moments_only);
    REQUIRE(lean != nullptr);
    REQUIRE(writing != nullptr);
    REQUIRE(mom != nullptr);
    const std::string tl = kernel_text(ps, lean->name), tw = kernel_text(ps, writing->name), tm = kernel_text(ps, mom->name);
    const bool has_eps = has(tw, "mark_epsilon");
    CHECK_MESSAGE(has_eps, "the writing kernel has no marking tolerance");
    CHECK(has(tw, "CELL_SET(celltype_out, mark"));
    CHECK_FALSE(has(tl, "CELL_SET(celltype_out, mark"));
    CHECK_FALSE(has(tm, "CELL_SET(celltype_out, mark"));
    for (const std::string* t : {&tl, &tw, &tm}) CHECK_MESSAGE(has(*t, "velocity_clamp"), "a fused kernel has no velocity limiter (FS-33)");
    const std::size_t clamp = tw.find("velocity_clamp");
    REQUIRE(clamp != std::string::npos);
    const std::size_t force_pos = tw.find("body_force");
    const bool after_force = force_pos == std::string::npos || clamp > force_pos;
    CHECK(after_force);
}

namespace {

std::string strip_comments(const std::string& t) {
    std::string out;
    for (std::size_t i = 0; i < t.size();) {
        if (t.compare(i, 2, "/*") == 0) {
            const std::size_t e = t.find("*/", i + 2);
            i = e == std::string::npos ? t.size() : e + 2;
        } else if (t.compare(i, 2, "//") == 0) {
            while (i < t.size() && t[i] != '\n') ++i;
        } else {
            out += t[i++];
        }
    }
    std::vector<std::string> lines;
    std::string cur;
    for (const char c : out) {
        if (c == '\n') {
            lines.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    lines.push_back(cur);
    std::string r;
    for (std::string& l : lines) {
        while (!l.empty() && (l.back() == ' ' || l.back() == '\t')) l.pop_back();
        if (l.find_first_not_of(" \t") != std::string::npos) r += l + "\n";
    }
    return r;
}

using turbolbm::test::lines_of;

bool has_table_read(const std::string& s) {
    static const std::regex re(R"(\b(pin|eq|pout)\s*\[\s*OPP\s*\[)");
    return std::regex_search(s, re);
}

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

bool branch_read_found(const std::string& commentless_text) {
    for (const std::string& r : branch_regions(commentless_text))
        if (has_table_read(r)) return true;
    return false;
}

}

TEST_CASE("finding 5: no table-indexed read of a private array (pin[OPP[, eq[OPP[, pout[OPP[) inside an `if` (condition or body) or after `?` in either P0 file") {
    for (const char* f : {"fs_p0.clh", "fs_p0_static.clh"}) {
        INFO(std::string(f));
        const std::string t = strip_comments(fragment_file(f));
        REQUIRE_FALSE(t.empty());
        CHECK_MESSAGE(has_table_read(t), "control: the file reads a private array through OPP[] somewhere; the check below would be vacuous otherwise");
        for (const std::string& r : branch_regions(t)) CHECK_MESSAGE(!has_table_read(r), f << ": a table-indexed read of a private array under a branch: " << r);
    }
    for (const char* f : {"fs_p0.clh", "fs_p0_static.clh"}) {
        const std::string t = strip_comments(fragment_file(f));
        static const std::regex nested(R"(\b\w+\s*\[\s*\w+\s*\[[^;]*)");
        std::set<std::string> seen;
        for (const std::string& r : branch_regions(t))
            for (std::sregex_iterator it(r.begin(), r.end(), nested), end; it != end; ++it) seen.insert(it->str());
        for (const std::string& m : seen) MESSAGE(std::string(f) << ": nested array read under a branch: " << m);
        MESSAGE(std::string(f) << ": " << seen.size() << " distinct nested array reads under a branch");
    }
    CHECK(branch_read_found(strip_comments("if (a != 0.0f) sum_ex += a * (pin[OPP[k]] - pout[k]);\n")));
    CHECK(branch_read_found(strip_comments("x = (a != 0.0f) ? eq[OPP[k]] : 0.0f;\n")));
    CHECK(branch_read_found(strip_comments("for (int k = 1; k < Q; k++)\n    if (g) f_WRITE_IN(n, OPP[k], parity_f, fs_recon_in(eq[k], eq[OPP[k]], pout[k]));\n")));
    CHECK(branch_read_found(strip_comments("if (own == 2u) {\n    const float d = pout[OPP[k]];\n}\n")));
    CHECK_FALSE(branch_read_found(strip_comments("const float dl = pin[OPP[k]] - pout[k];\nsum_ex += (a != 0.0f) ? a * dl : 0.0f;\n")));
    CHECK_FALSE(branch_read_found(strip_comments("/* if (a) pin[OPP[k]] */\nconst float e = eq[OPP[k]];\nif (g) w = e;\n")));
}

TEST_CASE("findings 6 and 11: the arithmetic of the reconstruction is in the library fs_recon.clh (fs_u_rec, fs_rho_gas) and both P0 files call it") {
    const std::string lib = strip_comments(fragment_file("fs_recon.clh"));
    static const std::regex def_u(R"(\b(void|float)\s+fs_u_rec\s*\()"), def_g(R"(\bfloat\s+fs_rho_gas\s*\()");
    CHECK_MESSAGE(std::regex_search(lib, def_u), "fs_recon.clh does not define fs_u_rec");
    CHECK_MESSAGE(std::regex_search(lib, def_g), "fs_recon.clh does not define fs_rho_gas");
    for (const char* f : {"fs_p0.clh", "fs_p0_static.clh"}) {
        INFO(std::string(f));
        const std::string t = strip_comments(fragment_file(f));
        CHECK_MESSAGE(has(t, "fs_u_rec("), "the pass text does not call fs_u_rec");
        CHECK_MESSAGE(has(t, "fs_rho_gas("), "the pass text does not call fs_rho_gas");
        CHECK_FALSE(has(t, "fs_clamp_comp("));
    }
}

TEST_CASE("finding 6: the two P0 texts, comments stripped, are equal except the lines of the force vector, which differ only by the term + FIELD_READ_C(force_static, n, c)") {
    const std::vector<std::string> a = lines_of(strip_comments(fragment_file("fs_p0.clh")));
    const std::vector<std::string> b = lines_of(strip_comments(fragment_file("fs_p0_static.clh")));
    REQUIRE_MESSAGE(a.size() == b.size(), "the two texts have " << a.size() << " and " << b.size() << " lines (comments and empty lines stripped)");
    static const std::regex term(R"(\s*\+\s*FIELD_READ_C\(\s*force_static\s*,\s*n\s*,\s*[^)]*\))");
    static const std::regex paren(R"(\(\s*(P\.body_force\[[^\]]*\])\s*\))");
    std::size_t differing = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) {
            CHECK_FALSE(has(b[i], "force_static"));
            continue;
        }
        ++differing;
        CHECK_MESSAGE(has(b[i], "FIELD_READ_C(force_static"), "line " << i + 1 << " differs without the static force term: '" << a[i] << "' against '" << b[i] << "'");
        CHECK_FALSE(has(a[i], "force_static"));
        const std::string norm = std::regex_replace(std::regex_replace(b[i], term, ""), paren, "$1");
        CHECK_MESSAGE(squeeze(norm) == squeeze(std::regex_replace(a[i], paren, "$1")), "line " << i + 1 << ": '" << b[i] << "' is not '" << a[i] << "' plus the term");
    }
    CHECK_MESSAGE(differing >= 1, "the static row differs in no line: it does not use force_static");
    CHECK_MESSAGE(differing <= 3, differing << " lines differ; the force vector has three components");
}
