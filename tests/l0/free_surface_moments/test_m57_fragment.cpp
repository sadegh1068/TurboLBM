#include <algorithm>
#include <regex>

#include "../free_surface_mass_exchange/m55_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m55l0;
using turbolbm_test_m12a::seq;

namespace {

std::vector<const md::FragmentDecl*> bringup_fragments() {
    std::vector<const md::FragmentDecl*> v;
    for (const md::FragmentDecl& f : fs_module().fragments)
        if (f.stage == md::Stage::incoming) v.push_back(&f);
    return v;
}

std::string file_text(const std::string& file) {
    const md::Module& m = fs_module();
    const auto it = m.fragment_text.find(file);
    REQUIRE_MESSAGE(it != m.fragment_text.end(), file << " is not a file of the module");
    return it->second;
}

md::ModelConfig config_for(const md::FragmentDecl& f) {
    md::ModelConfig cfg = fs_config(kThree);
    if (f.when && *f.when == "force.static") cfg.modules.insert(cfg.modules.end() - 1, "force.static");
    return cfg;
}

const md::ProgramSource& program() {
    static const Outcome o = assemble_reg(real_registry(), fs_config(kThree));
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    return o.ps;
}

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
    static const std::regex re(R"(\b(pin|pout|eq|opp|out|in|pop)\s*\[\s*(OPP|opp)\s*\[)");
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

std::size_t count_exchanges(const std::vector<std::string>& v) {
    return static_cast<std::size_t>(std::count_if(v.begin(), v.end(), [](const std::string& s) { return s.rfind("X{", 0) == 0; }));
}

}

TEST_CASE("manifest: the module has fragments in stage incoming for the flavour moments-only ONLY, two rows (when = force.static and its negation), each with set f") {
    const std::vector<const md::FragmentDecl*> fr = bringup_fragments();
    REQUIRE_MESSAGE(!fr.empty(), "free_surface has no fragment in stage `incoming`: the bring-up fragment does not exist");
    std::set<std::string> whens;
    bool main_file = false;
    for (const md::FragmentDecl* f : fr) {
        INFO("fragment " << f->id);
        REQUIRE(f->file.has_value());
        CHECK_MESSAGE(f->file->rfind("fs_recon_moments", 0) == 0, "file " << *f->file << ": the bring-up fragment files start with fs_recon_moments (fs_recon_moments.clh)");
        main_file = main_file || *f->file == "fs_recon_moments.clh";
        CHECK(f->set == "f");
        CHECK_FALSE(f->flavours[static_cast<std::size_t>(md::Flavour::lean)]);
        CHECK_FALSE(f->flavours[static_cast<std::size_t>(md::Flavour::writing)]);
        CHECK(f->flavours[static_cast<std::size_t>(md::Flavour::moments_only)]);
        whens.insert(f->when ? *f->when : std::string("(none)"));
    }
    CHECK_MESSAGE(main_file, "no fragment file fs_recon_moments.clh");
    CHECK_MESSAGE(fr.size() == 2, fr.size() << " fragments in stage incoming; expected the row without and the row with the static force field");
    CHECK_MESSAGE(whens == (std::set<std::string>{"force.static", "!force.static"}), "when values: " << join(whens));
}

TEST_CASE("manifest: the static-force row of the fragment reads force_static, the other does not; both read the stored fill level and P.sigma, P.velocity_clamp, P.body_force, and the clamp fragment is still in all three flavours") {
    REQUIRE_MESSAGE(!bringup_fragments().empty(), "free_surface has no fragment in stage `incoming`: the bring-up fragment does not exist");
    for (const md::FragmentDecl* f : bringup_fragments()) {
        INFO("fragment " << f->id);
        const std::set<std::string> reads = texts(f->reads);
        const bool stat = f->when && *f->when == "force.static";
        CHECK_MESSAGE(contains_all(reads, {"P.sigma", "P.velocity_clamp", "P.body_force", "fill_level", "celltype:phase"}), "reads: " << join(reads));
        CHECK_MESSAGE((reads.count("force_static") != 0) == stat, "reads: " << join(reads));
        for (const md::Access& w : f->writes) CHECK_MESSAGE(w.text == "f.pop", "writes " << w.text << ": the bring-up writes the population locals and nothing else");
        CHECK_MESSAGE(texts(f->writes).count("f.pop") == 1, "the fragment does not declare the write of f.pop");
    }
    const md::FragmentDecl* clamp = find_fragment(fs_module(), "fs_clamp.clh");
    REQUIRE(clamp != nullptr);
    for (const md::Flavour fl : {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only}) CHECK(clamp->flavours[static_cast<std::size_t>(fl)]);
}

TEST_CASE("the fragment text calls the library (fs_u_rec, fs_rho_gas, fs_recon_in) and holds no copy of its arithmetic; ASCII, no native_ math") {
    const std::vector<const md::FragmentDecl*> fr = bringup_fragments();
    REQUIRE_FALSE(fr.empty());
    for (const md::FragmentDecl* f : fr) {
        REQUIRE(f->file.has_value());
        INFO("file " << *f->file);
        const std::string raw = file_text(*f->file);
        const std::string t = strip_comments(raw);
        REQUIRE_FALSE(t.empty());
        CHECK_MESSAGE(has(t, "fs_u_rec("), "the fragment does not call fs_u_rec");
        CHECK_MESSAGE(has(t, "fs_rho_gas("), "the fragment does not call fs_rho_gas");
        CHECK_MESSAGE(has(t, "fs_recon_in("), "the fragment does not call fs_recon_in");
        CHECK_FALSE(has(squeeze(t), "6.0f*P.sigma"));
        CHECK_FALSE(has(t, "fs_clamp_comp("));
        CHECK_FALSE(has(t, "fs_gas_pressure("));
        CHECK_FALSE(has(squeeze(t), "+w["));
        CHECK_MESSAGE(has(t, "f_LOAD_OUT("), "the fragment does not load the outgoing populations through the generated f_LOAD_OUT");
        CHECK_FALSE(has(t, "f_STORE_OUT("));
        CHECK_FALSE(has(t, "f_WRITE_IN("));
        CHECK_FALSE(has(t, "CELL_SET("));
        CHECK_FALSE(has(t, "FIELD_WRITE("));
        bool ascii = true;
        for (const char c : raw) ascii = ascii && static_cast<unsigned char>(c) < 0x80;
        CHECK(ascii);
        CHECK(raw.find("native_") == std::string::npos);
        CHECK(raw.find("half_") == std::string::npos);
        CHECK(raw.find("#include") == std::string::npos);
        CHECK(raw.find("#define") == std::string::npos);
    }
}

TEST_CASE("the lexical check covers the new fragment files: no read <array>[OPP[...]] under an if or after ?; the control shapes are found, the workaround is clean") {
    const std::vector<const md::FragmentDecl*> fr = bringup_fragments();
    REQUIRE_FALSE(fr.empty());
    for (const md::FragmentDecl* f : fr) {
        REQUIRE(f->file.has_value());
        INFO("file " << *f->file);
        const std::string t = strip_comments(file_text(*f->file));
        for (const std::string& r : branch_regions(t)) CHECK_MESSAGE(!has_table_read(r), *f->file << ": a table-indexed read of a private array under a branch: " << r);
        if (!has_table_read(t)) MESSAGE(*f->file << ": the file has no table-indexed array read at all (the check is vacuous for it; fine)");
    }
    CHECK(branch_read_found(strip_comments("if (a != 0.0f) sum_ex += a * (pin[OPP[k]] - pout[k]);\n")));
    CHECK(branch_read_found(strip_comments("x = (a != 0.0f) ? eq[OPP[k]] : 0.0f;\n")));
    CHECK(branch_read_found(strip_comments("for (int k = 1; k < Q; k++)\n    if (g) f_WRITE_IN(n, OPP[k], parity_f, fs_recon_in(eq[k], eq[OPP[k]], pout[k]));\n")));
    CHECK(branch_read_found(strip_comments("if (own == 2u) {\n    const float d = pout[opp[k]];\n}\n")));
    CHECK_FALSE(branch_read_found(strip_comments("const float dl = pin[OPP[k]] - pout[k];\nsum_ex += (a != 0.0f) ? a * dl : 0.0f;\n")));
    CHECK_FALSE(branch_read_found(strip_comments("/* if (a) pin[OPP[k]] */\nconst float e = eq[OPP[k]];\nif (g) w = e;\n")));
}

TEST_CASE("the two rows of the fragment, comments stripped, are equal except the lines of the force vector, which differ only by the term + FIELD_READ_C(force_static, n, c)") {
    const std::vector<const md::FragmentDecl*> fr = bringup_fragments();
    const md::FragmentDecl* plain = nullptr;
    const md::FragmentDecl* stat = nullptr;
    for (const md::FragmentDecl* f : fr) {
        if (f->when && *f->when == "!force.static") plain = f;
        if (f->when && *f->when == "force.static") stat = f;
    }
    REQUIRE_MESSAGE((plain != nullptr && stat != nullptr), "the two rows of the fragment do not exist");
    const std::vector<std::string> a = lines_of(strip_comments(file_text(*plain->file)));
    const std::vector<std::string> b = lines_of(strip_comments(file_text(*stat->file)));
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

TEST_CASE("the fragment is in the moments-only kernel only: the lean and writing kernels do not call the reconstruction library, the moments-only kernel does, with the clamp (negative control: the moments-only kernel text has them)") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* lean = fused_kernel(ps, md::Flavour::lean);
    const md::KernelInfo* writing = fused_kernel(ps, md::Flavour::writing);
    const md::KernelInfo* mom = fused_kernel(ps, md::Flavour::moments_only);
    REQUIRE(lean != nullptr);
    REQUIRE(writing != nullptr);
    REQUIRE(mom != nullptr);
    const std::string tl = kernel_text(ps, lean->name), tw = kernel_text(ps, writing->name), tm = kernel_text(ps, mom->name);
    REQUIRE_FALSE(tm.empty());
    for (const char* call : {"fs_u_rec(", "fs_rho_gas(", "fs_recon_in(", "f_LOAD_OUT("}) {
        INFO("call " << call);
        CHECK_MESSAGE(has(tm, call), "the moments-only kernel does not call " << call);
        CHECK_FALSE(has(tl, call));
        CHECK_FALSE(has(tw, call));
    }
    CHECK(has(tm, "velocity_clamp"));
    CHECK_FALSE(has(tm, "FIELD_WRITE(mass"));
    CHECK_FALSE(has(tm, "f_WRITE_IN("));
    CHECK_FALSE(has(tm, "CELL_SET("));
}

TEST_CASE("the lean and writing KERNELS (their hashes) of a free-surface model are unchanged by the change; the program text as a whole and the moments-only kernel change (negative control); hashes of row 5 of tests/l0/module_passes/test_m51c_text_unchanged.cpp") {
    constexpr std::uint64_t kLean = 0x476f06e26015e204ull, kWriting = 0x8254908e4000b610ull;
    constexpr std::uint64_t kOldMoments = 0x379856d770b8c3d3ull;
    const md::ModuleRegistry reg = registry_with();
    const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}));
    const std::uint64_t hl = fnv1a64(kernel_text(ps, "fused_main_lean")), hw = fnv1a64(kernel_text(ps, "fused_main_writing")), hm = fnv1a64(kernel_text(ps, "fused_main_moments"));
    CHECK_MESSAGE(hl == kLean, "lean kernel changed: actual " << std::hex << hl);
    CHECK_MESSAGE(hw == kWriting, "writing kernel changed: actual " << std::hex << hw);
    CHECK_MESSAGE(hm != kOldMoments, "negative control: the moments kernel is byte for byte the earlier one, so the fragment is not in it (fails by design until the fragment exists)");
}

TEST_CASE("the on-demand (moments) sequence of a split block has no exchange point and no P0; it is the moments-only fused kernel alone") {
    md::ModelConfig cfg = fs_config(kThree);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, 1};
    const md::ModuleRegistry& reg = real_registry();
    sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{});
    sm::bind_kernels(s, md::assemble(reg, cfg));
    const std::vector<std::string> v = seq(s.moments);
    REQUIRE_MESSAGE(!v.empty(), "no on-demand sequence");
    CHECK_MESSAGE(count_exchanges(v) == 0, "the bring-up adds an exchange point (it reads only what E1 delivers)");
    CHECK(index_of(v, "mp_free_surface_p0") < 0);
    CHECK(index_of(v, "fused_main_moments") >= 0);
    CHECK(count_exchanges(seq(s.step_class("writing").passes)) == 3);
}

TEST_CASE("the model with the bring-up fragment assembles although its text calls the generated f_LOAD_OUT into an own array, and the fragment declares no population access beyond f.pop") {
    REQUIRE_MESSAGE(!bringup_fragments().empty(), "no bring-up fragment: nothing to decide with");
    for (const md::FragmentDecl* f : bringup_fragments()) {
        INFO("fragment " << f->id);
        const Outcome o = assemble_reg(real_registry(), config_for(*f));
        CHECK_MESSAGE(o.accepted, "CORRECTED if the refusal is about f_LOAD_OUT: " << what_of(o));
        REQUIRE(f->file.has_value());
        CHECK_MESSAGE(has(strip_comments(file_text(*f->file)), "f_LOAD_OUT("), "the control of the claim: the fragment text does call f_LOAD_OUT");
        for (const std::set<std::string>& s : {texts(f->reads), texts(f->writes)})
            for (const std::string& a : s) {
                CHECK_MESSAGE((a != "f" && a != "f:incoming" && a != "f:outgoing" && a != "f:in" && a != "f:out"), "the fragment declares the population access '" << a << "': CORRECTED (a declaration is needed for the call)");
            }
    }
}

TEST_CASE("the moments-only kernel of the model with the fragment takes no population buffer that the moments-only kernel of the model without free surface does not take") {
    const md::ProgramSource& ps = program();
    const md::KernelInfo* mom = fused_kernel(ps, md::Flavour::moments_only);
    REQUIRE(mom != nullptr);
    const md::ModelConfig plain = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {});
    const md::ProgramSource base = md::assemble(registry_with(), plain);
    const md::KernelInfo* bm = fused_kernel(base, md::Flavour::moments_only);
    REQUIRE(bm != nullptr);
    std::set<std::string> pops;
    for (const md::KernelArg& a : bm->args)
        if (a.src.kind == md::ArgSource::Kind::population && a.src.name == "f") pops.insert(a.name);
    REQUIRE_MESSAGE(!pops.empty(), "control: the plain moments-only kernel has the population buffer");
    for (const md::KernelArg& a : mom->args)
        if (a.src.kind == md::ArgSource::Kind::population && a.src.name == "f") CHECK_MESSAGE(pops.count(a.name) == 1, "the population buffer argument '" << a.name << "' is new in the moments-only kernel");
}

TEST_CASE("twin: the check looks at the text of the fragment: an undeclared read of rho appended to each fragment file is refused (E_ACCESS_UNDECLARED)") {
    REQUIRE_MESSAGE(!bringup_fragments().empty(), "no bring-up fragment: nothing to perturb");
    for (const md::FragmentDecl* f : bringup_fragments()) {
        REQUIRE(f->file.has_value());
        INFO("file " << *f->file);
        CHECK_MESSAGE(assemble_reg(real_registry(), config_for(*f)).accepted, "the unperturbed model of this row is not accepted");
        const Tree t;
        t.append("free_surface/" + *f->file, "float zz_rho = FIELD_READ(rho, n);\n");
        const Outcome o = assemble_reg(t.registry(), config_for(*f));
        REQUIRE_MESSAGE(!o.accepted, "the fragment with an undeclared read was accepted for a model that selects it");
        CHECK_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
        if (o.error) CHECK((o.error->code() == md::ErrorCode::E_ACCESS_UNDECLARED));
    }
}

namespace {

void replace_in(const Tree& t, const std::string& rel, const std::string& from, const std::string& to) {
    std::string x = t.read(rel);
    const std::size_t at = x.find(from);
    REQUIRE_MESSAGE(at != std::string::npos, rel << " has no text '" << from << "'");
    x.replace(at, from.size(), to);
    t.write(rel, x);
}

void set_flavours(const Tree& t, const std::string& file, const std::string& new_line) {
    std::vector<std::string> lines = split_lines(t.read("free_surface/module.toml"));
    std::size_t at = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (squeeze(lines[i]) == "file=\"" + file + "\"") at = i;
    REQUIRE_MESSAGE(at < lines.size(), "manifest has no fragment file " << file);
    std::size_t lo = at;
    while (lo > 0 && squeeze(lines[lo]).rfind("[[", 0) != 0) --lo;
    std::size_t hi = at + 1;
    while (hi < lines.size() && squeeze(lines[hi]).rfind("[", 0) != 0) ++hi;
    bool done = false;
    for (std::size_t i = lo; i < hi && !done; ++i)
        if (squeeze(lines[i]).rfind("flavours=", 0) == 0) {
            if (new_line.empty()) lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(i));
            else lines[i] = new_line;
            done = true;
        }
    REQUIRE_MESSAGE(done, "the fragment table of " << file << " has no flavours key");
    std::string out;
    for (const std::string& l : lines) out += l + "\n";
    t.write("free_surface/module.toml", out);
}

const char* const kRow = "fs_recon_moments.clh";

Outcome assemble_tree(const Tree& t) { return assemble_reg(t.registry(), fs_config(kThree)); }

void expect_form(const Outcome& o, const char* what) {
    REQUIRE_MESSAGE(!o.accepted, what << ": accepted");
    REQUIRE_MESSAGE(o.error.has_value(), what << ": not an AssemblyError: " << o.other);
    CHECK_MESSAGE((o.error->code() == md::ErrorCode::E_ACCESS_FORM), what << ": code " << static_cast<int>(o.error->code()) << ": " << o.error->what());
    CHECK(o.error->module() == "free_surface");
}

}

TEST_CASE("twin: the shipped fragment, with f_LOAD_OUT(n, parity_f, ...) and flavours = [moments-only], is accepted") {
    const Tree t;
    const Outcome o = assemble_tree(t);
    CHECK_MESSAGE(o.accepted, what_of(o));
    REQUIRE_FALSE(bringup_fragments().empty());
    CHECK(has(file_text(kRow), "f_LOAD_OUT(n, parity_f,"));
}

TEST_CASE("f_LOAD_OUT in a fused fragment of the flavour writing only is refused (E_ACCESS_FORM): a storing pass overwrites the outgoing slots of the cell concurrently") {
    const Tree t;
    set_flavours(t, kRow, "flavours = [\"writing\"]");
    expect_form(assemble_tree(t), "flavours = [writing]");
}

TEST_CASE("f_LOAD_OUT in a fused fragment of the flavour lean only is refused (E_ACCESS_FORM)") {
    const Tree t;
    set_flavours(t, kRow, "flavours = [\"lean\"]");
    expect_form(assemble_tree(t), "flavours = [lean]");
}

TEST_CASE("f_LOAD_OUT in a fused fragment with no flavours key (all three flavours) is refused (E_ACCESS_FORM)") {
    const Tree t;
    set_flavours(t, kRow, "");
    expect_form(assemble_tree(t), "no flavours key");
}

TEST_CASE("f_LOAD_OUT in a fused fragment with flavours = [moments-only, writing] is refused (E_ACCESS_FORM): admitted only when EVERY flavour of the fragment is moments-only") {
    const Tree t;
    set_flavours(t, kRow, "flavours = [\"moments-only\", \"writing\"]");
    expect_form(assemble_tree(t), "flavours = [moments-only, writing]");
}

TEST_CASE("f_LOAD_OUT in a moments-only fragment with a parity argument other than parity_f is refused (E_ACCESS_FORM)") {
    const Tree t;
    replace_in(t, std::string("free_surface/") + kRow, "f_LOAD_OUT(n, parity_f, pout)", "f_LOAD_OUT(n, 0u, pout)");
    expect_form(assemble_tree(t), "parity argument 0u");
}

TEST_CASE("f_LOAD_OUT in a moments-only fragment with a cell argument other than n is refused (E_ACCESS_FORM)") {
    const Tree t;
    replace_in(t, std::string("free_surface/") + kRow, "f_LOAD_OUT(n, parity_f, pout)", "f_LOAD_OUT(nb_at(1, 0, 0), parity_f, pout)");
    expect_form(assemble_tree(t), "cell argument nb_at(1, 0, 0)");
}

TEST_CASE("in module-pass text f_LOAD_OUT stays a read of f:outgoing that must be declared: p0 without the declaration is refused as undeclared, with it (the shipped manifest) accepted") {
    {
        const Tree t;
        CHECK_MESSAGE(assemble_tree(t).accepted, "twin: the shipped manifest of p0 declares f:outgoing and is accepted");
    }
    const Tree t;
    std::string toml = t.read("free_surface/module.toml");
    const std::size_t at = toml.find("\"f:incoming\", \"f:outgoing\"");
    REQUIRE_MESSAGE(at != std::string::npos, "the manifest has no reads entry \"f:incoming\", \"f:outgoing\"");
    toml.replace(at, std::string("\"f:incoming\", \"f:outgoing\"").size(), "\"f:incoming\"");
    t.write("free_surface/module.toml", toml);
    const Outcome o = assemble_tree(t);
    REQUIRE_MESSAGE(!o.accepted, "p0 without the declaration of f:outgoing was accepted");
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK_MESSAGE((o.error->code() == md::ErrorCode::E_ACCESS_UNDECLARED), "code " << static_cast<int>(o.error->code()) << ": " << o.error->what());
}

namespace {

std::vector<std::string> squeezed_lines(const std::string& commentless) {
    std::vector<std::string> v;
    for (const std::string& l : lines_of(commentless)) {
        const std::string q = squeeze(l);
        if (!q.empty()) v.push_back(q);
    }
    return v;
}

bool word_in(const std::string& line, const char* w) { return std::regex_search(line, std::regex(std::string("\\b") + w + "\\b")); }

std::vector<std::string> p0_as_fragment(const std::string& p0_commentless) {
    std::vector<std::string> out;
    for (const std::string& raw : lines_of(p0_commentless)) {
        std::string l = squeeze(raw);
        if (l.empty()) continue;
        bool mass = squeeze(raw).find("FIELD_WRITE(mass") != std::string::npos;
        for (const char* w : {"pin", "sum_mex", "sum_ex", "phi_y", "fs_link_weight", "m_new"}) mass = mass || word_in(raw, w);
        if (mass) continue;
        if (l == "constfloatr=fs_recon_in(eq[k],eq[opp[k]],pout[k]);") {
            out.push_back("constintj=opp[k];");
            out.push_back("constfloatr=f_ROUND(fs_recon_in(eq[k],eq[j],pout[k]));");
            continue;
        }
        if (l == "if(P.sigma!=0.0f)kappa=FIELD_READ(surface_curvature,n);") {
            for (const char* c : {"if(P.sigma!=0.0f){", "floatphi[27];", "uintcand=0u;", "for(inti=0;i<27;i++){", "constindex_ty=nb_at(i%3-1,(i/3)%3-1,i/9-1);", "constuintkd=CELL_GROUP_AT(celltype,y,kind);",
                                  "if(kd==KIND_WALL){", "phi[i]=phi_n;", "}else{", "phi[i]=(kd==KIND_EQUILIBRIUM)?1.0f:FIELD_READ(fill_level,y);", "cand|=1u<<i;", "}", "}", "phi[13]=phi_n;", "kappa=fs_kappa(phi,cand);", "}"})
                out.push_back(c);
            continue;
        }
        const std::string from = "f_WRITE_IN(n,OPP[k],parity_f,r);";
        const std::size_t at = l.find(from);
        if (at != std::string::npos) l.replace(at, from.size(), "f.pop[j]=r;");
        out.push_back(l);
    }
    return out;
}

void compare_rows(const char* p0_file, const char* frag_file) {
    const std::vector<std::string> want = p0_as_fragment(strip_comments(file_text(p0_file)));
    const std::vector<std::string> have = squeezed_lines(strip_comments(file_text(frag_file)));
    REQUIRE_MESSAGE(!have.empty(), frag_file << " is empty or missing");
    const std::size_t m = std::min(want.size(), have.size());
    std::size_t first = m;
    for (std::size_t i = 0; i < m; ++i)
        if (want[i] != have[i]) {
            first = i;
            break;
        }
    CHECK_MESSAGE((first == m && want.size() == have.size()), frag_file << " against " << p0_file << " transformed: " << have.size() << " and " << want.size() << " lines, first difference at line " << first + 1 << ": fragment '"
                                                                  << (first < have.size() ? have[first] : std::string("(end)")) << "' against P0 '" << (first < want.size() ? want[first] : std::string("(end)")) << "'");
}

}

TEST_CASE("T4 the fragment text is the text of P0 under the documented transformation (mass lines removed, f_WRITE_IN replaced by f.pop[...] = f_ROUND(r)), row without force.static") { compare_rows("fs_p0.clh", "fs_recon_moments.clh"); }

TEST_CASE("T4 the same for the row with force.static") { compare_rows("fs_p0_static.clh", "fs_recon_moments_static.clh"); }

TEST_CASE("T4 negative control: the transformation is sensitive: a P0 text with one changed library argument does not equal the fragment, and no mass line survives") {
    std::string p0 = file_text("fs_p0.clh");
    const std::string from = "fs_u_rec(pout, frc, P.velocity_clamp, urec)";
    const std::size_t at = p0.find(from);
    REQUIRE(at != std::string::npos);
    p0.replace(at, from.size(), "fs_u_rec(pout, frc, 0.5f, urec)");
    CHECK(p0_as_fragment(strip_comments(p0)) != squeezed_lines(strip_comments(file_text("fs_recon_moments.clh"))));
    for (const std::string& l : p0_as_fragment(strip_comments(file_text("fs_p0.clh")))) {
        CHECK(l.find("sum_ex") == std::string::npos);
        CHECK(l.find("FIELD_WRITE") == std::string::npos);
        CHECK(l.find("f_WRITE_IN") == std::string::npos);
    }
}

TEST_CASE("T5 the program of a model whose text does not use f_ROUND contains no pop_f_rt and no f_ROUND; the program of the free-surface model contains the round-trip function exactly once") {
    const md::ProgramSource base = md::assemble(registry_with(), config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {}));
    CHECK_FALSE(has(base.text, "pop_f_rt"));
    CHECK_FALSE(has(base.text, "f_ROUND"));
    const md::ProgramSource& fs = program();
    CHECK_MESSAGE(count_of(fs.text, "float pop_f_rt(") == 1, "definitions of pop_f_rt: " << count_of(fs.text, "float pop_f_rt("));
    CHECK_MESSAGE(count_of(fs.text, "#define f_ROUND(") == 1, "definitions of the macro f_ROUND: " << count_of(fs.text, "#define f_ROUND("));
    CHECK(has(kernel_text(fs, "fused_main_moments"), "f_ROUND("));
    CHECK_FALSE(has(kernel_text(fs, "fused_main_lean"), "f_ROUND("));
    CHECK_FALSE(has(kernel_text(fs, "fused_main_writing"), "f_ROUND("));
    CHECK(has(fs.text, "float pop_f_rt(const float v) { return v; }"));
    md::ModelConfig c16 = fs_config(kThree);
    c16.storage["f"] = md::Elem::f16c;
    const Outcome o = assemble_reg(real_registry(), c16);
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    CHECK(has(o.ps.text, "turbolbm_f16c_dec(turbolbm_f16c_enc("));
    CHECK_MESSAGE(count_of(o.ps.text, "float pop_f_rt(") == 1, "f16c program");
}
