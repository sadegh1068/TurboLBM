#include "m51c_support.hpp"

using namespace turbolbm_m51c;

namespace {

Src gather_with(const std::string& extra) {
    Src s = load("m51c_gather");
    s.set("gather.clh", s.text_of("gather.clh") + extra);
    return s;
}
Outcome run(const Src& s, const std::string& module) { return assemble_with_mocks({s}, {module}); }
Outcome run_tolerant(const Src& s, const std::string& module) {
    try {
        return run(s, module);
    } catch (const md::AssemblyError& e) {
        Outcome o;
        o.error = e;
        return o;
    }
}

void check_race(const Outcome& r) {
    CHECK_FALSE(r.accepted);
    CHECK_MESSAGE(r.error.has_value(), "not an AssemblyError: " << r.other);
    if (!r.error) return;
    CHECK((r.error->code() == md::ErrorCode::E_RACE));
    CHECK(r.error->requirement() == "ARCH-32");
    CHECK(r.error->module() == "m51c.pops");
}

void refused_form(const Outcome& o, const std::string& module, const std::string& file, std::uint32_t line) {
    check_refused(o, md::ErrorCode::E_ACCESS_FORM, module, file, line);
}

Src lib_with(const std::string& text) {
    Src s = load("m51c_lib");
    s.set("mix.clh", "// m51c.lib library with a form of the fix round\n" + text);
    return s;
}

}

TEST_CASE("F1 the cell argument of a population macro must be the plain identifier n") {
    CHECK(run(load("m51c_pops"), "m51c.pops").accepted);
    for (const char* cell : {"nb_at(1, 0, 0)", "n + 1u", "(n)", "xyz"}) {
        INFO(cell);
        const std::string c = cell;
        {
            Src s = load("m51c_pops");
            s.set("pre.clh", "// pre\nfloat pin[19];\nf_LOAD_IN(n, parity_f, pin);\nf_WRITE_IN(" + c + ", 1, parity_f, 0.0f);\n");
            refused_form(run(s, "m51c.pops"), "m51c.pops", "pre.clh", 4);
        }
        {
            Src s = load("m51c_pops");
            s.set("pre.clh", "// pre\nfloat pin[19];\nf_LOAD_IN(" + c + ", parity_f, pin);\nf_WRITE_IN(n, 1, parity_f, pin[1]);\n");
            refused_form(run(s, "m51c.pops"), "m51c.pops", "pre.clh", 3);
        }
        {
            Src s = load("m51c_pops");
            s.set("post.clh", "// post\nfloat p[19];\nf_LOAD_OUT(" + c + ", parity_f, p);\np[1] = p[1] + 0.25f;\nf_STORE_OUT(n, parity_f, p);\n");
            refused_form(run(s, "m51c.pops"), "m51c.pops", "post.clh", 3);
        }
        {
            Src s = load("m51c_pops");
            s.set("post.clh", "// post\nfloat p[19];\nf_LOAD_OUT(n, parity_f, p);\np[1] = p[1] + 0.25f;\nf_STORE_OUT(" + c + ", parity_f, p);\n");
            refused_form(run(s, "m51c.pops"), "m51c.pops", "post.clh", 5);
        }
    }
}

TEST_CASE("F2 pass text: the generated names of the framework are unreachable") {
    const std::vector<std::string> forms = {
        "FW_b(nb_at(1, 0, 0), acc);\n",
        "fld_b_st(fld_b, (ulong)n, acc);\n",
        "acc += fld_s_ld(fld_s, (ulong)n);\n",
        "acc += FR_s(n);\n",
        "acc += FRC_s(n, 0);\n",
        "FWC_b(n, 0, acc);\n",
        "acc += pop_f_ld(pop_f, (ulong)n);\n",
        "f_load_in(n, xyz, parity_f, pop_f, pin);\n",
        "f_store_out(n, xyz, parity_f, pop_f, fld_celltype, pin);\n",
        "f_write_in(n, xyz, 1, parity_f, acc, pop_f);\n",
    };
    for (const std::string& f : forms) {
        INFO(f);
        refused_form(run(gather_with(f), "m51c.gather"), "m51c.gather", "gather.clh", 8);
    }
    SUBCASE("twin: an identifier that merely contains such a prefix inside a longer word, and the declared macros, are accepted") {
        CHECK(run(gather_with("float my_fld_x = acc;\nFIELD_WRITE(b, n, my_fld_x * P.scale);\n"), "m51c.gather").accepted);
    }
}

TEST_CASE("F2 library text: #undef, a #define of a framework name, token pasting, generated names and global pointers are refused") {
    const std::vector<std::pair<const char*, std::string>> forms = {
        {"#undef of anything", "#undef M51C_UNUSED\n"},
        {"#undef of a framework macro", "#undef FIELD_READ\n"},
        {"#define FW_b", "#define FW_b(c, v) (v)\n"},
        {"#define FIELD_WRITE", "#define FIELD_WRITE(a, b, c) (c)\n"},
        {"#define CELL_SET", "#define CELL_SET(a, b, c) (c)\n"},
        {"token pasting", "#define M51C_PASTE(a, b) a##b\n"},
        {"fld_ identifier", "static inline float m51c_bad(float x) { return x + fld_a_ld(fld_a, (ulong)0); }\n"},
        {"FR_ identifier", "static inline float m51c_bad(float x) { return x + FR_a(0); }\n"},
        {"FW_ identifier", "static inline void m51c_bad(float x) { FW_c(0, x); }\n"},
        {"FRC_ identifier", "static inline float m51c_bad(float x) { return x + FRC_a(0, 0); }\n"},
        {"FWC_ identifier", "static inline void m51c_bad(float x) { FWC_c(0, 0, x); }\n"},
        {"pop_ identifier", "static inline float m51c_bad(float x) { return x + pop_f_ld(pop_f, (ulong)0); }\n"},
        {"<s>_load helper", "static inline void m51c_bad(float x) { f_load_in(0, 0, 0u, 0, 0); }\n"},
        {"<s>_store helper", "static inline void m51c_bad(float x) { f_store_out(0, 0, 0u, 0, 0, 0); }\n"},
        {"<s>_write helper", "static inline void m51c_bad(float x) { f_write_in(0, 0, 1, 0u, x, 0); }\n"},
        {"global pointer parameter", "static inline float m51c_bad(global float* p) { return p[0]; }\n"},
        {"__global pointer parameter", "static inline float m51c_bad(__global float* p) { return p[0]; }\n"},
        {"const global pointer parameter", "static inline float m51c_bad(const global float *p) { return p[0]; }\n"},
        {"GLOBAL pointer parameter", "static inline float m51c_bad(const GLOBAL float* restrict p) { return p[0]; }\n"},
    };
    for (const auto& [name, text] : forms) {
        INFO(name);
        refused_form(assemble_with_mocks({lib_with(text)}, {"m51c.lib"}), "m51c.lib", "mix.clh", 2);
    }
}

TEST_CASE("F2 library text: the generated names are refused in a library of a model with a pass too, and the positive controls pass") {
    SUBCASE("the mock library of the package") { CHECK(run(load("m51c_lib"), "m51c.lib").accepted); }
    SUBCASE("modules/free_surface/fs_plic.clh as a library, unchanged") {
        const std::string text = read_text_file(std::string(TURBOLBM_SOURCE_DIR) + "/modules/free_surface/fs_plic.clh");
        Src s;
        s.toml = "[module]\nname = \"m51c.plic\"\n\n[[library]]\nfile = \"fs_plic.clh\"\n";
        s.files = {{"fs_plic.clh", text}};
        const Outcome o = assemble_with_mocks({s}, {"m51c.plic"});
        CHECK_MESSAGE(o.accepted, what_of(o));
    }
    SUBCASE("a plain function with a by-value and a private pointer parameter is accepted") {
        CHECK(assemble_with_mocks({lib_with("static inline float m51c_ok(float* p, float x) { return p[0] + x; }\n")}, {"m51c.lib"}).accepted);
    }
}

TEST_CASE("F4 a pass that writes <s>:incoming and reads <s>:outgoing in one launch is a race unless order_independent") {
    Src s = load("m51c_pops");
    s.set("pre.clh", "// pre with load_out\nfloat pin[19];\nfloat pout[19];\nf_LOAD_IN(n, parity_f, pin);\nf_LOAD_OUT(n, parity_f, pout);\nf_WRITE_IN(n, 1, parity_f, pin[1] + 0.5f * pout[2]);\n");
    s.sub("reads  = [\"f:incoming\"]", "reads  = [\"f:incoming\", \"f:outgoing\"]");
    const Outcome o = run(s, "m51c.pops");
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == md::ErrorCode::E_RACE));
    CHECK(o.error->requirement() == "ARCH-32");
    CHECK(o.error->module() == "m51c.pops");
    CHECK(has(what_of(o), "pre"));

    SUBCASE("twin: declared order_independent, accepted") {
        s.sub("file   = \"pre.clh\"\n", "file   = \"pre.clh\"\norder_independent = true\n");
        CHECK(run(s, "m51c.pops").accepted);
    }
    SUBCASE("twin: the mock pre pass of the package (loads and writes incoming only) is accepted") { CHECK(run(load("m51c_pops"), "m51c.pops").accepted); }
    SUBCASE("twin: reading outgoing without writing incoming (the pass post) is accepted") {
        Src p = load("m51c_pops");
        CHECK(run(p, "m51c.pops").accepted);
    }

    const std::string key_line = "file   = \"pre.clh\"\n";
    SUBCASE("twin: write_in_from a class disjoint from the domain is accepted") {
        s.sub(key_line, key_line + "write_in_from = \"kind:wall\"\n");
        const Outcome a = run_tolerant(s, "m51c.pops");
        CHECK_MESSAGE(a.accepted, what_of(a));
    }
    SUBCASE("write_in_from a class that overlaps the domain is refused (E_RACE)") {
        s.sub(key_line, key_line + "write_in_from = \"kind:fluid | kind:wall\"\n");
        const Outcome r = run_tolerant(s, "m51c.pops");
        check_race(r);
    }
    SUBCASE("the spelling f without a part on the read side counts as both views: refused without the key (E_RACE)") {
        s.sub("reads  = [\"f:incoming\", \"f:outgoing\"]", "reads  = [\"f\"]");
        const Outcome r = run_tolerant(s, "m51c.pops");
        check_race(r);
        SUBCASE("twin: with write_in_from a disjoint class it is accepted") {
            s.sub(key_line, key_line + "write_in_from = \"kind:wall\"\n");
            const Outcome a = run_tolerant(s, "m51c.pops");
            CHECK_MESSAGE(a.accepted, what_of(a));
        }
    }
    SUBCASE("a pass that writes f:outgoing and reads f:incoming is refused unless order_independent") {
        Src w = load("m51c_pops");
        w.set("pre.clh", "// pre storing outgoing after load_in\nfloat pin[19];\nf_LOAD_IN(n, parity_f, pin);\nf_STORE_OUT(n, parity_f, pin);\n");
        w.sub("writes = [\"f:incoming\"]", "writes = [\"f:outgoing\"]");
        const Outcome r = run_tolerant(w, "m51c.pops");
        check_race(r);
        SUBCASE("twin: declared order_independent, accepted") {
            w.sub(key_line, key_line + "order_independent = true\n");
            const Outcome a = run_tolerant(w, "m51c.pops");
            CHECK_MESSAGE(a.accepted, what_of(a));
        }
    }
    const auto reverse_f = [&]() {
        Src w = load("m51c_pops");
        w.set("pre.clh", "// pre storing outgoing after load_in, spelled f without a part\nfloat pin[19];\nf_LOAD_IN(n, parity_f, pin);\nf_STORE_OUT(n, parity_f, pin);\n");
        w.sub("reads  = [\"f:incoming\"]", "reads  = [\"f\"]");
        w.sub("writes = [\"f:incoming\"]", "writes = [\"f\"]");
        return w;
    };
    SUBCASE("the reverse pass spelled writes = f, reads = f (no part) without the key: a race (E_RACE), the spelling counts as both views") {
        Src w = reverse_f();
        check_race(run_tolerant(w, "m51c.pops"));
        SUBCASE("twin: declared order_independent, accepted") {
            w.sub(key_line, key_line + "order_independent = true\n");
            const Outcome a = run_tolerant(w, "m51c.pops");
            CHECK_MESSAGE(a.accepted, what_of(a));
        }
    }
    SUBCASE("the reverse pass spelled f without a part with write_in_from = kind:wall and without order_independent is refused") {
        Src w = reverse_f();
        w.sub(key_line, key_line + "write_in_from = \"kind:wall\"\n");
        const Outcome r = run_tolerant(w, "m51c.pops");
        CHECK_FALSE(r.accepted);
        CHECK_MESSAGE(r.error.has_value(), "not an AssemblyError: " << r.other);
    }
    SUBCASE("write_in_from on a pass whose write is spelled f without a part is a manifest error (E_MANIFEST) that names the key, even where no race is left") {
        Src w = reverse_f();
        w.sub(key_line, key_line + "order_independent = true\nwrite_in_from = \"kind:wall\"\n");
        const Outcome r = run_tolerant(w, "m51c.pops");
        CHECK_FALSE(r.accepted);
        CHECK_MESSAGE(r.error.has_value(), "not an AssemblyError: " << r.other);
        if (r.error) CHECK((r.error->code() == md::ErrorCode::E_MANIFEST));
        CHECK(has(what_of(r), "write_in_from"));
    }
    SUBCASE("write_in_from disjoint from the domain, but the pass writes a cell-type group the class names: refused (E_RACE)") {
        s.toml += "\n[[celltype]]\nname   = \"mark\"\nwidth  = 2\nvalues = [\"none\", \"up\", \"down\", \"new\"]\n";
        s.sub(key_line, key_line + "write_in_from = \"kind:wall & mark:new\"\n");
        s.sub("writes = [\"f:incoming\"]", "writes = [\"f:incoming\", \"celltype:mark\"]");
        s.set("pre.clh", s.text_of("pre.clh") + "CELL_SET(celltype_out, mark, MARK_UP);\n");
        const Outcome r = run_tolerant(s, "m51c.pops");
        check_race(r);
    }
    SUBCASE("write_in_from on a pass that does not write f:incoming is a manifest error (E_MANIFEST) that names the key") {
        Src p = load("m51c_pops");
        p.sub("file   = \"post.clh\"\n", "file   = \"post.clh\"\nwrite_in_from = \"kind:wall\"\n");
        const Outcome r = run_tolerant(p, "m51c.pops");
        CHECK_FALSE(r.accepted);
        REQUIRE_MESSAGE(r.error.has_value(), "not an AssemblyError: " << r.other);
        CHECK((r.error->code() == md::ErrorCode::E_MANIFEST));
        CHECK(has(what_of(r), "write_in_from"));
    }
}

TEST_CASE("the race check looks at the selected pass rows only: two rows of one name with opposite `when`") {
    const auto two_rows = [](const std::string& racy_when, const std::string& plain_when) {
        Src s = load("m51c_pops");
        s.set("pre_racy.clh", "// racy row: loads outgoing and writes incoming\nfloat pin[19];\nfloat pout[19];\nf_LOAD_IN(n, parity_f, pin);\nf_LOAD_OUT(n, parity_f, pout);\nf_WRITE_IN(n, 1, parity_f, pin[1] + 0.5f * pout[2]);\n");
        s.sub("[[pass]]\nname   = \"pre\"\n", "[[pass]]\nname   = \"pre\"\nwhen   = \"" + plain_when + "\"\n");
        s.toml += "\n[[pass]]\nname   = \"pre\"\nwhen   = \"" + racy_when + "\"\ndomain = \"cells(kind:fluid)\"\nfile   = \"pre_racy.clh\"\nreads  = [\"f:incoming\", \"f:outgoing\"]\nwrites = [\"f:incoming\"]\nphase  = [\"step\"]\nbefore = [\"fused\"]\n";
        return s;
    };
    SUBCASE("only the unselected row is racy: the model assembles") {
        const Outcome o = run_tolerant(two_rows("!m51c.pops", "m51c.pops"), "m51c.pops");
        CHECK_MESSAGE(o.accepted, what_of(o));
    }
    SUBCASE("twin: the racy row is the selected one: refused (E_RACE)") {
        const Outcome o = run_tolerant(two_rows("m51c.pops", "!m51c.pops"), "m51c.pops");
        check_race(o);
    }
}

TEST_CASE("F5 a return in pass text that uses CELL_SET is refused; in a pass without CELL_SET it stays allowed") {
    Src c = load("m51c_cell");
    std::string t = c.text_of("mark.clh");
    const std::size_t at = t.find("CELL_SET(");
    REQUIRE(at != std::string::npos);
    t.insert(at, "if (cnt > 5u) return;\n");
    c.set("mark.clh", t);
    refused_form(run(c, "m51c.cell"), "m51c.cell", "mark.clh", 5);

    SUBCASE("twin: the same pass without the return is accepted") { CHECK(run(load("m51c_cell"), "m51c.cell").accepted); }
    SUBCASE("a return in a pass without CELL_SET") { CHECK(run(gather_with("if (acc < 0.0f) return;\n"), "m51c.gather").accepted); }
}
