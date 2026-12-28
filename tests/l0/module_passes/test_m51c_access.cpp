#include "m51c_support.hpp"

using namespace turbolbm_m51c;

namespace {

Src gather_with(const std::string& extra) {
    Src s = load("m51c_gather");
    s.set("gather.clh", s.text_of("gather.clh") + extra);
    return s;
}

Outcome run(const Src& s, const std::string& module) { return assemble_with_mocks({s}, {module}); }

void check_code_in(const Outcome& o, std::initializer_list<md::ErrorCode> codes, const std::string& module, const std::string& file, std::uint32_t line) {
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    bool ok = false;
    for (const md::ErrorCode c : codes) ok = ok || o.error->code() == c;
    CHECK_MESSAGE(ok, "code " << static_cast<int>(o.error->code()) << ": " << o.error->what());
    CHECK(o.error->requirement() == "ARCH-42");
    CHECK(o.error->module() == module);
    CHECK(has(o.error->what(), "[ARCH-42] " + module + " ("));
    CHECK(has(o.error->pos().file, file));
    CHECK(o.error->pos().line == line);
}

}

TEST_CASE("pass text: the base mock modules are accepted (twin of every refusal below)") {
    for (const char* mod : {"m51c_gather", "m51c_lib", "m51c_pops", "m51c_cell"}) {
        INFO(mod);
        const Src s = load(mod);
        const std::string name = std::string("m51c.") + (std::string(mod) == "m51c_gather" ? "gather" : std::string(mod) == "m51c_lib" ? "lib" : std::string(mod) == "m51c_pops" ? "pops" : "cell");
        const Outcome o = run(s, name);
        CHECK_MESSAGE(o.accepted, what_of(o));
    }
}

TEST_CASE("pass text: an undeclared field read is refused naming module, file and line") {
    const Outcome o = run(gather_with("acc += FIELD_READ(a, n);\n"), "m51c.gather");
    check_refused(o, md::ErrorCode::E_ACCESS_UNDECLARED, "m51c.gather", "gather.clh", 8);
    CHECK(o.error->requirement() == "ARCH-42");
    CHECK(has(what_of(o), "a"));

    SUBCASE("twin: declared under reads, accepted") {
        Src s = gather_with("acc += FIELD_READ(a, n);\n");
        s.sub("reads  = [\"s\", \"P.scale\"]", "reads  = [\"s\", \"a\", \"P.scale\"]");
        CHECK(run(s, "m51c.gather").accepted);
    }
    SUBCASE("a mention in a comment or in a string literal is not an access") {
        CHECK(run(gather_with("// FIELD_READ(a, n)\n/* FIELD_WRITE(a, n, 0.0f) */\n"), "m51c.gather").accepted);
    }
}

TEST_CASE("pass text: an undeclared field write, and a write to a name declared only under reads, are refused") {
    SUBCASE("a field that is not declared") {
        check_refused(run(gather_with("FIELD_WRITE(a, n, 0.0f);\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_UNDECLARED, "m51c.gather", "gather.clh", 8);
    }
    SUBCASE("a field declared only under reads") {
        check_refused(run(gather_with("FIELD_WRITE(s, n, 0.0f);\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_READONLY, "m51c.gather", "gather.clh", 8);
    }
    SUBCASE("twin: declared under writes, accepted") {
        Src s = gather_with("FIELD_WRITE(a, n, 0.0f);\n");
        s.sub("writes = [\"b\"]", "writes = [\"b\", \"a\"]");
        CHECK(run(s, "m51c.gather").accepted);
    }
}

TEST_CASE("pass text: a parameter of the module that the pass does not declare is refused") {
    check_refused(run(gather_with("acc += P.shift;\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_UNDECLARED, "m51c.gather", "gather.clh", 8);

    SUBCASE("twin: declared, accepted") {
        Src s = gather_with("acc += P.shift;\n");
        s.sub("reads  = [\"s\", \"P.scale\"]", "reads  = [\"s\", \"P.scale\", \"P.shift\"]");
        CHECK(run(s, "m51c.gather").accepted);
    }
}

TEST_CASE("pass text: the cell-type word read through CELL_GROUP is a read of the part, declared or refused") {
    check_refused(run(gather_with("uint kk = CELL_GROUP(celltype, kind);\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_UNDECLARED, "m51c.gather", "gather.clh", 8);
    Src s = gather_with("uint kk = CELL_GROUP(celltype, kind);\n");
    s.sub("reads  = [\"s\", \"P.scale\"]", "reads  = [\"s\", \"P.scale\", \"celltype:kind\"]");
    CHECK(run(s, "m51c.gather").accepted);
}

TEST_CASE("pass text: a name that is declared but absent from the text is refused at its manifest line") {
    Src s = load("m51c_gather");
    s.set("gather.clh", "float acc = 0.0f;\nacc += FIELD_READ(s, nb_at(1, 0, 0));\nacc += FIELD_READ(s, nb_at(-1, 0, 0));\nacc += FIELD_READ(s, nb_at(2, 0, 0));\nacc += FIELD_READ(s, nb_at(0, -2, 0));\nacc += FIELD_READ(s, nb_at(0, 0, 1));\nFIELD_WRITE(b, n, acc);\n");
    const Outcome o = run(s, "m51c.gather");
    check_refused(o, md::ErrorCode::E_ACCESS_UNUSED, "m51c.gather", "module.toml", line_of(s.toml, "reads  = [\"s\", \"P.scale\"]"));
    CHECK(o.error->requirement() == "ARCH-42");
    CHECK(has(what_of(o), "P.scale"));
}

TEST_CASE("pass text: a write to a neighbour cell is refused") {
    Src s = load("m51c_gather");
    s.set("gather.clh", "float acc = 0.0f;\nacc += FIELD_READ(s, nb_at(1, 0, 0));\nacc += FIELD_READ(s, nb_at(-1, 0, 0));\nacc += FIELD_READ(s, nb_at(2, 0, 0));\nacc += FIELD_READ(s, nb_at(0, -2, 0));\nacc += FIELD_READ(s, nb_at(0, 0, 1));\nFIELD_WRITE(b, nb_at(1, 0, 0), acc * P.scale);\n");
    const Outcome o = run(s, "m51c.gather");
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == md::ErrorCode::E_ACCESS_FORM));
    CHECK((o.error->requirement() == "ARCH-21" || o.error->requirement() == "ARCH-32"));
    CHECK(o.error->module() == "m51c.gather");
    CHECK(has(o.error->pos().file, "gather.clh"));
    CHECK(o.error->pos().line == 7);
    CHECK(has(what_of(o), "own cell"));

    SUBCASE("twin: the same write at the own cell n is accepted") {
        s.set("gather.clh", "float acc = 0.0f;\nacc += FIELD_READ(s, nb_at(1, 0, 0));\nacc += FIELD_READ(s, nb_at(-1, 0, 0));\nacc += FIELD_READ(s, nb_at(2, 0, 0));\nacc += FIELD_READ(s, nb_at(0, -2, 0));\nacc += FIELD_READ(s, nb_at(0, 0, 1));\nFIELD_WRITE(b, n, acc * P.scale);\n");
        CHECK(run(s, "m51c.gather").accepted);
    }
}

TEST_CASE("pass text: a macro definition, an include, a pragma and the address of a local are refused") {
    SUBCASE("#define") { check_refused(run(gather_with("#define M51C_K 1\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_FORM, "m51c.gather", "gather.clh", 8); }
    SUBCASE("#include") { check_refused(run(gather_with("#include \"x.h\"\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_FORM, "m51c.gather", "gather.clh", 8); }
    SUBCASE("#pragma") { check_refused(run(gather_with("#pragma unroll\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_FORM, "m51c.gather", "gather.clh", 8); }
    SUBCASE("address of a local") { check_refused(run(gather_with("float* q = &acc;\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_FORM, "m51c.gather", "gather.clh", 8); }
}

TEST_CASE("pass text: the population macros are accesses; the same pass declared without f:incoming under writes is refused") {
    SUBCASE("twin: declared as in the module, accepted") { CHECK(run(load("m51c_pops"), "m51c.pops").accepted); }
    SUBCASE("f_WRITE_IN without f:incoming under writes") {
        Src s = load("m51c_pops");
        s.sub("writes = [\"f:incoming\"]\n", "");
        const Outcome o = run(s, "m51c.pops");
        check_code_in(o, {md::ErrorCode::E_ACCESS_UNDECLARED, md::ErrorCode::E_ACCESS_READONLY}, "m51c.pops", "pre.clh", 3);
    }
    SUBCASE("f_STORE_OUT without f:outgoing under writes") {
        Src s = load("m51c_pops");
        s.sub("writes = [\"f:outgoing\"]\n", "");
        const Outcome o = run(s, "m51c.pops");
        check_code_in(o, {md::ErrorCode::E_ACCESS_UNDECLARED, md::ErrorCode::E_ACCESS_READONLY}, "m51c.pops", "post.clh", 4);
    }
    SUBCASE("f_LOAD_IN and f_WRITE_IN without any declaration of f:incoming") {
        Src s = load("m51c_pops");
        s.sub("reads  = [\"f:incoming\"]\nwrites = [\"f:incoming\"]\n", "");
        const Outcome o = run(s, "m51c.pops");
        REQUIRE_FALSE(o.accepted);
        REQUIRE(o.error.has_value());
        CHECK((o.error->code() == md::ErrorCode::E_ACCESS_UNDECLARED));
        CHECK(o.error->requirement() == "ARCH-42");
        CHECK(has(o.error->pos().file, "pre.clh"));
        CHECK((o.error->pos().line == 2 || o.error->pos().line == 3));
    }
    SUBCASE("f:incoming declared under writes, but no f_WRITE_IN in the text: declared and absent") {
        Src s = load("m51c_pops");
        s.set("pre.clh", "float pin[19];\nf_LOAD_IN(n, parity_f, pin);\nfloat z = pin[1];\n");
        const Outcome o = run(s, "m51c.pops");
        check_refused(o, md::ErrorCode::E_ACCESS_UNUSED, "m51c.pops", "module.toml", line_of(s.toml, "writes = [\"f:incoming\"]"));
    }
}

TEST_CASE("pass text with CELL_SET: the write of celltype:mark is accepted with a read of celltype:phase at neighbours and refused with a read of celltype:mark at neighbours") {
    SUBCASE("accepted: the mock module") { CHECK(run(load("m51c_cell"), "m51c.cell").accepted); }
    SUBCASE("CELL_SET without the declaration of the write: refused") {
        Src s = load("m51c_cell");
        s.sub("writes = [\"celltype:mark\"]\n", "");
        const Outcome o = run(s, "m51c.cell");
        check_code_in(o, {md::ErrorCode::E_ACCESS_UNDECLARED}, "m51c.cell", "mark.clh", 5);
    }
    SUBCASE("a neighbour read of the group that the pass writes: E_RACE") {
        Src s = load("m51c_cell");
        s.sub("reads  = [\"celltype:phase\"]", "reads  = [\"celltype:mark\"]");
        s.sub("part  = \"phase\"", "part  = \"mark\"");
        std::string t = s.text_of("mark.clh");
        for (std::size_t p = t.find("phase) == PHASE_G"); p != std::string::npos; p = t.find("phase) == PHASE_G")) t.replace(p, 17, "mark) == MARK_UP");
        s.set("mark.clh", t);
        const Outcome o = run(s, "m51c.cell");
        REQUIRE_FALSE(o.accepted);
        REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
        CHECK((o.error->code() == md::ErrorCode::E_RACE));
        CHECK(o.error->requirement() == "ARCH-32");
        CHECK(o.error->module() == "m51c.cell");
        CHECK(has(what_of(o), "celltype:mark"));
    }
}

TEST_CASE("pass text: nb[k] is not a form of a pass; declaring nb is refused (use nb_at)") {
    Src s = gather_with("acc += FIELD_READ(s, nb[1]);\n");
    s.sub("reads  = [\"s\", \"P.scale\"]", "reads  = [\"s\", \"P.scale\", \"nb\"]");
    const Outcome o = run(s, "m51c.gather");
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == md::ErrorCode::E_ACCESS_FORM));
    CHECK(o.error->requirement() == "ARCH-42");
    CHECK(o.error->module() == "m51c.gather");
    CHECK(has(what_of(o), "nb"));
}

TEST_CASE("pass text: a unary & in an argument is refused") {
    check_refused(run(gather_with("acc += FIELD_READ(s, n) + *(&acc);\n"), "m51c.gather"), md::ErrorCode::E_ACCESS_FORM, "m51c.gather", "gather.clh", 8);
}
