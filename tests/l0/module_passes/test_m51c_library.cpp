#include "m51c_support.hpp"

using namespace turbolbm_m51c;

namespace {

std::size_t pos_of(const std::string& hay, const std::string& needle) { return hay.find(needle); }

Src lib_only(const std::string& name, const std::string& text) {
    Src s;
    s.toml = "[module]\nname = \"" + name + "\"\n\n[[library]]\nfile = \"lib.clh\"\n";
    s.files = {{"lib.clh", text}};
    return s;
}

}

TEST_CASE("library: emitted once per program, before the first kernel and before its first user, with a fragment, a pass and two flavours using it") {
    const Outcome o = assemble_with_mocks({load("m51c_lib")}, {"m51c.lib"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const std::string& t = o.ps.text;
    const std::string def = "static inline float m51c_mix(float x, float y)";
    REQUIRE(count_of(t, def) == 1);
    const std::size_t d = pos_of(t, def);
    const std::size_t first_kernel = pos_of(t, "KERNEL void ");
    REQUIRE(first_kernel != std::string::npos);
    CHECK(d < first_kernel);
    CHECK(d < pos_of(t, "m51c_mix(FIELD_READ(a, n), 1.0f)"));
    CHECK(d < pos_of(t, "m51c_mix(acc, 3.0f)"));
    CHECK(has(kernel_text(o.ps, "fused_main_lean"), "m51c_mix(FIELD_READ(a, n), 1.0f)"));
    CHECK(has(kernel_text(o.ps, "fused_main_writing"), "m51c_mix(FIELD_READ(a, n), 1.0f)"));
    CHECK(has(kernel_text(o.ps, "mp_m51c_lib_lgather"), "m51c_mix(acc, 3.0f)"));
    CHECK_FALSE(has(kernel_text(o.ps, "fused_main_lean"), def));
    CHECK_FALSE(has(kernel_text(o.ps, "mp_m51c_lib_lgather"), def));
    CHECK(count_of(t, "m51c_mix(float") == 1);
}

TEST_CASE("library: after the generated helpers (the accessors and the streaming functions precede it)") {
    const Outcome o = assemble_with_mocks({load("m51c_lib")}, {"m51c.lib"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const std::string& t = o.ps.text;
    const std::size_t d = pos_of(t, "static inline float m51c_mix(");
    REQUIRE(d != std::string::npos);
    for (const char* helper : {"fld_celltype_ld", "f_is_updated"}) {
        INFO(helper);
        const std::size_t h = pos_of(t, helper);
        REQUIRE(h != std::string::npos);
        CHECK(h < d);
    }
}

TEST_CASE("library text is line-mapped: module, library file and line in it") {
    const Outcome o = assemble_with_mocks({load("m51c_lib")}, {"m51c.lib"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const Src s = load("m51c_lib");
    const std::uint32_t in_file = line_of(s.text_of("mix.clh"), "static inline float m51c_mix");
    const std::uint32_t in_program = line_of(o.ps.text, "static inline float m51c_mix");
    REQUIRE(in_file == 1);
    REQUIRE(in_program > 0);
    const auto at = o.ps.lines.lookup(in_program);
    REQUIRE(at.has_value());
    CHECK(at->first.module == "m51c.lib");
    CHECK(has(at->first.file, "mix.clh"));
    CHECK(at->second == in_file);
}

TEST_CASE("library: a module that is registered but not enabled contributes no library text") {
    const Outcome o = assemble_with_mocks({load("m51c_lib")}, {});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    CHECK_FALSE(has(o.ps.text, "m51c_mix"));
    CHECK_FALSE(has(o.ps.text, "m51c"));
}

TEST_CASE("library: the libraries of two enabled modules are emitted in the order of the enabled modules, so that the second may call the first") {
    const Src a = lib_only("m51c.liba", "static inline float m51c_la(float x) { return x + 1.0f; }\n");
    const Src b = lib_only("m51c.libb", "static inline float m51c_lb(float x) { return m51c_la(x) * 2.0f; }\n");
    SUBCASE("a then b") {
        const Outcome o = assemble_with_mocks({a, b}, {"m51c.liba", "m51c.libb"});
        REQUIRE_MESSAGE(o.accepted, what_of(o));
        CHECK(pos_of(o.ps.text, "static inline float m51c_la(") < pos_of(o.ps.text, "static inline float m51c_lb("));
        CHECK(count_of(o.ps.text, "static inline float m51c_la(") == 1);
        CHECK(count_of(o.ps.text, "static inline float m51c_lb(") == 1);
        CHECK(pos_of(o.ps.text, "static inline float m51c_lb(") < pos_of(o.ps.text, "KERNEL void "));
    }
    SUBCASE("negative control: the order of enabling is the order of the text (b then a gives the reverse)") {
        const Outcome o = assemble_with_mocks({a, b}, {"m51c.libb", "m51c.liba"});
        REQUIRE_MESSAGE(o.accepted, what_of(o));
        CHECK(pos_of(o.ps.text, "static inline float m51c_lb(") < pos_of(o.ps.text, "static inline float m51c_la("));
    }
    SUBCASE("only the enabled one of two registered libraries is emitted") {
        const Outcome o = assemble_with_mocks({a, b}, {"m51c.liba"});
        REQUIRE_MESSAGE(o.accepted, what_of(o));
        CHECK(has(o.ps.text, "m51c_la("));
        CHECK_FALSE(has(o.ps.text, "m51c_lb"));
    }
}

TEST_CASE("a library may contain no reserved form: each form is refused naming the module, the library file and the line") {
    const std::vector<std::pair<const char*, const char*>> forms = {
        {"FIELD_READ", "static inline float m51c_bad(float x) { return x + FIELD_READ(a, n); }\n"},
        {"FIELD_WRITE", "static inline void m51c_bad(float x) { FIELD_WRITE(c, n, x); }\n"},
        {"nb[]", "static inline float m51c_bad(float x) { return x + (float)nb[1]; }\n"},
        {"celltype", "static inline uint m51c_bad(uint x) { return x + (uint)celltype; }\n"},
        {"celltype_out", "static inline void m51c_bad(uint x) { celltype_out = x; }\n"},
        {"CELL_GROUP", "static inline uint m51c_bad(uint x) { return x + CELL_GROUP(celltype, kind); }\n"},
        {"P.name", "static inline float m51c_bad(float x) { return x + P.scale; }\n"},
        {"population local", "static inline float m51c_bad(float x) { return x + f.rho; }\n"},
    };
    for (const auto& [name, text] : forms) {
        INFO(name);
        Src s = load("m51c_lib");
        s.set("mix.clh", std::string("// m51c.lib library with a reserved form\n") + text);
        const Outcome o = assemble_with_mocks({s}, {"m51c.lib"});
        check_refused(o, md::ErrorCode::E_ACCESS_FORM, "m51c.lib", "mix.clh", 2);
        CHECK(o.error->requirement() == "ARCH-42");
    }

    SUBCASE("twin: a function of its arguments (the same shape without the reserved form) is accepted") {
        Src s = load("m51c_lib");
        s.set("mix.clh", "// m51c.lib library\nstatic inline float m51c_mix(float x, float y) { return x * 2.0f + y; }\n");
        CHECK(assemble_with_mocks({s}, {"m51c.lib"}).accepted);
    }
    SUBCASE("a reserved form in a comment is not a form") {
        Src s = load("m51c_lib");
        s.set("mix.clh", "// FIELD_READ(a, n), nb[1], celltype\nstatic inline float m51c_mix(float x, float y) { return x * 2.0f + y; } /* P.scale */\n");
        CHECK(assemble_with_mocks({s}, {"m51c.lib"}).accepted);
    }
}
