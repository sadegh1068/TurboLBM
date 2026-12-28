#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m51b_support.hpp"

using namespace turbolbm_m51b;

namespace {

const char* kDeclLine = "celltype_t celltype_out = celltype;";
const char* kStoreLine = "if (celltype_out != celltype) fld_celltype_st(fld_celltype, (ulong)n, celltype_out);";

std::size_t lines_equal(const std::vector<std::string>& lines, const std::string& what) {
    std::size_t n = 0;
    for (const std::string& l : lines)
        if (trim(l) == what) ++n;
    return n;
}

Mock only(const std::string& form_text, const std::string& reads, const std::string& writes, std::vector<std::string> uses) {
    Mock m;
    m.reads = reads;
    m.writes = writes;
    m.uses = std::move(uses);
    m.text = form_text;
    return m;
}

}

TEST_CASE("celltype_out stage: a write outside stage outgoing is refused, naming the module and celltype_out") {
    for (const char* stage : {"incoming", "force", "observe"}) {
        INFO("stage " << stage);
        Mock m;
        m.stage = stage;
        const Outcome o = run_mock(m);
        check_refused(o, md::ErrorCode::E_LOCAL_FORBIDDEN, "ARCH-11", "m51b.mark");
        CHECK(has(what_of(o), "celltype_out"));
        CHECK(has(what_of(o), "m51b.mark/mark"));
    }
    SUBCASE("twin: stage outgoing is accepted") {
        const Outcome o = run_mock(Mock{});
        INFO(what_of(o));
        CHECK(o.accepted);
    }
}

TEST_CASE("celltype_out in moments-only: the moments-only kernel never holds the write or the store of the cell type") {
    SUBCASE("a fragment of stage outgoing without a flavours key: lean and writing store the word, moments-only does not") {
        const Outcome o = run_mock(Mock{});
        REQUIRE(o.accepted);
        for (const char* kernel : {"fused_main_lean", "fused_main_writing"}) {
            INFO(kernel);
            const std::string text = kernel_text(o.ps, kernel);
            REQUIRE_FALSE(text.empty());
            CHECK(has(text, "celltype_out"));
        }
        const std::string mom = kernel_text(o.ps, "fused_main_moments");
        REQUIRE_FALSE(mom.empty());
        CHECK_FALSE(has(mom, "celltype_out"));
        CHECK_FALSE(has(mom, "fld_celltype_st"));
    }
    SUBCASE("a write of celltype_out in a stage that the moments-only kernel runs (observe) is refused, naming module and fragment") {
        Mock m;
        m.stage = "observe";
        m.flavours = "\"moments-only\"";
        const Outcome o = run_mock(m);
        REQUIRE_FALSE(o.accepted);
        REQUIRE(o.error.has_value());
        CHECK(o.error->module() == "m51b.mark");
        CHECK((o.error->requirement() == "ARCH-11" || o.error->requirement() == "ARCH-19"));
        CHECK(has(what_of(o), "celltype_out"));
    }
    SUBCASE("a fragment of stage outgoing listed for moments-only alone: refused, or not placed in the kernel; never a store in it") {
        Mock m;
        m.flavours = "\"moments-only\"";
        const Outcome o = run_mock(m);
        if (o.accepted) {
            const std::string mom = kernel_text(o.ps, "fused_main_moments");
            CHECK_FALSE(has(mom, "celltype_out"));
            CHECK_FALSE(has(mom, "fld_celltype_st"));
        } else {
            REQUIRE(o.error.has_value());
            CHECK(o.error->module() == "m51b.mark");
        }
    }
}

TEST_CASE("store once: the kernel declares celltype_out from celltype, runs the fragment, and stores the word once after stage 12, when it changed") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        const Outcome o = run_mock(Mock{}, wall);
        REQUIRE(o.accepted);
        for (const char* kernel : {"fused_main_lean", "fused_main_writing"}) {
            INFO(kernel);
            const std::string text = kernel_text(o.ps, kernel);
            REQUIRE_FALSE(text.empty());
            const std::vector<std::string> lines = split_lines(text);
            CHECK(lines_equal(lines, kDeclLine) == 1u);
            CHECK(lines_equal(lines, kStoreLine) == 1u);
            const std::size_t load = find_line(lines, "const celltype_t celltype = FIELD_READ(celltype, n);");
            const std::size_t decl = find_line(lines, kDeclLine);
            const std::size_t frag = find_line(lines, "{ /* m51b.mark: mark.clh */");
            const std::size_t st12 = find_line(lines, "/* 12 store */");
            const std::size_t store = find_line(lines, kStoreLine);
            REQUIRE(load < lines.size());
            REQUIRE(decl < lines.size());
            REQUIRE(frag < lines.size());
            REQUIRE(st12 < lines.size());
            REQUIRE(store < lines.size());
            CHECK(load < decl);
            CHECK(decl < frag);
            CHECK(frag < st12);
            CHECK(st12 < store);
            REQUIRE(store + 1 < lines.size());
            CHECK(trim(lines[store + 1]) == "}");
            CHECK(count_of(text, "fld_celltype_st(") == 1u);
        }
    }
}

TEST_CASE("store once: a kernel whose flavour does not hold the fragment is byte for byte the kernel of the program without the module") {
    Mock m;
    m.flavours = "\"lean\"";
    const Outcome with = run_mock(m);
    REQUIRE(with.accepted);
    const ParsedModule pm(mock_toml(m), {{"mark.clh", mark_text()}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const md::ProgramSource base = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step));
    CHECK(has(kernel_text(with.ps, "fused_main_lean"), "celltype_out"));
    CHECK_FALSE(has(kernel_text(with.ps, "fused_main_writing"), "celltype_out"));
    CHECK(kernel_text(with.ps, "fused_main_writing") == kernel_text(base, "fused_main_writing"));
    CHECK(kernel_text(with.ps, "fused_main_moments") == kernel_text(base, "fused_main_moments"));
}

TEST_CASE("macros emitted only when a token uses them: the four definitions, exactly, in a program that uses the forms") {
    const Outcome o = run_mock(Mock{});
    REQUIRE(o.accepted);
    const std::vector<std::string> lines = split_lines(o.ps.text);
    CHECK(lines_equal(lines, "#define CELL_GROUP(ct, g) ((uint)(ct) & CT_MASK_##g)") == 1u);
    CHECK(lines_equal(lines, "#define CELL_GROUP_AT(fld, cell, g) CELL_GROUP(fld_celltype_ld(fld_celltype, (ulong)(cell)), g)") == 1u);
    CHECK(lines_equal(lines, "#define CELL_HAS_AT(fld, cell, g) (CELL_GROUP_AT(fld, cell, g) != 0u)") == 1u);
    CHECK(lines_equal(lines, "#define CELL_SET(out, g, v) ((out) = (celltype_t)(((uint)(out) & ~(uint)CT_MASK_##g) | (uint)(v)))") == 1u);
    CHECK(has(o.ps.text, "#define MARK_UP "));
    CHECK(has(o.ps.text, "#define PHASE_G "));
    const std::size_t def = o.ps.text.find("#define CELL_SET(");
    const std::size_t first_kernel = o.ps.text.find("KERNEL void ");
    REQUIRE(def != std::string::npos);
    REQUIRE(first_kernel != std::string::npos);
    CHECK(def < first_kernel);
}

TEST_CASE("macros emitted only when a token uses them: the plain model has none of them and no celltype_out") {
    const md::ModuleRegistry reg = registry_with();
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", wall));
        CHECK(count_of(ps.text, "CELL_GROUP") == 0u);
        CHECK(count_of(ps.text, "CELL_HAS_AT") == 0u);
        CHECK(count_of(ps.text, "CELL_SET") == 0u);
        CHECK(count_of(ps.text, "celltype_out") == 0u);
        CHECK(has(ps.text, "#define CELL_KIND(ct)"));
        CHECK(has(ps.text, "#define CELL_HAS(ct, g)"));
    }
}

TEST_CASE("macros emitted only when a token uses them: a fragment that uses one form gets that macro and not the others") {
    const std::string reads_phase = "\"celltype:phase\", \"nb\"";
    SUBCASE("CELL_GROUP_AT alone") {
        const Outcome o = run_mock(only("uint a = CELL_GROUP_AT(celltype, nb[1], phase);\nif (a == 0u) { }\n", reads_phase, "", {"phase"}));
        INFO(what_of(o));
        REQUIRE(o.accepted);
        CHECK(has(o.ps.text, "#define CELL_GROUP_AT("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_HAS_AT("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_SET("));
        CHECK(count_of(o.ps.text, "celltype_out") == 0u);
    }
    SUBCASE("CELL_HAS_AT alone") {
        const Outcome o = run_mock(only("if (CELL_HAS_AT(celltype, nb[1], wall_adjacent)) { }\n", "\"celltype:wall_adjacent\", \"nb\"", "", {"wall_adjacent"}));
        INFO(what_of(o));
        REQUIRE(o.accepted);
        CHECK(has(o.ps.text, "#define CELL_HAS_AT("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_SET("));
    }
    SUBCASE("CELL_GROUP alone (the own word)") {
        const Outcome o = run_mock(only("if (CELL_GROUP(celltype, phase) == PHASE_I) { }\n", "\"celltype:phase\"", "", {}));
        INFO(what_of(o));
        REQUIRE(o.accepted);
        CHECK(has(o.ps.text, "#define CELL_GROUP("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_GROUP_AT("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_HAS_AT("));
        CHECK_FALSE(has(o.ps.text, "#define CELL_SET("));
    }
    SUBCASE("CELL_SET alone") {
        const Outcome o = run_mock(only("CELL_SET(celltype_out, mark, MARK_UP);\n", "\"celltype:phase\"", "\"celltype_out:mark\"", {}));
        CHECK_FALSE(o.accepted);
        const Outcome o2 = run_mock(only("CELL_SET(celltype_out, mark, MARK_UP);\n", "", "\"celltype_out:mark\"", {}));
        INFO(what_of(o2));
        REQUIRE(o2.accepted);
        CHECK(has(o2.ps.text, "#define CELL_SET("));
        CHECK_FALSE(has(o2.ps.text, "#define CELL_GROUP_AT("));
        CHECK(count_of(kernel_text(o2.ps, "fused_main_lean"), "celltype_out") >= 2u);
    }
}
