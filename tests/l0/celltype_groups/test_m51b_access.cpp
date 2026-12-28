#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m51b_support.hpp"

using namespace turbolbm_m51b;

namespace {

std::string group_text(const std::string& read_group, const std::string& write_group, const std::string& value) {
    return "uint m51b_n = 0u;\n"
           "for (int k = 1; k < Q; k++) {\n"
           "    if (CELL_GROUP_AT(celltype, nb[k], " + read_group + ") != 0u) m51b_n = m51b_n + 1u;\n"
           "}\n"
           "CELL_SET(celltype_out, " + write_group + ", (m51b_n > 3u) ? " + value + " : 0u);\n";
}

Mock reading(const std::string& part, const std::string& writes) {
    Mock m;
    m.reads = "\"celltype:" + part + "\", \"nb\"";
    m.writes = writes;
    m.uses = {part};
    return m;
}

}

TEST_CASE("per-group accepted: a fragment reads phase at lattice(f) and writes celltype_out:mark") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        SUBCASE("the shared mock module of the package (phase, kind and wall_adjacent read at the neighbours, mark written)") {
            const Outcome o = run_mock(Mock{}, wall);
            INFO(what_of(o));
            CHECK(o.accepted);
        }
        SUBCASE("the minimal form of the check script: only phase read at the neighbours") {
            const Outcome o = run_mock(reading("phase", "\"celltype_out:mark\""), group_text("phase", "mark", "MARK_UP"), wall);
            INFO(what_of(o));
            CHECK(o.accepted);
        }
        SUBCASE("kind read at the neighbours (the check script reads kind too)") {
            const Outcome o = run_mock(reading("kind", "\"celltype_out:mark\""), group_text("kind", "mark", "MARK_UP"), wall);
            INFO(what_of(o));
            CHECK(o.accepted);
        }
    }
    SUBCASE("on the two-array generator as well") {
        const Outcome o = run_mock(Mock{}, mark_text(), md::WallMode::one_step, kThree, "streaming.two_array");
        INFO(what_of(o));
        CHECK(o.accepted);
    }
}

TEST_CASE("per-group refused: whole-word neighbour read of celltype with a CELL_SET of mark (negative control of the accepted case)") {
    Mock m;
    m.reads = "\"celltype\", \"nb\"";
    m.uses = {"*"};
    const std::string text =
        "uint m51b_n = 0u;\n"
        "for (int k = 1; k < Q; k++) {\n"
        "    const celltype_t m51b_t = FIELD_READ(celltype, nb[k]);\n"
        "    if (((uint)m51b_t & CT_MASK_phase) == PHASE_G) m51b_n = m51b_n + 1u;\n"
        "}\n"
        "CELL_SET(celltype_out, mark, (m51b_n > 3u) ? MARK_UP : MARK_NONE);\n";
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        const Outcome o = run_mock(m, text, wall);
        check_refused(o, md::ErrorCode::E_RACE, "ARCH-32", "m51b.mark");
        CHECK(has(what_of(o), "pass '"));
        CHECK(has(what_of(o), "main"));
        CHECK(has(what_of(o), "celltype"));
    }
}

TEST_CASE("per-group refused: CELL_GROUP_AT of the written group mark at the neighbours") {
    const Outcome o = run_mock(reading("mark", "\"celltype_out:mark\""), group_text("mark", "mark", "MARK_UP"));
    check_refused(o, md::ErrorCode::E_RACE, "ARCH-32", "m51b.mark");
    CHECK(has(what_of(o), "pass '"));
    CHECK(has(what_of(o), "main"));
    CHECK(has(what_of(o), "celltype:mark"));
}

TEST_CASE("per-group refused: the group written is the group read at the neighbours (phase)") {
    SUBCASE("write phase, read phase at the neighbours") {
        const Outcome o = run_mock(reading("phase", "\"celltype_out:phase\""), group_text("phase", "phase", "PHASE_G"));
        check_refused(o, md::ErrorCode::E_RACE, "ARCH-32", "m51b.mark");
        CHECK(has(what_of(o), "celltype:phase"));
    }
}

TEST_CASE("per-group refused: a write of the whole word (celltype_out = ...) conflicts with the neighbour read of any group") {
    const Mock m = reading("phase", "\"celltype_out\"");
    const std::string text =
        "uint m51b_n = 0u;\n"
        "for (int k = 1; k < Q; k++) {\n"
        "    if (CELL_GROUP_AT(celltype, nb[k], phase) == PHASE_G) m51b_n = m51b_n + 1u;\n"
        "}\n"
        "celltype_out = (celltype_t)m51b_n;\n";
    const Outcome o = run_mock(m, text);
    check_refused(o, md::ErrorCode::E_RACE, "ARCH-32", "m51b.mark");
}

TEST_CASE("ownership: celltype_out:mark is recorded as a write of the part mark of celltype, own cell; the neighbour reads keep their parts") {
    const ParsedModule pm(mock_toml(Mock{}), {{"mark.clh", mark_text()}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const md::ProgramAccess pa = md::program_access(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"m51b.mark"}));
    std::size_t writes_mark = 0, writes_other = 0, reads_phase_nb = 0, reads_kind_nb = 0;
    for (const md::PassAccess& p : pa.passes)
        for (const md::FieldUse& u : p.uses) {
            if (u.decl.module != "m51b.mark") continue;
            if (u.field == "celltype" && u.write) (u.part == "mark" ? writes_mark : writes_other)++;
            if (u.field == "celltype" && !u.write && u.where.neighbours && u.part == "phase") ++reads_phase_nb;
            if (u.field == "celltype" && !u.write && u.where.neighbours && u.part == "kind") ++reads_kind_nb;
        }
    CHECK(writes_mark >= 1u);
    CHECK(writes_other == 0u);
    CHECK(reads_phase_nb >= 1u);
    CHECK(reads_kind_nb >= 1u);
}

TEST_CASE("declared access: the declaration is compared with the per-group forms of the text") {
    SUBCASE("CELL_SET of mark with no write declared: undeclared write") {
        Mock m;
        m.writes = "";
        const Outcome o = run_mock(m);
        check_refused(o, md::ErrorCode::E_ACCESS_UNDECLARED, "ARCH-42", "m51b.mark");
        CHECK(has(what_of(o), "celltype_out"));
    }
    SUBCASE("a neighbour read of kind with only phase declared: undeclared read") {
        Mock m;
        m.reads = "\"celltype:phase\", \"celltype:wall_adjacent\", \"nb\"";
        m.uses = {"phase", "wall_adjacent"};
        const Outcome o = run_mock(m);
        check_refused(o, md::ErrorCode::E_ACCESS_UNDECLARED, "ARCH-42", "m51b.mark");
        CHECK(has(what_of(o), "celltype"));
    }
    SUBCASE("a write declared for a group that the text does not write: declared but unused") {
        Mock m;
        m.writes = "\"celltype_out:mark\", \"celltype_out:phase\"";
        const Outcome o = run_mock(m);
        check_refused(o, md::ErrorCode::E_ACCESS_UNUSED, "ARCH-42", "m51b.mark");
        CHECK(has(what_of(o), "phase"));
    }
    SUBCASE("a part read declared that the text does not read: declared but unused") {
        Mock m;
        m.reads = "\"celltype:phase\", \"celltype:kind\", \"celltype:wall_adjacent\", \"celltype:user\", \"nb\"";
        m.uses = {"phase", "kind", "wall_adjacent", "user"};
        const Outcome o = run_mock(m);
        check_refused(o, md::ErrorCode::E_ACCESS_UNUSED, "ARCH-42", "m51b.mark");
        CHECK(has(what_of(o), "user"));
    }
    SUBCASE("twin: the complete declaration is accepted") {
        const Outcome o = run_mock(Mock{});
        INFO(what_of(o));
        CHECK(o.accepted);
    }
}
