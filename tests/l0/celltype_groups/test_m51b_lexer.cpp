#include <ostream>

#include <doctest/doctest.h>

#include <set>
#include <string>
#include <vector>

#include "model/assembler/access.hpp"

namespace md = turbolbm::model;
using Kind = turbolbm::model::Access::Kind;

namespace {

md::LexedAccess lex(const std::string& text) { return md::lex_access(text, std::set<std::string>{"f"}); }

std::vector<md::Occurrence> of_kind(const md::LexedAccess& r, Kind k) {
    std::vector<md::Occurrence> v;
    for (const md::Occurrence& o : r.occurrences)
        if (o.kind == k) v.push_back(o);
    return v;
}

}

TEST_CASE("lexer forms: CELL_GROUP(celltype, g) reads the part g of the own word") {
    const md::LexedAccess r = lex("const uint a = CELL_GROUP(celltype, phase);\n");
    REQUIRE(r.occurrences.size() == 1u);
    const md::Occurrence& o = r.occurrences[0];
    CHECK((o.kind == Kind::celltype));
    CHECK(o.part == "phase");
    CHECK(o.read);
    CHECK_FALSE(o.write);
    CHECK(o.cell.empty());
    CHECK(o.line == 1u);
    CHECK(r.form.empty());
}

TEST_CASE("lexer forms: CELL_GROUP_AT(celltype, cell, g) reads the part g at `cell`") {
    SUBCASE("a plain cell variable") {
        const md::LexedAccess r = lex("float x = 0.0f;\nconst uint a = CELL_GROUP_AT(celltype, m, mark);\n");
        REQUIRE(r.occurrences.size() == 1u);
        const md::Occurrence& o = r.occurrences[0];
        CHECK((o.kind == Kind::celltype));
        CHECK(o.part == "mark");
        CHECK(o.read);
        CHECK_FALSE(o.write);
        CHECK(o.cell == "m");
        CHECK(o.line == 2u);
        CHECK(r.form.empty());
    }
    SUBCASE("a neighbour cell nb[k], blanks removed from the cell argument") {
        const md::LexedAccess r = lex("const uint a = CELL_GROUP_AT(celltype, nb[ k ], phase);\n");
        const auto ct = of_kind(r, Kind::celltype);
        REQUIRE(ct.size() == 1u);
        CHECK(ct[0].part == "phase");
        CHECK(ct[0].read);
        CHECK_FALSE(ct[0].write);
        CHECK(ct[0].cell == "nb[k]");
        for (const md::Occurrence& o : r.occurrences)
            CHECK((o.kind == Kind::celltype || o.kind == Kind::nb));
        CHECK(r.form.empty());
    }
}

TEST_CASE("lexer forms: CELL_HAS_AT(celltype, cell, g) reads the part g at `cell`") {
    const md::LexedAccess r = lex("if (CELL_HAS_AT(celltype, nb[3], wall_adjacent)) { }\n");
    const auto ct = of_kind(r, Kind::celltype);
    REQUIRE(ct.size() == 1u);
    CHECK(ct[0].part == "wall_adjacent");
    CHECK(ct[0].read);
    CHECK_FALSE(ct[0].write);
    CHECK(ct[0].cell == "nb[3]");
    CHECK(ct[0].line == 1u);
    for (const md::Occurrence& o : r.occurrences) CHECK((o.kind == Kind::celltype || o.kind == Kind::nb));
    CHECK(r.form.empty());
}

TEST_CASE("lexer forms: CELL_SET(celltype_out, g, v) writes the part g of celltype_out, once, and only a write") {
    const md::LexedAccess r = lex("{\n    CELL_SET(celltype_out, mark, MARK_UP);\n}\n");
    REQUIRE(r.occurrences.size() == 1u);
    const md::Occurrence& o = r.occurrences[0];
    CHECK((o.kind == Kind::celltype_out));
    CHECK(o.part == "mark");
    CHECK(o.write);
    CHECK_FALSE(o.read);
    CHECK(o.line == 2u);
    CHECK(r.form.empty());

    SUBCASE("the value may be any expression; names inside it are not collected unless reserved forms") {
        const md::LexedAccess r2 = lex("CELL_SET(celltype_out, mark, (cnt > 2u) ? MARK_NEW : MARK_NONE);\n");
        REQUIRE(r2.occurrences.size() == 1u);
        CHECK((r2.occurrences[0].kind == Kind::celltype_out));
        CHECK(r2.occurrences[0].part == "mark");
        CHECK(r2.occurrences[0].write);
    }
    SUBCASE("a read of the own group in the value is an occurrence of its own") {
        const md::LexedAccess r3 = lex("CELL_SET(celltype_out, mark, CELL_GROUP(celltype, phase) == PHASE_I ? MARK_UP : MARK_NONE);\n");
        const auto out = of_kind(r3, Kind::celltype_out);
        const auto ct = of_kind(r3, Kind::celltype);
        REQUIRE(out.size() == 1u);
        REQUIRE(ct.size() == 1u);
        CHECK(out[0].part == "mark");
        CHECK(out[0].write);
        CHECK(ct[0].part == "phase");
        CHECK(ct[0].read);
    }
}

TEST_CASE("lexer forms: the whole-word forms stay whole-word (controls: the per-group forms differ from them)") {
    SUBCASE("FIELD_READ(celltype, nb[k]) reads the whole word at nb[k]: no part") {
        const auto ct = of_kind(lex("const celltype_t t = FIELD_READ(celltype, nb[k]);\n"), Kind::celltype);
        REQUIRE(ct.size() == 1u);
        CHECK(ct[0].part.empty());
        CHECK(ct[0].read);
        CHECK(ct[0].cell == "nb[k]");
    }
    SUBCASE("celltype_out = celltype; writes the whole word of celltype_out and reads the whole word") {
        const md::LexedAccess r = lex("celltype_out = celltype;\n");
        const auto out = of_kind(r, Kind::celltype_out);
        const auto ct = of_kind(r, Kind::celltype);
        REQUIRE(out.size() == 1u);
        REQUIRE(ct.size() == 1u);
        CHECK(out[0].part.empty());
        CHECK(out[0].write);
        CHECK(ct[0].part.empty());
        CHECK(ct[0].read);
    }
    SUBCASE("CELL_KIND(celltype) and CELL_HAS(celltype, g) are unchanged") {
        const auto k = of_kind(lex("const uint a = CELL_KIND(celltype);\n"), Kind::celltype);
        REQUIRE(k.size() == 1u);
        CHECK(k[0].part == "kind");
        const auto h = of_kind(lex("const bool b = CELL_HAS(celltype, wall_adjacent);\n"), Kind::celltype);
        REQUIRE(h.size() == 1u);
        CHECK(h[0].part == "wall_adjacent");
        CHECK(h[0].cell.empty());
    }
}

TEST_CASE("lexer forms: a program line with all four forms gives the four occurrences in text order") {
    const md::LexedAccess r = lex(
        "const uint p = CELL_GROUP(celltype, phase);\n"
        "const uint q = CELL_GROUP_AT(celltype, m, kind);\n"
        "const bool w = CELL_HAS_AT(celltype, m, wall_adjacent);\n"
        "CELL_SET(celltype_out, mark, MARK_DOWN);\n");
    REQUIRE(r.occurrences.size() == 4u);
    CHECK(r.occurrences[0].part == "phase");
    CHECK(r.occurrences[0].line == 1u);
    CHECK(r.occurrences[1].part == "kind");
    CHECK(r.occurrences[1].line == 2u);
    CHECK(r.occurrences[2].part == "wall_adjacent");
    CHECK(r.occurrences[2].line == 3u);
    CHECK((r.occurrences[3].kind == Kind::celltype_out));
    CHECK(r.occurrences[3].line == 4u);
    CHECK(r.form.empty());
}
