#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "m51b_support.hpp"

using namespace turbolbm_m51b;

namespace {

Mock with(const std::string& reads, const std::string& writes, std::vector<std::string> uses, const std::string& text) {
    Mock m;
    m.reads = reads;
    m.writes = writes;
    m.uses = std::move(uses);
    m.text = text;
    return m;
}

void refused_at(const Mock& m, md::ErrorCode code, std::uint32_t line) {
    const Outcome o = run_mock(m);
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == code));
    CHECK(o.error->module() == "m51b.mark");
    CHECK(has(o.error->what(), "mark.clh"));
    CHECK(o.error->pos().line == line);
}

}

TEST_CASE("CELL_SET target: a first argument other than celltype_out is refused at assembly") {
    SUBCASE("CELL_SET(celltype, mark, MARK_UP) with reads = [celltype]") {
        refused_at(with("\"celltype\"", "", {}, "uint a = 0u;\nCELL_SET(celltype, mark, MARK_UP);\n"), md::ErrorCode::E_ACCESS_FORM, 2);
    }
    SUBCASE("CELL_SET on a local of the fragment") {
        refused_at(with("", "", {}, "uint q = 0u;\nCELL_SET(q, mark, MARK_UP);\n"), md::ErrorCode::E_ACCESS_FORM, 2);
    }
}

TEST_CASE("unknown group: refused at assembly naming module, file and line, also when declared") {
    SUBCASE("CELL_GROUP(celltype, bogus), celltype:bogus declared") {
        refused_at(with("\"celltype:bogus\"", "", {}, "uint a = 0u;\nif (CELL_GROUP(celltype, bogus) == 0u) { }\n"), md::ErrorCode::E_UNKNOWN_NAME, 2);
    }
    SUBCASE("CELL_GROUP_AT(celltype, nb[1], bogus), celltype:bogus declared") {
        refused_at(with("\"celltype:bogus\", \"nb\"", "", {"bogus"}, "uint a = 0u;\nif (CELL_GROUP_AT(celltype, nb[1], bogus) == 0u) { }\n"), md::ErrorCode::E_UNKNOWN_NAME, 2);
    }
    SUBCASE("CELL_HAS_AT(celltype, nb[1], bogus), celltype:bogus declared") {
        refused_at(with("\"celltype:bogus\", \"nb\"", "", {"bogus"}, "uint a = 0u;\nif (CELL_HAS_AT(celltype, nb[1], bogus)) { }\n"), md::ErrorCode::E_UNKNOWN_NAME, 2);
    }
    SUBCASE("CELL_SET(celltype_out, bogus, 0u), celltype_out:bogus declared") {
        refused_at(with("", "\"celltype_out:bogus\"", {}, "uint a = 0u;\nCELL_SET(celltype_out, bogus, 0u);\n"), md::ErrorCode::E_UNKNOWN_NAME, 2);
    }
}

TEST_CASE("non-literal group argument: refused at assembly naming file and line, also when the whole word is declared") {
    for (const char* declared : {"\"celltype:phase\"", "\"celltype\""}) {
        INFO(declared);
        SUBCASE("CELL_GROUP(celltype, (phase))") {
            refused_at(with(declared, "", {}, "uint a = 0u;\nif (CELL_GROUP(celltype, (phase)) == 0u) { }\n"), md::ErrorCode::E_ACCESS_FORM, 2);
        }
        SUBCASE("a macro parameter that is not a plain identifier: CELL_GROUP(celltype, g + 0)") {
            refused_at(with(declared, "", {}, "uint a = 0u;\nif (CELL_GROUP(celltype, phase + 0) == 0u) { }\n"), md::ErrorCode::E_ACCESS_FORM, 2);
        }
    }
}
