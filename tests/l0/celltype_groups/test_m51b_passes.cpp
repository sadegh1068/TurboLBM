#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "../assembler/fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

Module group_pass(const std::string& read, const std::string& write) {
    Module p = pass_module("m51b.p");
    add_pass(p, "p", "cells", {read.empty() ? std::string("celltype") : "celltype:" + read}, {"celltype:" + write});
    add_use(p, "celltype", "lattice(f)", {}, {}, read);
    return p;
}

}

TEST_CASE("passes per group: reading phase2 at the neighbours and writing mark is race free, in both directions of the rule") {
    SUBCASE("accepted: reads phase2 at lattice(f), writes mark") {
        M11World w;
        w.enable("m11.phase2");
        w.add_enabled(group_pass("phase2", "mark"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: reads kind at lattice(f), writes mark") {
        M11World w;
        w.add_enabled(group_pass("kind", "mark"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("refused: reads mark at lattice(f), writes mark") {
        M11World w;
        w.add_enabled(group_pass("mark", "mark"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "m51b.p");
        CHECK(e.requirement() == "ARCH-32");
        CHECK(contains(e.what(), "pass 'p'"));
        CHECK(contains(e.what(), "celltype:mark"));
    }
    SUBCASE("refused: reads the whole word at lattice(f), writes mark") {
        M11World w;
        w.add_enabled(group_pass("", "mark"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "m51b.p");
        CHECK(e.requirement() == "ARCH-32");
        CHECK(contains(e.what(), "pass 'p'"));
    }
    SUBCASE("refused: reads phase2 at lattice(f), writes phase2") {
        M11World w;
        w.enable("m11.phase2");
        w.add_enabled(group_pass("phase2", "phase2"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "m51b.p");
        CHECK(contains(e.what(), "celltype:phase2"));
    }
}
