#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/open_checks.hpp"

namespace {

namespace md = turbolbm::model;

md::Module module_with_sets(const std::string& name, std::initializer_list<const char*> sets) {
    md::Module m;
    m.name = name;
    for (const char* s : sets) {
        md::SetDecl d;
        d.name = s;
        d.lattice = "D3Q19";
        m.sets.push_back(d);
    }
    return m;
}

}

TEST_CASE("the number of population sets: boundary.open with two sets is refused naming its requirement code, with one set it is accepted") {
    md::ModuleRegistry reg;
    reg.add(module_with_sets("boundary.open", {}));
    reg.add(module_with_sets("test.one_set", {"f"}));
    reg.add(module_with_sets("test.second_set", {"g"}));

    md::ModelConfig one;
    one.modules = {"boundary.open", "test.one_set"};
    CHECK_NOTHROW(md::check_open_model(reg, one));

    md::ModelConfig two;
    two.modules = {"boundary.open", "test.one_set", "test.second_set"};
    try {
        md::check_open_model(reg, two);
        FAIL("a model with two population sets was accepted");
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find("OPEN-12") != std::string::npos, what);
        CHECK_MESSAGE(what.find("population set") != std::string::npos, what);
    }

    md::ModelConfig without_open;
    without_open.modules = {"test.one_set", "test.second_set"};
    CHECK_NOTHROW(md::check_open_model(reg, without_open));
}
