#include "m40_rig.hpp"

using namespace turbolbm::model;
using namespace turbolbm_m40;

namespace {

const char* kGenToml = R"TOML(
[module]
name = "m40.gen"

[[field]]
name        = "body_list"
element     = "u32"
kind        = "sparse"
halo        = "none"
persistence = "checkpointed"
entries     = { class = "kind:moving_wall", user = true }

[[pass]]
name      = "body_velocity"
generator = "body.velocity"
domain    = "entries(body_list)"
reads     = ["body_list"]
writes    = ["u"]
phase     = ["step", "geometry"]
before    = ["fused"]

[[pass]]
name   = "plain"
domain = "cells"
file   = "plain.cl"
reads  = ["u"]
)TOML";

const Files kGenFiles = {{"plain.cl", "// hand-written pass text\n"}};

const char* kGenInGeneratorModule = R"TOML(
[module]
name      = "m40.gen_in_generator_module"
generator = "streaming.inplace"

[[pass]]
name      = "body_velocity"
generator = "body.velocity"
domain    = "cells(kind:moving_wall)"
writes    = ["u"]
)TOML";

}

TEST_CASE("pass generator: key generator parses, file must then be absent, any module") {
    SUBCASE("a [[pass]] with generator has no file; a pass with file has no generator") {
        const ParsedModule p(kGenToml, kGenFiles);
        const Module& m = p.module;
        REQUIRE(m.passes.size() == 2);
        const PassDecl& g = m.passes[0];
        CHECK(g.name == "body_velocity");
        REQUIRE(g.generator.has_value());
        CHECK(*g.generator == "body.velocity");
        CHECK_FALSE(g.file.has_value());
        CHECK(g.domain == "entries(body_list)");
        REQUIRE(g.reads.size() == 1);
        CHECK(g.reads[0].name == "body_list");
        REQUIRE(g.writes.size() == 1);
        CHECK(g.writes[0].name == "u");
        CHECK(g.phases == std::vector<PassPhase>{PassPhase::step, PassPhase::geometry});
        CHECK(g.before == std::vector<std::string>{"fused"});
        CHECK(m.fragment_text.count("body_velocity") == 0);
        const PassDecl& plain = m.passes[1];
        CHECK_FALSE(plain.generator.has_value());
        REQUIRE(plain.file.has_value());
        CHECK(*plain.file == "plain.cl");
    }
    SUBCASE("the same in a module with [module] generator") {
        const ParsedModule p(kGenInGeneratorModule, {});
        REQUIRE(p.module.generator.has_value());
        REQUIRE(p.module.passes.size() == 1);
        REQUIRE(p.module.passes[0].generator.has_value());
        CHECK(*p.module.passes[0].generator == "body.velocity");
        CHECK_FALSE(p.module.passes[0].file.has_value());
    }
    SUBCASE("generator together with file is refused") {
        const Refusal r = try_load(mutate(kGenToml, "generator = \"body.velocity\"", "generator = \"body.velocity\"\nfile      = \"plain.cl\""), kGenFiles);
        check_refused(r, "m40.gen", {"generator", "file"});
        CHECK(has(r.file, "module.toml"));
        CHECK(r.line > 0);
    }
    SUBCASE("generator together with file is refused in a generator module as well") {
        const Refusal r = try_load(mutate(kGenInGeneratorModule, "domain    =", "file      = \"plain.cl\"\ndomain    ="), kGenFiles);
        check_refused(r, "m40.gen_in_generator_module", {"generator", "file"});
    }
    SUBCASE("neither generator nor file in a module without [module] generator is refused (as before)") {
        const Refusal r = try_load(mutate(kGenToml, "generator = \"body.velocity\"\n", ""), kGenFiles);
        check_refused(r, "m40.gen", {"body_velocity"});
    }
    SUBCASE("generator must be a non-empty string") {
        check_refused(try_load(mutate(kGenToml, "generator = \"body.velocity\"", "generator = 3"), kGenFiles), "m40.gen", {"generator"});
        check_refused(try_load(mutate(kGenToml, "generator = \"body.velocity\"", "generator = \"\""), kGenFiles), "m40.gen", {"generator"});
        check_refused(try_load(mutate(kGenToml, "generator = \"body.velocity\"", "generator = [\"body.velocity\"]"), kGenFiles), "m40.gen", {"generator"});
    }
    SUBCASE("an unknown generator name parses (the assembler refuses it: test_m40_assembler.cpp)") {
        const ParsedModule p(mutate(kGenToml, "body.velocity", "no.such.generator"), kGenFiles);
        REQUIRE(p.module.passes[0].generator.has_value());
        CHECK(*p.module.passes[0].generator == "no.such.generator");
    }
}

namespace {

const char* kBoxToml = R"TOML(
[module]
name = "m40.box"

[[field]]
name    = "T"
element = "f32"
kind    = "scalar"

[[uses]]
field = "T"
where = "box(-1,1)"

[[uses]]
field = "T"
where = "box(0,2)"

[[uses]]
field = "T"
where = "box(-2,2)"

[[uses]]
field = "T"
where = "box(2,2)"

[[uses]]
field = "T"
where = "box(0,0)"

[[uses]]
field = "T"
where = "faces"
)TOML";

}

TEST_CASE("box uses: box(lo,hi) with -2 <= lo <= hi <= 2 parses to two integers; anything else is refused") {
    SUBCASE("accepted forms, widths 1 and 2") {
        const ParsedModule p(kBoxToml, {});
        REQUIRE(p.module.uses.size() == 6);
        const std::pair<int, int> want[] = {{-1, 1}, {0, 2}, {-2, 2}, {2, 2}, {0, 0}};
        for (std::size_t i = 0; i < 5; ++i) {
            INFO("use " << i);
            CHECK(p.module.uses[i].where == "box");
            CHECK(p.module.uses[i].box == std::array<std::int32_t, 2>{want[i].first, want[i].second});
        }
        CHECK(p.module.uses[5].where == "faces");
    }
    const std::string first = "where = \"box(-1,1)\"";
    SUBCASE("a bound outside -2..2 is refused") {
        for (const char* bad : {"box(-3,0)", "box(0,3)", "box(-3,3)", "box(-9,9)"}) {
            INFO(bad);
            check_refused(try_load(mutate(kBoxToml, first, std::string("where = \"") + bad + "\"")), "m40.box", {"box"});
        }
    }
    SUBCASE("lo > hi is refused") {
        check_refused(try_load(mutate(kBoxToml, first, "where = \"box(1,0)\"")), "m40.box", {"box"});
        check_refused(try_load(mutate(kBoxToml, first, "where = \"box(2,-2)\"")), "m40.box", {"box"});
    }
    SUBCASE("malformed boxes are refused") {
        for (const char* bad : {"box(a,b)", "box(1)", "box(0.5,1)", "box(,1)", "box(0,1,2)", "box(0,1", "box 0,1"}) {
            INFO(bad);
            check_refused(try_load(mutate(kBoxToml, first, std::string("where = \"") + bad + "\"")), "m40.box", {"where"});
        }
    }
}

namespace {

const char* kLagToml = R"TOML(
[module]
name = "m40.lag"

[[param]]
name    = "cap"
type    = "i32"
default = 0

[[lagrangian]]
name             = "markers"
attributes       = [ { name = "x", type = "f32", components = 3 }, { name = "id", type = "u64" }, { name = "tag", type = "u8", components = 2 }, { name = "n", type = "i32" }, { name = "k", type = "u32", components = 4 } ]
ghost_attributes = ["x", "id"]
ghost_reach      = 1
capacity         = "P.cap"
overflow         = "stop"
persistence      = "scratch"
)TOML";

const char* kLagMinimal = R"TOML(
[module]
name = "m40.lag_min"

[[lagrangian]]
name       = "markers"
attributes = [ { name = "x", type = "f32" } ]
)TOML";

}

TEST_CASE("lagrangian keys: every key parses into LagrangianDecl, defaults as in the documentation, unknown key and bad values refused") {
    SUBCASE("every key") {
        const ParsedModule p(kLagToml, {});
        REQUIRE(p.module.lagrangian.size() == 1);
        const LagrangianDecl& s = p.module.lagrangian[0];
        CHECK(s.name == "markers");
        REQUIRE(s.attributes.size() == 5);
        struct W { const char* name; const char* type; std::uint32_t comps; };
        const W want[] = {{"x", "f32", 3}, {"id", "u64", 1}, {"tag", "u8", 2}, {"n", "i32", 1}, {"k", "u32", 4}};
        for (std::size_t i = 0; i < 5; ++i) {
            INFO("attribute " << i);
            CHECK(s.attributes[i].name == want[i].name);
            CHECK(s.attributes[i].type == want[i].type);
            CHECK(s.attributes[i].components == want[i].comps);
        }
        CHECK(s.ghost_attributes == std::vector<std::string>{"x", "id"});
        CHECK(s.ghost_reach == 1u);
        CHECK(s.capacity_param == "cap");
        CHECK(s.overflow == "stop");
        CHECK((s.persistence == Persistence::scratch));
        CHECK(s.pos.line > 0);
        CHECK(has(s.pos.file, "module.toml"));
    }
    SUBCASE("defaults: ghost_reach 2, overflow stop, no ghost attributes, no capacity parameter, components 1") {
        const ParsedModule p(kLagMinimal, {});
        REQUIRE(p.module.lagrangian.size() == 1);
        const LagrangianDecl& s = p.module.lagrangian[0];
        CHECK(s.ghost_attributes.empty());
        CHECK(s.ghost_reach == 2u);
        CHECK(s.capacity_param.empty());
        CHECK(s.overflow == "stop");
        REQUIRE(s.attributes.size() == 1);
        CHECK(s.attributes[0].components == 1u);
    }
    SUBCASE("persistence checkpointed") {
        const ParsedModule p(mutate(kLagToml, "\"scratch\"", "\"checkpointed\""), {});
        CHECK((p.module.lagrangian[0].persistence == Persistence::checkpointed));
    }
    SUBCASE("ghost_reach 2 and capacity 0 meaning the framework default are accepted") {
        const ParsedModule p(mutate(kLagToml, "ghost_reach      = 1", "ghost_reach      = 2"), {});
        CHECK(p.module.lagrangian[0].ghost_reach == 2u);
    }
    SUBCASE("an unknown key is refused") {
        check_refused(try_load(mutate(kLagToml, "overflow         = \"stop\"", "overflow         = \"stop\"\nbogus = 1")), "m40.lag", {"bogus"});
    }
    SUBCASE("a ghost attribute that is not in attributes is refused") {
        check_refused(try_load(mutate(kLagToml, "ghost_attributes = [\"x\", \"id\"]", "ghost_attributes = [\"x\", \"vel\"]")), "m40.lag", {"vel", "ghost"});
    }
    SUBCASE("attribute type outside i32, u32, u64, f32, u8 is refused") {
        for (const char* bad : {"f64", "f16s", "i64", "bool"}) {
            INFO(bad);
            check_refused(try_load(mutate(kLagToml, "{ name = \"id\", type = \"u64\" }", std::string("{ name = \"id\", type = \"") + bad + "\" }")), "m40.lag", {"id"});
        }
    }
    SUBCASE("components outside 1..4 is refused") {
        check_refused(try_load(mutate(kLagToml, "components = 3", "components = 0")), "m40.lag", {"components"});
        check_refused(try_load(mutate(kLagToml, "components = 3", "components = 5")), "m40.lag", {"components"});
    }
    SUBCASE("ghost_reach outside 1..2 is refused") {
        check_refused(try_load(mutate(kLagToml, "ghost_reach      = 1", "ghost_reach      = 0")), "m40.lag", {"ghost_reach"});
        check_refused(try_load(mutate(kLagToml, "ghost_reach      = 1", "ghost_reach      = 3")), "m40.lag", {"ghost_reach"});
    }
    SUBCASE("overflow other than stop and persistence other than the two values are refused") {
        check_refused(try_load(mutate(kLagToml, "overflow         = \"stop\"", "overflow         = \"grow\"")), "m40.lag", {"overflow"});
        check_refused(try_load(mutate(kLagToml, "\"scratch\"", "\"banana\"")), "m40.lag", {"persistence"});
    }
    SUBCASE("a malformed attribute is refused: missing name, missing type, unknown key, duplicate name") {
        check_refused(try_load(mutate(kLagToml, "{ name = \"id\", type = \"u64\" }", "{ type = \"u64\" }")), "m40.lag", {"name"});
        check_refused(try_load(mutate(kLagToml, "{ name = \"id\", type = \"u64\" }", "{ name = \"id\" }")), "m40.lag", {"type"});
        check_refused(try_load(mutate(kLagToml, "{ name = \"id\", type = \"u64\" }", "{ name = \"id\", type = \"u64\", unit = \"m\" }")), "m40.lag", {"unit"});
        check_refused(try_load(mutate(kLagToml, "{ name = \"id\", type = \"u64\" }", "{ name = \"x\", type = \"u64\" }")), "m40.lag", {"x"});
    }
    SUBCASE("capacity must be P.<name> of an i32 parameter of the module") {
        check_refused(try_load(mutate(kLagToml, "\"P.cap\"", "\"cap\"")), "m40.lag", {"capacity"});
        check_refused(try_load(mutate(kLagToml, "\"P.cap\"", "\"P.missing\"")), "m40.lag", {"missing"}, true);
        check_refused(try_load(mutate(kLagToml, "type    = \"i32\"\ndefault = 0", "type    = \"f32\"\ndefault = 0.0")), "m40.lag", {"cap"}, true);
        check_refused(try_load(mutate(kLagToml, "\"P.cap\"", "5")), "m40.lag", {"capacity"});
    }
    SUBCASE("the set needs a name and a name without . or:") {
        check_refused(try_load(mutate(kLagToml, "name             = \"markers\"\n", "")), "m40.lag", {"name"});
        check_refused(try_load(mutate(kLagToml, "\"markers\"", "\"mark.ers\"")), "m40.lag", {"mark.ers"});
    }
}

namespace {

const char* kRefToml = R"TOML(
[module]
name = "m40.ref"

[[param]]
name    = "T_ref"
type    = "f32"
default = 300.0

[[population_set]]
name      = "g"
lattice   = "d3q7"
element   = "f32"
reference = "P.T_ref"
)TOML";

}

TEST_CASE("reference parameter: population_set reference is a number or P.<f32 parameter of the module>") {
    SUBCASE("a number is a double") {
        const ParsedModule p(mutate(kRefToml, "reference = \"P.T_ref\"", "reference = 0.25"), {});
        REQUIRE(p.module.sets.size() == 1);
        REQUIRE(std::holds_alternative<double>(p.module.sets[0].reference));
        CHECK(std::get<double>(p.module.sets[0].reference) == 0.25);
    }
    SUBCASE("an integer literal is a number too") {
        const ParsedModule p(mutate(kRefToml, "reference = \"P.T_ref\"", "reference = 2"), {});
        REQUIRE(std::holds_alternative<double>(p.module.sets[0].reference));
        CHECK(std::get<double>(p.module.sets[0].reference) == 2.0);
    }
    SUBCASE("no key: the number 0 (as before)") {
        const ParsedModule p(mutate(kRefToml, "reference = \"P.T_ref\"\n", ""), {});
        REQUIRE(std::holds_alternative<double>(p.module.sets[0].reference));
        CHECK(std::get<double>(p.module.sets[0].reference) == 0.0);
    }
    SUBCASE("P.T_ref is kept as written") {
        const ParsedModule p(kRefToml, {});
        REQUIRE(std::holds_alternative<std::string>(p.module.sets[0].reference));
        CHECK(std::get<std::string>(p.module.sets[0].reference) == "P.T_ref");
        CHECK_FALSE(std::holds_alternative<double>(p.module.sets[0].reference));
    }
    SUBCASE("the module loads (the parameter exists and is f32)") {
        CHECK_FALSE(try_load(kRefToml).refused);
    }
    SUBCASE("a missing parameter is refused naming it") {
        check_refused(try_load(mutate(kRefToml, "P.T_ref", "P.T_missing")), "m40.ref", {"T_missing"}, true);
    }
    SUBCASE("a parameter that is not f32 is refused") {
        check_refused(try_load(mutate(kRefToml, "type    = \"f32\"\ndefault = 300.0", "type    = \"i32\"\ndefault = 300")), "m40.ref", {"T_ref"}, true);
        check_refused(try_load(mutate(kRefToml, "type    = \"f32\"\ndefault = 300.0", "type    = \"vec3\"\ndefault = [1.0, 2.0, 3.0]")), "m40.ref", {"T_ref"}, true);
    }
    SUBCASE("a string that is not P.<name> and a value of another type are refused") {
        check_refused(try_load(mutate(kRefToml, "\"P.T_ref\"", "\"T_ref\"")), "m40.ref", {"reference"});
        check_refused(try_load(mutate(kRefToml, "\"P.T_ref\"", "\"Q.T_ref\"")), "m40.ref", {"reference"});
        check_refused(try_load(mutate(kRefToml, "\"P.T_ref\"", "true")), "m40.ref", {"reference"});
        check_refused(try_load(mutate(kRefToml, "\"P.T_ref\"", "[1.0]")), "m40.ref", {"reference"});
    }
}

TEST_CASE("a [[field]] of kind lagrangian is refused by the parser, naming the module; the [[lagrangian]] table replaces it") {
    const char* field = R"TOML(
[module]
name = "m40.lag_field"

[[field]]
name    = "xm"
element = "f32"
kind    = "lagrangian(markers)"
)TOML";
    const Refusal r = try_load(field);
    check_refused(r, "m40.lag_field", {"lagrangian"});
    CHECK(has(r.file, "module.toml"));
    CHECK(r.line > 0);
    CHECK_FALSE(try_load(kLagMinimal).refused);
    CHECK_FALSE(try_load(mutate(field, "kind    = \"lagrangian(markers)\"", "kind    = \"scalar\"")).refused);
}
