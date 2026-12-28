#include <ostream>

#include "../sim_scheduler/fixture_m12a.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "m51b_support.hpp"
#include "model/program/program.hpp"

using Seq = std::vector<std::string>;
namespace mdl = turbolbm::model;
namespace sch = turbolbm::sim;

namespace {

bool writes_mark(const sch::PassNode& n) {
    return std::any_of(n.writes.begin(), n.writes.end(), [](const sch::PartUse& u) { return u.field == "celltype" && u.part == "mark"; });
}

struct Built {
    mdl::ProgramAccess pa;
    sch::ProgramGraph g;
    sch::Schedule s;
};

Built build(const std::string& flavours, bool reader) {
    turbolbm_m51b::Mock m;
    m.flavours = flavours;
    const turbolbm_m17b::ParsedModule pm(turbolbm_m51b::mock_toml(m), {{"mark.clh", turbolbm_m51b::mark_text()}});
    const mdl::ModuleRegistry reg = turbolbm_m17b::registry_with({&pm.module});
    const mdl::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", mdl::WallMode::one_step, {"m51b.mark"});
    Built b;
    b.pa = mdl::program_access(reg, cfg);
    if (reader) {
        mdl::FieldUse u;
        u.field = "celltype";
        u.part = "mark";
        u.write = false;
        u.where.neighbours = true;
        u.where.text = "lattice(f)";
        for (mdl::PassAccess& p : b.pa.passes)
            if (p.fused) p.uses.push_back(u);
    }
    b.g = sch::program_graph(reg, cfg, b.pa);
    b.s = sch::make_schedule(b.g, sch::ScheduleOptions{{"rho", "u"}});
    return b;
}

}

TEST_CASE("graph: a fused kernel whose fragment writes celltype_out:mark is a writer of celltype:mark at the own cell") {
    const Built b = build("", false);
    REQUIRE(b.g.instances.size() == 1u);
    for (const sch::PassNode& n : b.g.instances[0]) {
        INFO(static_cast<int>(n.flavour));
        if (n.flavour == mdl::Flavour::moments_only) CHECK_FALSE(writes_mark(n));
        else CHECK(writes_mark(n));
    }
}

TEST_CASE("graph: a fragment limited to flavours lean marks only the lean kernel as a writer of celltype:mark") {
    const Built b = build("\"lean\"", false);
    REQUIRE(b.g.instances.size() == 1u);
    bool lean_seen = false;
    for (const sch::PassNode& n : b.g.instances[0]) {
        INFO(static_cast<int>(n.flavour));
        if (n.flavour == mdl::Flavour::lean) {
            lean_seen = true;
            CHECK(writes_mark(n));
        } else {
            CHECK_FALSE(writes_mark(n));
        }
    }
    CHECK(lean_seen);
}

TEST_CASE("schedule: a later neighbour read of celltype:mark is exchanged at the step boundary, before the kernel that reads it") {
    const Built b = build("", true);
    bool found = false;
    for (const char* cls : {"lean", "writing"}) {
        const Seq q = turbolbm_test_m12a::seq(b.s.step_class(cls).passes);
        INFO(cls << ": " << [&] { std::string t; for (const std::string& x : q) t += x + " "; return t; }());
        const auto fused = std::find_if(q.begin(), q.end(), [](const std::string& x) { return x == "main" || x.rfind("fused_main", 0) == 0; });
        const auto x = std::find_if(q.begin(), q.end(), [](const std::string& s) { return s.rfind("X{", 0) == 0 && s.find("celltype:mark") != std::string::npos; });
        if (fused != q.end() && x != q.end()) {
            CHECK(x < fused);
            found = true;
        }
    }
    CHECK(found);
}
