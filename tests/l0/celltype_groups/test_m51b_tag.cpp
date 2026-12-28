#include <ostream>

#include "../sim_scheduler/fixture_m12a.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/assembler/access.hpp"
#include "model/program/program.hpp"

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

std::string phase_toml(const std::string& skipped_values) {
    std::string t = "[module]\nname = \"m51b.phase\"\n\n[[celltype]]\nname = \"phase\"\nwidth = 2\nvalues = [\"none\", \"F\", \"I\", \"G\"]\n";
    if (!skipped_values.empty()) t += "not_updated = [" + skipped_values + "]\n";
    return t;
}

struct Facts {
    std::set<std::string> neighbour_parts;
    bool neighbour_whole_word = false;
    std::set<std::string> written_parts;
    Seq setup;
};

Facts facts(const turbolbm_m17b::ParsedModule* pm, md::WallMode wall) {
    md::ModuleRegistry reg = load_modules();
    md::ModelConfig cfg = six_modules(wall);
    if (pm != nullptr) {
        reg.add(pm->module);
        cfg.modules.push_back("m51b.phase");
    }
    Facts f;
    for (const md::PassAccess& p : md::program_access(reg, cfg).passes) {
        if (p.name != "wall_adjacent_tag") continue;
        for (const md::FieldUse& u : p.uses) {
            if (u.field != "celltype") continue;
            if (u.write) f.written_parts.insert(u.part);
            else if (u.where.neighbours) {
                f.neighbour_parts.insert(u.part);
                if (u.part.empty()) f.neighbour_whole_word = true;
            }
        }
    }
    sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"rho", "u"}});
    sm::bind_kernels(s, md::assemble(reg, cfg));
    f.setup = seq(s.setup);
    return f;
}

const Seq kPlainSetup = {"X{celltype:kind}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}"};

}

TEST_CASE("tag pass with phase allocated: neighbour reads of kind and phase per group, never the whole word; the setup schedule exchanges both groups before the tag pass") {
    const turbolbm_m17b::ParsedModule pm(phase_toml("\"G\""), {});
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(static_cast<int>(wall));
        const Facts f = facts(&pm, wall);
        CHECK(f.neighbour_parts == std::set<std::string>{"kind", "phase"});
        CHECK_FALSE(f.neighbour_whole_word);
        CHECK(f.written_parts == std::set<std::string>{"wall_adjacent"});
        CHECK(f.setup == Seq{"X{celltype:kind,celltype:phase}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}"});
    }
}

TEST_CASE("tag pass: a group that no wall-like or not-updated list names is not read (control: phase allocated, no list)") {
    const turbolbm_m17b::ParsedModule pm(phase_toml(""), {});
    const Facts f = facts(&pm, md::WallMode::one_step);
    CHECK(f.neighbour_parts == std::set<std::string>{"kind"});
    CHECK_FALSE(f.neighbour_whole_word);
    CHECK(f.setup == kPlainSetup);
}

TEST_CASE("tag pass without phase: the declaration and the plain-flow setup schedule are unchanged") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(static_cast<int>(wall));
        const Facts f = facts(nullptr, wall);
        CHECK(f.neighbour_parts == std::set<std::string>{"kind"});
        CHECK_FALSE(f.neighbour_whole_word);
        CHECK(f.written_parts == std::set<std::string>{"wall_adjacent"});
        CHECK(f.setup == kPlainSetup);
    }
    SUBCASE("a registered module with phase that is not enabled changes nothing") {
        const turbolbm_m17b::ParsedModule pm(phase_toml("\"G\""), {});
        md::ModuleRegistry reg = load_modules();
        reg.add(pm.module);
        const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
        sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"rho", "u"}});
        sm::bind_kernels(s, md::assemble(reg, cfg));
        CHECK(seq(s.setup) == kPlainSetup);
        CHECK(class_names(s) == Seq{"lean", "writing", "writing+halo"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"fused_main_lean", "X{f/ddf}"});
    }
}
