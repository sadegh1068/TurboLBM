#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../sim_scheduler/fixture_m12a.hpp"
#include "m51c_support.hpp"
#include "model/registry/registry.hpp"
#include "sim/scheduler/describe.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m51c;
using turbolbm_test_m12a::parity_text;
using turbolbm_test_m12a::seq;

namespace {

namespace sm = turbolbm::sim;

md::ModelConfig split_config(const std::vector<std::string>& extra) {
    md::ModelConfig c = mock_config(extra);
    c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, 2};
    return c;
}

struct Built {
    sm::Schedule schedule;
    md::ProgramSource ps;
    std::string described;
};

Built build(const std::vector<Src>& srcs, const std::vector<std::string>& enabled, const sm::ScheduleOptions& opt = {}) {
    Mods mods;
    for (const Src& s : srcs) mods.add(s);
    const md::ModuleRegistry reg = mods.registry();
    const md::ModelConfig cfg = split_config(enabled);
    Built b;
    b.ps = md::assemble(reg, cfg);
    b.schedule = sm::make_schedule(sm::program_graph(reg, cfg), opt);
    sm::bind_kernels(b.schedule, b.ps);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg), cfg);
    b.described = sm::describe(b.schedule, mreg, cfg);
    return b;
}

using turbolbm::test::index_of;

std::size_t count_in(const std::vector<std::string>& v, const std::string& s) { return static_cast<std::size_t>(std::count(v.begin(), v.end(), s)); }

}

TEST_CASE("two passes of one module run in the declared order within the step, with the exchange of s between them, in every step class") {
    const Built b = build({load("m51c_gather")}, {"m51c.gather"});
    for (const char* cls : {"lean", "writing"}) {
        INFO(cls);
        const std::vector<std::string> v = seq(b.schedule.step_class(cls).passes);
        REQUIRE(count_in(v, "mp_m51c_gather_fill") == 1);
        REQUIRE(count_in(v, "mp_m51c_gather_gather") == 1);
        REQUIRE(count_in(v, "X{s}") == 1);
        const std::ptrdiff_t i_main = index_of(v, "fused_main_" + std::string(cls));
        const std::ptrdiff_t i_fill = index_of(v, "mp_m51c_gather_fill");
        const std::ptrdiff_t i_x = index_of(v, "X{s}");
        const std::ptrdiff_t i_gather = index_of(v, "mp_m51c_gather_gather");
        REQUIRE(i_main >= 0);
        CHECK(i_main < i_fill);
        CHECK(i_fill < i_x);
        CHECK(i_x < i_gather);
    }
    const sm::StepClass& lean = b.schedule.step_class("lean");
    for (const sm::ScheduledPass& p : lean.passes)
        if (p.role == sm::PassRole::exchange && p.exchange.size() == 1 && p.exchange[0].field == "s") {
            CHECK(p.exchange[0].part.empty());
            CHECK((p.exchange[0].mode == md::HaloMode::read));
        }
    for (const sm::ScheduledPass& p : lean.passes) {
        if (p.name == "fill") {
            CHECK(p.kernel == "mp_m51c_gather_fill");
            CHECK((p.role == sm::PassRole::pass));
            CHECK(p.reads == std::vector<std::string>{"a"});
            CHECK(p.writes == std::vector<std::string>{"s"});
        }
        if (p.name == "gather") {
            CHECK(p.kernel == "mp_m51c_gather_gather");
            CHECK(p.writes == std::vector<std::string>{"b"});
            CHECK(std::find(p.reads.begin(), p.reads.end(), "s") != p.reads.end());
        }
    }
    const std::vector<std::string> setup = seq(b.schedule.setup);
    CHECK(index_of(setup, "mp_m51c_gather_fill") < 0);
    CHECK(index_of(setup, "mp_m51c_gather_gather") < 0);
}

TEST_CASE("the scheduler shows the passes: describe() lists them in the declared order, bound to their kernels") {
    const Built b = build({load("m51c_gather")}, {"m51c.gather"});
    const std::size_t lean = b.described.find("step class lean");
    REQUIRE(lean != std::string::npos);
    const std::size_t fill = b.described.find("  pass fill: kernel mp_m51c_gather_fill", lean);
    const std::size_t gather = b.described.find("  pass gather: kernel mp_m51c_gather_gather", lean);
    REQUIRE(fill != std::string::npos);
    REQUIRE(gather != std::string::npos);
    CHECK(fill < gather);
    const std::size_t x = b.described.find("exchange: s (read)", lean);
    REQUIRE(x != std::string::npos);
    CHECK((fill < x && x < gather));
}

TEST_CASE("negative control: declaring the order the other way round gives the other order") {
    Src s = load("m51c_gather");
    s.sub("after  = [\"fused\"]", "after  = [\"gather\"]");
    s.sub("after  = [\"fill\"]", "after  = [\"fused\"]");
    const Built b = build({s}, {"m51c.gather"});
    const std::vector<std::string> v = seq(b.schedule.step_class("lean").passes);
    REQUIRE(index_of(v, "mp_m51c_gather_fill") >= 0);
    REQUIRE(index_of(v, "mp_m51c_gather_gather") >= 0);
    CHECK(index_of(v, "mp_m51c_gather_gather") < index_of(v, "mp_m51c_gather_fill"));
}

TEST_CASE("a pass before the fused pass has parity f0, one after it f1 (the parity of the next load)") {
    const Built b = build({load("m51c_pops")}, {"m51c.pops"});
    for (const char* cls : {"lean", "writing"}) {
        INFO(cls);
        const std::vector<sm::ScheduledPass>& passes = b.schedule.step_class(cls).passes;
        const std::vector<std::string> v = seq(passes);
        const std::ptrdiff_t i_pre = index_of(v, "mp_m51c_pops_pre"), i_post = index_of(v, "mp_m51c_pops_post"), i_main = index_of(v, "fused_main_" + std::string(cls));
        REQUIRE(i_pre >= 0);
        REQUIRE(i_post >= 0);
        REQUIRE(i_main >= 0);
        CHECK(i_pre < i_main);
        CHECK(i_main < i_post);
        CHECK(parity_text(passes[static_cast<std::size_t>(i_pre)]) == "f0");
        CHECK(parity_text(passes[static_cast<std::size_t>(i_post)]) == "f1");
        CHECK(parity_text(passes[static_cast<std::size_t>(i_main)]) == "f0");
    }
    CHECK(has(b.described, "pass pre: kernel mp_m51c_pops_pre"));
    CHECK(has(b.described, "parity f+0"));
    CHECK(has(b.described, "parity f+1"));
}

TEST_CASE("test_drop names a real record: X{s} is removed from every step class, a name that matches nothing is an error") {
    sm::ScheduleOptions opt;
    opt.test_drop = {"s"};
    const Built b = build({load("m51c_gather")}, {"m51c.gather"}, opt);
    for (const char* cls : {"lean", "writing"}) {
        const std::vector<std::string> v = seq(b.schedule.step_class(cls).passes);
        CHECK(index_of(v, "X{s}") < 0);
        CHECK(index_of(v, "mp_m51c_gather_gather") >= 0);
    }

    SUBCASE("a drop entry that matches no exchange record is an error (Configuration)") {
        Mods mods;
        mods.add(load("m51c_gather"));
        const md::ModuleRegistry reg = mods.registry();
        const md::ModelConfig cfg = split_config({"m51c.gather"});
        sm::ScheduleOptions bad;
        bad.test_drop = {"t_no_such_field"};
        CHECK_THROWS_AS(sm::make_schedule(sm::program_graph(reg, cfg), bad), turbolbm::Error);
    }
}

TEST_CASE("a pass with CELL_SET and the cell-type groups of its module appears in the schedule with its domain and its group accesses") {
    const Built b = build({load("m51c_cell")}, {"m51c.cell"});
    const std::vector<sm::ScheduledPass>& passes = b.schedule.step_class("lean").passes;
    bool seen = false;
    for (const sm::ScheduledPass& p : passes)
        if (p.name == "markpass") {
            seen = true;
            CHECK(p.kernel == "mp_m51c_cell_markpass");
            CHECK(p.domain == "cells(phase:I)");
            CHECK(std::find(p.reads.begin(), p.reads.end(), "celltype:phase") != p.reads.end());
            CHECK(std::find(p.writes.begin(), p.writes.end(), "celltype:mark") != p.writes.end());
        }
    CHECK(seen);
}
