#include "m51a_rig.hpp"

using namespace turbolbm_m51a;

namespace {

struct PlainRow {
    bool one_step, moving, consumer;
    Seq setup, lean, writing, halo, moments;
};

const std::vector<PlainRow>& plain_rows() {
    static const std::vector<PlainRow> rows = {
        {true, false, false, {"X{celltype:kind}", "main"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf}"}, {}, {"main"}},
        {true, false, true, {"X{celltype:kind}", "main", "X{rho,u}"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf,rho,u}"}, {"main", "X{rho,u}"}},
        {true, true, false, {"X{celltype,u}", "main", "X{u}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf}"}, {}, {"X{u}", "main"}},
        {true, true, true, {"X{celltype,u}", "main", "X{rho,u}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf,rho,u}"}, {"X{u}", "main", "X{rho,u}"}},
        {false, false, false, {"main"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf}"}, {}, {"main"}},
        {false, false, true, {"main", "X{rho,u}"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf}"}, {"main", "X{f/ddf,rho,u}"}, {"main", "X{rho,u}"}},
        {false, true, false, {"X{celltype,u}", "main", "X{u}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf}"}, {}, {"X{u}", "main"}},
        {false, true, true, {"X{celltype,u}", "main", "X{rho,u}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf}"}, {"X{u}", "main", "X{f/ddf,rho,u}"}, {"X{u}", "main", "X{rho,u}"}},
    };
    return rows;
}

}

TEST_CASE("plain flow: the schedules equal those without the step-boundary rule, both wall modes, with and without moving walls and a consumer halo") {
    for (const PlainRow& r : plain_rows()) {
        INFO("one_step=" << r.one_step << " moving=" << r.moving << " consumer=" << r.consumer);
        const sm::ProgramGraph g = plain_graph(r.one_step, r.moving);
        const sm::Schedule s = r.consumer ? sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}}) : sm::make_schedule(g);
        CHECK(class_names(s) == (r.consumer ? Seq{"lean", "writing", "writing+halo"} : Seq{"lean", "writing"}));
        CHECK(seq(s.setup) == r.setup);
        CHECK(seq(s.step_class("lean").passes) == r.lean);
        CHECK(seq(s.step_class("writing").passes) == r.writing);
        if (r.consumer) CHECK(seq(s.step_class("writing+halo").passes) == r.halo);
        CHECK(seq(s.moments) == r.moments);
        CHECK(exchange_points(s.step_class("writing").passes) == (r.moving ? 2 : 1));
    }
}

TEST_CASE("a pass that writes what it reads is no boundary reader: the moving-wall pass keeps X{u} before main") {
    const sm::ProgramGraph g = plain_graph(true, true);
    const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}});
    CHECK(seq(s.step_class("writing").passes) == Seq{"X{u}", "main", "X{f/ddf}"});
    CHECK(seq(s.step_class("writing+halo").passes) == Seq{"X{u}", "main", "X{f/ddf,rho,u}"});
    const sm::ScheduledPass& last = s.step_class("writing").passes.back();
    REQUIRE((last.role == sm::PassRole::exchange));
    REQUIRE(last.exchange.size() == 1);
    CHECK(last.exchange[0].field == "f");

    SUBCASE("negative control: a fused pass that reads u at neighbours and does not write it IS a boundary reader, u joins the exchange of the step end") {
        const sm::Schedule c = sm::make_schedule(reader_only_graph());
        CHECK(seq(c.step_class("lean").passes) == Seq{"main", "P", "X{f/ddf,u}"});
        const sm::ScheduledPass& end = c.step_class("lean").passes.back();
        REQUIRE((end.role == sm::PassRole::exchange));
        bool has_u = false;
        for (const sm::ExchangePart& e : end.exchange) has_u = has_u || e.field == "u";
        CHECK(has_u);
    }
}

TEST_CASE("free surface: exactly 3 exchange points per step, parts of the boundary exchange as in the check") {
    const sm::ProgramGraph g = free_surface_graph();
    const Seq writing = {"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,rho,u}", "P3", "P4", "X{f/ddf,celltype:phase,fill_level,excess_mass}"};

    SUBCASE("writing") {
        const sm::Schedule s = sm::make_schedule(g);
        CHECK(class_names(s) == Seq{"writing"});
        CHECK(seq(s.step_class("writing").passes) == writing);
        CHECK(exchange_points(s.step_class("writing").passes) == 3);
        CHECK((s.step_class("writing").passes.front().role != sm::PassRole::exchange));
        CHECK(seq(s.moments) == Seq{"main"});
        CHECK(exchange_points(s.moments) == 0);
        CHECK(seq(s.setup) == Seq{"X{celltype:kind,celltype:phase}", "tag", "prepare", "X{rho,u}", "init", "X{f/ddf,fill_level}", "main", "X{celltype:mark,rho,u,excess_mass}"});
    }
    SUBCASE("writing+halo") {
        const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}});
        CHECK(class_names(s) == Seq{"writing", "writing+halo"});
        CHECK(seq(s.step_class("writing").passes) == writing);
        CHECK(seq(s.step_class("writing+halo").passes) == Seq{"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,rho,u}", "P3", "P4", "X{f/ddf,celltype:phase,rho,u,fill_level,excess_mass}"});
        CHECK(exchange_points(s.step_class("writing+halo").passes) == 3);
        CHECK(seq(s.moments) == Seq{"main", "X{rho,u}"});
    }
    SUBCASE("negative control: the part that no pass of the step writes is not due at the step end") {
        sm::ProgramGraph h = g;
        h.passes.erase(h.passes.begin() + 3);
        const sm::Schedule s = sm::make_schedule(h);
        const Seq got = seq(s.step_class("writing").passes);
        REQUIRE(!got.empty());
        CHECK(got.back() == "X{f/ddf}");
        CHECK(got.front() == "P0");
    }
}

TEST_CASE("ScheduleOptions test_drop removes the named parts from every exchange record of every step class") {
    const sm::ProgramGraph g = free_surface_graph();
    const sm::Schedule base = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}});

    SUBCASE("a part: celltype:phase leaves the other parts of the field and the other fields") {
        const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}, {"celltype:phase"}});
        CHECK(seq(s.step_class("writing").passes) == Seq{"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,rho,u}", "P3", "P4", "X{f/ddf,fill_level,excess_mass}"});
        CHECK(seq(s.step_class("writing+halo").passes) == Seq{"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,rho,u}", "P3", "P4", "X{f/ddf,rho,u,fill_level,excess_mass}"});
    }
    SUBCASE("a field: every part of it, in every class and every record") {
        const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}, {"rho", "fill_level"}});
        CHECK(seq(s.step_class("writing").passes) == Seq{"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,u}", "P3", "P4", "X{f/ddf,celltype:phase,excess_mass}"});
        CHECK(seq(s.step_class("writing+halo").passes) == Seq{"P0", "main", "X{celltype:mark}", "P2", "X{celltype:mark,u}", "P3", "P4", "X{f/ddf,celltype:phase,u,excess_mass}"});
    }
    SUBCASE("negative control: an entry that matches no exchange record of any step class is a Configuration error naming the entry (R1)") {
        for (const char* entry : {"nosuch", "celltype:nosuch", "celltype:kind"}) {
            const std::string msg = config_error([&] { (void)sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}, {entry}}); });
            CHECK(contains(msg, entry));
        }
        const std::string msg = config_error([&] { (void)sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}, {"rho", "nosuch"}}); });
        CHECK(contains(msg, "nosuch"));
    }
    SUBCASE("an empty drop list is the default") {
        const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}, {}});
        for (const char* c : {"writing", "writing+halo"}) CHECK(seq(s.step_class(c).passes) == seq(base.step_class(c).passes));
    }
}

TEST_CASE("test_drop: field:part on a record that carries the whole field splits the record (R1)") {
    sm::PassNode p1 = step_pass("P1");
    writes_own(p1, "celltype");
    sm::PassNode p2 = step_pass("P2");
    reads_nb(p2, "celltype");
    const sm::ProgramGraph g = mock_graph({p1, p2});
    CHECK(seq(sm::make_schedule(g).step_class("lean").passes) == Seq{"main", "P1", "X{celltype}", "P2", "X{f/ddf}"});
    const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{}, {"celltype:phase"}});
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "X{celltype:kind,celltype:mark}", "P2", "X{f/ddf}"});
    CHECK(seq(s.step_class("writing").passes) == Seq{"main", "P1", "X{celltype:kind,celltype:mark}", "P2", "X{f/ddf}"});
}

TEST_CASE("test_drop: a field entry removes the record, and an exchange point left with no record is removed from the schedule (R1)") {
    SUBCASE("field entry on a record of that field only") {
        sm::PassNode p1 = step_pass("P1");
        writes_own(p1, "a");
        sm::PassNode p2 = step_pass("P2");
        reads_nb(p2, "a");
        const sm::ProgramGraph g = mock_graph({p1, p2});
        CHECK(seq(sm::make_schedule(g).step_class("lean").passes) == Seq{"main", "P1", "X{a}", "P2", "X{f/ddf}"});
        const sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{}, {"a"}});
        CHECK(seq(s.step_class("lean").passes) == Seq{"main", "P1", "P2", "X{f/ddf}"});
        CHECK(exchange_points(s.step_class("lean").passes) == 1);
    }
    SUBCASE("free surface: dropping celltype:mark empties the record before P2; the point disappears and does not count") {
        const sm::Schedule s = sm::make_schedule(free_surface_graph(), sm::ScheduleOptions{{}, {"celltype:mark"}});
        CHECK(seq(s.step_class("writing").passes) == Seq{"P0", "main", "P2", "X{rho,u}", "P3", "P4", "X{f/ddf,celltype:phase,fill_level,excess_mass}"});
        CHECK(exchange_points(s.step_class("writing").passes) == 2);
    }
}
