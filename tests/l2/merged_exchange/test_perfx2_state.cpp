#include <ostream>

#include <doctest/doctest.h>

#include "xm_common.hpp"

using namespace turbolbm_px2;

namespace {

struct Trio {
    std::unique_ptr<sm::BlockGroup> ref;
    std::vector<std::unique_ptr<sm::BlockGroup>> others;
    Trio(const Harness& h, std::size_t p, sm::ExchangeFault fault) : ref(h.make(p, sm::ExchangePath::per_message, fault)) {
        for (const sm::ExchangePath path : merged_paths()) others.push_back(h.make(p, path, fault));
    }
    void start(const Harness& h, std::size_t p) {
        h.start(*ref, p);
        for (auto& o : others) h.start(*o, p);
    }
    void advance(std::uint64_t n, const std::string& cls) {
        ref->run(n, cls);
        for (auto& o : others) {
            o->run(n, cls);
            REQUIRE(ref->step() == o->step());
        }
    }
    void same(const std::string& when) {
        const std::vector<sm::RawState> r = ref->raw_states();
        for (std::size_t i = 0; i < others.size(); ++i) {
            const std::string d = diff_states(r, others[i]->raw_states());
            CHECK_MESSAGE(d.empty(), when << ", path " << path_name(merged_paths()[i]) << ": " << d);
        }
    }
};

}

TEST_CASE("X4: the raw state of every block is bit-identical between the per-message path and both merged paths after set-up and after 1, 2 and 7 steps, every model and partition") {
    for (Harness* h : all_harnesses()) {
        const std::vector<std::string> parts = h->parts();
        for (std::size_t p = 0; p < parts.size(); ++p) {
            INFO("model " << h->name() << ", partition " << parts[p]);
            Trio t(*h, p, sm::ExchangeFault::none);
            t.start(*h, p);
            t.same("after set-up");
            t.advance(1, h->step_class());
            t.same("after 1 step");
            t.advance(1, h->step_class());
            t.same("after 2 steps");
            t.advance(5, h->step_class());
            t.same("after 7 steps");
            const std::unique_ptr<sm::BlockGroup> c = h->make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
            h->start(*c, p);
            CHECK_MESSAGE(!diff_states(c->raw_states(), t.ref->raw_states()).empty(), "seven steps changed nothing");
        }
    }
}

TEST_CASE("X4: a cell-type change with the full population exchange (change_cells) leaves the paths bit-identical, and so do the steps after it") {
    Harness& h = plain();
    const std::vector<std::string> parts = h.parts();
    for (std::size_t p = 0; p < parts.size(); ++p) {
        INFO("partition " << parts[p]);
        Trio t(h, p, sm::ExchangeFault::none);
        t.start(h, p);
        t.advance(3, h.step_class());
        const std::vector<sm::RawState> before = t.ref->raw_states();
        REQUIRE(h.change_cells(*t.ref, p));
        for (auto& o : t.others) REQUIRE(h.change_cells(*o, p));
        CHECK_MESSAGE(!diff_states(before, t.ref->raw_states()).empty(), "the cell-type change changed nothing");
        t.same("after change_cells");
        t.advance(2, h.step_class());
        t.same("two steps after change_cells");
    }
}

TEST_CASE("X4: a host write of T makes an ad-hoc exchange record; the paths stay bit-identical through it") {
    Harness& h = thermal();
    const std::vector<std::string> parts = h.parts();
    for (std::size_t p = 0; p < parts.size(); ++p) {
        INFO("partition " << parts[p]);
        Trio t(h, p, sm::ExchangeFault::none);
        t.start(h, p);
        t.advance(2, h.step_class());
        const std::uint64_t t_before = t.ref->field_exchanges("T");
        REQUIRE(h.host_write(*t.ref, 5u));
        for (auto& o : t.others) REQUIRE(h.host_write(*o, 5u));
        t.advance(1, h.step_class());
        t.same("after the step that follows the host write");
        for (auto& o : t.others) CHECK(o->field_exchanges("T") == t.ref->field_exchanges("T"));
        CHECK_MESSAGE(t.ref->field_exchanges("T") > t_before, "the host write caused no extra exchange of T");
        REQUIRE(h.host_write(*t.ref, 9u));
        for (auto& o : t.others) REQUIRE(h.host_write(*o, 9u));
        t.advance(2, h.step_class());
        t.same("after a second host write and two steps");
    }
}

TEST_CASE("X8: under faces_only, no_prepared_moments and g_limited_faces both merged paths skip the same entries as the per-message path (equal states), and the fault matters") {
    struct Row {
        Harness* h;
        const char* part;
        sm::ExchangeFault fault;
        const char* name;
    };
    const Row rows[3] = {{&plain(), "d2q9 one_step 2x2x1 unequal", sm::ExchangeFault::faces_only, "faces_only"},
                         {&plain_static(), "d2q9 one_step 2x2x1 unequal", sm::ExchangeFault::no_prepared_moments, "no_prepared_moments"},
                         {&thermal(), "2x2x1", sm::ExchangeFault::g_limited_faces, "g_limited_faces"}};
    for (const Row& row : rows) {
        const std::size_t p = find_part(*row.h, row.part);
        INFO("fault " << row.name << ", model " << row.h->name() << ", partition " << row.h->parts()[p]);
        Trio t(*row.h, p, row.fault);
        const std::unique_ptr<sm::BlockGroup> healthy = row.h->make(p, sm::ExchangePath::per_message, sm::ExchangeFault::none);
        t.start(*row.h, p);
        row.h->start(*healthy, p);
        bool matters = !diff_states(t.ref->raw_states(), healthy->raw_states()).empty();
        t.same("after set-up under the fault");
        for (const std::uint64_t n : {1u, 2u}) {
            t.advance(n, row.h->step_class());
            healthy->run(n, row.h->step_class());
            t.same("under the fault, after " + std::to_string(t.ref->step()) + " steps");
            matters = matters || !diff_states(t.ref->raw_states(), healthy->raw_states()).empty();
        }
        CHECK_MESSAGE(matters, "the fault changed nothing in the per-message path: the control would be vacuous");
    }
}
