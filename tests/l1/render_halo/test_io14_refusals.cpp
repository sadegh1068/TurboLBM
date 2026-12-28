#include "m6_1a_rig.hpp"

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

sm::Consumer base(const char* name) {
    sm::Consumer c;
    c.name = name;
    c.fields = {"u", "rho"};
    c.start = 1;
    c.every = 1;
    return c;
}

void expect_refused(const Thrown& t, const char* what) {
    INFO(what);
    CHECK_MESSAGE(t.thrown, "the consumer was accepted");
    CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    CHECK_MESSAGE(has(t.what, "IO-14"), t.what);
}

}

TEST_CASE("refusals on the single-block driver: on_frame without bring_up, bring_up with halo, bring_up with on_sample") {
    turbolbm_m12b::Rig rig(modules(), plain_config(), turbolbm_m12b::Sched::computed, false, sm::ReadPolicy::automatic, 0, {"rho", "u"});
    sm::Driver& d = rig.drv;

    {
        sm::Consumer plain = base("plain");
        CHECK_NOTHROW((void)d.add_consumer(plain));
        sm::Consumer cb = base("on_sample");
        cb.on_sample = [](sm::Driver&, std::uint64_t) {};
        CHECK_NOTHROW((void)d.add_consumer(cb));
        sm::Consumer halo = base("halo");
        halo.halo = true;
        CHECK_NOTHROW((void)d.add_consumer(halo));
        sm::Consumer frame = base("frame");
        REQUIRE_MESSAGE(set_bring_up(frame, [](std::uint64_t) {}), kNoBringUp);
        CHECK_NOTHROW((void)d.add_consumer(frame));
    }
    {
        sm::Consumer c = base("on_frame_only");
        REQUIRE_MESSAGE(set_on_frame(c, [](std::uint64_t) {}), kNoBringUp);
        expect_refused(catch_error([&] { (void)d.add_consumer(c); }), "on_frame without bring_up");
    }
    {
        sm::Consumer c = base("bring_up_halo");
        REQUIRE_MESSAGE(set_bring_up(c, [](std::uint64_t) {}), kNoBringUp);
        c.halo = true;
        expect_refused(catch_error([&] { (void)d.add_consumer(c); }), "bring_up with halo");
    }
    {
        sm::Consumer c = base("bring_up_on_sample");
        REQUIRE_MESSAGE(set_bring_up(c, [](std::uint64_t) {}), kNoBringUp);
        c.on_sample = [](sm::Driver&, std::uint64_t) {};
        expect_refused(catch_error([&] { (void)d.add_consumer(c); }), "bring_up with on_sample");
    }
}

TEST_CASE("refusals on the block-group engine: on_frame without bring_up, bring_up with on_sample; a bring_up consumer with on_frame is accepted") {
    std::unique_ptr<sa::Engine> e = make_engine({2, 2, 2}, sm::ReadPolicy::automatic);

    {
        sm::Consumer frame = base("frame");
        REQUIRE_MESSAGE(set_bring_up(frame, [](std::uint64_t) {}), kNoBringUp);
        CHECK_NOTHROW((void)e->add_consumer(frame));
        sm::Consumer plain = base("plain");
        CHECK_NOTHROW((void)e->add_consumer(plain));
    }
    {
        sm::Consumer c = base("on_frame_only");
        REQUIRE_MESSAGE(set_on_frame(c, [](std::uint64_t) {}), kNoBringUp);
        expect_refused(catch_error([&] { (void)e->add_consumer(c); }), "on_frame without bring_up");
    }
    {
        sm::Consumer c = base("bring_up_on_sample");
        REQUIRE_MESSAGE(set_bring_up(c, [](std::uint64_t) {}), kNoBringUp);
        c.on_sample = [](sm::Driver&, std::uint64_t) {};
        expect_refused(catch_error([&] { (void)e->add_consumer(c); }), "bring_up with on_sample");
    }
}
