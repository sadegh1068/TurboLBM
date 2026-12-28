#include "m6_1a_rig.hpp"

#include <stdexcept>
#include <string>
#include <vector>

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

sm::Consumer frame_consumer(const char* name, std::uint64_t start, std::uint64_t every, std::function<void(std::uint64_t)> hook) {
    sm::Consumer c;
    c.name = name;
    c.fields = {"u", "rho"};
    c.start = start;
    c.every = every;
    REQUIRE_MESSAGE(set_bring_up(c, std::move(hook)), kNoBringUp);
    return c;
}

struct Seen {
    std::vector<std::uint64_t> times;
};

template <class Add, class Run>
std::string throwing(Add add, Run run, Seen& s2, Seen& s3, bool throws) {
    add(frame_consumer("c1", 1, 100, [throws](std::uint64_t) { if (throws) throw std::runtime_error("boom1"); }));
    add(frame_consumer("c2", 1, 100, [&s2, throws](std::uint64_t t) { s2.times.push_back(t); if (throws) throw std::runtime_error("boom2"); }));
    add(frame_consumer("c3", 1, 100, [&s3](std::uint64_t t) { s3.times.push_back(t); }));
    try {
        run();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}

TEST_CASE("refusal on the group engine: bring_up with halo names its requirement code and bring_up") {
    std::unique_ptr<sa::Engine> e = make_engine({2, 2, 2}, sm::ReadPolicy::automatic);
    sm::Consumer c = frame_consumer("bring_up_halo", 1, 1, [](std::uint64_t) {});
    c.halo = true;
    const Thrown t = catch_error([&] { (void)e->add_consumer(c); });
    CHECK_MESSAGE(t.thrown, "bring_up with halo was accepted");
    CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    CHECK_MESSAGE(has(t.what, "IO-14"), t.what);
    CHECK_MESSAGE(has(t.what, "bring_up"), t.what);
}

TEST_CASE("a writing consumer and a bring_up consumer due at the same t: both served, equal values, the step stays lean") {
    struct Frame {
        std::uint64_t t = 0;
        std::vector<std::byte> rho, u;
    };
    std::vector<Frame> writing, frames;
    sm::RunStats stats;
    {
        DriverRig r;
        sm::Driver& d = r.drv();
        sm::Consumer w;
        w.name = "writing";
        w.fields = {"u", "rho"};
        w.start = 3;
        w.every = 3;
        w.on_sample = [&](sm::Driver& dd, std::uint64_t t) { writing.push_back({t, dd.read_field("rho"), dd.read_field("u")}); };
        d.add_consumer(w);
        d.add_consumer(frame_consumer("frame", 3, 3, [&](std::uint64_t t) { frames.push_back({t, d.read_field("rho"), d.read_field("u")}); }));
        d.setup();
        d.run(9);
        stats = d.finish();
    }
    REQUIRE(writing.size() == 3);
    REQUIRE(frames.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        INFO("time " << 3 * (i + 1));
        CHECK(writing[i].t == frames[i].t);
        CHECK(differing(writing[i].rho, frames[i].rho) == 0);
        CHECK(differing(writing[i].u, frames[i].u) == 0);
    }
    CHECK(stats.writing_steps == 0);
    CHECK(stats.moments_passes == 3);

    std::vector<Frame> single, group;
    for (const std::array<std::uint32_t, 3> p : {std::array<std::uint32_t, 3>{1, 1, 1}, std::array<std::uint32_t, 3>{2, 2, 2}}) {
        std::vector<Frame>& out = p[0] == 1 ? single : group;
        std::unique_ptr<sa::Engine> e = make_engine(p, sm::ReadPolicy::strict);
        sa::Engine* eng = e.get();
        sm::Consumer w;
        w.name = "writing";
        w.fields = {"u", "rho"};
        w.start = 3;
        w.every = 3;
        e->add_consumer(w);
        e->add_consumer(frame_consumer("frame", 3, 3, [&out, eng](std::uint64_t t) { out.push_back({t, eng->host("rho").bytes, eng->host("u").bytes}); }));
        e->setup();
        e->run(9);
        e->finish();
    }
    REQUIRE(single.size() == 3);
    REQUIRE(group.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(single[i].t == group[i].t);
        CHECK(differing(single[i].rho, group[i].rho) == 0);
        CHECK(differing(single[i].u, group[i].u) == 0);
        CHECK(differing(single[i].rho, frames[i].rho) == 0);
    }
}

TEST_CASE("an on_frame that throws does not stop the other due consumers; the first exception is rethrown after them (driver)") {
    {
        DriverRig r;
        Seen s2, s3;
        const std::string msg = throwing([&](sm::Consumer c) { r.drv().add_consumer(std::move(c)); }, [&] { r.drv().setup(); r.drv().run(2); }, s2, s3, false);
        CHECK(msg.empty());
        CHECK(s2.times == std::vector<std::uint64_t>{1});
        CHECK(s3.times == std::vector<std::uint64_t>{1});
    }
    DriverRig r;
    Seen s2, s3;
    const std::string msg = throwing([&](sm::Consumer c) { r.drv().add_consumer(std::move(c)); }, [&] { r.drv().setup(); r.drv().run(2); }, s2, s3, true);
    CHECK_MESSAGE(has(msg, "boom1"), msg);
    CHECK_MESSAGE(!has(msg, "boom2"), msg);
    CHECK(s2.times == std::vector<std::uint64_t>{1});
    CHECK(s3.times == std::vector<std::uint64_t>{1});
}

TEST_CASE("an on_frame that throws does not stop the other due consumers; the first exception is rethrown after them (group engine)") {
    {
        std::unique_ptr<sa::Engine> e = make_engine({2, 2, 2}, sm::ReadPolicy::automatic);
        Seen s2, s3;
        const std::string msg = throwing([&](sm::Consumer c) { (void)e->add_consumer(std::move(c)); }, [&] { e->setup(); e->run(2); }, s2, s3, false);
        CHECK(msg.empty());
        CHECK(s2.times == std::vector<std::uint64_t>{1});
        CHECK(s3.times == std::vector<std::uint64_t>{1});
    }
    std::unique_ptr<sa::Engine> e = make_engine({2, 2, 2}, sm::ReadPolicy::automatic);
    Seen s2, s3;
    const std::string msg = throwing([&](sm::Consumer c) { (void)e->add_consumer(std::move(c)); }, [&] { e->setup(); e->run(2); }, s2, s3, true);
    CHECK_MESSAGE(has(msg, "boom1"), msg);
    CHECK_MESSAGE(!has(msg, "boom2"), msg);
    CHECK_MESSAGE(s2.times == std::vector<std::uint64_t>{1}, "c2 was not served after c1 threw");
    CHECK_MESSAGE(s3.times == std::vector<std::uint64_t>{1}, "c3 was not served after c1 threw");
}
