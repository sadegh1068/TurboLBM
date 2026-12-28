#include "m6_1a_rig.hpp"

#include <vector>

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

struct Frame {
    std::uint64_t t = 0;
    long long valid = -2;
    std::vector<std::byte> rho, u;
};

}

TEST_CASE("bring_up on the single-block driver: on_frame at t = 3, 6, 9, fields valid at t, equal to a writing consumer's, no writing step") {
    std::vector<Frame> ref;
    sm::RunStats ref_stats;
    {
        DriverRig r;
        sm::Consumer c;
        c.name = "writing";
        c.fields = {"u", "rho"};
        c.start = 3;
        c.every = 3;
        c.on_sample = [&](sm::Driver& d, std::uint64_t t) { ref.push_back({t, turbolbm_m12b::vtime(d, "rho"), d.read_field("rho"), d.read_field("u")}); };
        r.drv().add_consumer(c);
        r.drv().setup();
        r.drv().run(9);
        ref_stats = r.drv().finish();
    }
    REQUIRE(ref.size() == 3);
    CHECK(ref_stats.writing_steps == 2);

    std::vector<Frame> got;
    sm::RunStats stats;
    {
        DriverRig r;
        sm::Driver& d = r.drv();
        sm::Consumer c;
        c.name = "frame";
        c.fields = {"u", "rho"};
        c.start = 3;
        c.every = 3;
        REQUIRE_MESSAGE(set_bring_up(c, [&](std::uint64_t t) { got.push_back({t, turbolbm_m12b::vtime(d, "rho"), d.read_field("rho"), d.read_field("u")}); }), kNoBringUp);
        d.add_consumer(c);
        d.setup();
        d.run(9);
        stats = d.finish();
        CHECK(d.step() == 9);
    }
    REQUIRE(got.size() == 3);
    const std::uint64_t at[3] = {3, 6, 9};
    for (std::size_t i = 0; i < 3; ++i) {
        INFO("frame " << i << " at t = " << at[i]);
        CHECK(got[i].t == at[i]);
        CHECK(got[i].valid == static_cast<long long>(at[i]));
        CHECK(differing(got[i].rho, ref[i].rho) == 0);
        CHECK(differing(got[i].u, ref[i].u) == 0);
    }
    CHECK(stats.writing_steps == 0);
    CHECK(stats.moments_passes == 3);
    CHECK(stats.steps == 9);
    CHECK(differing(got[0].u, got[1].u) > 0);
    CHECK(differing(got[1].rho, ref[0].rho) > 0);
}

TEST_CASE("bring_up on engines of 1 and 2 x 2 x 2 blocks: fields read inside on_frame are valid at t and equal the on-demand pass of a consumer-free engine") {
    const std::array<std::uint32_t, 3> partitions[2] = {{1, 1, 1}, {2, 2, 2}};
    for (const std::array<std::uint32_t, 3>& p : partitions) {
        INFO("blocks " << p[0] << "x" << p[1] << "x" << p[2]);
        std::vector<Frame> ref;
        {
            std::unique_ptr<sa::Engine> e = make_engine(p, sm::ReadPolicy::automatic);
            e->setup();
            for (const std::uint64_t t : {3u, 6u, 9u}) {
                e->run(3);
                e->finish();
                REQUIRE(e->step() == t);
                const sm::HostArray rho = e->host("rho");
                const sm::HostArray u = e->host("u");
                ref.push_back({t, rho.valid_time ? static_cast<long long>(*rho.valid_time) : -1, rho.bytes, u.bytes});
            }
        }
        std::vector<Frame> got;
        {
            std::unique_ptr<sa::Engine> e = make_engine(p, sm::ReadPolicy::strict);
            sa::Engine* eng = e.get();
            sm::Consumer c;
            c.name = "frame";
            c.fields = {"u", "rho"};
            c.start = 3;
            c.every = 3;
            REQUIRE_MESSAGE(set_bring_up(c, [&](std::uint64_t t) {
                                const sm::HostArray rho = eng->host("rho");
                                const sm::HostArray u = eng->host("u");
                                got.push_back({t, rho.valid_time ? static_cast<long long>(*rho.valid_time) : -1, rho.bytes, u.bytes});
                            }),
                            kNoBringUp);
            e->add_consumer(c);
            e->setup();
            e->run(9);
            e->finish();
            CHECK(e->step() == 9);
        }
        REQUIRE(got.size() == 3);
        const std::uint64_t at[3] = {3, 6, 9};
        for (std::size_t i = 0; i < 3; ++i) {
            INFO("frame " << i << " at t = " << at[i]);
            CHECK(got[i].t == at[i]);
            CHECK(got[i].valid == static_cast<long long>(at[i]));
            CHECK(ref[i].valid == static_cast<long long>(at[i]));
            CHECK(differing(got[i].rho, ref[i].rho) == 0);
            CHECK(differing(got[i].u, ref[i].u) == 0);
        }
        CHECK(differing(ref[0].u, ref[1].u) > 0);
    }
}
