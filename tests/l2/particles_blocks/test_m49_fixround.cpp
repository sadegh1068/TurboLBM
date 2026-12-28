#include <algorithm>

#include "m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

std::unique_ptr<sm::BlockGroup> make_group_h(const Case& c, const Cuts& cuts, std::uint32_t health_interval) {
    sm::BlockGroupConfig bc;
    bc.model = model_of(c);
    bc.partition.global = c.box;
    bc.partition.cuts = cuts;
    bc.partition.periodic = c.periodic;
    bc.partition.halo = 1;
    bc.driver.allow_lagrangian = true;
    bc.driver.health_interval = health_interval;
    bc.fault = c.fault;
    std::vector<be::Device*> devs{&be::test_device()};
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), registry(), bc);
}

lag::ParticleImage image_of_records(std::vector<ParticleRecord> v, std::uint64_t next_id) {
    lag::ParticleImage img;
    img.owned = std::move(v);
    img.state.next_id = next_id;
    return img;
}

HP tracer_at(std::uint64_t id, std::array<int, 3> i, std::array<float, 3> s) {
    HP p;
    p.id = id;
    p.i = i;
    p.s = s;
    p.force_carrying = false;
    return p;
}

bool names_ascending_and_ext48(const std::string& t) {
    return turbolbm::test::m47::contains(t, "ascending") && (turbolbm::test::m47::contains(t, "EXT-48") || turbolbm::test::m47::contains(t, "IO-20"));
}

}

TEST_CASE("T1 restore of an unsorted image is refused and the state is unchanged: a single Driver and a block of a group; InvalidArgument naming its requirement code or and ascending [FAILS until ParticleSet::restore checks the order]") {
    init_cache();
    const std::vector<HP> five = {tracer_at(0, {3, 3, 3}, {0.1f, 0.2f, 0.3f}), tracer_at(1, {5, 3, 3}, {0.1f, 0.2f, 0.3f}), tracer_at(2, {7, 3, 3}, {0.1f, 0.2f, 0.3f}), tracer_at(3, {9, 3, 3}, {0.1f, 0.2f, 0.3f}), tracer_at(4, {11, 3, 3}, {0.1f, 0.2f, 0.3f})};
    std::vector<ParticleRecord> unsorted;
    for (const std::uint64_t id : {8u, 6u, 7u}) unsorted.push_back(make_record(tracer_at(id, {2 + static_cast<int>(id), 6, 6}, {0.4f, 0.5f, 0.6f})));
    const lag::ParticleImage bad = image_of_records(unsorted, 9);

    SUBCASE("single driver") {
        TwoWayOptions o;
        TwoWay tw(o);
        lag::ParticleSet& set = lag::particles_of(tw.drv);
        set.create(records_of(five));
        const std::vector<ParticleRecord> before = set.read_slots();
        const ParticleState st0 = set.state();
        const Stop s = catch_stop([&] { set.restore(bad); });
        INFO(s.text);
        CHECK(s.thrown);
        CHECK(s.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(names_ascending_and_ext48(s.text));
        CHECK(turbolbm::test::m46::same_lists(set.read_slots(), before));
        CHECK(same_state(set.state(), st0));
        std::vector<ParticleRecord> sorted = unsorted;
        std::sort(sorted.begin(), sorted.end(), [](const ParticleRecord& a, const ParticleRecord& b) { return a.id < b.id; });
        CHECK_NOTHROW(set.restore(image_of_records(sorted, 9)));
        CHECK(set.owned_count() == 3);
        lag::ParticleImage opt = bad;
        if (!allow_unsorted_owned(opt)) {
            FAIL_CHECK("ParticleImage::allow_unsorted_owned does not exist yet");
        } else {
            CHECK_NOTHROW(set.restore(opt));
            const std::vector<ParticleRecord> slots = set.read_slots();
            REQUIRE(slots.size() == 3);
            CHECK(slots[0].id == 8);
            CHECK(slots[1].id == 6);
            CHECK(slots[2].id == 7);
        }
    }
    SUBCASE("block of a group") {
        Case c;
        c.box = {32, 16, 16};
        c.periodic = {true, true, true};
        c.capacity = 256;
        c.body_force = {0.0, 0.0, 0.0};
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        std::vector<HP> ps;
        for (std::uint64_t q = 0; q < 6; ++q) ps.push_back(tracer_at(q, {20 + static_cast<int>(q), 8, 8}, {0.3f, 0.3f, 0.3f}));
        seed_particles(*g, c, ps);
        REQUIRE(g->driver(1).particle_set().owned_count() == 6);
        lag::ParticleSet& set = g->driver(1).particle_set();
        const std::vector<ParticleRecord> before = set.read_slots();
        const ParticleState st0 = set.state();
        const lag::ParticleImage badg = image_of_records({make_record(tracer_at(7, {25, 8, 8}, {0.3f, 0.3f, 0.3f})), make_record(tracer_at(6, {24, 8, 8}, {0.3f, 0.3f, 0.3f}))}, 8);
        const Stop s = catch_stop([&] { set.restore(badg); });
        INFO(s.text);
        CHECK(s.thrown);
        CHECK(s.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(names_ascending_and_ext48(s.text));
        CHECK(turbolbm::test::m46::same_lists(set.read_slots(), before));
        CHECK(same_state(set.state(), st0));
        CHECK_NOTHROW(g->run(2, kStepClass));
    }
}

TEST_CASE("T1 an unsorted owned set that reaches merge_arrivals is an Internal error, not a silent append [FAILS until merge_arrivals throws; needs ParticleImage::allow_unsorted_owned]") {
    init_cache();
    Case c;
    c.box = {32, 16, 16};
    c.periodic = {true, true, true};
    c.kernel = 0;
    c.capacity = 256;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_mean = {0.1f, 0.0f, 0.0f};
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
    write_state(*g, c);
    g->setup();
    std::vector<HP> ps;
    for (std::uint64_t q = 0; q < 3; ++q) ps.push_back(tracer_at(q, {15, 4 + 3 * static_cast<int>(q), 8}, {0.95f, 0.5f, 0.5f}));
    for (std::uint64_t q = 10; q < 13; ++q) ps.push_back(tracer_at(q, {20 + 2 * static_cast<int>(q - 10), 8, 8}, {0.5f, 0.5f, 0.5f}));
    seed_particles(*g, c, ps);
    REQUIRE(g->driver(1).particle_set().owned_count() == 3);
    lag::ParticleSet& set = g->driver(1).particle_set();
    lag::ParticleImage img = set.checkpoint_image();
    std::reverse(img.owned.begin(), img.owned.end());
    if (!allow_unsorted_owned(img)) FAIL_CHECK("ParticleImage::allow_unsorted_owned does not exist yet (the restore below is accepted today without it)");
    set.restore(img);
    REQUIRE(set.read_slots().front().id == 12);
    const Stop s = catch_stop([&] { g->run(3, kStepClass); });
    INFO(s.text);
    REQUIRE_MESSAGE(s.thrown, "the unsorted owned set was merged or appended silently");
    CHECK(s.kind == turbolbm::ErrorKind::Internal);
}

namespace {

Case t2_case() {
    Case c;
    c.box = {32, 16, 16};
    c.periodic = {true, true, false};
    c.kernel = 0;
    c.capacity = 256;
    c.body_force = {0.0, 0.0, 0.0};
    return c;
}

HP t2_particle(std::uint64_t id, int x, bool above) {
    HP p;
    p.id = id;
    p.i = {x, 8, 0};
    p.s = {0.0f, 0.0f, 0.6f};
    p.F = {0.0f, 0.0f, above ? 2.525f : 2.475f};
    return p;
}

lag::ParticleImage t2_image(const HP& p) { return image_of_records({make_record(p)}, 2); }

}

TEST_CASE("T2 after a particle health failure the NEXT run(5) of the split group throws at once and step() is unchanged, health_interval 0 and 4; setup() and restore() clear the flags and the group runs again [the throw at once FAILS until the group checks the flags before it steps]") {
    init_cache();
    for (const std::uint32_t interval : {0u, 4u}) {
        INFO("health_interval " << interval);
        const Case c = t2_case();
        const std::vector<HP> inside{t2_particle(0, 4, false), t2_particle(1, 20, false)};
        const std::vector<HP> above{t2_particle(0, 4, true), t2_particle(1, 20, true)};
        auto replace = [&](sm::BlockGroup& g, const std::vector<HP>& ps) {
            for (std::size_t b = 0; b < g.size(); ++b) g.driver(b).particle_set().restore(t2_image(ps[b]));
        };
        std::unique_ptr<sm::BlockGroup> g = make_group_h(c, cuts_two_x(), interval);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, inside);
        const std::vector<sm::RawState> raw = g->raw_states();
        replace(*g, above);
        const Stop first = catch_stop([&] { g->run(1, kStepClass); });
        REQUIRE(first.thrown);
        CHECK(first.kind == turbolbm::ErrorKind::Numerical);
        const std::uint64_t at_failure = g->step();
        const Stop next = catch_stop([&] { g->run(5, kStepClass); });
        INFO(next.text);
        REQUIRE(next.thrown);
        CHECK(next.kind == turbolbm::ErrorKind::Numerical);
        CHECK(g->step() == at_failure);
        replace(*g, inside);
        write_state(*g, c);
        g->setup();
        const Stop after_setup = catch_stop([&] { g->run(2, kStepClass); });
        INFO(after_setup.text);
        CHECK_FALSE(after_setup.thrown);
        CHECK(g->step() == 2);
        replace(*g, above);
        const Stop second = catch_stop([&] { g->run(1, kStepClass); });
        REQUIRE(second.thrown);
        const std::uint64_t at_second = g->step();
        const Stop next2 = catch_stop([&] { g->run(5, kStepClass); });
        REQUIRE(next2.thrown);
        CHECK(g->step() == at_second);
        g->restore(raw);
        const Stop after_restore = catch_stop([&] { g->run(2, kStepClass); });
        INFO(after_restore.text);
        CHECK_FALSE(after_restore.thrown);
        CHECK(g->step() == 2);
    }
}

namespace {

bool same_attributes(const ParticleRecord& a, const ParticleRecord& b) {
    return a.id == b.id && a.index == b.index && turbolbm::test::m46::bits_equal(a.offset, b.offset) && a.active == b.active && a.kind == b.kind && turbolbm::test::m46::bits_equal(a.force, b.force);
}

}

TEST_CASE("T3 at E2: after the throw every block holds its own owned particles (ids and attributes bit-identical to before the step), no ghosts, no arrivals applied, and the message names the counts of every block; row 1: the ghosts overflow, row 2: the ARRIVALS overflow") {
    init_cache();
    for (const int row : {1, 2}) {
        INFO("row " << row);
        Case c;
        c.box = {32, 16, 16};
        c.periodic = {true, true, true};
        c.kernel = row == 1 ? 2 : 0;
        c.capacity = 40;
        c.body_force = {0.0, 0.0, 0.0};
        std::vector<HP> ps;
        if (row == 1) {
            for (std::size_t q = 0; q < 60; ++q) {
                HP p;
                p.id = q;
                p.i = {14 + static_cast<int>(q % 4), 4 + static_cast<int>((q / 4) % 8), 4 + static_cast<int>(q / 32)};
                p.s = {0.3f + 0.01f * static_cast<float>(q % 7), 0.4f, 0.6f};
                p.F = {1e-6f, 0.0f, 0.0f};
                ps.push_back(p);
            }
        } else {
            c.u_mean = {0.3f, 0.0f, 0.0f};
            for (std::uint64_t q = 0; q < 4; ++q) ps.push_back(tracer_at(q, {15, 3 + 3 * static_cast<int>(q), 8}, {0.95f, 0.5f, 0.5f}));
            for (std::uint64_t q = 4; q < 42; ++q) ps.push_back(tracer_at(q, {22 + static_cast<int>(q % 6), 1 + static_cast<int>(q % 13), 1 + static_cast<int>((q / 6) % 13)}, {0.5f, 0.5f, 0.5f}));
        }
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts_two_x());
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        std::vector<std::vector<ParticleRecord>> before;
        for (std::size_t b = 0; b < g->size(); ++b) before.push_back(g->driver(b).particle_set().read_slots());
        const Stop s = catch_stop([&] { g->run(1, kStepClass); });
        INFO(s.text);
        REQUIRE(s.thrown);
        CHECK(s.kind == turbolbm::ErrorKind::Configuration);
        CHECK(turbolbm::test::m47::contains(s.text, "EXT-44"));
        CHECK(turbolbm::test::m47::contains(s.text, "block 0"));
        CHECK(turbolbm::test::m47::contains(s.text, "block 1"));
        CHECK(turbolbm::test::m47::contains(s.text, row == 1 ? "owned 30" : "owned 42"));
        for (std::size_t b = 0; b < g->size(); ++b) {
            const lag::ParticleSet& set = g->driver(b).particle_set();
            INFO("block " << b);
            CHECK(set.owned_count() == before[b].size());
            CHECK(set.ghost_count() == 0);
            const std::vector<ParticleRecord> after = set.read_slots();
            REQUIRE(after.size() == before[b].size());
            for (std::size_t q = 0; q < after.size(); ++q) {
                if (row == 1) {
                    CHECK(same_attributes(after[q], before[b][q]));
                } else {
                    CHECK(after[q].id == before[b][q].id);
                }
            }
        }
    }
}

namespace {

struct Traffic {
    std::uint64_t to_host_bytes = 0, to_host_calls = 0, to_device_bytes = 0, to_device_calls = 0, maps = 0, map_bytes = 0;
};

Traffic window(sm::BlockGroup& g, std::uint64_t steps) {
    const be::TransferStats a = be::test_device().transfer_stats();
    g.run(steps, kStepClass);
    const be::TransferStats b = be::test_device().transfer_stats();
    return {b.to_host_bytes - a.to_host_bytes, b.to_host_calls - a.to_host_calls, b.to_device_bytes - a.to_device_bytes, b.to_device_calls - a.to_device_calls, b.maps - a.maps, b.map_bytes - a.map_bytes};
}

std::vector<HP> traffic_particles(std::size_t far, std::size_t near) {
    std::vector<HP> v;
    std::mt19937_64 g(5001);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    for (std::size_t q = 0; q < near; ++q) {
        HP p;
        p.id = q;
        p.i = {15 + static_cast<int>(q % 2), 2 + static_cast<int>(g() % 28), 2 + static_cast<int>(g() % 28)};
        p.s = {static_cast<float>(ur(g)), static_cast<float>(ur(g)), static_cast<float>(ur(g))};
        p.F = {1e-6f, 0.0f, 0.0f};
        v.push_back(p);
    }
    std::mt19937_64 h(5002);
    for (std::size_t q = 0; q < far; ++q) {
        HP p;
        p.id = near + q;
        for (int a = 0; a < 3; ++a) p.i[a] = ((h() & 1) != 0 ? 20 : 4) + static_cast<int>(h() % 9);
        p.s = {static_cast<float>(ur(h)), static_cast<float>(ur(h)), static_cast<float>(ur(h))};
        p.force_carrying = (q % 2) == 1;
        p.F = {0.0f, 0.0f, 0.0f};
        v.push_back(p);
    }
    return v;
}

Traffic measure(const Cuts& cuts, std::size_t far, std::size_t near = 48) {
    Case c;
    c.box = {32, 32, 32};
    c.periodic = {true, true, true};
    c.kernel = 1;
    c.capacity = 8192;
    c.body_force = {0.0, 0.0, 0.0};
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, traffic_particles(far, near));
    g->run(3, kStepClass);
    return window(*g, 10);
}

}

TEST_CASE("T4 host work of the block group with particles, measured with the transfer counter of the device: 2 and 8 blocks move the same bytes per step with 1000 and with 4000 particles when the same 48 are near the faces, nothing the size of a particle array or a field crosses per step, a 1-block group transfers 0 bytes") {
    init_cache();
    const Cuts eight{std::vector<std::uint32_t>{16}, std::vector<std::uint32_t>{16}, std::vector<std::uint32_t>{16}};
    const std::size_t array_bytes = 4000 * sizeof(ParticleRecord);
    struct Row {
        const char* name;
        Cuts cuts;
    };
    for (const Row& row : {Row{"2 blocks", cuts_two_x()}, Row{"8 blocks", eight}}) {
        INFO(std::string(row.name));
        const Traffic small = measure(row.cuts, 952);
        const Traffic large = measure(row.cuts, 3952);
        MESSAGE(std::string(row.name) << ": device to host per 10 steps " << small.to_host_bytes << " B in " << small.to_host_calls << " calls (1000 particles), " << large.to_host_bytes << " B in " << large.to_host_calls << " calls (4000 particles)");
        CHECK(small.to_host_bytes > 0);
        CHECK(large.to_host_bytes == small.to_host_bytes);
        CHECK(large.to_host_calls == small.to_host_calls);
        CHECK(large.to_device_bytes == small.to_device_bytes);
        CHECK(large.to_device_calls == small.to_device_calls);
        CHECK(large.maps == small.maps);
        CHECK(large.map_bytes == small.map_bytes);
        const Traffic none = measure(row.cuts, 0, 0);
        MESSAGE(std::string(row.name) << ": without particles " << none.to_host_bytes << " B to the host and " << none.to_device_bytes << " B to the device per 10 steps");
        CHECK(large.to_host_bytes >= none.to_host_bytes);
        CHECK((large.to_host_bytes - none.to_host_bytes) / 10 < array_bytes / 4);
        CHECK((large.to_device_bytes - none.to_device_bytes) / 10 < array_bytes / 4);
        CHECK(large.map_bytes == none.map_bytes);
    }
    const Traffic one = measure(cuts_one(), 3952);
    CHECK(one.to_host_bytes == 0);
    CHECK(one.to_host_calls == 0);
    CHECK(one.to_device_bytes == 0);
    CHECK(one.to_device_calls == 0);
    CHECK(one.maps == 0);
}

namespace {

struct CrossRun {
    Snapshot after1, after10;
    std::array<std::array<std::uint32_t, 3>, 4> owner_origin_before{}, owner_origin_after{};
};

std::array<std::uint32_t, 3> origin_of_owner(sm::BlockGroup& g, std::uint64_t id) {
    for (std::size_t b = 0; b < g.size(); ++b)
        for (const ParticleRecord& r : g.driver(b).particle_set().read_owned())
            if (r.id == id) return g.partition().blocks()[b].origin;
    FAIL("particle " << id << " is not owned by any block");
    return {};
}

CrossRun run_crossing(const Cuts& cuts) {
    Case c;
    c.box = {24, 16, 18};
    c.periodic = {true, true, false};
    c.kernel = 1;
    c.capacity = 1024;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_mean = {0.04f, 0.04f, 0.0f};
    c.u_edit = [](std::vector<float>& u, const Case& cc) {
        const std::size_t N = cc.cells();
        for (std::uint32_t z = 0; z < cc.box[2]; ++z)
            for (std::uint32_t y = 0; y < cc.box[1]; ++y)
                for (std::uint32_t x = 0; x < cc.box[0]; ++x) u[2 * N + cc.at(x, y, z)] += z < 9 ? -0.05f : 0.0f;
    };
    std::vector<HP> ps;
    ps.push_back(tracer_at(0, {8, 4, 7}, {0.99f, 0.5f, 0.01f}));
    ps.push_back(tracer_at(1, {8, 7, 7}, {0.99f, 0.99f, 0.01f}));
    for (std::uint64_t id = 2; id < 4; ++id) {
        HP p = tracer_at(id, id == 2 ? std::array<int, 3>{8, 12, 7} : std::array<int, 3>{8, 7, 7}, {0.98f, id == 2 ? 0.5f : 0.98f, 0.02f});
        p.force_carrying = true;
        p.F = {1e-4f, 1e-4f, 1e-4f};
        ps.push_back(p);
    }
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, ps);
    CrossRun r;
    for (std::uint64_t id = 0; id < 4; ++id) r.owner_origin_before[id] = origin_of_owner(*g, id);
    g->run(1, kStepClass);
    for (std::uint64_t id = 0; id < 4; ++id) r.owner_origin_after[id] = origin_of_owner(*g, id);
    r.after1 = snapshot(*g);
    g->run(9, kStepClass);
    r.after10 = snapshot(*g);
    return r;
}

}

TEST_CASE("T5 edge and corner crossings: particles that cross the x cut and the z cut (edge), and the x, y and z cuts (corner), in ONE step of the 2 x 2 x 2 partition, tracers and force-carrying, are bit-identical to the single block after 1 and after 10 steps") {
    init_cache();
    const Cuts eight{std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{8}, std::vector<std::uint32_t>{7}};
    const CrossRun one = run_crossing(cuts_one());
    const CrossRun many = run_crossing(eight);
    const std::array<std::array<bool, 3>, 4> expect = {{{true, false, true}, {true, true, true}, {true, false, true}, {true, true, true}}};
    for (std::size_t id = 0; id < 4; ++id) {
        INFO("particle " << id);
        for (int a = 0; a < 3; ++a) CHECK((many.owner_origin_before[id][a] != many.owner_origin_after[id][a]) == expect[id][static_cast<std::size_t>(a)]);
    }
    const Diff d1 = diff(one.after1, many.after1);
    CHECK_MESSAGE(d1.total() == 0, "after the crossing step, 8 blocks against 1 block: " << describe(d1));
    const Diff d10 = diff(one.after10, many.after10);
    CHECK_MESSAGE(d10.total() == 0, "after 10 steps, 8 blocks against 1 block: " << describe(d10));
    CHECK(many.after1.image.owned.size() == 4);
    for (std::size_t id = 0; id < 4; ++id)
        for (int a = 0; a < 3; ++a) CHECK(one.owner_origin_before[id][a] == one.owner_origin_after[id][a]);
}
