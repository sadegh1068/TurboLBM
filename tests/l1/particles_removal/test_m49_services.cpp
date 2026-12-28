#include <algorithm>

#include "../particles_two_way/m48_rig.hpp"

using namespace turbolbm::test::m48;

namespace {

turbolbm::backend::Device& dev() { return device_for("m49_services"); }

CellField periodic_box(int n) { return CellField(Domain{{n, n, n}, {true, true, true}}); }

struct Stop {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string text;
};
template <class F>
Stop catch_stop(F&& f) {
    Stop s;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        s.thrown = true;
        s.kind = e.kind();
        s.text = e.what();
    }
    return s;
}

}

TEST_CASE("A2 crowded bin: 20000 particles in ONE index cell: binning (ascending id inside the bin, whatever the construction history), the sort and the gather complete; the gather equals the host oracle of 2.6 and the exact scatter; three histories are bit-identical") {
    const CellField f = periodic_box(16);
    const std::vector<HP> ps = random_set(49201, 20000, {8, 8, 8}, {9, 9, 9}, 1.0, 0, 0);
    for (const HP& p : ps) REQUIRE((p.i == std::array<int, 3>{8, 8, 8}));
    for (const int route : {0, 1, 2}) {
        INFO("history " << route);
        ParticleSet set(dev(), 32768);
        store_history(set, ps, route, false);
        set.bin(turbolbm::test::m46::TestGrid{{0, 0, 0}, {16, 16, 16}, {16, 16, 16}, {true, true, true}}.to_service());
        const turbolbm::sim::lagrangian::Bins b = set.read_bins();
        std::vector<std::uint64_t> want;
        for (const HP& p : ps) want.push_back(p.id);
        std::sort(want.begin(), want.end());
        const std::size_t cell = 8 + 16 * (8 + 16 * 8);
        REQUIRE(b.start.size() == 16u * 16 * 16 + 1);
        CHECK(b.start[cell + 1] - b.start[cell] == 20000);
        CHECK(b.ids == want);
    }
    for (const InterpKernel k : {InterpKernel::phi2, InterpKernel::phi4}) {
        INFO("kernel " << kernel_name(k));
        std::vector<float> ref;
        for (const int route : {0, 1, 2}) {
            GRig r(dev(), f, k, 32768);
            store_history(r.set, ps, route, true);
            const std::vector<float> out = r.run();
            if (route == 0) {
                ref = out;
                CHECK(max_abs_diff(out, gather_ref_f32(f, k, ps)) < 5e-4);
                CHECK(max_abs_diff(out, scatter_ref_d(f, k, ps)) < 3e-3);
                CHECK(max_abs_diff(out, std::vector<float>(out.size(), 0.0f)) > 1.0);
            } else {
                CHECK(differing_bits(out, ref) == 0);
            }
        }
    }
}

TEST_CASE("A3 compaction at E2 on one block: 12 tracers that leave through a domain face are counted once and compacted at E2; the capacity they held is reusable (24 new particles fit, the 25th does not), the order by id is stable; before E2 the same creation is refused") {
    (void)dev();
    TwoWayOptions o;
    o.capacity = 64;
    o.eq_x = true;
    o.periodic = std::array<bool, 3>{false, true, true};
    o.u_uniform = std::array<float, 3>{0.05f, 0.0f, 0.0f};
    TwoWay tw(o);
    turbolbm::sim::lagrangian::ParticleSet& set = turbolbm::sim::lagrangian::particles_of(tw.drv);

    std::vector<ParticleRecord> v;
    std::mt19937_64 g(49301);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    std::size_t leaving = 0;
    for (std::size_t q = 0; q < 60; ++q) {
        const bool out = q % 5 == 4;
        const double x = out ? 14.6 + 0.4 * ur(g) : 2.0 + 10.0 * ur(g);
        leaving += out ? 1u : 0u;
        v.push_back(turbolbm::test::m47::record_at({x, 3.0 + 10.0 * ur(g), 3.0 + 10.0 * ur(g)}, turbolbm::sim::lagrangian::kKindTracer));
    }
    REQUIRE(leaving == 12);
    set.create(v);
    REQUIRE(set.owned_count() == 60);

    std::vector<ParticleRecord> more;
    for (int q = 0; q < 8; ++q) more.push_back(turbolbm::test::m47::record_at({5.0 + q, 5.0, 5.0}, turbolbm::sim::lagrangian::kKindTracer));
    const Stop before = catch_stop([&] { (void)set.create(more); });
    CHECK(before.thrown);
    CHECK(before.kind == turbolbm::ErrorKind::Configuration);
    CHECK(turbolbm::test::m47::contains(before.text, "EXT-44"));
    CHECK(set.owned_count() == 60);

    tw.drv.run(20);
    tw.drv.finish();
    CHECK(set.counters()[1] == 12);
    CHECK(set.counters()[0] == 0);
    CHECK(set.counters()[2] == 0);
    REQUIRE(set.owned_count() == 48);
    const std::vector<ParticleRecord> slots = set.read_slots();
    CHECK(turbolbm::test::m46::ascending_ids(slots));
    for (const ParticleRecord& r : slots) {
        CHECK(r.active == 1);
        CHECK(r.id % 5 != 4);
    }

    std::vector<ParticleRecord> fresh;
    for (int q = 0; q < 16; ++q) fresh.push_back(turbolbm::test::m47::record_at({4.0 + 0.5 * q, 6.0, 6.0}, turbolbm::sim::lagrangian::kKindTracer));
    std::vector<std::uint64_t> ids;
    REQUIRE_NOTHROW(ids = set.create(fresh));
    REQUIRE(ids.size() == 16);
    CHECK(ids.front() == 60);
    CHECK(ids.back() == 75);
    CHECK(set.owned_count() == 64);
    CHECK(turbolbm::test::m46::ascending_ids(set.read_slots()));
    const std::vector<ParticleRecord> one_more{fresh.front()};
    const Stop full = catch_stop([&] { (void)set.create(one_more); });
    CHECK(full.thrown);
    CHECK(turbolbm::test::m47::contains(full.text, "EXT-44"));
    CHECK(set.counters()[1] == 12);

    tw.drv.run(5);
    tw.drv.finish();
    CHECK(set.owned_count() == 64);
    CHECK(turbolbm::test::m46::ascending_ids(set.read_slots()));
}

TEST_CASE("A3 compaction at E2 on one block: particles deactivated from the host (set_active) are removed at the next E2 and their ids are never reused; the stable order by id is kept across creation, deactivation and E2") {
    (void)dev();
    TwoWayOptions o;
    o.capacity = 64;
    TwoWay tw(o);
    turbolbm::sim::lagrangian::ParticleSet& set = turbolbm::sim::lagrangian::particles_of(tw.drv);
    std::vector<ParticleRecord> v;
    for (int q = 0; q < 60; ++q) v.push_back(turbolbm::test::m47::record_at({1.0 + 0.2 * q, 2.0 + 0.1 * (q % 7), 3.0}, turbolbm::sim::lagrangian::kKindTracer));
    set.create(v);
    std::vector<std::uint64_t> off;
    for (std::uint64_t q = 0; q < 60; q += 3) off.push_back(q);
    set.set_active(off, false);
    CHECK(set.owned_count() == 60);
    tw.drv.run(1);
    tw.drv.finish();
    REQUIRE(set.owned_count() == 40);
    CHECK(turbolbm::test::m46::ascending_ids(set.read_slots()));
    for (const ParticleRecord& r : set.read_slots()) CHECK(r.id % 3 != 0);
    std::vector<ParticleRecord> fresh;
    for (int q = 0; q < 20; ++q) fresh.push_back(turbolbm::test::m47::record_at({2.0 + q, 9.0, 9.0}, turbolbm::sim::lagrangian::kKindTracer));
    const std::vector<std::uint64_t> ids = set.create(fresh);
    REQUIRE(ids.size() == 20);
    CHECK(ids.front() == 60);
    CHECK(set.owned_count() == 60);
    CHECK(turbolbm::test::m46::ascending_ids(set.read_slots()));
    CHECK(set.state().next_id == 80);
    CHECK(set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
}
