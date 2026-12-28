#include "m47_rig.hpp"

#include "../../common/m46_particles.hpp"

using namespace turbolbm::test::m47;
namespace m46 = turbolbm::test::m46;

namespace {

turbolbm::backend::Device& dev() { return device("m47_misc"); }

CellField walled_random_field(std::uint64_t seed) {
    CellField f(Domain{{16, 16, 12}, {true, true, false}});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<float> uf(-0.15f, 0.15f);
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
    return f;
}

std::vector<ParticleRecord> random_set(std::uint64_t seed, int n) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> ux(0.0, 16.0), uz(0.6, 10.4);
    std::normal_distribution<float> nd(0.0f, 1e-4f);
    std::vector<ParticleRecord> v;
    for (int i = 0; i < n; ++i) {
        ParticleRecord r = record_at({ux(g), ux(g), uz(g)}, i % 2 == 0 ? kKindForceCarrying : kKindTracer, {nd(g), nd(g), nd(g)});
        r.id = static_cast<std::uint64_t>(i);
        v.push_back(r);
    }
    return v;
}

}

TEST_CASE("results are independent of how the particles got into the set: 5 routes (one add, chunks, interleaved add and E2 merge, both ways) give bit-identical particles, counters and lost force after 15 passes; control: the FP32 sum of the same contributions depends on the order") {
    const CellField f = walled_random_field(47301);
    const std::vector<ParticleRecord> base = random_set(47302, 3000);
    auto run = [&](int route, turbolbm::sim::lagrangian::ParticleState* state, std::vector<ParticleRecord>* out) {
        Rig r(dev(), f, InterpKernel::phi3, Integrator::adams_bashforth, 4096);
        std::vector<ParticleRecord> a, b;
        const std::size_t n = base.size();
        switch (route) {
            case 0: r.set.add(base); break;
            case 1:
                r.set.add(std::vector<ParticleRecord>(base.begin(), base.begin() + 700));
                r.set.add(std::vector<ParticleRecord>(base.begin() + 700, base.begin() + 701));
                r.set.add(std::vector<ParticleRecord>(base.begin() + 701, base.end()));
                break;
            default:
                for (std::size_t i = 0; i < n; ++i) {
                    const bool first = route == 2 ? (i % 2 == 0) : route == 3 ? (i % 2 == 1) : (i < n / 2);
                    (first ? a : b).push_back(base[i]);
                }
                r.set.add(a);
                r.set.merge_arrivals(b, {});
        }
        r.run(15);
        *out = r.set.read_owned();
        *state = r.set.state();
    };
    turbolbm::sim::lagrangian::ParticleState ref_state;
    std::vector<ParticleRecord> ref;
    run(0, &ref_state, &ref);
    REQUIRE(ref.size() == base.size());
    CHECK(ref_state.lost_count[0] > 20);
    bool any_force = false;
    for (const turbolbm::Fixed128& v : ref_state.lost_force) any_force = any_force || !(v == turbolbm::Fixed128{});
    CHECK(any_force);
    for (int route = 1; route < 5; ++route) {
        INFO("route " << route);
        turbolbm::sim::lagrangian::ParticleState st;
        std::vector<ParticleRecord> got;
        run(route, &st, &got);
        CHECK(m46::same_lists(got, ref));
        CHECK(st.lost_count == ref_state.lost_count);
        CHECK(st.lost_force == ref_state.lost_force);
    }
    std::vector<float> contrib;
    for (const ParticleRecord& r : base) {
        if (r.kind != kKindForceCarrying) continue;
        const double share = lost_share_d(f, InterpKernel::phi3, {r.index[0], r.index[1], r.index[2]}, r.offset);
        contrib.push_back(static_cast<float>(share * static_cast<double>(r.force[2])));
    }
    float in_order = 0.0f;
    for (const float c : contrib) in_order += c;
    int differing = 0;
    std::mt19937_64 g2(47304);
    for (int order = 0; order < 10; ++order) {
        const std::vector<std::size_t> p = m46::permutation(g2, contrib.size());
        float s = 0.0f;
        for (const std::size_t i : p) s += contrib[i];
        if (!bits_equal(s, in_order)) ++differing;
    }
    CHECK(differing > 0);
}

TEST_CASE("ghost copies and deactivated particles are not touched by the pass; a ghost adds no lost force and no counter (the owner of the particle counts)") {
    const CellField f = p2b_field();
    Rig r(dev(), f, InterpKernel::phi4, Integrator::euler);
    r.set.create(std::vector<ParticleRecord>{record_at({8.3, 8.6, 6.4}), record_io({3, 3, 0}, {0.2f, 0.2f, 0.1f})});
    const turbolbm::sim::lagrangian::GhostRecord ghost{100, {5, 5, 0}, {0.3f, 0.6f, 0.8f}, {0.0f, 0.0f, -1e-5f}};
    const turbolbm::sim::lagrangian::GhostRecord in_wall{101, {6, 6, 0}, {0.3f, 0.6f, 0.1f}, {1e-5f, 0.0f, 0.0f}};
    r.set.merge_arrivals({}, std::vector<turbolbm::sim::lagrangian::GhostRecord>{ghost, in_wall});
    REQUIRE(r.set.ghost_count() == 2);
    const std::vector<turbolbm::sim::lagrangian::GhostRecord> g0 = r.set.read_ghosts();
    r.run(4);
    const std::vector<turbolbm::sim::lagrangian::GhostRecord> g1 = r.set.read_ghosts();
    CHECK(m46::same_lists(g1, g0));
    CHECK(r.set.counters() == std::array<std::uint64_t, 3>{1, 0, 0});
    CHECK(lost_force(r.set.state()) == std::array<double, 3>{0.0, 0.0, 0.0});
    const std::vector<ParticleRecord> owned = r.set.read_slots();
    REQUIRE(owned.size() == 2);
    CHECK(owned[0].active == 1);
    CHECK(owned[1].active == 0);
    Rig r2(dev(), f, InterpKernel::phi4, Integrator::euler);
    r2.set.create(std::vector<ParticleRecord>{record_io({3, 3, 0}, {0.2f, 0.2f, 0.1f})});
    r2.run(1);
    const ParticleRecord frozen = r2.first();
    r2.run(4);
    CHECK(m46::same(r2.first(), frozen));
}

TEST_CASE("HOST-WORK RULE: a run of 50 passes over 2000 particles moves no byte and issues no transfer or map between host and device (0 particle-data transfers per step); control: reading the counters afterwards does transfer") {
    const CellField f = walled_random_field(47305);
    Rig r(dev(), f, InterpKernel::phi4, Integrator::adams_bashforth, 4096);
    r.set.create(random_set(47306, 2000));
    r.run(3);
    const turbolbm::backend::TransferStats s0 = dev().transfer_stats();
    r.run(50);
    const turbolbm::backend::TransferStats s1 = dev().transfer_stats();
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.to_device_calls == s0.to_device_calls);
    CHECK(s1.maps == s0.maps);
    CHECK(s1.map_bytes == s0.map_bytes);
    CHECK_NOTHROW(r.pass.check_health());
    const std::array<std::uint64_t, 3> c = r.set.counters();
    const turbolbm::backend::TransferStats s2 = dev().transfer_stats();
    CHECK(s2.to_host_calls > s1.to_host_calls);
    (void)c;
}

TEST_CASE("bin key: an active particle with i_p = -1 and s_p >= 1/2 on a non-periodic axis is binned into edge cell 0 (clamped index), one with s_p >= 1/2 at i_p = L-1 stays in cell L-1; inactive particles are never binned") {
    turbolbm::sim::lagrangian::BinGrid grid;
    grid.lo = {0, 0, 0};
    grid.extent = {16, 16, 12};
    grid.domain = {16, 16, 12};
    grid.periodic = {false, true, false};
    ParticleSet set(dev(), 256);
    std::vector<ParticleRecord> recs;
    recs.push_back(record_io({-1, 8, 6}, {0.5f, 0.3f, 0.3f}));
    recs.push_back(record_io({-1, 8, 6}, {0.75f, 0.3f, 0.3f}));
    recs.push_back(record_io({15, 8, 6}, {0.25f, 0.3f, 0.3f}));
    recs.push_back(record_io({3, 8, -1}, {0.6f, 0.3f, 0.3f}));
    ParticleRecord dead = record_io({4, 4, 4}, {0.2f, 0.2f, 0.2f});
    dead.active = 0;
    recs.push_back(dead);
    for (std::size_t i = 0; i < recs.size(); ++i) recs[i].id = 10 + i;
    set.add(recs);
    set.bin(grid);
    const turbolbm::sim::lagrangian::Bins b = set.read_bins();
    auto cell = [&](int x, int y, int z) { return static_cast<std::size_t>(x + 16 * (y + 16 * z)); };
    auto ids_in = [&](std::size_t c) { return std::vector<std::uint64_t>(b.ids.begin() + b.start[c], b.ids.begin() + b.start[c + 1]); };
    CHECK(ids_in(cell(0, 8, 6)) == std::vector<std::uint64_t>{10, 11});
    CHECK(ids_in(cell(15, 8, 6)) == std::vector<std::uint64_t>{12});
    CHECK(ids_in(cell(3, 8, 0)) == std::vector<std::uint64_t>{13});
    CHECK(b.ids.size() == 4);
}
