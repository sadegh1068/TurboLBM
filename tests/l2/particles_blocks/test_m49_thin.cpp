#include <algorithm>

#include "m49_p1.hpp"

using namespace turbolbm::test::m49;

namespace {

Case thin_case(int kernel, std::array<std::uint32_t, 3> box, sm::ExchangeFault fault = sm::ExchangeFault::none) {
    Case c;
    c.box = box;
    c.periodic = {true, true, true};
    c.kernel = kernel;
    c.integrator = 1;
    c.capacity = 512;
    c.body_force = {0.0, 0.0, 0.0};
    c.u_amp = 0.05f;
    c.u_seed = 4901;
    c.u_mean = {0.12f, 0.0f, 0.0f};
    c.fault = fault;
    return c;
}

std::vector<HP> thin_particles(const Case& c) {
    return random_particles(4902, 40, {0.0, 0.0, 0.0}, {static_cast<double>(c.box[0]), static_cast<double>(c.box[1]), static_cast<double>(c.box[2])}, 1e-3, 4);
}

Bins expected_bins(sm::BlockGroup& g, const Case& c, std::size_t b, std::size_t& multiplicity_max) {
    const dm::Partition& part = g.partition();
    const std::uint64_t cells = part.blocks()[b].cells_padded();
    std::vector<std::vector<std::uint64_t>> lists(cells);
    const lag::ParticleSet& set = g.driver(b).particle_set();
    std::vector<std::pair<std::uint64_t, std::array<std::int32_t, 3>>> all;
    for (const ParticleRecord& r : set.read_slots())
        if (r.active) all.push_back({r.id, r.index});
    for (const GhostRecord& r : set.read_ghosts()) all.push_back({r.id, r.index});
    multiplicity_max = 0;
    for (const auto& [id, idx] : all) {
        const std::array<std::uint32_t, 3> key = key_of(c, idx);
        std::size_t mult = 0;
        for (std::uint64_t n = 0; n < cells; ++n) {
            const std::optional<std::array<std::uint32_t, 3>> gc = part.global_of(static_cast<std::uint32_t>(b), n);
            if (gc && *gc == key) {
                lists[n].push_back(id);
                ++mult;
            }
        }
        multiplicity_max = std::max(multiplicity_max, mult);
    }
    Bins out;
    out.start.assign(cells + 1, 0);
    for (std::uint64_t n = 0; n < cells; ++n) {
        std::sort(lists[n].begin(), lists[n].end());
        out.start[n + 1] = out.start[n] + static_cast<std::uint32_t>(lists[n].size());
        out.ids.insert(out.ids.end(), lists[n].begin(), lists[n].end());
    }
    return out;
}

struct ThinOut {
    Snapshot fin;
    std::size_t blocks_with_wrong_bins = 0;
    std::size_t multiplicity_max = 0;
    std::uint64_t crossings = 0;
    std::uint32_t max_cuts_one_particle = 0;
};

ThinOut run_thin(const Case& c, const Cuts& cuts, std::uint64_t steps) {
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, thin_particles(c));
    CrossTracker ct;
    ct.update(*g);
    while (g->step() < steps) {
        g->run(5, kStepClass);
        ct.update(*g);
    }
    ThinOut o;
    o.fin = snapshot(*g);
    o.crossings = ct.crossings;
    o.max_cuts_one_particle = ct.max_per_particle();
    for (std::size_t b = 0; b < g->size(); ++b) {
        std::size_t mult = 0;
        const Bins want = expected_bins(*g, c, b, mult);
        o.multiplicity_max = std::max(o.multiplicity_max, mult);
        const Bins got = g->driver(b).particle_set().read_bins();
        if (!turbolbm::test::m46::same(got, want)) ++o.blocks_with_wrong_bins;
    }
    return o;
}

void thin_row(int kernel, std::array<std::uint32_t, 3> box, std::uint32_t cut) {
    init_cache();
    INFO("kernel " << kernel << " box " << box[0] << "x" << box[1] << "x" << box[2] << " cut " << cut);
    const Cuts thin{std::vector<std::uint32_t>{cut}, {}, {}};
    const ThinOut one = run_thin(thin_case(kernel, box), cuts_one(), 20);
    const ThinOut two = run_thin(thin_case(kernel, box), thin, 20);
    CHECK(two.crossings >= 3);
    CHECK(two.max_cuts_one_particle >= 2);
    MESSAGE("thin: crossings " << two.crossings << ", most cuts crossed by one particle " << two.max_cuts_one_particle);
    CHECK_MESSAGE(two.multiplicity_max >= 2, "a particle in two storage cells of one block must exist: the case is thin");
    CHECK_MESSAGE(two.blocks_with_wrong_bins == 0, "bins of the thin blocks against the host reference");
    const Diff d = diff(one.fin, two.fin);
    CHECK_MESSAGE(d.total() == 0, "thin blocks against 1 block: " << describe(d));
    const ThinOut ctl = run_thin(thin_case(kernel, box, sm::ExchangeFault::bin_highest_storage_cell_only), thin, 20);
    CHECK_MESSAGE(ctl.blocks_with_wrong_bins > 0, "the control (one storage cell per particle) must differ from the reference bins");
    const Diff dc = diff(one.fin, ctl.fin);
    CHECK_MESSAGE(dc.force_spread > 0, "the control must lose contributions in the gather: " << describe(dc));
}

}

TEST_CASE("thin periodic blocks, 4 x 8 x 8, phi3, 2 blocks of 2 cells: both storage cells of a global cell hold the particle in the bins; 20 steps equal the 1-block run bit for bit; control: one storage cell only differs") {
    thin_row(1, {4, 8, 8}, 2);
}

TEST_CASE("thin periodic blocks, 2 x 8 x 8, phi2, 2 blocks of 1 cell: both storage cells of a global cell hold the particle in the bins; 20 steps equal the 1-block run bit for bit; control: one storage cell only differs") {
    thin_row(0, {2, 8, 8}, 1);
}

TEST_CASE("restart onto a thin periodic partition: the checkpoint of 4 blocks (y and z cut) at step 20 restarted on 2 thin blocks along x gives the bits and the per-block array order of the uninterrupted thin run; control: restore keeping the stored array order differs") {
    init_cache();
    const std::array<std::uint32_t, 3> box{4, 8, 8};
    const Case c = thin_case(1, box);
    Cuts source;
    source[1] = {4};
    source[2] = {4};
    Cuts thin;
    thin[0] = {2};
    auto start = [&](const Cuts& cuts) {
        std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, thin_particles(c));
        return g;
    };
    ck::Loaded loaded;
    {
        std::unique_ptr<sm::BlockGroup> g = start(source);
        g->run(20, kStepClass);
        loaded = checkpoint_files(*g, c, "thin_source");
    }
    std::unique_ptr<sm::BlockGroup> ref = start(thin);
    ref->run(20, kStepClass);
    const std::vector<std::vector<ParticleRecord>> slots20 = slots_of(*ref);
    ref->run(20, kStepClass);
    const Snapshot fin_ref = snapshot(*ref);
    const std::vector<std::vector<ParticleRecord>> slots40 = slots_of(*ref);

    for (const bool stored_order : {false, true}) {
        INFO(std::string(stored_order ? "control: stored array order kept" : "restart with the order of ascending id"));
        std::unique_ptr<sm::BlockGroup> g = make_group(c, thin);
        restore_from(*g, loaded, stored_order);
        const std::vector<std::vector<ParticleRecord>> at_restore = slots_of(*g);
        if (stored_order) {
            const Stop st = catch_stop([&] { g->run(20, kStepClass); });
            if (st.thrown) CHECK(st.kind == turbolbm::ErrorKind::Internal);
            CHECK_MESSAGE(differing_slot_blocks(slots20, at_restore) > 0, "the control must give another array order");
            continue;
        }
        g->run(20, kStepClass);
        const Snapshot fin = snapshot(*g);
        const std::vector<std::vector<ParticleRecord>> end = slots_of(*g);
        if (!stored_order) {
            const Diff d = diff(fin_ref, fin);
            CHECK_MESSAGE(d.total() == 0, "restart on the thin partition: " << describe(d));
            CHECK(differing_slot_blocks(slots20, at_restore) == 0);
            CHECK(differing_slot_blocks(slots40, end) == 0);
        } else {
            CHECK_MESSAGE(differing_slot_blocks(slots20, at_restore) > 0, "the control must give another array order");
        }
    }
}
