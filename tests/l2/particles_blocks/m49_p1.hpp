#pragma once

#include "m49_rig.hpp"

namespace turbolbm::test::m49 {

inline constexpr std::uint64_t kCheckpointStep = 250, kEndStep = 500, kSampleEvery = 50;

struct Trace {
    std::vector<std::uint64_t> steps;
    std::vector<std::vector<ParticleRecord>> owned;
};

struct RunOut {
    Trace trace;
    Snapshot fin;
    std::uint64_t crossings = 0;
    std::size_t order_violations = 0;
    std::size_t slots_checked = 0;
    std::vector<std::vector<ParticleRecord>> slots_250;
    std::vector<std::vector<ParticleRecord>> slots_end;
    bool internal_error = false;
};

inline void advance(sm::BlockGroup& g, std::uint64_t until, RunOut& out, CrossTracker& ct) {
    while (g.step() < until) {
        g.run(kChunk, kStepClass);
        ct.update(g);
        if (g.step() % kSampleEvery == 0) {
            out.trace.steps.push_back(g.step());
            out.trace.owned.push_back(image_of(g).owned);
            for (std::size_t b = 0; b < g.size(); ++b) {
                const lag::ParticleSet& set = g.driver(b).particle_set();
                ++out.slots_checked;
                if (!turbolbm::test::m46::ascending_ids(set.read_slots()) || !ghosts_ascending(set.read_ghosts())) ++out.order_violations;
            }
        }
    }
    out.crossings = ct.crossings;
}

inline RunOut run_p1(const Case& c, const Cuts& cuts, const std::string& tag, ck::Loaded* loaded = nullptr) {
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, p1_particles());
    RunOut out;
    CrossTracker ct;
    ct.update(*g);
    advance(*g, kCheckpointStep, out, ct);
    out.slots_250 = slots_of(*g);
    if (loaded) *loaded = checkpoint_files(*g, c, tag);
    advance(*g, kEndStep, out, ct);
    out.fin = snapshot(*g);
    out.slots_end = slots_of(*g);
    return out;
}

inline RunOut run_restart(const Case& c, const Cuts& cuts, const ck::Loaded& loaded, bool stored_order = false, std::vector<std::vector<ParticleRecord>>* at_restore = nullptr) {
    std::unique_ptr<sm::BlockGroup> g = make_group(c, cuts);
    restore_from(*g, loaded, stored_order);
    if (at_restore) *at_restore = slots_of(*g);
    RunOut out;
    CrossTracker ct;
    ct.update(*g);
    if (stored_order) {
        try {
            advance(*g, kEndStep, out, ct);
        } catch (const turbolbm::Error& e) {
            if (e.kind() != turbolbm::ErrorKind::Internal) throw;
            out.internal_error = true;
            return out;
        }
    } else {
        advance(*g, kEndStep, out, ct);
    }
    out.fin = snapshot(*g);
    out.slots_end = slots_of(*g);
    return out;
}

inline void write_samples(const std::string& combo, const std::string& run, const RunOut& r, const RunOut& ref, std::uint64_t crossings_total) {
    static bool first = true;
    const std::filesystem::path p = turbolbm::test::m47::out_dir("m4_9") / "p1_error.csv";
    std::ofstream f(p, first ? std::ios::trunc : std::ios::app);
    if (first) f << "combo,run,step,differing_records,max_position_error,crossings_total\n";
    first = false;
    for (std::size_t i = 0; i < r.trace.steps.size(); ++i) {
        std::size_t k = 0;
        while (k < ref.trace.steps.size() && ref.trace.steps[k] != r.trace.steps[i]) ++k;
        if (k == ref.trace.steps.size()) continue;
        f << combo << ',' << run << ',' << r.trace.steps[i] << ',' << differing_records(r.trace.owned[i], ref.trace.owned[k]) << ',' << max_position_error(r.trace.owned[i], ref.trace.owned[k]) << ',' << crossings_total << '\n';
    }
}

}
