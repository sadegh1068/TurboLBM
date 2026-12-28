#pragma once

#include "checkpoint/ckpt_rig.hpp"
#include "m58_case.hpp"
#include "sim/io/checkpoint/partition.hpp"

namespace turbolbm_m58 {

namespace ck = turbolbm::sim::ckpt;

struct Final {
    Snap snap;
    std::optional<MassView> mass;
    std::string mass_error;
    sm::FsCurvatureSums curv;
    std::string curv_error;
};

inline void bring_up(sm::BlockGroup& g) {
    if (g.size() > 1) g.run_record("moments");
    else (void)g.driver(0).read("rho");
}

inline Final finalise(sm::BlockGroup& g) {
    Final f;
    bring_up(g);
    f.snap = take(g);
    try {
        f.mass = mass_view(g);
    } catch (const std::exception& e) {
        f.mass_error = e.what();
    }
    try {
        f.curv = g.fs_curvature(0.0f);
    } catch (const std::exception& e) {
        f.curv_error = e.what();
    }
    return f;
}

inline Final finalise(Single& s) {
    Final f;
    (void)s.drv.read("rho");
    (void)s.drv.read("u");
    f.snap = take(s.drv);
    f.mass = mass_view(s.drv);
    f.curv = s.drv.fs_curvature(0.0f);
    return f;
}

inline std::size_t compare_final(const md::ModelRegistry& reg, const Dims& dims, const Final& ref, const Final& x, std::string& text, const Per& per = Per{false, false, false}) {
    const Diff d = compare(reg, dims, ref.snap, x.snap, per);
    std::size_t n = d.total();
    text = describe_diff(d);
    if (!x.curv_error.empty()) {
        text += "; curvature: " + x.curv_error;
        ++n;
    } else if (!((ref.curv.abs_dev_raw == x.curv.abs_dev_raw) && (ref.curv.sum_raw == x.curv.sum_raw) && ref.curv.count == x.curv.count)) {
        text += "; curvature sums differ";
        ++n;
    }
    if (!x.mass_error.empty()) {
        text += "; mass total: " + x.mass_error;
        ++n;
    } else if (ref.mass && x.mass && !((ref.mass->raw == x.mass->raw) && (ref.mass->fluid_raw == x.mass->fluid_raw) && ref.mass->n_f == x.mass->n_f && ref.mass->n_i == x.mass->n_i && ref.mass->n_g == x.mass->n_g)) {
        text += "; M_tot or the census differ";
        ++n;
    }
    return n;
}

inline ck::Meta meta_of(sm::BlockGroup& g, const md::ModelConfig& cfg, const Dims& shape, std::uint64_t step) {
    ck::Meta meta;
    meta.code_version = "turbolbm-test 0.0.1";
    meta.step = step;
    meta.config = cfg;
    meta.shape = shape;
    for (const dm::Block& b : g.partition().blocks()) {
        ck::BlockPlace p;
        p.index = b.index;
        p.owned = b.owned;
        p.offset = b.origin;
        p.split = b.split;
        p.halo = (b.split[0] || b.split[1] || b.split[2]) ? b.halo : 0;
        meta.partition.push_back(p);
    }
    meta.celltype_table = ck::celltype_to_toml(g.model(0).registry.celltypes);
    return meta;
}

inline std::vector<sm::RawState> repartitioned(sm::BlockGroup& src, const std::vector<sm::RawState>& states, sm::BlockGroup& dst, const md::ModelConfig& cfg, const Dims& shape, const std::string& tag) {
    const std::filesystem::path root = turbolbm_m37a::fresh_dir("m5_8_" + tag);
    const std::filesystem::path dir = ck::write(root, meta_of(src, cfg, shape, states[0].step), states, src.model(0).registry.fields, 1);
    const ck::Loaded loaded = ck::read(dir);
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t b = 0; b < dst.size(); ++b) regs.push_back(&dst.model(b).registry.fields);
    return ck::repartition(loaded, dst.partition(), std::span<const md::FieldRegistry* const>(regs.data(), regs.size()), &turbolbm_m13b::modules());
}

inline std::size_t zero_excess(std::vector<sm::RawState>& states) {
    std::size_t zeroed = 0;
    for (sm::RawState& s : states)
        for (auto& f : s.fields)
            if (f.first == "excess_mass") {
                for (std::size_t i = 0; i < f.second.size(); ++i) zeroed += f.second[i] != std::byte{0} ? 1u : 0u;
                std::fill(f.second.begin(), f.second.end(), std::byte{0});
            }
    return zeroed;
}

inline std::uint64_t checkpoint_step(const Trace& tr) {
    std::uint64_t best = 8;
    std::size_t best_count = 0;
    for (std::uint64_t n = 8; n <= 30; ++n) {
        std::size_t cnt = 0;
        for (const float v : turbolbm_m54::f32_of_bytes(tr.snaps[n].mex)) cnt += v != 0.0f ? 1u : 0u;
        if (cnt > best_count) {
            best_count = cnt;
            best = n;
        }
    }
    return best;
}

}
