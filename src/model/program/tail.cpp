#include <algorithm>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model/assembler/internal.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/gen_streaming/pass_generators.hpp"
#include "model/gen_streaming/service_kernels.hpp"
#include "model/gen_streaming/two_array.hpp"
#include "model/assembler/internal.hpp"
#include "model/program/diag_kernels.hpp"
#include "model/program/force_pass.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/program/health.hpp"
#include "model/program/pf_checks.hpp"
#include "model/program/prepare.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

void emit_program_tail(Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, std::vector<KernelInfo>& infos, InitFault fault) {
    std::vector<std::string> names;
    for (const KernelPlan& kp : plan.kernels)
        for (const std::string& s : kp.sets)
            if ((plan.sets.at(s).generator == "streaming.inplace" || plan.sets.at(s).generator == "streaming.two_array") && std::find(names.begin(), names.end(), s) == names.end())
                names.push_back(s);
    if (names.empty()) return;

    const ModelConfig& cfg = plan.config;
    std::vector<SetContext> ctxs;
    ctxs.reserve(names.size());
    for (const std::string& s : names) {
        const SetPlan& sp = plan.sets.at(s);
        ctxs.push_back(SetContext{*sp.decl, *sp.lat, sp.storage, cfg.wall, fe.index(), plan.registry.celltypes, cfg.block, scalar_moment_field(plan, s)});
    }
    std::vector<bool> two_array;
    std::vector<const SetContext*> ptrs;
    std::size_t first_inplace = ctxs.size();
    for (std::size_t i = 0; i < ctxs.size(); ++i) {
        two_array.push_back(plan.sets.at(names[i]).generator == "streaming.two_array");
        if (!two_array[i]) {
            ptrs.push_back(&ctxs[i]);
            if (first_inplace == ctxs.size()) first_inplace = i;
        }
    }

    const auto push = [&](KernelInfo k, const std::string& instance, KernelRole role) {
        k.shape = cfg.shape;
        k.instance = instance;
        k.role = role;
        infos.push_back(std::move(k));
    };

    for (std::size_t i = 0; i < ctxs.size(); ++i) {
        if (two_array[i]) emit_two_array_init(e, ctxs[i], fault);
        else emit_init(e, ctxs[i], fault);
    }
    if (!ptrs.empty())
        push(emit_tag_kernel(e, std::span<const SetContext* const>(ptrs)), plan.sets.at(names[first_inplace]).streaming->passes(ctxs[first_inplace]).at(0).name, KernelRole::pass);
    for (std::size_t i = 0; i < ctxs.size(); ++i)
        if (ctxs[i].scalar_field.empty()) push(two_array[i] ? emit_two_array_init_kernel(e, ctxs[i]) : emit_init_kernel(e, ctxs[i]), "init", KernelRole::pass);
    const auto generator = [&](std::size_t i) { return two_array[i] ? "streaming.two_array" : "streaming.inplace"; };
    for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_view_kernel(e, ctxs[i], generator(i), Primitive::load_in, "view_incoming_"), "view", KernelRole::view);
    for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_view_outgoing_kernel(e, ctxs[i], generator(i)), "view", KernelRole::view);
    for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_write_incoming_kernel(e, ctxs[i], generator(i)), "view", KernelRole::view);
    for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_refile_kernel(e, ctxs[i], generator(i)), "view", KernelRole::view);
    for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_activate_kernel(e, ctxs[i], generator(i)), "view", KernelRole::view);
    if (has_body_moving(plan)) {
        for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_activation_density_kernel(e, ctxs[i], generator(i)), "view", KernelRole::view);
        for (std::size_t i = 0; i < ctxs.size(); ++i) push(emit_activation_store_kernel(e, ctxs[i], generator(i), plan, fe), "view", KernelRole::view);
        for (std::size_t i = 0; i < ctxs.size(); ++i)
            if (!ctxs[i].scalar_field.empty()) {
                push(emit_activation_cover_kernel(e, ctxs[i], plan), "view", KernelRole::view);
                push(emit_activation_input_kernel(e, ctxs[i], plan), "view", KernelRole::view);
            }
        push(emit_scatter_celltype_kernel(e, plan), "view", KernelRole::view);
        std::string vset;
        for (const Module* m : plan.active.modules)
            for (const std::string& p : m->provides)
                if (vset.empty() && p.rfind("velocity:", 0) == 0) vset = p.substr(9);
        if (!vset.empty() && plan.sets.count(vset) != 0) push(body_velocity_pass_generator().emit(e, plan, vset), "view", KernelRole::view);
    }
    if (has_reductions(plan)) {
        const std::unique_ptr<IndexEmitter> linear = make_index_emitter(cfg.block, LaunchShape::linear);
        emit_reduce_helpers(e, plan);
        const bool sums = std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [](const Module* m) { return m->name == "observe.sums"; });
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (sums) {
                const SetPlan& sp = plan.sets.at(names[i]);
                const SetContext rc{*sp.decl, *sp.lat, sp.storage, cfg.wall, *linear, plan.registry.celltypes, cfg.block};
                infos.push_back(emit_sum_incoming_kernel(e, rc, generator(i)));
            }
            if (has_force(plan, names[i])) infos.push_back(emit_force_kernel(e, plan, fe, names[i]));
            if (has_fwall(plan, names[i])) infos.push_back(emit_fwall_kernel(e, plan, fe, names[i]));
        }
        KernelInfo combine = emit_exact_combine_kernel(e);
        combine.domain = cfg.block.owned;
        infos.push_back(std::move(combine));
    }
    if (has_health(plan)) {
        const std::string hs = health_set(plan);
        const auto at = std::find(names.begin(), names.end(), hs);
        if (at != names.end()) {
            const std::size_t i = static_cast<std::size_t>(at - names.begin());
            const std::unique_ptr<IndexEmitter> linear = make_index_emitter(cfg.block, LaunchShape::linear);
            const SetPlan& sp = plan.sets.at(names[i]);
            const SetContext rc{*sp.decl, *sp.lat, sp.storage, cfg.wall, *linear, plan.registry.celltypes, cfg.block};
            emit_health_helpers(e);
            infos.push_back(emit_health_kernel(e, rc, generator(i), !pf_module(plan.config).empty(), plan.config.tile_edge));
            KernelInfo combine = emit_health_combine_kernel(e);
            combine.domain = cfg.block.owned;
            infos.push_back(std::move(combine));
            for (std::size_t j = 0; j < names.size(); ++j) {
                const SetPlan& sj = plan.sets.at(names[j]);
                if (lattice_kind(*sj.lat) != LatticeKind::scalar) continue;
                const SetContext sc{*sj.decl, *sj.lat, sj.storage, cfg.wall, *linear, plan.registry.celltypes, cfg.block};
                infos.push_back(emit_health_scalar_kernel(e, sc, generator(j), rc, generator(i), plan.config.tile_edge));
                KernelInfo merge = emit_health_scalar_combine_kernel(e, names[j]);
                merge.domain = cfg.block.owned;
                infos.push_back(std::move(merge));
            }
        }
    }
    if (has_reduce_module(plan) || has_probe_module(plan)) {
        const std::unique_ptr<IndexEmitter> linear = make_index_emitter(cfg.block, LaunchShape::linear);
        if (has_reduce_module(plan) && !has_reductions(plan)) {
            emit_reduce_helpers(e, plan);
            KernelInfo combine = emit_exact_combine_kernel(e);
            combine.domain = cfg.block.owned;
            infos.push_back(std::move(combine));
        }
        emit_diag_kernels(e, plan, *linear, infos);
    }
    if (has_fs_curvature(plan)) {
        const std::unique_ptr<IndexEmitter> linear = make_index_emitter(cfg.block, LaunchShape::linear);
        emit_fs_kernels(e, plan, *linear, has_reductions(plan) || has_reduce_module(plan), infos);
    }
    for (const std::string& s : names) {
        if (has_prepare(plan, s)) push(emit_prepare_kernel(e, plan, fe, s), "prepare", KernelRole::pass);
    }
    emit_exchange_kernels(e, plan, infos);
}

}
