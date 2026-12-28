#include "model/gen_streaming/pass_generators.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/service_kernels.hpp"
#include "model/gen_streaming/two_array.hpp"

namespace turbolbm::model {

namespace {

class BodyVelocityPass final : public PassGenerator {
public:
    std::string_view name() const override { return "body.velocity"; }
    bool driver_launched() const override { return true; }
    KernelInfo emit(Emitter& e, const ProgramPlan& plan, const std::string& set) const override { return emit_body_velocity_kernel(e, plan, set); }
};

class ScalarInitPass final : public PassGenerator {
public:
    std::string_view name() const override { return "scalar.init"; }
    std::string set_for(const PassDecl& p, const std::string&) const override { return p.name.rfind("init_", 0) == 0 ? p.name.substr(5) : p.name; }
    KernelInfo emit(Emitter& e, const ProgramPlan& plan, const std::string& set) const override {
        const SetPlan& sp = plan.sets.at(set);
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(plan.config.block, plan.config.shape);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, *index, plan.registry.celltypes, plan.config.block, scalar_moment_field(plan, set)};
        return sp.generator == "streaming.two_array" ? emit_two_array_init_kernel(e, ctx) : emit_init_kernel(e, ctx);
    }
};

}

KernelInfo emit_gen_pass_head(Emitter& e, const ProgramPlan& plan, const std::string& module, const PassDecl& pass, std::vector<KernelArg> args) {
    std::string prefix = module;
    std::replace(prefix.begin(), prefix.end(), '.', '_');
    KernelInfo info;
    info.name = "mp_" + prefix + "_" + pass.name;
    info.instance = pass.name;
    info.domain = plan.config.block.owned;
    info.shape = plan.config.shape;
    info.role = KernelRole::pass;
    e.section("framework", "kernel_head");
    std::string head = "KERNEL void " + info.name + "(";
    for (std::size_t i = 0; i < args.size(); ++i) head += (i ? ", " : "") + kernel_arg_text(args[i]);
    e.line(head + ")");
    e.line("{");
    e.indent(1);
    e.section("framework", "kernel");
    info.args = std::move(args);
    return info;
}

int gen_pass_open_bounded(const ProgramPlan& plan) {
    const auto it = plan.config.params.find("open_bounded");
    return (it != plan.config.params.end() && !it->second.v.empty() ? static_cast<int>(it->second.v.front()) : 0) | plan.config.edge_axes;
}

std::string gen_pass_scalar_param(const ProgramPlan& plan, const std::string& name, std::vector<KernelArg>& args) {
    const auto it = plan.config.params.find(name);
    if (it != plan.config.params.end() && it->second.fold && !it->second.v.empty()) return float_literal(static_cast<float>(it->second.v.front()));
    args.push_back(KernelArg{"p_" + name, ArgType::f32, Elem::f32, {ArgSource::Kind::param, name, 0}});
    return "p_" + name;
}

const PassGenerator& scalar_init_pass_generator() {
    static const ScalarInitPass g;
    return g;
}

const PassGenerator& body_velocity_pass_generator() {
    static const BodyVelocityPass g;
    return g;
}

}
