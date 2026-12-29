#include "model/program/program.hpp"

#include <string_view>
#include <vector>

#include "model/assembler/emitter.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/gen_particles/particle_generator.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/gen_streaming/pass_generators.hpp"
#include "model/gen_streaming/two_array.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/program/open_checks.hpp"
#include "model/program/pf_checks.hpp"
#include "model/program/reg_checks.hpp"
#include "model/program/wale_checks.hpp"

namespace turbolbm::model {

void emit_program_tail(Emitter&, const ProgramPlan&, const KernelFrontEnd&, std::vector<KernelInfo>&, InitFault);

AssemblerHooks production_hooks(const KernelFrontEnd& front, InitFault fault) {
    AssemblerHooks h;
    h.streaming = [](std::string_view n) -> const StreamingGenerator* {
        if (n == "streaming.inplace") return &inplace_streaming();
        if (n == "streaming.two_array") return &two_array_streaming();
        return nullptr;
    };
    h.fragments = [](std::string_view n) -> const FragmentGenerator* {
        return n == "field_write" ? &field_write_generator() : nullptr;
    };
    h.passes = [](std::string_view n) -> const PassGenerator* {
        if (n == "body.velocity") return &body_velocity_pass_generator();
        if (n == "scalar.init") return &scalar_init_pass_generator();
        if (n == "boundary.open.target") return &open_target_pass_generator();
        if (n == "boundary.open.rebuild") return &open_rebuild_pass_generator();
        if (n == "subgrid.wale.nu") return &wale_nu_pass_generator();
        if (n == "boundary.wall_function.stress") return &wall_stress_pass_generator();
        if (n == "boundary.wall_function.layer") return &wall_layer_pass_generator();
        if (n == "collision.hrr.strain") return &reg_strain_pass_generator();
        if (n == "collision.hrr.strain_ibb") return &reg_strain_ibb_pass_generator();
        if (n == "boundary.pf_outflow.copy") return &pf_outflow_copy_pass_generator();
        if (n == "free_surface.kappa") return &fs_kappa_pass_generator();
        return n == "particles" ? &particle_pass_generator() : nullptr;
    };
    h.front = &front;
    h.tail = [fault](Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, std::vector<KernelInfo>& infos) {
        emit_program_tail(e, plan, fe, infos, fault);
    };
    h.closing = [](Emitter& e, const ProgramPlan& plan, std::vector<KernelInfo>& infos) { emit_merged_exchange_kernels(e, plan, infos); };
    return h;
}

ProgramSource assemble(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_open_model(reg, cfg);
    check_wale_model(reg, cfg);
    check_reg_model(reg, cfg);
    check_pf_model(cfg);
    const auto fe = make_front_end(cfg);
    return assemble_with(reg, cfg, production_hooks(*fe));
}

ProgramAccess program_access(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_open_model(reg, cfg);
    check_wale_model(reg, cfg);
    check_reg_model(reg, cfg);
    check_pf_model(cfg);
    const auto fe = make_front_end(cfg);
    return program_access(reg, cfg, production_hooks(*fe));
}

}
