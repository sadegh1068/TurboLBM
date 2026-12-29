#pragma once

#include <string>
#include <vector>

#include "model/assembler/interfaces.hpp"

namespace turbolbm::model {

KernelInfo emit_gen_pass_head(Emitter&, const ProgramPlan&, const std::string& module, const PassDecl& pass, std::vector<KernelArg> args);
int gen_pass_open_bounded(const ProgramPlan&);
std::string gen_pass_scalar_param(const ProgramPlan&, const std::string& name, std::vector<KernelArg>& args);

const PassGenerator& body_velocity_pass_generator();

const PassGenerator& scalar_init_pass_generator();

const PassGenerator& open_target_pass_generator();
const PassGenerator& open_rebuild_pass_generator();

const PassGenerator& wale_nu_pass_generator();

const PassGenerator& wall_stress_pass_generator();
const PassGenerator& wall_layer_pass_generator();

const PassGenerator& reg_strain_pass_generator();
const PassGenerator& reg_strain_ibb_pass_generator();

const PassGenerator& pf_outflow_copy_pass_generator();

}
