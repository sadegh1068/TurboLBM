#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kHealthComponents = 5;

bool has_health(const ProgramPlan&);

std::string health_set(const ProgramPlan&);

void emit_health_helpers(Emitter&);

// Of several bad cells the check names the first in the order of the memory (of the bricks, also while such a block is in the plain order).
KernelInfo emit_health_kernel(Emitter&, const SetContext&, std::string_view generator, bool phase_field = false, std::uint32_t tile_edge = 0);
KernelInfo emit_health_combine_kernel(Emitter&);

KernelInfo emit_health_scalar_kernel(Emitter&, const SetContext&, std::string_view generator, const SetContext& flow, std::string_view flow_generator, std::uint32_t tile_edge = 0);
KernelInfo emit_health_scalar_combine_kernel(Emitter&, const std::string& set);

}
