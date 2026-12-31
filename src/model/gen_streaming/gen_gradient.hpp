#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

void emit_wale_class_function(Emitter& e, const ProgramPlan& plan, bool for_reg = false);

struct GradientEmission {
    const IndexEmitter& index;
    int dim = 3;
    std::array<std::uint32_t, 3> pad{};
    std::string sfx = "u";
    int bounded = 0;
    std::string ddx;
    bool bricks = false;
    bool tagged = false;
};

void emit_velocity_gradient(Emitter& e, const GradientEmission& g);

}
