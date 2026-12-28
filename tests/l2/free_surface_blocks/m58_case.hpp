#pragma once

#include "m58_rig.hpp"

namespace turbolbm_m58 {

constexpr std::uint64_t kSteps = 60;

inline const Trace& shared_trace(const Case& c) {
    static const Trace tr = run_trace(single(c.dims, dynamic_par()), c, kSteps);
    return tr;
}

inline const md::ModelRegistry& dyn_registry() { return single(Dims{14, 12, 10}, dynamic_par()).built.registry; }

}
