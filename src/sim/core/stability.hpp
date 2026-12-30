#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::sim {

struct Warning {
    std::string requirement, subject, text;
    std::uint64_t step = 0;
};

std::string g6(double v);

std::vector<Warning> core29_warnings(float omega, double u_max);

/* TRT and the MRT preset trt on the unrefined grid of a refined run (nu in its cells, u_max over all grids): such a run can blow up next to a refined patch
   when u_max sqrt(lambda) / (3 nu) > 0.8 or 1/2 + lambda / (3 nu) > 7. */
std::optional<Warning> refined_trt_warning(double lambda, double nu, double u_max);

std::optional<Warning> warn_range_warning(const model::ParamDecl&, std::string_view module, double v, std::optional<double> time = {});

std::optional<Warning> core11_parameter_warning(std::array<float, 3> sum, std::string_view param, std::uint64_t t);

}
