#include "sim/core/stability.hpp"

#include <cmath>
#include <cstdio>
#include <utility>

namespace turbolbm::sim {

namespace {

const char* const kSuggest = "; consider TRT or MRT with Lambda = 1/4";

/* v rounded up to 3 digits: a limit read from the text and used as it stands keeps the rule */
std::string up3(double v) {
    const double unit = std::pow(10.0, std::floor(std::log10(v)) - 2.0);
    return g6(std::ceil(v / unit) * unit);
}

Warning core29(const char* subject, std::string text) { return Warning{"CORE-29", subject, std::move(text), 0}; }

}

std::string g6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

std::vector<Warning> core29_warnings(float omega, double u_max) {
    const double tau = 1.0 / static_cast<double>(omega);
    const double nu = (tau - 0.5) / 3.0;
    std::vector<Warning> out;
    if (u_max > 0.4 && tau >= 0.55)
        out.push_back(core29("(a)", "[CORE-29] u_max = " + g6(u_max) + " > 0.4 with tau = " + g6(tau) + " >= 0.55: above the practical stability limit" + kSuggest));
    if (tau < 0.55 && tau < 0.5 + u_max / 8.0)
        out.push_back(core29("(b)", "[CORE-29] tau = " + g6(tau) + " < 0.55 and below 1/2 + u_max/8 = " + g6(0.5 + u_max / 8.0) + " (u_max = " + g6(u_max) + ")" + kSuggest));
    if (u_max / nu > 10.0)
        out.push_back(core29("(c)", "[CORE-29] grid Reynolds number u_max/nu = " + g6(u_max / nu) + " > 10 (u_max = " + g6(u_max) + ", nu = " + g6(nu) + ")" + kSuggest));
    if (tau > 2.0) out.push_back(core29("(d)", "[CORE-29] tau = " + g6(tau) + " > 2: accuracy degrades for large tau"));
    return out;
}

std::optional<Warning> refined_trt_warning(double lambda, double nu, double u_max) {
    const double k = u_max * std::sqrt(lambda) / (3.0 * nu), tau_minus = 0.5 + lambda / (3.0 * nu);
    if (!(k > 0.8 || tau_minus > 7.0)) return std::nullopt;
    return core29("refined patches", "[CORE-29] a run with refined patches and TRT (or the MRT preset trt) can blow up next to a patch at this viscosity: 1/2 + Lambda/(3 nu) = " + g6(tau_minus) + " (limit 7), u_max sqrt(Lambda)/(3 nu) = " + g6(k) +
                      " (limit 0.8), with nu = " + g6(nu) + ", Lambda = " + g6(lambda) + ", u_max = " + g6(u_max) + " at setup; use nu >= " + up3(std::sqrt(lambda) / 2.4) + " U, U the largest velocity of the whole run, and nu >= " +
                      up3(lambda / 19.5) + ", or the regularised collision with sigma = 1");
}

std::optional<Warning> warn_range_warning(const model::ParamDecl& d, std::string_view module, double v, std::optional<double> time) {
    if (!d.warn_range) return std::nullopt;
    const double lo = (*d.warn_range)[0], hi = (*d.warn_range)[1];
    if (v >= lo && v <= hi) return std::nullopt;
    Warning w;
    w.requirement = d.warn_requirement;
    w.subject = std::string(module) + "." + d.name;
    w.text = "[" + d.warn_requirement + "] parameter '" + d.name + "' of module '" + std::string(module) + "' = " + g6(v) + (time ? " at time " + g6(*time) : std::string()) +
             " lies outside the recommended range [" + g6(lo) + ", " + g6(hi) + "]";
    return w;
}

std::optional<Warning> core11_parameter_warning(std::array<float, 3> sum, std::string_view param, std::uint64_t t) {
    const double m = std::sqrt(static_cast<double>(sum[0]) * sum[0] + static_cast<double>(sum[1]) * sum[1] + static_cast<double>(sum[2]) * sum[2]);
    if (!(m > 0.0 && m < 1e-5)) return std::nullopt;
    Warning w;
    w.requirement = "CORE-11";
    w.subject = std::string(param);
    w.text = "[CORE-11] force parameters: 0 < |f| < 1e-5 from step " + std::to_string(t) + " on (|f| = " + g6(m) + ", set by '" + std::string(param) + "')";
    return w;
}

}
