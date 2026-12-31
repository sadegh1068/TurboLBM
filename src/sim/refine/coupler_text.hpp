#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sim/refine/coupler.hpp"

namespace turbolbm::sim::refine {

/* A float literal of OpenCL C. */
std::string fmt_f(double v);
/* Replaces every `marker`. */
void splice_inline(std::string& s, const std::string& marker, const std::string& text);

/* The kernels of a tile level (CouplerSpec::tiles), made from the finished kernels of a fixed patch by replacing statements in their text, in this order. The arithmetic stays the same.
   A statement that is not found is an internal error. */
void tile_coupler_text(std::string& source, const CouplerSpec& sp);
/* The arguments of these kernels, from those of the kernels of a fixed patch. */
void tile_signatures(std::vector<backend::KernelSignature>& sigs, const CouplerSpec& sp);
/* The populations and the eddy viscosity of a level whose tiles are stored one after the other are read and written where its tiles keep them. */
void link_coupler_text(std::string& source, const CouplerSpec& sp);
/* The same for a level that is stored in bricks (CouplerSpec::brick_c, brick_f). */
void brick_coupler_text(std::string& source, const CouplerSpec& sp);
/* The program of a tile level is built without contraction, so that a compiler cannot fuse the same statement in one kernel and not in the other. Its fused operations are written as FMA():
   `from`, a statement of the kernels of a fixed patch, becomes `to`. */
struct FusedStatement {
    std::string_view from, to;
};
std::span<const FusedStatement> fused_statements();
void fuse_coupler_text(std::string& source, const CouplerSpec& sp);

}
