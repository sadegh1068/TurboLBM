#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/core/run/control.hpp"
#include "sim/core/run/manifest.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/geometry/expr/expr.hpp"
#include "sim/geometry/faces.hpp"
#include "sim/geometry/faces_detail.hpp"
#include "sim/geometry/shapes.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

std::string lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

constexpr double kWallFunctionClear = 10.0;   /* cells of the patch between a wall with a wall function and the edge of the patch */

std::uint8_t face_kind_code(geo::Condition cond) {
    switch (cond) {
        case geo::Condition::wall: return 1;
        case geo::Condition::moving_wall: return 2;
        case geo::Condition::equilibrium: return 3;
        case geo::Condition::pressure: return 4;
        case geo::Condition::open:
        case geo::Condition::wet_velocity:
        case geo::Condition::wet_pressure:
        case geo::Condition::slip:
        case geo::Condition::outflow:
        case geo::Condition::periodic: return 0;
    }
    return 0;
}

void apply_touching_faces(
    geo::Grid& grid,
    const rf::PatchGeometry& pg,
    const std::array<std::uint32_t, 3>& root_shape,
    const std::vector<geo::FaceSpec>& specs,
    int dim,
    std::vector<std::int32_t>* src = nullptr,
    std::vector<std::int32_t>* order = nullptr) {
    if (pg.level == 0) {
        geo::apply_faces(grid, specs);
        if (src != nullptr || order != nullptr) {
            const auto eff = geo::detail::effective_faces_pos(specs);
            geo::detail::for_each_layer_cell(grid.shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
                const geo::FaceSpec* best = geo::detail::resolve_cell(eff, geo::detail::faces_at(grid.shape, i, j, k));
                if (best == nullptr) return;
                if (src != nullptr) (*src)[c] = -1;
                if (order != nullptr) (*order)[c] = static_cast<std::int32_t>(best->order);
            });
        }
        return;
    }
    std::array<const geo::FaceSpec*, 6> eff{};
    for (const geo::FaceSpec& s : specs) {
        const auto fi = static_cast<std::size_t>(s.face);
        if (eff[fi] == nullptr || s.order >= eff[fi]->order) eff[fi] = &s;
    }

    const std::array<std::uint32_t, 3> S = pg.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const std::size_t D = static_cast<std::size_t>(dim);

    std::vector<std::pair<std::size_t, const geo::FaceSpec*>> active;
    for (std::size_t fi = 0; fi < 6; ++fi) {
        if (fi / 2 >= D || eff[fi] == nullptr) continue;
        if (eff[fi]->cond == geo::Condition::periodic || eff[fi]->cond == geo::Condition::open) continue;
        active.emplace_back(fi, eff[fi]);
    }
    std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
        return a.second->order < b.second->order;
    });

    const auto resolved = geo::detail::effective_faces_pos(specs);
    unsigned moving_faces = 0;
    for (const auto& [fi, sp] : active)
        if (sp->cond == geo::Condition::moving_wall) moving_faces |= 1u << fi;
    const auto faces_on = [&](const std::array<std::uint32_t, 3>& cell) {
        unsigned on = 0;
        for (std::size_t a = 0; a < D; ++a) {
            const double pos0 = pg.cell_lo_0[a] + (static_cast<double>(cell[a]) + 0.5 - static_cast<double>(pg.pad_lo[a])) * pg.dx;
            if (pos0 < 0.5) on |= 1u << (2 * a);
            if (pos0 > static_cast<double>(root_shape[a]) - 1.5) on |= 1u << (2 * a + 1);
        }
        return on;
    };

    for (const auto& [fi, sp] : active) {
        const std::size_t axis = fi / 2;
        const bool high = (fi % 2) == 1;
        const std::uint8_t kcode = face_kind_code(sp->cond);
        const double hi_thresh = static_cast<double>(root_shape[axis]) - 1.5;

        for (std::uint32_t z = 0; z < S[2]; ++z) {
            for (std::uint32_t y = 0; y < S[1]; ++y) {
                for (std::uint32_t x = 0; x < S[0]; ++x) {
                    const std::uint32_t c = (axis == 0) ? x : (axis == 1 ? y : z);
                    const double pos0 = pg.cell_lo_0[axis] + (static_cast<double>(c) + 0.5 - static_cast<double>(pg.pad_lo[axis])) * pg.dx;
                    const bool in_band = high ? (pos0 > hi_thresh) : (pos0 < 0.5);
                    if (!in_band) continue;
                    const unsigned on = moving_faces != 0 ? faces_on({x, y, z}) : 0u;
                    const bool tangential = (on & moving_faces) != 0 && geo::detail::moving_walls_tangential(resolved, on);
                    if (tangential && geo::detail::resolve_cell(resolved, on)->face != sp->face) continue;
                    const bool at_rest = tangential && sp->cond == geo::Condition::moving_wall && geo::detail::moving_walls_differ(resolved, on);
                    const std::size_t n = x + static_cast<std::size_t>(S[0]) * (y + static_cast<std::size_t>(S[1]) * z);
                    grid.kind[n] = kcode;
                    grid.user[n] = 0;
                    if (src != nullptr) (*src)[n] = -1;
                    if (order != nullptr) (*order)[n] = static_cast<std::int32_t>(sp->order);
                    if (!grid.open.empty()) grid.open[n] = 0;
                    if (sp->cond == geo::Condition::moving_wall || sp->cond == geo::Condition::equilibrium) {
                        for (std::size_t a = 0; a < D; ++a) grid.u[a * N + n] = at_rest ? 0.0f : static_cast<float>(sp->velocity[a]);
                    }
                    if (sp->cond == geo::Condition::equilibrium || sp->cond == geo::Condition::pressure) {
                        grid.rho[n] = static_cast<float>(sp->density);
                    }
                }
            }
        }
    }
}

RefinementPatch to_public_patch(const rf::PatchGeometry& g, int dim) {
    RefinementPatch p;
    p.index = g.index;
    p.parent = g.parent;
    p.level = g.level;
    p.lo = g.lo;
    p.hi = g.hi;
    p.interior = g.interior;
    p.dx = g.dx;
    p.origin = {
        g.cell_lo_0[0] + 0.5 * g.dx,
        g.cell_lo_0[1] + 0.5 * g.dx,
        dim == 2 ? 0.0 : (g.cell_lo_0[2] + 0.5 * g.dx),
    };
    return p;
}

/* The faces of patch `pg` with one parent cell of fluid between the face and a wall, as "y- (48 cells)": [0] the wall beyond the face, [1] the wall inside the box.
   kind: the cell kinds of the parent on its grid. */
std::array<std::string, 2> one_cell_faces(const rf::PatchGeometry& pg, const rf::PatchGeometry& par, const std::vector<std::uint8_t>& kind, int dim) {
    static const char* const kSide[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    std::array<std::string, 2> faces;
    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
        for (std::size_t hi = 0; hi < 2; ++hi) {
            if ((hi ? pg.pad_hi[a] : pg.pad_lo[a]) == 0) continue;   // no edge there
            const std::size_t b = (a + 1) % 3, c = (a + 2) % 3;
            std::uint64_t found = 0, inner = 0;
            for (std::int64_t j = pg.lo[b]; j < pg.hi[b]; ++j)
                for (std::int64_t k = pg.lo[c]; k < pg.hi[c]; ++k) {
                    // The kind of the parent cell s cells outwards of the first cell outside the box (-1 and -2: the first two cells inside); -1: beyond the parent.
                    const auto at = [&](std::int64_t s) {
                        std::array<std::int64_t, 3> v{};
                        v[a] = hi ? static_cast<std::int64_t>(pg.hi[a]) + s : static_cast<std::int64_t>(pg.lo[a]) - 1 - s;
                        v[b] = j;
                        v[c] = k;
                        for (std::size_t d = 0; d < 3; ++d) {
                            const std::int64_t n = par.shape[d];
                            v[d] += par.pad_lo[d];
                            if (par.periodic[d] && par.pad_lo[d] == 0 && par.pad_hi[d] == 0) v[d] = ((v[d] % n) + n) % n;
                            else if (v[d] < 0 || v[d] >= n) return -1;
                        }
                        return static_cast<int>(kind[static_cast<std::size_t>(v[0] + static_cast<std::int64_t>(par.shape[0]) * (v[1] + static_cast<std::int64_t>(par.shape[1]) * v[2]))]);
                    };
                    const auto wall = [](int k2) { return k2 == 1 || k2 == 2; };
                    if (at(0) != 0) continue;
                    if (wall(at(1))) ++found;                        // the wall beyond the face
                    if (pg.hi[a] - pg.lo[a] >= 2 && at(-1) == 0 && wall(at(-2))) ++inner;        // the wall inside the box
                }
            const auto face = [&](std::string& list, std::uint64_t n) {
                if (n != 0) list += (list.empty() ? "" : ", ") + std::string(kSide[2 * a + hi]) + " (" + std::to_string(n) + " cells)";
            };
            face(faces[0], found);
            face(faces[1], inner);
        }
    return faces;
}

std::vector<std::uint32_t> coupled_shell(const std::vector<rf::PatchGeometry>& geoms, std::size_t patch, int dim, const std::array<bool, 3>& per) {
    const std::array<std::uint32_t, 3>& S = geoms[patch].shape;
    const std::int64_t ext[3] = {S[0], S[1], S[2]};
    std::vector<std::uint32_t> shell;
    for (const rf::PatchGeometry& ch : geoms) {
        if (ch.index == 0 || ch.parent != patch) continue;
        if (shell.empty()) shell.assign(static_cast<std::size_t>(S[0]) * S[1] * S[2], 0);
        for (std::uint32_t z = 0; z < ch.shape[2]; ++z)
            for (std::uint32_t y = 0; y < ch.shape[1]; ++y)
                for (std::uint32_t x = 0; x < ch.shape[0]; ++x) {
                    const std::uint32_t f[3] = {x, y, z};
                    bool ghost = false;
                    for (std::size_t a = 0; a < 3; ++a) ghost = ghost || f[a] < ch.pad_lo[a] || f[a] >= ch.shape[a] - ch.pad_hi[a];
                    if (!ghost) continue;
                    std::int64_t ic[3] = {0, 0, 0};
                    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
                        const std::int64_t r = static_cast<std::int64_t>(f[a]) - ch.pad_lo[a];
                        ic[a] = static_cast<std::int64_t>(ch.lo_padded[a]) + (r >= 0 ? r / 2 : (r - 1) / 2);
                    }
                    const int zr = dim == 3 ? 1 : 0;
                    for (int dz = -zr; dz <= zr; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const std::int64_t d[3] = {dx, dy, dz};
                                std::array<std::int64_t, 3> v{};
                                bool in = true;
                                for (std::size_t a = 0; a < 3; ++a) {
                                    v[a] = ic[a] + d[a];
                                    if (per[a]) v[a] = ((v[a] % ext[a]) + ext[a]) % ext[a];
                                    else if (v[a] < 0 || v[a] >= ext[a]) in = false;
                                }
                                if (in) shell[static_cast<std::size_t>(v[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(v[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(v[2]))] = ch.index;
                            }
                }
    }
    return shell;
}

}

std::uint32_t Simulation::Impl::add_refinement(std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t parent) {
    require_open("add_refinement");
    if (dim == 2) {
        lo[2] = 0;
        hi[2] = 1;
    }
    rf::PatchDecl d;
    d.parent = parent;
    d.lo = lo;
    d.hi = hi;
    refinements.push_back(d);
    try {
        (void)rf::build_patch_hierarchy(opt.shape, dim, periodic_axes(), refinements);
    } catch (...) {
        refinements.pop_back();
        throw;
    }
    return static_cast<std::uint32_t>(refinements.size());
}

std::size_t Simulation::Impl::patch_count() const {
    return 1 + refinements.size();
}

RefinementPatch Simulation::Impl::patch_info(std::size_t patch) const {
    const std::vector<rf::PatchGeometry> geoms_now =
        !refine_geoms.empty() ? refine_geoms : rf::build_patch_hierarchy(opt.shape, dim, periodic_axes(), refinements);
    if (patch >= geoms_now.size()) {
        throw Error(ErrorKind::InvalidArgument, "refinement: patch index " + std::to_string(patch) + " out of range");
    }
    return to_public_patch(geoms_now[patch], dim);
}

std::uint64_t Simulation::Impl::patch_time(std::size_t patch) const {
    if (ml_engine) return ml_engine->patch_step(patch);
    if (patch >= patch_count()) throw Error(ErrorKind::InvalidArgument, "refinement: patch index out of range");
    return patch == 0 ? time() : 0;
}

void Simulation::Impl::check_ibb_interfaces(std::size_t patch, const geo::Grid& grid, const std::vector<std::int32_t>& src, const std::vector<std::uint8_t>* thermal_rule) const {
    const bool th = thermal_rule != nullptr;
    const turbolbm::Lattice& rule_lat = th ? turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7") : *lat;
    const std::string what = th ? "thermal rule cell" : "interpolated wall cell";
    constexpr std::int64_t kFineClear = 5;
    static const char* const kSide[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    const rf::PatchGeometry& pg = refine_geoms[patch];
    const std::array<std::uint32_t, 3>& S = grid.shape;
    const std::int64_t ext[3] = {S[0], S[1], S[2]};
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const auto idx = [&](std::array<std::int64_t, 3> p) {
        for (std::size_t a = 0; a < 3; ++a) p[a] = ((p[a] % ext[a]) + ext[a]) % ext[a];
        return static_cast<std::size_t>(p[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(p[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(p[2]));
    };
    const auto cell = [&](const std::array<std::int64_t, 3>& p, std::size_t pi) { return "(" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + ", " + std::to_string(p[2]) + ") of patch " + std::to_string(pi) + " (level " + std::to_string(refine_geoms[pi].level) + ")"; };

    std::array<bool, 3> per{};
    for (std::size_t a = 0; a < 3; ++a) per[a] = pg.periodic[a] && pg.pad_lo[a] == 0 && pg.pad_hi[a] == 0;
    const std::vector<std::uint32_t> shell = coupled_shell(refine_geoms, patch, dim, per);

    for (std::size_t c = 0; c < N; ++c) {
        if (th ? (*thermal_rule)[c] == 0 : (grid.kind[c] != 1 || src[c] < 0 || !geoms[static_cast<std::size_t>(src[c])].shape.interpolated)) continue;
        const std::array<std::int64_t, 3> p = {static_cast<std::int64_t>(c % S[0]), static_cast<std::int64_t>((c / S[0]) % S[1]), static_cast<std::int64_t>(c / (static_cast<std::size_t>(S[0]) * S[1]))};
        bool surface = false;
        for (int k = 1; k < rule_lat.q && !surface; ++k) {
            const auto& ck = rule_lat.c[static_cast<std::size_t>(k)];
            surface = grid.kind[idx({p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]})] == 0;
        }
        if (!surface) continue;
        if (th) {
            for (int k = 1; k < rule_lat.q; ++k) {
                const auto& ck = rule_lat.c[static_cast<std::size_t>(k)];
                bool wrapped = false;
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t q = p[a] + ck[a];
                    wrapped = wrapped || (q < 0 && pg.pad_hi[a] > 0) || (q >= ext[a] && pg.pad_lo[a] > 0);
                }
                if (wrapped && grid.kind[idx({p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]})] == 0)
                    throw Error(ErrorKind::Configuration, "BND-16: the " + what + " " + cell(p, patch) + " has a fluid neighbour across the periodic wrap of the patch grid (the wrap joins faces of the patch that are not periodic with each other, so the neighbour is a ghost cell of the coupler); a thermal rule that transforms the loaded value must not reach it (EXT-51, spec 09 NEW-11, spec 15 section 6.4)");
            }
        }
        if (patch > 0)
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
                for (int hi = 0; hi < 2; ++hi) {
                    if ((hi ? pg.pad_hi[a] : pg.pad_lo[a]) == 0) continue;
                    const std::int64_t clear = hi ? static_cast<std::int64_t>(S[a] - pg.pad_hi[a]) - 1 - p[a] : p[a] - static_cast<std::int64_t>(pg.pad_lo[a]);
                    if (clear < kFineClear)
                        throw Error(ErrorKind::Configuration, "BND-16: the " + what + " " + cell(p, patch) + " lies within " + std::to_string(kFineClear) + " cells of the coarse-fine interface of that patch (face " +
                                                                  kSide[2 * a + static_cast<std::size_t>(hi)] + ", " + std::to_string(std::max<std::int64_t>(clear, 0)) + " clear cells); " +
                                                                  (th ? std::string("a thermal rule that transforms the loaded value (fixed temperature, moving wall, pressure cell) needs ") : std::string("interpolated bounce-back needs ")) +
                                                                  std::to_string(kFineClear) + " clear cells of its level there, and a body crossing a level interface is not supported (" + (th ? "EXT-51, " : "") + "spec 09 NEW-11, spec 15 section 6.4)");
                }
        if (shell.empty()) continue;
        const int zr = dim == 3 ? 2 : 0;
        const auto in_shell = [&](std::array<std::int64_t, 3> v) -> std::uint32_t {
            for (std::size_t a = 0; a < 3; ++a)
                if (!per[a] && (v[a] < 0 || v[a] >= ext[a])) return 0;
            return shell[idx(v)];
        };
        for (int dz = -zr; dz <= zr; ++dz)
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                    if (const std::uint32_t ch = in_shell({p[0] + dx, p[1] + dy, p[2] + dz}); ch != 0)
                        throw Error(ErrorKind::Configuration, "BND-16: the " + what + " " + cell(p, patch) + " lies within 2 cells of the coarse cells through which refined patch " + std::to_string(ch) +
                                                                  " is coupled; keep " + (th ? "such a cell" : "an interpolated body") + " at least 3 clear cells of level " + std::to_string(pg.level) + " inside or 4 outside the box of patch " + std::to_string(ch) +
                                                                  " (a body crossing a level interface is not supported; " + (th ? "EXT-51, " : "") + "spec 09 NEW-11, spec 15 section 6.4)");
    }
}

void Simulation::Impl::check_rule_interfaces(std::size_t patch, const geo::Grid& grid) const {
    constexpr std::int64_t kFineRows = 3;
    static const char* const kSide[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    const rf::PatchGeometry& pg = refine_geoms[patch];
    const std::array<std::uint32_t, 3>& S = grid.shape;
    const std::int64_t ext[3] = {S[0], S[1], S[2]};
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const auto idx = [&](std::array<std::int64_t, 3> p) {
        for (std::size_t a = 0; a < 3; ++a) p[a] = ((p[a] % ext[a]) + ext[a]) % ext[a];
        return static_cast<std::size_t>(p[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(p[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(p[2]));
    };
    std::array<bool, 3> per{};
    for (std::size_t a = 0; a < 3; ++a) per[a] = pg.periodic[a] && pg.pad_lo[a] == 0 && pg.pad_hi[a] == 0;
    const std::vector<std::uint32_t> shell = coupled_shell(refine_geoms, patch, dim, per);
    const bool stg_mw = stg_velocity.has_value();
    for (std::size_t c = 0; c < N; ++c) {
        const std::uint8_t kd = grid.kind[c];
        if (kd != 2 && kd != 4) continue;
        const std::array<std::int64_t, 3> p = {static_cast<std::int64_t>(c % S[0]), static_cast<std::int64_t>((c / S[0]) % S[1]), static_cast<std::int64_t>(c / (static_cast<std::size_t>(S[0]) * S[1]))};
        const std::string what = std::string(kd == 2 ? "moving-wall" : "pressure") + " cell (" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + ", " + std::to_string(p[2]) + ") of patch " +
                                 std::to_string(patch) + " (level " + std::to_string(pg.level) + ")";
        for (int k = 1; k < lat->q; ++k) {
            const auto& ck = lat->c[static_cast<std::size_t>(k)];
            const std::array<std::int64_t, 3> q = {p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]};
            if (grid.kind[idx(q)] != 0) continue;
            if (patch > 0)
                for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
                    if ((q[a] < 0 && pg.pad_hi[a] > 0) || (q[a] >= ext[a] && pg.pad_lo[a] > 0))
                        throw Error(ErrorKind::Configuration, "BND-16: the " + what + " has a fluid neighbour across the periodic wrap of the patch grid (face " + kSide[2 * a + (q[a] < 0 ? 1u : 0u)] +
                                                                  " is a ghost row of the coupler, not a neighbour); its rule would act there; keep moving walls and pressure cells " +
                                                                  std::to_string(kFineRows + 1) + " clear cells of level " + std::to_string(pg.level) + " inside the interface of the patch or out of the patch (spec 09 NEW-11)");
                    for (int hi = 0; hi < 2; ++hi) {
                        if ((hi ? pg.pad_hi[a] : pg.pad_lo[a]) == 0) continue;
                        const std::int64_t depth = hi ? static_cast<std::int64_t>(S[a] - pg.pad_hi[a]) - 1 - q[a] : q[a] - static_cast<std::int64_t>(pg.pad_lo[a]);
                        if (depth < kFineRows)
                            throw Error(ErrorKind::Configuration, "BND-16: the " + what + " has a fluid neighbour " + (depth < 0 ? std::string("in a ghost row") : "within " + std::to_string(kFineRows) + " rows") +
                                                                      " of the coarse-fine interface of that patch (face " + kSide[2 * a + static_cast<std::size_t>(hi)] + "), which the coupler fills or restricts without the rule; keep moving walls and pressure cells " +
                                                                      std::to_string(kFineRows + 1) + " clear cells of level " + std::to_string(pg.level) + " inside the interface of the patch or out of the patch (spec 09 NEW-11)");
                    }
                }
            if (shell.empty() || (kd == 2 && !stg_mw)) continue;
            bool in = true;
            for (std::size_t a = 0; a < 3; ++a) in = in && (per[a] || (q[a] >= 0 && q[a] < ext[a]));
            if (const std::uint32_t ch = in ? shell[idx(q)] : 0u; ch != 0)
                throw Error(ErrorKind::Configuration, "BND-16: the " + what + " has a fluid neighbour among the coarse cells through which refined patch " + std::to_string(ch) + " is coupled; the coupler reads them without " +
                                                          (kd == 2 ? std::string("the STG velocity fluctuation of the wall") : std::string("the anti-bounce-back of the pressure cell")) + "; keep such a cell 3 clear cells of level " +
                                                          std::to_string(pg.level) + " outside the box of patch " + std::to_string(ch) + " (spec 09 NEW-11)");
        }
    }
}

bool Simulation::Impl::buoyancy_active(const std::string& name, const std::vector<double>& value) const {
    if (!thermal_on()) return false;
    double beta = opt.thermal->beta;
    std::array<double, 3> gravity = opt.thermal->gravity;
    const auto take = [&](const std::string& n, const std::vector<double>& v) {
        if (n == "beta" && v.size() == 1) beta = v[0];
        if (n == "gravity" && v.size() == 3) gravity = {v[0], v[1], v[2]};
    };
    for (const auto& [n, v] : params) take(n, v);
    take(name, value);
    return beta != 0.0 && (gravity[0] != 0.0 || gravity[1] != 0.0 || gravity[2] != 0.0);
}

void Simulation::Impl::finalize_refined() {
    if (opt.blocks != std::array<std::uint32_t, 3>{1, 1, 1}) {
        throw Error(ErrorKind::Configuration, "refinement: combining multi-device blocks with mesh refinement is not yet supported");
    }
    if (fs_on()) throw Error(ErrorKind::Configuration, "refinement: free surface is not supported with mesh refinement (NEW-11)");
    if (buoyancy_active()) {
        throw Error(ErrorKind::Configuration, "refinement: thermal with buoyancy (beta != 0 and a non-zero gravity) is not supported with mesh refinement; a passive scalar (beta = 0 or zero gravity) is (EXT-51, NEW-16)");
    }
    if (!opt.particles.empty()) throw Error(ErrorKind::Configuration, "refinement: particles are not yet supported with mesh refinement");
    if (!moving.empty()) throw Error(ErrorKind::Configuration, "refinement: moving bodies are not yet supported with mesh refinement");
    if (!images.empty()) throw Error(ErrorKind::Configuration, "refinement: image outputs are not yet supported with mesh refinement");
    if (window) throw Error(ErrorKind::Configuration, "GFX-35: the live window is not supported with mesh refinement (chapter 07 section 4)");
    if (lower_str(opt.streaming) == "two_array") {
        throw Error(ErrorKind::Configuration, "refinement: streaming='two_array' is not supported with mesh refinement; use the default in-place streaming");
    }

    const std::array<bool, 3> per = periodic_axes();
    refine_geoms = rf::build_patch_hierarchy(opt.shape, dim, per, refinements);

    const Needs need = needs();
    const std::size_t D = static_cast<std::size_t>(dim);
    std::vector<geo::FaceSpec> face_specs;
    for (const FaceDecl& f : faces) face_specs.push_back(f.spec);

    std::array<bool, 6> open_face{false, false, false, false, false, false};
    if (need.open) {
        std::array<const geo::FaceSpec*, 6> eff{};
        for (const geo::FaceSpec& s : face_specs) {
            const auto fi = static_cast<std::size_t>(s.face);
            if (eff[fi] == nullptr || s.order >= eff[fi]->order) eff[fi] = &s;
        }
        for (std::size_t fi = 0; fi < 6; ++fi) {
            if (eff[fi] != nullptr && eff[fi]->cond == geo::Condition::open) open_face[fi] = true;
        }
    }

    std::shared_ptr<turbolbm::backend::Device> dev = sa::open_device(opt.devices);
    std::filesystem::path mpath;
    const md::ModuleRegistry& mreg = sa::module_registry(opt.modules_dir, &mpath);
    md::ModelConfig root_cfg = build_config();
    root_cfg.test_faults.insert(root_cfg.test_faults.end(), test_faults.begin(), test_faults.end());
    const std::string ckind = lower_str(opt.collision.kind);
    const std::array<double, 3> f0 = body_force.value_or(std::array<double, 3>{0.0, 0.0, 0.0});
    const double tau0 = 3.0 * opt.collision.viscosity + 0.5;

    std::vector<rf::MultiLevelEngine::PatchSetup> setups;
    setups.reserve(refine_geoms.size());
    std::vector<bool> patch_has_open(refine_geoms.size(), false);

    for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
        const rf::PatchGeometry& pg = refine_geoms[p];
        bool touches_open = false;
        if (need.open) {
            for (std::size_t fi = 0; fi < 6; ++fi) {
                if (pg.touches_outer[fi] && open_face[fi]) touches_open = true;
            }
        }
        if (p > 0 && touches_open) {
            throw Error(ErrorKind::Configuration, "refinement: refined patch " + std::to_string(p) + " cannot touch an open characteristic face directly; keep open boundaries on the coarse level");
        }
        patch_has_open[p] = (p == 0 && need.open);

        const double scale = static_cast<double>(1ull << pg.level);
        rf::MultiLevelEngine::PatchSetup ps;
        ps.geom = pg;
        ps.model_cfg = rf::scale_model_config(
            root_cfg, *lat, pg, patch_has_open[p],
            opt.collision.viscosity, ckind,
            opt.collision.magic, opt.collision.preset, opt.collision.bulk_viscosity);
        ps.driver_opt = driver_options();
        ps.tau = 0.5 + scale * (tau0 - 0.5);
        ps.body_force = {f0[0] / scale, f0[1] / scale, f0[2] / scale};
        setups.push_back(std::move(ps));
    }

    const auto frame0 = [&](const rf::PatchGeometry& pg) {
        const std::array<double, 3> origin0 = {
            pg.cell_lo_0[0] + (0.5 - static_cast<double>(pg.pad_lo[0])) * pg.dx,
            pg.cell_lo_0[1] + (0.5 - static_cast<double>(pg.pad_lo[1])) * pg.dx,
            dim == 2 ? 0.0 : (pg.cell_lo_0[2] + (0.5 - static_cast<double>(pg.pad_lo[2])) * pg.dx),
        };
        const std::array<double, 3> step0 = {pg.dx, pg.dx, dim == 2 ? 1.0 : pg.dx};
        return std::pair{origin0, step0};
    };

    /* The cells of a patch grid inside a shape. Ghost cells beyond a periodic end take the shape at the cells that they stand for. The result for a mesh that is not watertight depends on its ray axis: it is one for
       the whole grid, and so is the note. */
    const auto cells_in = [&](const GeomDecl& g, const rf::PatchGeometry& pg, std::vector<geo::MeshNote>* notes) {
        struct Part {  // cells [at, at + n) of an axis, whose centres `shift` moves into the domain [-0.5, extent - 0.5)
            std::uint32_t at = 0, n = 0;
            double shift = 0.0;
        };
        const auto [origin, step] = frame0(pg);
        std::array<std::vector<Part>, 3> parts;
        for (std::size_t a = 0; a < 3; ++a) {
            if (a >= D || !per[a]) {
                parts[a] = {Part{0, pg.shape[a], 0.0}};
                continue;
            }
            const double extent = static_cast<double>(opt.shape[a]);
            for (std::uint32_t c = 0; c < pg.shape[a]; ++c) {
                const double shift = -extent * std::floor((origin[a] + static_cast<double>(c) * step[a] + 0.5) / extent);
                if (parts[a].empty() || parts[a].back().shift != shift) parts[a].push_back(Part{c, 0, shift});
                ++parts[a].back().n;
            }
        }
        std::vector<std::uint8_t> mask(static_cast<std::size_t>(pg.shape[0]) * pg.shape[1] * pg.shape[2], 0);
        const bool whole = parts[0].size() == 1 && parts[1].size() == 1 && parts[2].size() == 1;
        for (const Part& pz : parts[2])
            for (const Part& py : parts[1])
                for (const Part& px : parts[0]) {
                    const std::array<std::uint32_t, 3> n3 = {px.n, py.n, pz.n};
                    const std::array<double, 3> first = {origin[0] + static_cast<double>(px.at) * step[0] + px.shift, origin[1] + static_cast<double>(py.at) * step[1] + py.shift, origin[2] + static_cast<double>(pz.at) * step[2] + pz.shift};
                    const std::array<const Part*, 3> own = {&px, &py, &pz};
                    std::array<std::vector<geo::CellRange>, 3> ranges;
                    for (std::size_t a = 0; a < 3 && !whole; ++a)
                        for (const Part& q : parts[a]) ranges[a].push_back({static_cast<double>(q.at) - static_cast<double>(own[a]->at) + (q.shift - own[a]->shift) / step[a], q.n});
                    std::vector<geo::MeshNote> found;
                    const std::vector<std::uint8_t> part = geo::rasterise_mapped(*g.built, n3, first, step, g.shape.si ? std::optional<double>(units->m()) : std::nullopt, 0, notes != nullptr ? &found : nullptr, ranges);
                    if (notes != nullptr && notes->empty())
                        for (const geo::MeshNote& f : found) notes->push_back({f.mesh, f.axis, 0, {}, f.repair});
                    for (std::size_t m = 0; m < found.size(); ++m) {
                        const auto w = static_cast<std::size_t>(found[m].axis);
                        if (found[m].columns == 0 || own[w] != &parts[w].front()) continue;   // the parts along the rays share their columns
                        const std::array<std::uint32_t, 2> at = {found[m].first[0] + own[(w + 1) % 3]->at, found[m].first[1] + own[(w + 2) % 3]->at};
                        geo::MeshNote& sum = (*notes)[m];
                        if (sum.columns == 0 || at[1] < sum.first[1] || (at[1] == sum.first[1] && at[0] < sum.first[0])) sum.first = at;
                        sum.columns += found[m].columns;
                    }
                    for (std::size_t m = 0; m < part.size(); ++m) {
                        const std::size_t x = px.at + m % n3[0], y = py.at + (m / n3[0]) % n3[1], z = pz.at + m / (static_cast<std::size_t>(n3[0]) * n3[1]);
                        mask[x + pg.shape[0] * (y + static_cast<std::size_t>(pg.shape[1]) * z)] = part[m];
                    }
                }
        return mask;
    };

    const bool thermal = thermal_on();
    const auto stamp_thermal = [&](const rf::PatchGeometry& pg, const geo::Grid& grid, const std::vector<std::int32_t>& gsrc, const std::vector<std::int32_t>& order, std::vector<std::uint8_t>& tfixed, std::vector<float>* Tfield) {
        const std::size_t N = grid.kind.size();
        tfixed.assign(N, 0);
        for (std::size_t n = 0; n < N; ++n) {
            if (grid.kind[n] != 1 && grid.kind[n] != 2) continue;
            const std::int32_t g = gsrc[n];
            if (g >= 0 && geoms[static_cast<std::size_t>(g)].temperature) {
                tfixed[n] = 1;
                if (Tfield != nullptr) (*Tfield)[n] = static_cast<float>(*geoms[static_cast<std::size_t>(g)].temperature);
            }
        }
        for (std::size_t n = 0; n < N; ++n) {
            if (order[n] < 0) continue;
            const FaceDecl& fd = faces[static_cast<std::size_t>(order[n])];
            tfixed[n] = 0;
            if (!fd.cond.temperature) continue;
            if (grid.kind[n] == 1 || grid.kind[n] == 2) tfixed[n] = 1;
            if (Tfield != nullptr) (*Tfield)[n] = static_cast<float>(*fd.cond.temperature);
        }
        const std::array<std::uint32_t, 3>& S = pg.shape;
        const turbolbm::Lattice& lg = turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7");
        for (std::size_t n = 0; n < N; ++n) {
            if (grid.kind[n] != 1 || tfixed[n] == 0) continue;
            const std::int64_t p[3] = {static_cast<std::int64_t>(n % S[0]), static_cast<std::int64_t>((n / S[0]) % S[1]), static_cast<std::int64_t>(n / (static_cast<std::size_t>(S[0]) * S[1]))};
            int own = 0, across = 0;
            for (int k = 1; k < lg.q; ++k) {
                std::int64_t q[3];
                bool wrapped = false;
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t ext = S[a];
                    q[a] = p[a] + lg.c[static_cast<std::size_t>(k)][a];
                    if (q[a] < 0 || q[a] >= ext) {
                        wrapped = wrapped || (q[a] < 0 && pg.pad_hi[a] > 0) || (q[a] >= ext && pg.pad_lo[a] > 0);
                        q[a] = ((q[a] % ext) + ext) % ext;
                    }
                }
                const std::size_t m = static_cast<std::size_t>(q[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(q[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(q[2]));
                if (grid.kind[m] != 0) continue;
                (wrapped ? across : own)++;
            }
            if (own == 0 && across > 0) tfixed[n] = 0;
        }
    };

    static const char* const kFace[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    std::array<const geo::FaceSpec*, 6> eff_face{};
    for (const geo::FaceSpec& s : face_specs) {
        const auto fi = static_cast<std::size_t>(s.face);
        if (eff_face[fi] == nullptr || s.order >= eff_face[fi]->order) eff_face[fi] = &s;
    }
    if (thermal) {
        for (std::size_t p = 1; p < refine_geoms.size(); ++p) {
            for (std::size_t fi = 0; fi < 2 * D; ++fi) {
                if (refine_geoms[p].touches_outer[fi] && eff_face[fi] != nullptr && (eff_face[fi]->cond == geo::Condition::equilibrium || eff_face[fi]->cond == geo::Condition::pressure)) {
                    throw Error(ErrorKind::Configuration, "refinement: with Thermal, keep thermal inlet and outlet faces on the coarse level (refined patch " + std::to_string(p) + " touches face " + kFace[fi] + ") (EXT-51)");
                }
            }
        }
    }

    std::vector<IbbRows> ibb_of(refine_geoms.size());
    std::vector<WmRows> wm_of(refine_geoms.size());
    wm_text.clear();
    const auto has_module = [&](const char* m) { return std::find(root_cfg.modules.begin(), root_cfg.modules.end(), m) != root_cfg.modules.end(); };
    const bool rule_cells = has_module("boundary.moving_wall") || has_module("boundary.pressure");
    if (need.ibb || thermal || rule_cells) {
        for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
            const rf::PatchGeometry& pg = refine_geoms[p];
            const std::array<std::uint32_t, 3> S = pg.shape;
            const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
            geo::Grid grid;
            grid.shape = S;
            grid.dim = static_cast<std::uint32_t>(dim);
            grid.kind.assign(N, 0);
            grid.user.assign(N, 0);
            if (patch_has_open[p]) grid.open.assign(N, 0);
            grid.rho.assign(N, 1.0f);
            grid.u.assign(D * N, 0.0f);
            const auto [origin0, step0] = frame0(pg);
            std::vector<std::int32_t> src(N, -1);
            for (const Op& op : ops) {
                if (!op.geometry) continue;
                const GeomDecl& g = geoms[op.index];
                const std::vector<std::uint8_t> mask = cells_in(g, pg, nullptr);
                for (std::size_t n = 0; n < N; ++n) {
                    if (!mask[n]) continue;
                    grid.kind[n] = g.kind == "moving_wall" ? 2 : 1;
                    src[n] = static_cast<std::int32_t>(op.index);
                }
            }
            std::vector<std::int32_t> order(thermal ? N : 0, -1);
            apply_touching_faces(grid, pg, opt.shape, face_specs, dim, &src, thermal ? &order : nullptr);
            if (need.ibb) {
                check_ibb_cells(grid, src, " of patch " + std::to_string(p) + " (level " + std::to_string(pg.level) + ")");
                check_ibb_interfaces(p, grid, src);
                ibb_of[p] = ibb_rows(grid, src, origin0, step0);
                if (need.wall_function) {
                    std::array<bool, 3> wrap{};
                    for (std::size_t a = 0; a < 3; ++a) wrap[a] = pg.pad_lo[a] == 0 && pg.pad_hi[a] == 0 && (p == 0 || a >= D || pg.periodic[a]);
                    std::vector<std::array<double, 6>> covered;
                    for (const rf::PatchGeometry& child : refine_geoms) {
                        if (child.level != pg.level + 1 || child.parent != pg.index) continue;
                        std::array<double, 6> b{};
                        for (std::size_t a = 0; a < 3; ++a) {
                            b[a] = child.cell_lo_0[a];
                            b[a + 3] = child.cell_lo_0[a] + child.interior[a] * child.dx;
                        }
                        covered.push_back(b);
                    }
                    std::array<double, 6> box{};   /* the patch without its ghost cells, in cells of the grid; a face without ghost cells is no edge */
                    for (std::size_t a = 0; a < 3; ++a) {
                        box[a] = pg.pad_lo[a] == 0 ? -1.0e9 : static_cast<double>(pg.pad_lo[a]) - 0.5;
                        box[a + 3] = pg.pad_hi[a] == 0 ? 1.0e9 : static_cast<double>(S[a] - pg.pad_hi[a]) - 0.5;
                    }
                    wm_of[p] = wm_rows(grid, src, origin0, step0, wrap, covered, p > 0 ? &box : nullptr);
                    if (wm_of[p].edge < kWallFunctionClear - 0.1) {
                        const std::uint64_t c = wm_of[p].edge_cell;
                        std::ostringstream m;
                        m << "BND-21: the wall next to cell (" << c % S[0] << ", " << (c / S[0]) % S[1] << ", " << c / (static_cast<std::uint64_t>(S[0]) * S[1]) << ") of patch " << p << " (level " << pg.level << ") has only " << std::setprecision(3) << wm_of[p].edge
                          << " cells of the patch between itself and the edge of the patch, measured along its normal; a wall with a wall function needs " << kWallFunctionClear << " there, because its mixing layer must not reach the edge: make the patch larger";
                        throw Error(ErrorKind::Configuration, m.str());
                    }
                    wm_note(p, wm_of[p]);
                }
            }
            if (thermal) {
                if (p > 0) {
                    for (std::size_t n = 0; n < N; ++n) {
                        if (grid.kind[n] != 3 && grid.kind[n] != 4) continue;
                        const std::uint32_t c[3] = {static_cast<std::uint32_t>(n % S[0]), static_cast<std::uint32_t>((n / S[0]) % S[1]), static_cast<std::uint32_t>(n / (static_cast<std::size_t>(S[0]) * S[1]))};
                        std::string named = "of the root";
                        for (std::size_t a = 0; a < D && named == "of the root"; ++a) {
                            const double pos0 = pg.cell_lo_0[a] + (static_cast<double>(c[a]) + 0.5 - static_cast<double>(pg.pad_lo[a])) * pg.dx;
                            for (std::size_t hi = 0; hi < 2; ++hi) {
                                const geo::FaceSpec* f = eff_face[2 * a + hi];
                                if (f == nullptr || (f->cond != geo::Condition::equilibrium && f->cond != geo::Condition::pressure)) continue;
                                if (hi ? pos0 > static_cast<double>(opt.shape[a]) - 1.5 : pos0 < 0.5) {
                                    named = kFace[2 * a + hi];
                                    break;
                                }
                            }
                        }
                        throw Error(ErrorKind::Configuration, "refinement: with Thermal, keep thermal inlet and outlet faces on the coarse level (refined patch " + std::to_string(p) + " touches face " + named + ") (EXT-51)");
                    }
                }
                std::vector<std::uint8_t> tfixed;
                stamp_thermal(pg, grid, src, order, tfixed, nullptr);
                std::vector<std::uint8_t> rule(N, 0);
                for (std::size_t n = 0; n < N; ++n) rule[n] = (grid.kind[n] == 1 && tfixed[n] != 0) || grid.kind[n] == 2 || grid.kind[n] == 4;
                check_ibb_interfaces(p, grid, src, &rule);
            }
            if (rule_cells) check_rule_interfaces(p, grid);
        }
    }
    std::vector<std::array<std::uint64_t, 2>> ibb_per_patch(need.ibb ? refine_geoms.size() : 0);
    for (std::size_t p = 0; p < ibb_per_patch.size(); ++p) {
        const rf::PatchGeometry& pg = refine_geoms[p];
        ibb_per_patch[p][0] = ibb_of[p].cells.size();
        for (const std::uint64_t c : ibb_of[p].cells) {
            const std::int64_t r[3] = {static_cast<std::int64_t>(c % pg.shape[0]) - pg.pad_lo[0], static_cast<std::int64_t>((c / pg.shape[0]) % pg.shape[1]) - pg.pad_lo[1],
                                       static_cast<std::int64_t>(c / (static_cast<std::uint64_t>(pg.shape[0]) * pg.shape[1])) - pg.pad_lo[2]};
            for (const rf::PatchGeometry& ch : refine_geoms) {
                if (ch.index == 0 || ch.parent != p) continue;
                bool in = true;
                for (std::size_t a = 0; a < 3; ++a) in = in && r[a] >= static_cast<std::int64_t>(ch.lo[a]) && r[a] < static_cast<std::int64_t>(ch.hi[a]);
                if (in) {
                    ++ibb_per_patch[p][1];
                    break;
                }
            }
        }
    }

    auto ml = std::make_unique<rf::MultiLevelEngine>(*dev, mreg, std::move(setups));

    std::uint64_t ibb_total = 0;
    std::vector<turbolbm::sim::Warning> mesh_warnings;
    std::vector<Op> inits_first = ops;
    std::stable_partition(inits_first.begin(), inits_first.end(), [](const Op& op) { return !op.geometry; });
    std::vector<std::vector<std::uint8_t>> parent_kinds(refine_geoms.size());
    for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
        const rf::PatchGeometry& pg = refine_geoms[p];
        const std::array<std::uint32_t, 3> S = pg.shape;
        const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];

        geo::Grid grid;
        grid.shape = S;
        grid.dim = static_cast<std::uint32_t>(dim);
        grid.kind.assign(N, 0);
        grid.user.assign(N, 0);
        if (patch_has_open[p]) grid.open.assign(N, 0);
        grid.rho.assign(N, 1.0f);
        grid.u.assign(D * N, 0.0f);
        std::vector<float> Tfield(thermal ? N : 0, thermal ? static_cast<float>(opt.thermal->T0) : 0.0f);
        std::vector<std::int32_t> gsrc(thermal ? N : 0, -1);

        const auto [origin0, step0] = frame0(pg);

        for (const Op& op : inits_first) {
            if (op.geometry) {
                const GeomDecl& g = geoms[op.index];
                std::vector<geo::MeshNote> notes;
                const std::vector<std::uint8_t> mask = cells_in(g, pg, &notes);
                for (const geo::MeshNote& note : notes) {
                    if (note.columns == 0) continue;
                    turbolbm::sim::Warning w;
                    w.requirement = "IO-5";
                    w.subject = "mesh";
                    w.text = note.text() + " (patch " + std::to_string(p) + ")";
                    mesh_warnings.push_back(std::move(w));
                }
                const bool is_moving = g.kind == "moving_wall";
                std::array<double, 3> vel{};
                if (is_moving) vel = *g.velocity;
                if (is_moving && g.shape.si) {
                    for (double& v : vel) v = units->to_lattice(v, turbolbm::sim::kVelocity);
                }
                for (std::size_t n = 0; n < N; ++n) {
                    if (!mask[n]) continue;
                    grid.kind[n] = is_moving ? 2 : 1;
                    grid.user[n] = static_cast<std::uint8_t>(g.force_user);
                    if (thermal) gsrc[n] = static_cast<std::int32_t>(op.index);
                    if (is_moving) {
                        for (std::size_t a = 0; a < D; ++a) grid.u[a * N + n] = static_cast<float>(vel[a]);
                    }
                }
            } else {
                const InitDecl& d = inits[op.index];
                const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(d.expression, d.constants, true);
                std::span<float> out = (d.field == "rho") ? std::span<float>(grid.rho) : (thermal && d.field == "T") ? std::span<float>(Tfield) : std::span<float>(grid.u);
                std::optional<std::array<double, 3>> si;
                if (d.si) {
                    si = std::array<double, 3>{units->m(), units->s(),
                                               units->factor(d.field == "rho" ? turbolbm::sim::kDensity : turbolbm::sim::kVelocity)};
                }
                turbolbm::sim::expr::fill_mapped(c, S, origin0, step0, opt.shape, 0.0, out, si);
            }
        }

        std::vector<std::int32_t> face_order(thermal ? N : 0, -1);
        apply_touching_faces(grid, pg, opt.shape, face_specs, dim, nullptr, thermal ? &face_order : nullptr);
        if (std::any_of(refine_geoms.begin() + 1, refine_geoms.end(), [p](const rf::PatchGeometry& ch) { return ch.parent == p; })) parent_kinds[p] = grid.kind;
        if (p > 0) {
            const auto [beyond, inside] = one_cell_faces(pg, refine_geoms[pg.parent], parent_kinds[pg.parent], dim);
            if (!beyond.empty() || !inside.empty())
                mesh_warnings.push_back(turbolbm::sim::Warning{"BND-16", "patch " + std::to_string(p),
                                                               "BND-16: one parent cell of fluid lies between a face of refined patch " + std::to_string(p) + " and a wall" + (beyond.empty() ? std::string() : ", the wall beyond the face " + beyond) +
                                                                   (inside.empty() ? std::string() : ", the wall inside the box at the face " + inside) +
                                                                   ". The ghost cells there are interpolated from one side only, and the error is larger than with no or with two parent cells of fluid (in a channel 1.25e-3 of the centre velocity "
                                                                   "against 4e-4). Move the face by one parent cell."});
        }
        std::vector<std::uint8_t> tfixed;
        if (thermal) stamp_thermal(pg, grid, gsrc, face_order, tfixed, &Tfield);

        if (p == 0) {
            std::array<std::array<double, 3>, 4> sum{};
            std::array<std::uint64_t, 4> count{};
            for (std::size_t n = 0; n < N; ++n) {
                const unsigned u = grid.user[n];
                if (u == 0 || u > 3) continue;
                sum[u][0] += static_cast<double>(n % S[0]);
                sum[u][1] += static_cast<double>((n / S[0]) % S[1]);
                sum[u][2] += static_cast<double>(n / (static_cast<std::size_t>(S[0]) * S[1]));
                ++count[u];
            }
            for (BodyInfo& b : bodies) {
                if (b.user == 0 || count[b.user] == 0) continue;
                for (std::size_t a = 0; a < 3; ++a) b.R[a] = sum[b.user][a] / static_cast<double>(count[b.user]);
            }
        }

        const md::CelltypeLayout& layout = ml->built_model(p).registry.celltypes;
        const md::BitGroup* kg = layout.find("kind");
        const md::BitGroup* ug = layout.find("user");
        const md::BitGroup* og = patch_has_open[p] ? layout.find("open") : nullptr;
        const md::BitGroup* tkg = thermal ? layout.find("thermal_kind") : nullptr;
        if (thermal && tkg == nullptr) throw Error(ErrorKind::Internal, "IO-29: the thermal model has no cell-type group `thermal_kind`");
        const std::uint32_t kind_code[5] = {0u, kg->code("wall"), kg->code("moving_wall"), kg->code("equilibrium"), kg->code("pressure")};
        std::uint32_t user_code[4] = {0u, 0u, 0u, 0u};
        if (ug != nullptr) {
            for (unsigned u = 1; u <= 3; ++u) user_code[u] = ug->code("u" + std::to_string(u));
        }
        const std::size_t w = md::elem_bytes(layout.elem());
        std::vector<std::byte> words(N * w);
        for (std::size_t n = 0; n < N; ++n) {
            std::uint32_t word = kind_code[grid.kind[n]];
            if (og != nullptr && !grid.open.empty() && grid.open[n] != 0) word |= og->code("set");
            if (grid.user[n] != 0 && ug != nullptr) word |= user_code[grid.user[n]];
            if (thermal) word |= tkg->code(tfixed[n] != 0 ? "fixed" : "adiabatic");
            std::memcpy(words.data() + n * w, &word, w);
        }

        ml->upload_initial(p, "celltype", words);
        ml->upload_initial(p, "rho", std::as_bytes(std::span<const float>(grid.rho)));
        ml->upload_initial(p, "u", std::as_bytes(std::span<const float>(grid.u)));
        if (thermal) ml->upload_initial(p, "T", std::as_bytes(std::span<const float>(Tfield)));
        if (need.ibb) {
            const md::FieldSpec* fs = ml->built_model(p).registry.fields.find("ibb_q");
            if (fs == nullptr) throw Error(ErrorKind::Internal, "BND-12: the model of patch " + std::to_string(p) + " has no field ibb_q");
            std::vector<std::byte> payload = ibb_payload(ibb_of[p], fs->components);
            ibb_total += ibb_of[p].cells.size();
            ml->driver(p).set_sparse_list("ibb_q", std::move(ibb_of[p].cells), std::move(payload));
            if (need.wall_function) {
                WmRows& r = wm_of[p];
                std::vector<std::byte> rows = wm_payload(r);
                ml->driver(p).set_sparse_list("wm_st", r.cells, std::vector<std::byte>(r.cells.size() * 27 * sizeof(float)));
                ml->driver(p).set_sparse_list("wm_geo", std::move(r.cells), std::move(rows));
                std::vector<std::byte> layer = wm_layer_payload(r);
                ml->driver(p).set_sparse_list("wm_lay", std::move(r.layer_cells), std::move(layer));
            }
        }
    }

    for (const auto& [name, val] : params) ml->set_parameter(name, val);
    ml->setup();
    force_patches.clear();
    open_refined_series(*ml, 0);

    const md::FieldRegistry& freg0 = ml->built_model(0).registry.fields;
    for (const OutputDecl& o : outs) {
        for (const std::string& f : o.fields) {
            if (freg0.find(f) == nullptr) {
                throw Error(ErrorKind::InvalidArgument, "IO-16: output field '" + f + "' is not in the model");
            }
        }
    }
    if (ckpt) turbolbm::sim::ckpt::refuse_used_root(ckpt->path);
    for (OutputDecl& o : outs) {
        const bool hdf = std::find(o.formats.begin(), o.formats.end(), "vtkhdf") != o.formats.end();
        const bool legacy = std::find(o.formats.begin(), o.formats.end(), "vtk") != o.formats.end();
        o.writer = std::make_unique<turbolbm::sim::out::FieldOutput>(o.path, o.series, hdf, legacy);
    }

    device = std::move(dev);
    ml_engine = std::move(ml);
    modules_path = std::move(mpath);
    ibb_entries = ibb_total;
    ibb_patch_entries = std::move(ibb_per_patch);
    started_utc = sa::utc_now_iso();
    status = "running";
    const std::size_t n_warn = own_warnings.size();
    own_warnings.insert(own_warnings.end(), mesh_warnings.begin(), mesh_warnings.end());
    try {
        write_manifests("running", std::nullopt, true);
    } catch (...) {
        own_warnings.resize(n_warn);
        throw;
    }
    finalized = true;
}

void Simulation::Impl::run_refined(std::uint64_t steps) {
    namespace run_ns = turbolbm::sim::run;
    constexpr std::uint64_t kChunk = 100;
    const auto next_due = [](std::uint64_t t, std::uint64_t every) { return (t / every + 1) * every; };

    stopped_flag = false;
    stop_why = StopReason::none;
    status = "running";
    ended_utc.clear();
    message.clear();

    std::vector<std::unique_ptr<run_ns::StopControl>> controls;
    for (const Path& d : manifest_dirs()) controls.push_back(std::make_unique<run_ns::StopControl>(d));
    if (controls.empty()) {
        std::error_code ec;
        controls.push_back(std::make_unique<run_ns::StopControl>(std::filesystem::temp_directory_path(ec) / "turbolbm_no_stop_file_directory"));
    }
    struct Installed {
        run_ns::StopControl* c = nullptr;
        ~Installed() {
            if (c != nullptr) c->uninstall();
        }
    } installed;
    try {
        controls.front()->install();
        installed.c = controls.front().get();
    } catch (const Error&) {
    }

    const std::uint64_t target = time() + steps;
    try {
        while (time() < target) {
            const std::uint64_t t0 = time();
            std::uint64_t n = std::min<std::uint64_t>(kChunk, target - t0);
            for (const OutputDecl& o : outs) {
                if (o.every > 0) n = std::min(n, next_due(t0, o.every) - t0);
            }
            if (ckpt && ckpt->every > 0) n = std::min(n, next_due(t0, ckpt->every) - t0);
            ml_engine->run(n);
            const std::uint64_t t = time();
            write_outputs(t);
            if (ckpt && ckpt->every > 0 && t % ckpt->every == 0) write_checkpoint();
            if (t < target) {
                bool stop = false;
                for (const auto& c : controls) stop = c->poll() || stop;
                if (stop) {
                    if (ckpt && !(has_ckpt && last_written_ckpt == t)) write_checkpoint();
                    drain_outputs();
                    stopped_flag = true;
                    for (const auto& c : controls) {
                        if (c->reason() == run_ns::StopReason::signal) stop_why = StopReason::signal;
                        else if (c->reason() == run_ns::StopReason::file && stop_why == StopReason::none) stop_why = StopReason::file;
                    }
                    status = "stopped";
                    write_manifests("stopped", std::nullopt, true);
                    return;
                }
            }
        }
        ml_engine->finish();
        require_healthy(10);
        drain_outputs();
    } catch (const std::exception& e) {
        status = "failed";
        message = e.what();
        try {
            drain_outputs();
        } catch (...) {
        }
        try {
            write_manifests("failed", std::nullopt, false);
        } catch (...) {
        }
        throw;
    }
    status = "completed";
    write_manifests("completed", std::nullopt, true);
}

void Simulation::Impl::write_checkpoint_refined() {
    namespace ck = turbolbm::sim::ckpt;
    if (!ml_engine->built_model(0).config.test_faults.empty())
        throw Error(ErrorKind::InvalidArgument, "IO-31: a refined run with test faults cannot be checkpointed (the faults are not stored)");
    flush_diagnostics();
    const std::vector<turbolbm::sim::RawState> all = ml_engine->raw_states();
    const md::ModelConfig& cfg0 = ml_engine->built_model(0).config;
    ck::Meta meta;
    meta.code_version = turbolbm::sim::run::kCodeVersion;
    meta.step = all.at(0).step;
    meta.config = cfg0;
    meta.shape = opt.shape;
    meta.partition.push_back({0, cfg0.block.owned, {0, 0, 0}, cfg0.block.split, cfg0.block.halo});
    meta.celltype_table = ck::celltype_to_toml(ml_engine->built_model(0).registry.celltypes);
    meta.front_end_table = front_end_text();
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t p = 1; p < ml_engine->patch_count(); ++p) {
        const rf::PatchGeometry& g = ml_engine->geometry(p);
        ck::PatchMeta pm;
        pm.index = static_cast<std::uint32_t>(p);
        pm.parent = g.parent;
        pm.level = g.level;
        pm.lo = g.lo;
        pm.hi = g.hi;
        pm.shape = g.shape;
        pm.step = all[p].step;
        pm.config = ml_engine->built_model(p).config;
        pm.celltype_table = ck::celltype_to_toml(ml_engine->built_model(p).registry.celltypes);
        meta.patches.push_back(std::move(pm));
        regs.push_back(&ml_engine->built_model(p).registry.fields);
    }
    const std::span<const turbolbm::sim::RawState> states(all);
    ck::write(ckpt->path, meta, states.first(1), ml_engine->built_model(0).registry.fields, ckpt->keep, {}, states.subspan(1), regs);
    has_ckpt = true;
    last_written_ckpt = meta.step;
    write_manifests(status, std::nullopt, false);
}

void Simulation::Impl::restart_refined(const turbolbm::sim::ckpt::Loaded& loaded) {
    namespace ck = turbolbm::sim::ckpt;
    refine_geoms = rf::build_patch_hierarchy(opt.shape, dim, periodic_axes(), refinements);
    if (refine_geoms.size() != loaded.meta.patches.size() + 1)
        throw Error(ErrorKind::InvalidArgument, "IO-19: the checkpoint holds " + std::to_string(loaded.meta.patches.size()) + " refined patch(es), its [[refinement]] declarations give " + std::to_string(refine_geoms.size() - 1));
    for (std::size_t p = 1; p < refine_geoms.size(); ++p) {
        const rf::PatchGeometry& g = refine_geoms[p];
        const ck::PatchMeta& m = loaded.meta.patches[p - 1];
        if (m.index != p || m.parent != g.parent || m.level != g.level || m.lo != g.lo || m.hi != g.hi || m.shape != g.shape)
            throw Error(ErrorKind::InvalidArgument, "IO-19: [[patch]] " + std::to_string(p) + " of the checkpoint (parent, level, lo, hi, shape) differs from the patch that its [[refinement]] declarations give: an inconsistent checkpoint");
    }
    std::shared_ptr<turbolbm::backend::Device> dev = sa::open_device(opt.devices);
    const md::ModuleRegistry& mreg = sa::module_registry(opt.modules_dir, &modules_path);
    const md::ModelConfig& root_cfg = loaded.meta.config;
    const std::string ckind = lower_str(opt.collision.kind);
    const double tau0 = 3.0 * opt.collision.viscosity + 0.5;
    std::array<double, 3> f0{0.0, 0.0, 0.0};
    if (const auto it = root_cfg.params.find("body_force"); it != root_cfg.params.end())
        for (std::size_t a = 0; a < 3 && a < it->second.v.size(); ++a) f0[a] = it->second.v[a];
    std::vector<rf::MultiLevelEngine::PatchSetup> setups;
    for (const rf::PatchGeometry& pg : refine_geoms) {
        const double scale = static_cast<double>(1ull << pg.level);
        rf::MultiLevelEngine::PatchSetup ps;
        ps.geom = pg;
        ps.model_cfg = rf::scale_model_config(root_cfg, *lat, pg, false, opt.collision.viscosity, ckind, opt.collision.magic, opt.collision.preset, opt.collision.bulk_viscosity);
        ps.driver_opt = driver_options();
        ps.tau = 0.5 + scale * (tau0 - 0.5);
        ps.body_force = {f0[0] / scale, f0[1] / scale, f0[2] / scale};
        setups.push_back(std::move(ps));
    }
    auto ml = std::make_unique<rf::MultiLevelEngine>(*dev, mreg, std::move(setups));
    std::vector<turbolbm::sim::RawState> states{loaded.states.at(0)};
    for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
        ck::Meta stored;
        stored.config = p == 0 ? loaded.meta.config : loaded.meta.patches[p - 1].config;
        stored.celltype_table = p == 0 ? loaded.meta.celltype_table : loaded.meta.patches[p - 1].celltype_table;
        ck::check_same_config(stored.config, ml->built_model(p).config, mreg);
        ck::check_same_storage(ml->built_model(p).config, stored);
        ck::check_same_celltype(ml->built_model(p).registry.celltypes, stored);
        if (p > 0) states.push_back(loaded.patch_states.at(p - 1));
    }
    ml->restore(states);
    ml->require_healthy();
    force_patches.clear();
    open_refined_series(*ml, loaded.meta.step);
    ibb_patch_entries.clear();
    if (std::find(root_cfg.modules.begin(), root_cfg.modules.end(), "boundary.interpolated") != root_cfg.modules.end()) {
        for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
            const rf::PatchGeometry& pg = refine_geoms[p];
            std::array<std::uint64_t, 2> e{0, 0};
            for (const turbolbm::sim::UserListState& u : states[p].user_lists) {
                if (u.field != "ibb_q") continue;
                e[0] = u.cells.size();
                for (const std::uint64_t c : u.cells) {
                    const std::int64_t r[3] = {static_cast<std::int64_t>(c % pg.shape[0]) - pg.pad_lo[0], static_cast<std::int64_t>((c / pg.shape[0]) % pg.shape[1]) - pg.pad_lo[1],
                                               static_cast<std::int64_t>(c / (static_cast<std::uint64_t>(pg.shape[0]) * pg.shape[1])) - pg.pad_lo[2]};
                    for (const rf::PatchGeometry& ch : refine_geoms) {
                        if (ch.index == 0 || ch.parent != p) continue;
                        bool in = true;
                        for (std::size_t a = 0; a < 3; ++a) in = in && r[a] >= static_cast<std::int64_t>(ch.lo[a]) && r[a] < static_cast<std::int64_t>(ch.hi[a]);
                        if (in) {
                            ++e[1];
                            break;
                        }
                    }
                }
            }
            ibb_patch_entries.push_back(e);
        }
    }
    device = std::move(dev);
    ml_engine = std::move(ml);
}

FieldArray Simulation::Impl::field_host_patch(const std::string& name, std::size_t patch) {
    finalize();
    if (!ml_engine) {
        if (patch != 0) throw Error(ErrorKind::InvalidArgument, "refinement: patch index " + std::to_string(patch) + " out of range (no refinements declared)");
        return field_host(name);
    }
    turbolbm::sim::HostArray h = ml_engine->read_field(patch, name, false);
    FieldArray a;
    a.field = std::move(h.field);
    a.element = elem_name(h.elem);
    a.shape = h.shape;
    a.components = h.components;
    a.bytes = std::move(h.bytes);
    a.valid_time = h.valid_time;
    return a;
}

std::size_t Simulation::Impl::force_patch(rf::MultiLevelEngine& ml, std::uint32_t body_id, const std::string& who) {
    const std::uint32_t user = bodies.at(body_id - 1).user;
    if (const auto it = force_patches.find(user); it != force_patches.end()) return it->second;

    std::vector<std::size_t> holders;
    std::vector<std::uint32_t> edge_near(refine_geoms.size(), 0);
    bool wrapped = false;
    for (std::size_t p = 0; p < refine_geoms.size(); ++p) {
        const rf::PatchGeometry& pg = refine_geoms[p];
        const std::array<std::uint32_t, 3>& S = pg.shape;
        const std::int64_t ext[3] = {S[0], S[1], S[2]};
        const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
        const auto idx = [&](const std::array<std::int64_t, 3>& v) { return static_cast<std::size_t>(v[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(v[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(v[2])); };
        const auto foreign = [&](const std::array<std::int64_t, 3>& v) -> std::uint32_t {
            const auto within = [&](const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& hi) {
                for (std::size_t a = 0; a < 3; ++a)
                    if (v[a] < lo[a] || v[a] >= hi[a]) return false;
                return true;
            };
            if (!within(pg.pad_lo, {S[0] - pg.pad_hi[0], S[1] - pg.pad_hi[1], S[2] - pg.pad_hi[2]})) return pg.index;
            for (const rf::PatchGeometry& ch : refine_geoms)
                if (ch.index != 0 && ch.parent == p && within(ch.lo_padded, ch.hi_padded)) return ch.index;
            return 0;
        };

        const md::CelltypeLayout& layout = ml.built_model(p).registry.celltypes;
        const md::BitGroup* kg = layout.find("kind");
        const md::BitGroup* ug = layout.find("user");
        const std::uint32_t body = ug->code("u" + std::to_string(user));
        const turbolbm::sim::HostArray ct = ml.read_field(p, "celltype", true);
        const std::size_t w = md::elem_bytes(ct.elem);
        const auto word = [&](std::size_t n) {
            std::uint32_t v = 0;
            std::memcpy(&v, ct.bytes.data() + n * w, w);
            return v;
        };
        const auto is_fluid = [&](std::size_t n) { return (word(n) & kg->mask()) == kg->code("fluid"); };
        const auto too_near = [&](const std::array<std::int64_t, 3>& f) -> std::uint32_t {
            if (const std::uint32_t o = foreign(f); p == 0 || o != 0) return o;
            const std::int64_t zr = dim == 3 ? 1 : 0;
            for (std::int64_t z = f[2] - zr; z <= f[2] + zr; ++z)
                for (std::int64_t y = f[1] - 1; y <= f[1] + 1; ++y)
                    for (std::int64_t x = f[0] - 1; x <= f[0] + 1; ++x) {
                        if (x < 0 || y < 0 || z < 0 || x >= ext[0] || y >= ext[1] || z >= ext[2]) continue;
                        if (foreign({x, y, z}) == p && is_fluid(idx({x, y, z}))) return pg.index;
                    }
            return 0;
        };
        bool own = false;
        for (std::size_t n = 0; n < N; ++n) {
            if ((word(n) & ug->mask()) != body) continue;
            const std::int64_t s[3] = {static_cast<std::int64_t>(n % S[0]), static_cast<std::int64_t>((n / S[0]) % S[1]), static_cast<std::int64_t>(n / (static_cast<std::size_t>(S[0]) * S[1]))};
            for (int k = 1; k < lat->q; ++k) {
                std::array<std::int64_t, 3> f{};
                bool joined = false;
                for (std::size_t a = 0; a < 3; ++a) {
                    f[a] = s[a] + lat->c[static_cast<std::size_t>(k)][a];
                    if (f[a] >= 0 && f[a] < ext[a]) continue;
                    joined = joined || pg.pad_lo[a] > 0 || pg.pad_hi[a] > 0;
                    f[a] = (f[a] + ext[a]) % ext[a];
                }
                if (!is_fluid(idx(f))) continue;
                own = own || (!joined && foreign(f) == 0);
                wrapped = wrapped || joined;
                if (edge_near[p] == 0) edge_near[p] = joined ? static_cast<std::uint32_t>(p) : too_near(f);
            }
        }
        if (own) holders.push_back(p);
    }

    const auto grid_name = [](std::size_t p) { return p == 0 ? std::string("the unrefined part") : "refined patch " + std::to_string(p); };
    std::string why;
    if (holders.size() > 1) {
        why = "lies partly in " + grid_name(holders[0]);
        for (std::size_t i = 1; i < holders.size(); ++i) why += " and partly in " + grid_name(holders[i]);
    } else {
        const std::size_t p = holders.empty() ? 0 : holders[0];
        const std::uint32_t edge = holders.empty() ? *std::max_element(edge_near.begin(), edge_near.end()) : edge_near[p];
        if (edge == 0) {
            force_patches[user] = p;
            return p;
        }
        why = "is less than one parent cell away from the edge of refined patch " + std::to_string(edge);
    }
    throw Error(ErrorKind::Configuration, who + " in a refined run needs the whole surface of the body on one grid, at least one parent cell away from the edge of every refined patch, but the surface of body " +
                                                std::to_string(body_id) + " " + why + "; choose the patches so that the body lies well inside one of them or well outside all of them" +
                                                (wrapped && holders.size() == 1 ? ", and declare a body that covers an outer face of the box with boundary() instead" : ""));
}

turbolbm::sim::ForceBody Simulation::Impl::patch_force_body(const rf::PatchGeometry& pg, const BodyInfo& b) const {
    turbolbm::sim::ForceBody fb = force_body_of(b);
    std::array<double, 3> local_R = *fb.R;
    for (int a = 0; a < dim; ++a) {
        const auto sa = static_cast<std::size_t>(a);
        local_R[sa] = (local_R[sa] - pg.cell_lo_0[sa]) / pg.dx - 0.5 + static_cast<double>(pg.pad_lo[sa]);
    }
    fb.R = local_R;
    return fb;
}

/* The grid that holds the body records its force: patch steps 2^level t for the steps t of the unrefined grid. flush_diagnostic converts the samples. */
void Simulation::Impl::open_refined_series(rf::MultiLevelEngine& ml, std::uint64_t step) {
    for (DiagDecl& d : diags) {
        d.patch = force_patch(ml, d.body, "IO-13: the force diagnostic '" + d.name + "'");
        const rf::PatchGeometry& pg = ml.geometry(d.patch);
        constexpr std::uint64_t kNever = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t before = d.start > step ? 0 : (step - d.start) / d.every * d.every;   // from the start to the last sample
        const std::uint64_t first = d.start > step ? d.start : d.every > kNever - d.start - before ? kNever : d.start + before + d.every;
        const auto patch_steps = [&](std::uint64_t t) { return t > (kNever >> pg.level) ? kNever : t << pg.level; };
        turbolbm::sim::ForceSeries fs;
        fs.set = "f";
        fs.bodies.push_back(patch_force_body(pg, bodies.at(d.body - 1)));
        fs.start = patch_steps(first);
        fs.every = patch_steps(d.every);
        fs.flush = d.flush;
        d.series = ml.driver(d.patch).add_force_series(std::move(fs));
    }
}

Simulation::ForceValue Simulation::Impl::forces_refined(Body b) {
    if (b.id == 0 || b.id > bodies.size() || !bodies[b.id - 1].is_force()) {
        throw Error(ErrorKind::InvalidArgument, "IO-13: body " + std::to_string(b.id) + " is not a force body");
    }
    const std::size_t p = force_patch(*ml_engine, b.id, "IO-13: forces()");
    const rf::PatchGeometry& pg = ml_engine->geometry(p);
    const turbolbm::sim::ForceBody arr[1] = {patch_force_body(pg, bodies[b.id - 1])};
    const turbolbm::sim::ForceResult res = ml_engine->driver(p).forces("f", arr).at(0);

    const double f_scale = std::pow(2.0, static_cast<double>(pg.level * static_cast<std::uint32_t>(dim - 1)));
    const double t_scale = std::pow(2.0, static_cast<double>(pg.level * static_cast<std::uint32_t>(dim)));
    ForceValue v;
    for (std::size_t a = 0; a < 3; ++a) {
        v.force[a] = res.force[a] / f_scale;
        v.torque[a] = res.torque[a] / t_scale;
    }
    v.links = res.links;
    v.step = ml_engine->step();
    return v;
}

}
