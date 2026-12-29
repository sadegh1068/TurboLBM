#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/geometry/faces_detail.hpp"
#include "model/modules/registry.hpp"
#include "sim/geometry/interpolated.hpp"

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

const char* const kFace[6] = {"x-", "x+", "y-", "y+", "z-", "z+"};

std::string lower_of(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string g(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

int face_index(const std::string& f) {
    for (int i = 0; i < 6; ++i)
        if (f == kFace[i]) return i;
    return -1;
}

[[noreturn]] void refuse(const std::string& msg) { throw Error(ErrorKind::Configuration, msg); }

}

void Simulation::Impl::check_bnd_declarations() const {
    const Needs n = needs();
    const bool sponge = opt.sponge.has_value();
    for (const GeomDecl& gd : geoms)
        if (gd.shape.interpolated && gd.kind != "wall")
            refuse("BND-16: interpolated bounce-back cannot be used with an interpolated shape of kind " + gd.kind + " (stationary walls only; version 1)");
    if (!n.wet && !sponge && !n.ibb) return;
    const std::string what = std::string(n.wet ? "wet faces " : "") + (sponge ? "the sponge layer " : "") + (n.ibb ? "interpolated bounce-back " : "");
    const auto no = [&](const std::string& reason) { refuse("BND-16: " + what + "cannot be used with " + reason + " (version 1)"); };
    const std::string kind = lower_of(opt.collision.kind);
    if (opt.blocks[0] * opt.blocks[1] * opt.blocks[2] != 1) no("more than one block (" + std::to_string(opt.blocks[0]) + " x " + std::to_string(opt.blocks[1]) + " x " + std::to_string(opt.blocks[2]) + ")");
    if (!refinements.empty() && (n.wet || sponge))
        refuse("BND-16: " + std::string(n.wet ? "wet faces " : "") + (sponge ? "the sponge layer " : "") + "cannot be used with mesh refinement (version 1)");
    const bool q27 = lat->name == "d3q27" && !n.wet && !sponge;
    if (lat->name != "d2q9" && lat->name != "d3q19" && !q27) no("the lattice " + opt.lattice + (n.wet || sponge ? " (D2Q9 and D3Q19 only)" : " (D2Q9, D3Q19 and D3Q27 only)"));
    if (opt.free_surface) no("free surface");
    if (pf_on()) no("the phase-field model (PhaseField)");
    if (thermal_on()) no("thermal");
    if (opt.wall_mode == "implicit" && (n.wet || n.ibb)) no("the implicit wall mode (wet faces and interpolated links need one_step)");
    if (!opt.particles.empty() && (n.wet || sponge)) no("particles");
    if (n.wet && subgrid_cs && subgrid_model == "wale") no("the WALE subgrid model (wet faces)");
    if (n.wet && kind == "hrr") no("the HRR collision (wet faces)");
    if (sponge && n.open) no("the open face (CharacteristicBoundary) together with the sponge layer");
    if ((n.ibb || n.wet) && !moving.empty()) no("moving bodies");
    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    geo::check_wet_faces(specs, opt.shape, static_cast<std::uint32_t>(dim));
    if (!sponge) return;
    const Sponge& sp = *opt.sponge;
    if (kind != "srt") refuse("BND-11: the sponge layer needs the SRT collision, not " + opt.collision.kind);
    if (sp.faces.empty()) refuse("BND-9: the sponge declaration names no face");
    unsigned seen = 0;
    for (const std::string& f : sp.faces) {
        const int i = face_index(f);
        if (i < 0) refuse("BND-9: the sponge face '" + f + "' is none of x-, x+, y-, y+, z-, z+");
        if (seen & (1u << i)) refuse("BND-9: the sponge face " + f + " is named twice");
        if (i / 2 >= dim) refuse("BND-9: the sponge face " + f + " of a two-dimensional lattice is refused");
        seen |= 1u << i;
    }
    if (sp.thickness < 4) refuse("BND-9: the sponge thickness " + std::to_string(sp.thickness) + " is below 4 cells");
    const double omega = 1.0 / (3.0 * opt.collision.viscosity + 0.5), chi = sp.strength;
    if (!std::isfinite(chi) || chi < 0.0 || chi >= 4.0 / omega)
        refuse("BND-11: the sponge strength " + g(chi) + " is outside [0, 4/omega) = [0, " + g(4.0 / omega) + ") (the critical value of [XS p. 10], omega = " + g(omega) + ")");
    if (!(std::isfinite(sp.density) && sp.density > 0.0)) refuse("BND-11: the sponge target density " + g(sp.density) + " must be finite and positive");
    for (int a = 0; a < 3; ++a)
        if (!std::isfinite(sp.velocity[static_cast<std::size_t>(a)]) || (a >= dim && sp.velocity[static_cast<std::size_t>(a)] != 0.0))
            refuse("BND-11: the sponge target velocity must be finite (and its z component 0 on a two-dimensional lattice)");
}

void Simulation::Impl::check_bnd_model(const md::ModelConfig& cfg, const md::ModuleRegistry& reg) const {
    const Needs n = needs();
    if (!n.wet && !opt.sponge) return;
    const md::ActiveSet act = md::resolve(reg, cfg);
    if (!act.provides("force:f")) return;
    std::string which;
    for (const md::Module* m : act.modules)
        if (std::find(m->provides.begin(), m->provides.end(), "force:f") != m->provides.end()) which += (which.empty() ? "" : ", ") + m->name;
    if (n.wet) refuse("BND-16: wet faces cannot be used with a module that provides force:f (" + which + ") (version 1)");
    refuse("BND-11: the sponge layer cannot be used with a module that provides force:f (" + which + ")");
}

void Simulation::Impl::add_bnd_model(md::ModelConfig& cfg) const {
    const Needs n = needs();
    std::array<const FaceDecl*, 6> last{};
    for (const FaceDecl& f : faces) {
        const std::size_t i = static_cast<std::size_t>(f.spec.face);
        if (last[i] == nullptr || f.spec.order >= last[i]->spec.order) last[i] = &f;
    }
    int bounded = 0;
    for (std::size_t f = 0; f < 6; ++f)
        if (last[f] != nullptr && last[f]->spec.cond != geo::Condition::periodic) bounded |= 1 << (f / 2);
    const auto fold = [&](const char* name, double v) { cfg.params[name] = md::ParamValue{{v}, true}; };
    if (n.wet) {
        cfg.modules.push_back("boundary.wet_face");
        int code = 0;
        for (std::size_t f = 0; f < 6; ++f) {
            if (last[f] == nullptr) continue;
            const geo::Condition c = last[f]->spec.cond;
            const int v = c == geo::Condition::wet_velocity ? 1 : c == geo::Condition::wet_pressure ? 2 : c == geo::Condition::slip ? 3 : 0;
            code |= v << (2 * f);
        }
        fold("wf_faces", code);
        fold("bnd_nx", opt.shape[0]);
        fold("bnd_ny", opt.shape[1]);
        fold("bnd_nz", opt.shape[2]);
    }
    if (opt.sponge) {
        const Sponge& sp = *opt.sponge;
        cfg.modules.push_back("boundary.sponge");
        int mask = 0;
        for (const std::string& f : sp.faces) mask |= 1 << face_index(f);
        fold("sp_faces", mask);
        fold("sp_thickness", sp.thickness);
        fold("sp_bounded", bounded);
        fold("sp_nx", opt.shape[0]);
        fold("sp_ny", opt.shape[1]);
        fold("sp_nz", opt.shape[2]);
        cfg.params["sp_chi"] = md::ParamValue{{sp.strength}, false};
        cfg.params["sp_rho"] = md::ParamValue{{sp.density}, false};
        cfg.params["sp_u"] = md::ParamValue{{sp.velocity[0], sp.velocity[1], sp.velocity[2]}, false};
    }
    if (n.ibb) cfg.modules.push_back("boundary.interpolated");
    if (n.wall_function) cfg.modules.push_back("boundary.wall_function");
}

void Simulation::Impl::check_ibb_cells(const geo::Grid& grid, const std::vector<std::int32_t>& src, const std::string& where) const {
    const std::array<std::uint32_t, 3>& S = grid.shape;
    const std::int64_t ext[3] = {S[0], S[1], S[2]};
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const auto interp = [&](std::size_t c) { return grid.kind[c] == 1 && src[c] >= 0 && geoms[static_cast<std::size_t>(src[c])].shape.interpolated; };
    const auto coord = [&](std::size_t c) { return std::array<std::int64_t, 3>{static_cast<std::int64_t>(c % S[0]), static_cast<std::int64_t>((c / S[0]) % S[1]), static_cast<std::int64_t>(c / (static_cast<std::size_t>(S[0]) * S[1]))}; };
    const auto neighbour = [&](const std::array<std::int64_t, 3>& p, int k) {
        std::size_t m = 0, stride = 1;
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t v = ((p[a] + lat->c[static_cast<std::size_t>(k)][a]) % ext[a] + ext[a]) % ext[a];
            m += static_cast<std::size_t>(v) * stride;
            stride *= S[a];
        }
        return m;
    };
    for (std::size_t c = 0; c < N; ++c) {
        if (!interp(c)) continue;
        const auto p = coord(c);
        for (int k = 1; k < lat->q; ++k) {
            const std::size_t m = neighbour(p, k);
            const bool wet = !grid.wet.empty() && grid.wet[m] != 0, open = !grid.open.empty() && grid.open[m] != 0;
            if (wet || open || grid.kind[m] == 3) {
                const auto q = coord(m);
                refuse("BND-16: the interpolated wall cell (" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + ", " + std::to_string(p[2]) + ")" + where + " has the " + (wet ? "wet-face" : open ? "open" : "equilibrium") + " cell (" +
                       std::to_string(q[0]) + ", " + std::to_string(q[1]) + ", " + std::to_string(q[2]) + ") as a neighbour (version 1)");
            }
        }
    }
}

std::uint64_t Simulation::Impl::ibb_list(const geo::Grid& grid, const std::vector<std::int32_t>& src, turbolbm::sim::api::Engine& eng) const {
    const md::FieldSpec* fs = eng.registry().find("ibb_q");
    if (fs == nullptr) throw Error(ErrorKind::Internal, "BND-12: the model has no field ibb_q");
    IbbRows r = ibb_rows(grid, src, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
    const std::size_t E = r.cells.size();
    eng.set_sparse_list("ibb_q", std::move(r.cells), ibb_payload(r, fs->components));
    return E;
}

std::vector<std::byte> Simulation::Impl::ibb_payload(const IbbRows& r, std::uint32_t C) {
    const std::size_t E = r.cells.size();
    std::vector<std::byte> payload(E * C * sizeof(float));
    for (std::size_t e = 0; e < E; ++e)
        for (std::uint32_t k = 0; k < C; ++k) std::memcpy(payload.data() + (static_cast<std::size_t>(k) * E + e) * sizeof(float), &r.rows[e][k], sizeof(float));
    return payload;
}

Simulation::Impl::IbbRows Simulation::Impl::ibb_rows(const geo::Grid& grid, const std::vector<std::int32_t>& src, const std::array<double, 3>& origin, const std::array<double, 3>& step) const {
    const std::array<std::uint32_t, 3>& S = grid.shape;
    const std::int64_t ext[3] = {S[0], S[1], S[2]};
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const auto interp = [&](std::size_t c) { return grid.kind[c] == 1 && src[c] >= 0 && geoms[static_cast<std::size_t>(src[c])].shape.interpolated; };
    const auto coord = [&](std::size_t c) { return std::array<std::int64_t, 3>{static_cast<std::int64_t>(c % S[0]), static_cast<std::int64_t>((c / S[0]) % S[1]), static_cast<std::int64_t>(c / (static_cast<std::size_t>(S[0]) * S[1]))}; };
    const auto neighbour = [&](const std::array<std::int64_t, 3>& p, int k) {
        std::size_t m = 0, stride = 1;
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t v = ((p[a] + lat->c[static_cast<std::size_t>(k)][a]) % ext[a] + ext[a]) % ext[a];
            m += static_cast<std::size_t>(v) * stride;
            stride *= S[a];
        }
        return m;
    };
    std::map<std::size_t, geo::ShapePtr> shapes;
    std::size_t wanted = 0;
    for (const GeomDecl& g : geoms) wanted += g.shape.interpolated ? 1 : 0;
    for (std::size_t c = 0; c < N && shapes.size() < wanted; ++c) {
        if (grid.kind[c] != 0) continue;
        const auto p = coord(c);
        for (int k = 1; k < lat->q; ++k) {
            const std::size_t m = neighbour(p, k);
            if (!interp(m)) continue;
            const std::size_t gi = static_cast<std::size_t>(src[m]);
            if (shapes.find(gi) == shapes.end()) shapes.emplace(gi, geo::for_grid(geoms[gi].built, geo::Frame{S, origin, step, geoms[gi].shape.si ? std::optional<double>(units->m()) : std::nullopt}));
        }
    }
    IbbRows out;
    if (shapes.empty()) return out;
    const std::size_t nt = std::max<std::size_t>(1, std::min<std::size_t>(std::thread::hardware_concurrency(), N));
    std::vector<IbbRows> part(nt);
    std::vector<std::exception_ptr> errors(nt);
    const auto chunk = [&](std::size_t j) {
        try {
            std::vector<std::uint64_t>& cells = part[j].cells;
            std::vector<std::array<float, 27>>& rows = part[j].rows;
            for (std::size_t c = N * j / nt; c < N * (j + 1) / nt; ++c) {
                if (grid.kind[c] != 0) continue;
                const auto p = coord(c);
                std::array<float, 27> row;
                row.fill(0.5f);
                bool any = false;
                for (int k = 1; k < lat->q; ++k) {
                    const std::size_t m = neighbour(p, k);
                    if (!interp(m)) continue;
                    const std::size_t gi = static_cast<std::size_t>(src[m]);
                    const auto it = shapes.find(gi);
                    const auto& ck = lat->c[static_cast<std::size_t>(k)];
                    const auto w = coord(m);
                    const double scale = geoms[gi].shape.si ? units->m() : 1.0;
                    const geo::Vec3 cs{ck[0] * step[0], ck[1] * step[1], ck[2] * step[2]};
                    const geo::Vec3 xb{origin[0] + static_cast<double>(w[0]) * step[0] - cs[0], origin[1] + static_cast<double>(w[1]) * step[1] - cs[1], origin[2] + static_cast<double>(w[2]) * step[2] - cs[2]};
                    const float q = static_cast<float>(geo::link_q(*it->second, xb, cs, scale));
                    row[static_cast<std::size_t>(k)] = q;
                    any = any || q != 0.5f;
                }
                if (!any) continue;
                cells.push_back(c);
                rows.push_back(row);
            }
        } catch (...) {
            errors[j] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    try {
        for (std::size_t j = 1; j < nt; ++j) pool.emplace_back(chunk, j);
    } catch (...) {
        for (std::thread& t : pool) t.join();
        throw;
    }
    chunk(0);
    for (std::thread& t : pool) t.join();
    for (const std::exception_ptr& e : errors)
        if (e) std::rethrow_exception(e);
    for (IbbRows& r : part) {
        out.cells.insert(out.cells.end(), r.cells.begin(), r.cells.end());
        out.rows.insert(out.rows.end(), r.rows.begin(), r.rows.end());
    }
    return out;
}

std::string Simulation::Impl::bnd_describe() const {
    const Needs n = needs();
    std::string out;
    if (n.wet) {
        std::array<const FaceDecl*, 6> last{};
        for (const FaceDecl& f : faces) {
            const std::size_t i = static_cast<std::size_t>(f.spec.face);
            if (last[i] == nullptr || f.spec.order >= last[i]->spec.order) last[i] = &f;
        }
        for (std::size_t f = 0; f < 6; ++f) {
            if (last[f] == nullptr) continue;
            const geo::FaceSpec& s = last[f]->spec;
            if (s.cond == geo::Condition::wet_velocity)
                out += std::string("boundary.wet_face: face ") + kFace[f] + " RegularisedInlet velocity (" + g(s.velocity[0]) + ", " + g(s.velocity[1]) + ", " + g(s.velocity[2]) + ") (the field u at its cells, read every step; BND-4)\n";
            else if (s.cond == geo::Condition::wet_pressure)
                out += std::string("boundary.wet_face: face ") + kFace[f] + " RegularisedOutlet density " + g(s.density) + " (the field rho at its cells, read every step; tangential velocity 0; BND-5)\n";
            else if (s.cond == geo::Condition::slip)
                out += std::string("boundary.wet_face: face ") + kFace[f] + " FreeSlip (on-node mirror, BND-7)\n";
        }
        std::vector<geo::FaceSpec> specs;
        for (const FaceDecl& f : faces) specs.push_back(f.spec);
        const std::array<std::uint64_t, 3> c = geo::count_wet_cells(specs, opt.shape);
        out += "boundary.wet_face: cells " + std::to_string(c[0]) + " velocity, " + std::to_string(c[1]) + " pressure, " + std::to_string(c[2]) +
               " slip; the output fields rho and u at these cells show the inputs (prescribed), not computed values\n";
    }
    if (opt.sponge) {
        const Sponge& sp = *opt.sponge;
        out += "boundary.sponge: faces";
        for (std::size_t i = 0; i < sp.faces.size(); ++i) out += (i ? ", " : " ") + sp.faces[i];
        out += " chi " + g(sp.strength);
        out += "; thickness " + std::to_string(sp.thickness) + ", offset 1, profile [XS eq. (34)]; target density " + g(sp.density) + " velocity (" + g(sp.velocity[0]) + ", " + g(sp.velocity[1]) + ", " + g(sp.velocity[2]) +
               ")\n";
    }
    if (!ibb_patch_entries.empty()) {
        out += "boundary.interpolated: " + std::to_string(ibb_entries) + " entry cells of ibb_q over all patches (linear interpolated bounce-back); per patch:";
        for (std::size_t p = 0; p < ibb_patch_entries.size(); ++p)
            out += std::string(p ? "," : "") + " " + std::to_string(p) + ": " + std::to_string(ibb_patch_entries[p][0]) +
                   (ibb_patch_entries[p][1] ? " (" + std::to_string(ibb_patch_entries[p][1]) + " in covered cells, duplicates)" : std::string());
        out += "\n";
    } else if (n.ibb || ibb_entries != 0) out += "boundary.interpolated: " + std::to_string(ibb_entries) + " entry cells of ibb_q (linear interpolated bounce-back)\n";
    out += wm_text;
    return out;
}

}
