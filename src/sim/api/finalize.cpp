#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <utility>

#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "model/gen_particles/capacity.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/stg/stg.hpp"
#include "sim/geometry/consistency.hpp"
#include "sim/geometry/expr/expr.hpp"
#include "sim/geometry/faces_detail.hpp"
#include "sim/geometry/mesh/mesh_shape.hpp"
#include "sim/geometry/shapes.hpp"
#include "sim/units/units.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

geo::Vec3 vec3_arg(const ShapeSpec& s, const char* name) {
    const auto it = s.args.find(name);
    if (it == s.args.end()) bad("IO-1: shape '" + s.type + "' needs the argument '" + name + "'");
    const std::vector<double>& v = it->second;
    if (v.size() != 3 && v.size() != 2) bad("IO-1: argument '" + std::string(name) + "' of shape '" + s.type + "' needs 3 numbers (2 in a two-dimensional case)");
    return geo::Vec3{v[0], v[1], v.size() == 3 ? v[2] : 0.0};
}

double num_arg(const ShapeSpec& s, const char* name) {
    const auto it = s.args.find(name);
    if (it == s.args.end()) bad("IO-1: shape '" + s.type + "' needs the argument '" + name + "'");
    if (it->second.size() != 1) bad("IO-1: argument '" + std::string(name) + "' of shape '" + s.type + "' needs one number");
    return it->second[0];
}

int axis_arg(const ShapeSpec& s) {
    const double a = num_arg(s, "axis");
    if (a != 0.0 && a != 1.0 && a != 2.0) bad("IO-1: argument 'axis' of shape '" + s.type + "' must be 0, 1 or 2");
    return static_cast<int>(a);
}

geo::ShapePtr mesh_shape(const ShapeSpec& s) {
    if (s.path.empty()) bad("IO-4: shape 'Mesh' needs a path");
    turbolbm::sim::mesh::Mesh m = turbolbm::sim::mesh::read(sa::path_from_utf8(s.path));
    for (const auto& step : s.transforms) {
        const std::string& name = step.first;
        const std::vector<double>& v = step.second;
        const auto count = [&](std::size_t n) {
            if (v.size() != n) bad("IO-4: transform '" + name + "' of shape 'Mesh' needs " + std::to_string(n) + " number(s), not " + std::to_string(v.size()));
        };
        if (name == "scale") {
            count(1);
            if (!(std::isfinite(v[0]) && v[0] > 0.0)) bad("IO-4: the scale factor of shape 'Mesh' must be finite and positive");
            turbolbm::sim::mesh::scale(m, v[0]);
        } else if (name == "fit") {
            count(2);
            if (v[0] != 0.0 && v[0] != 1.0 && v[0] != 2.0) bad("IO-4: the axis of transform 'fit' of shape 'Mesh' must be 0, 1 or 2");
            turbolbm::sim::mesh::fit(m, static_cast<int>(v[0]), v[1]);
        } else if (name == "rotate") {
            count(4);
            turbolbm::sim::mesh::rotate(m, {v[0], v[1], v[2]}, v[3]);
        } else if (name == "at") {
            count(3);
            turbolbm::sim::mesh::at(m, {v[0], v[1], v[2]});
        } else {
            bad("IO-4: unknown transform '" + name + "' of shape 'Mesh' (scale, fit, rotate, at)");
        }
    }
    for (const auto& p : m.vertices)
        for (double x : p)
            if (!std::isfinite(x)) bad("IO-4: the transforms of mesh '" + s.path + "' give a vertex coordinate that is not finite");
    return turbolbm::sim::mesh::shape(std::move(m), s.repair, s.path);
}

}

bool has_mesh(const ShapeSpec& s) {
    if (lower(s.type) == "mesh") return true;
    for (const ShapeSpec& w : s.with)
        if (has_mesh(w)) return true;
    return false;
}

geo::ShapePtr build_shape(const ShapeSpec& s) {
    const std::string t = lower(s.type);
    if (t != "mesh" && (!s.path.empty() || !s.transforms.empty() || s.repair)) bad("IO-4: path, transforms and repair belong to shape 'Mesh', not to '" + s.type + "'");
    geo::ShapePtr base;
    if (t == "mesh") base = mesh_shape(s);
    else if (t == "sphere") base = geo::sphere(vec3_arg(s, "center"), num_arg(s, "radius"));
    else if (t == "box") base = geo::box(vec3_arg(s, "lo"), vec3_arg(s, "hi"));
    else if (t == "cylinder") {
        std::optional<double> length;
        if (s.args.count("length")) length = num_arg(s, "length");
        base = geo::cylinder(vec3_arg(s, "center"), num_arg(s, "radius"), axis_arg(s), length);
    } else if (t == "cone") base = geo::cone(vec3_arg(s, "base"), axis_arg(s), num_arg(s, "radius"), num_arg(s, "height"));
    else if (t == "torus") base = geo::torus(vec3_arg(s, "center"), axis_arg(s), num_arg(s, "major"), num_arg(s, "minor"));
    else if (t == "halfspace" || t == "half_space") base = geo::half_space(vec3_arg(s, "point"), vec3_arg(s, "normal"));
    else bad("IO-1: unknown shape type '" + s.type + "' (Sphere, Box, Cylinder, Cone, Torus, HalfSpace, Mesh)");
    const std::string op = lower(s.op);
    if (op != "union" && op != "intersect" && op != "subtract") bad("IO-1: unknown boolean operation '" + s.op + "' (union, intersect, subtract)");
    for (const ShapeSpec& w : s.with) {
        geo::ShapePtr other = build_shape(w);
        if (op == "union") base = geo::unite(std::move(base), std::move(other));
        else if (op == "intersect") base = geo::intersect(std::move(base), std::move(other));
        else base = geo::subtract(std::move(base), std::move(other));
    }
    return base;
}

Simulation::Impl::Needs Simulation::Impl::needs() const {
    Needs n;
    std::array<const FaceDecl*, 6> last{};
    for (const FaceDecl& f : faces) {
        const std::size_t i = static_cast<std::size_t>(f.spec.face);
        if (last[i] == nullptr || f.spec.order >= last[i]->spec.order) last[i] = &f;
    }
    for (const FaceDecl* f : last) {
        if (f == nullptr) continue;
        n.moving = n.moving || f->spec.cond == geo::Condition::moving_wall;
        n.pressure = n.pressure || f->spec.cond == geo::Condition::pressure;
        n.equilibrium = n.equilibrium || f->spec.cond == geo::Condition::equilibrium;
        n.open = n.open || f->spec.cond == geo::Condition::open;
        n.wet = n.wet || f->spec.cond == geo::Condition::wet_velocity || f->spec.cond == geo::Condition::wet_pressure || f->spec.cond == geo::Condition::slip;
        if (f->spec.cond == geo::Condition::outflow) {
            n.outflow = true;
            n.outflow_face = static_cast<int>(f->spec.face);
            ++n.outflow_faces;
        }
    }
    for (const GeomDecl& g : geoms) {
        n.moving = n.moving || g.kind == "moving_wall";
        n.equilibrium = n.equilibrium || g.kind == "equilibrium";
    }
    for (const GeomDecl& g : geoms) n.ibb = n.ibb || (g.shape.interpolated && g.kind == "wall");
    for (const GeomDecl& g : geoms) n.wall_function = n.wall_function || (g.shape.wall_function > 0.0 && g.kind == "wall");
    return n;
}

md::ModelConfig Simulation::Impl::build_config() const {
    const Needs need = needs();
    const std::string kind = lower(opt.collision.kind);
    md::ModelConfig cfg;
    std::string streaming_module = "streaming.inplace";
    if (!opt.streaming.empty()) {
        streaming_module = opt.streaming.rfind("streaming.", 0) == 0 ? opt.streaming : "streaming." + opt.streaming;
        if (streaming_module != "streaming.inplace" && streaming_module != "streaming.two_array")
            throw Error(ErrorKind::Configuration, "ARCH-18: Options::streaming '" + opt.streaming + "' is none of streaming.inplace, streaming.two_array (the prefix may be left out)");
    }
    if (pf_on()) {
        const PhaseField& pf = *opt.phase_field;
        cfg.modules = {"phasefield." + opt.lattice, streaming_module, "boundary.wall"};
        if (need.equilibrium) cfg.modules.push_back("boundary.pf_equilibrium");
        if (need.outflow) {
            cfg.modules.push_back("boundary.pf_outflow");
            cfg.params["pf_outflow_face"] = md::ParamValue{{static_cast<double>(need.outflow_face)}, true};
        }
        if (opt.health) cfg.modules.push_back("observe.health");
        cfg.modules.push_back("output.fields");
        cfg.storage["h"] = cfg.storage["f"] = elem_parse(opt.storage);
        cfg.wall = opt.wall_mode == "one_step" ? md::WallMode::one_step : md::WallMode::implicit;
        cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
        cfg.derived_outputs = {"rho", "u"};
        cfg.block = md::BlockGeometry{opt.shape, {false, false, false}, 0};
        const std::pair<const char*, double> values[] = {{"rho_light", pf.rho_light}, {"rho_heavy", pf.rho_heavy}, {"nu_light", pf.nu_light}, {"nu_heavy", pf.nu_heavy},
                                                         {"sigma", pf.sigma},         {"xi", pf.xi},               {"mobility", pf.mobility}};
        for (const auto& [name, v] : values) cfg.params[name] = md::ParamValue{{v}, false};
        cfg.params["gravity"] = md::ParamValue{{pf.gravity[0], pf.gravity[1], pf.gravity[2]}, false};
        cfg.component_halos = sa::image_halo_requests(image_views(), false);
        return cfg;
    }
    cfg.modules = {"lattice." + opt.lattice, streaming_module, "boundary.wall"};
    cfg.modules.push_back(kind == "srt" ? "collision.srt" : kind == "trt" ? "collision.trt" : kind == "srt_projected" || kind == "trt_projected" ? "collision." + kind : kind == "rr" ? "collision.rr" : kind == "hrr" ? "collision.hrr" : kind == "cumulant" ? (lat->name == "d3q19" ? "collision.cumulant_d3q19" : "collision.cumulant") : "collision.mrt." + opt.lattice);
    if ((kind == "srt_projected" || kind == "trt_projected") && opt.free_surface) throw Error(ErrorKind::Configuration, "10-O4: the projected collisions SRT_PROJECTED and TRT_PROJECTED cannot be used with free surface (its clamps act through the mass and momentum relaxation)");
    if (body_force || opt.free_surface) cfg.modules.push_back("force.uniform");
    if (stg_force) cfg.modules.push_back("force.stg");
    if (thermal_on()) cfg.modules.push_back(dim == 2 ? "thermal.d2q5" : "thermal.d3q7");
    if (need.moving) cfg.modules.push_back("boundary.moving_wall");
    if (!moving.empty()) cfg.modules.push_back("body.moving");
    const bool moving_force = std::any_of(moving.begin(), moving.end(), [](const MovingBody& b) { return b.force; });
    if (need.pressure) cfg.modules.push_back("boundary.pressure");
    if (need.equilibrium) cfg.modules.push_back("boundary.equilibrium");
    if (stg_velocity) {
        if (!need.equilibrium && !need.moving) {
            bad("SyntheticTurbulence: mode='velocity' requires at least one EquilibriumBoundary or MovingWall boundary");
        }
        cfg.modules.push_back("boundary.stg");
    }
    if (need.open) add_open_model(cfg);
    add_bnd_model(cfg);
    if (thermal_on() && need.pressure) cfg.modules.push_back("thermal.outlet");
    if (n_force > 0 || moving_force) cfg.modules.push_back("observe.force");
    if (moving_force) cfg.modules.push_back("observe.body_ids");
    if (n_force > 0 && moving.empty() && !refined()) cfg.modules.push_back("observe.force_wall");
    if (opt.health) cfg.modules.push_back("observe.health");
    if (subgrid_cs) cfg.modules.push_back(subgrid_model == "wale" ? "subgrid.wale" : "subgrid.smagorinsky");
    if (!opt.particles.empty()) {
        cfg.modules.push_back("particles");
        if (opt.particles.front().coupling == "two_way") cfg.modules.push_back("particles.two_way");
    }
    cfg.modules.push_back("output.fields");
    fs_add_modules(cfg);

    const bool sr = opt.storage == "f16s_sr" || opt.storage == "f16c_sr";
    const std::string flow_storage = sr ? opt.storage.substr(0, 4) : opt.storage;
    cfg.storage["f"] = elem_parse(flow_storage);
    cfg.stochastic_rounding = sr;
    cfg.wall = opt.wall_mode == "one_step" ? md::WallMode::one_step : md::WallMode::implicit;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.derived_outputs = {"rho", "u"};
    if (thermal_on()) {
        cfg.derived_outputs.push_back("T");
        const Thermal& th = *opt.thermal;
        cfg.storage["g"] = elem_parse(th.storage ? *th.storage : flow_storage);
        const double cs2 = turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7").cs2;
        const double tau_T = th.tau ? *th.tau : *th.alpha / cs2 + 0.5;
        cfg.params["tau_T"] = md::ParamValue{{tau_T}, false};
        cfg.params["beta"] = md::ParamValue{{th.beta}, false};
        cfg.params["gravity"] = md::ParamValue{{th.gravity[0], th.gravity[1], th.gravity[2]}, false};
        cfg.params["T0"] = md::ParamValue{{th.T0}, false};
        cfg.params["T_ref"] = md::ParamValue{{th.T_ref ? *th.T_ref : th.T0}, false};
        for (const MovingBody& b : moving)
            if (b.temperature) cfg.params["body" + std::to_string(b.slot) + "_T_w"] = md::ParamValue{{*b.temperature}, false};
    }
    if (!opt.particles.empty()) {
        const Particles& p = opt.particles.front();
        static const char* const kernels[] = {"phi2", "phi3", "phi4", "phi4c"};
        double kernel = 0.0;
        for (int i = 0; i < 4; ++i)
            if (p.kernel == kernels[i]) kernel = i;
        std::uint64_t n0 = 0;
        for (const PendingParticles& pp : pending_particles) n0 += pp.positions.size();
        const std::uint32_t nb = opt.blocks[0] * opt.blocks[1] * opt.blocks[2];
        cfg.params["kernel"] = md::ParamValue{{kernel}, false};
        cfg.params["integrator"] = md::ParamValue{{p.integrator == "adams_bashforth" ? 1.0 : 0.0}, false};
        cfg.params["capacity"] = md::ParamValue{{static_cast<double>(md::lagrangian_capacity(p.capacity, n0, nb))}, false};
    }
    cfg.block = md::BlockGeometry{opt.shape, {false, false, false}, 0};

    const double omega = 1.0 / (3.0 * opt.collision.viscosity + 0.5);
    if (kind != "mrt" && opt.collision.bulk_viscosity) bad("CORE-30: a bulk viscosity needs the MRT collision");
    if (kind != "cumulant" && opt.collision.bulk_rate) bad("CUM-10: bulk_rate belongs to the collision CUMULANT (got kind " + opt.collision.kind + ")");
    if (kind == "srt" || kind == "srt_projected" || kind == "rr" || kind == "hrr" || kind == "cumulant") {
        if (opt.collision.magic) bad("CORE-8: the magic parameter belongs to the TRT and MRT collisions");
        cfg.params["omega"] = md::ParamValue{{omega}, false};
        if (kind == "hrr") cfg.params["reg_sigma"] = md::ParamValue{{opt.collision.sigma.value_or(0.9)}, false};
        if (kind == "cumulant") cfg.params["cum_omega_bulk"] = md::ParamValue{{opt.collision.bulk_rate.value_or(1.0)}, false};
    } else if (kind == "trt" || kind == "trt_projected") {
        cfg.params["omega"] = md::ParamValue{{omega}, false};
        if (opt.collision.magic) cfg.params["trt_lambda"] = md::ParamValue{{*opt.collision.magic}, false};
    } else {
        md::MrtRates rates;
        rates.omega = omega;
        if (opt.collision.magic) rates.lambda = *opt.collision.magic;
        rates.preset = md::mrt_preset(opt.collision.preset);
        rates.nu_bulk = opt.collision.bulk_viscosity;
        cfg.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(*lat, rates), true};
    }
    if (body_force) cfg.params["body_force"] = md::ParamValue{{(*body_force)[0], (*body_force)[1], (*body_force)[2]}, false};
    if (subgrid_cs) cfg.params[subgrid_model == "wale" ? "wale_cw" : "les_cs"] = md::ParamValue{{*subgrid_cs}, false};
    const auto stg_dx_eff = [&](const SyntheticTurbulence& s) {
        double dx = 1.0;
        if (!refinements.empty()) {
            const auto geoms = turbolbm::sim::refine::build_patch_hierarchy(opt.shape, dim, periodic_axes(), refinements);
            for (const auto& pg : geoms) {
                if (pg.level == 0) continue;
                bool overlap = true;
                for (int a = 0; a < dim; ++a) {
                    const auto sa = static_cast<std::size_t>(a);
                    const double p_lo = pg.cell_lo_0[sa];
                    const double p_hi = pg.cell_lo_0[sa] + static_cast<double>(pg.interior[sa]) * pg.dx;
                    if (s.hi[sa] < p_lo || s.lo[sa] > p_hi) overlap = false;
                }
                if (overlap) dx = std::min(dx, pg.dx);
            }
        }
        return dx;
    };
    if (stg_force) {
        const auto prep = turbolbm::sim::stg::build_stg_params(*stg_force, dim, opt.shape, periodic_axes(), stg_dx_eff(*stg_force));
        cfg.params["stg_meta"] = md::ParamValue{prep.meta, false};
        cfg.params["stg_uc"] = md::ParamValue{prep.uc, false};
        cfg.params["stg_modes"] = md::ParamValue{prep.modes, false};
    }
    if (stg_velocity) {
        const auto prep = turbolbm::sim::stg::build_stg_params(*stg_velocity, dim, opt.shape, periodic_axes(), stg_dx_eff(*stg_velocity));
        cfg.params["stg_bc_meta"] = md::ParamValue{prep.meta, false};
        cfg.params["stg_bc_uc"] = md::ParamValue{prep.uc, false};
        cfg.params["stg_bc_modes"] = md::ParamValue{prep.modes, false};
    }
    cfg.component_halos = sa::image_halo_requests(image_views(), fs_on());
    return cfg;
}

std::array<bool, 3> Simulation::Impl::periodic_axes() const {
    std::array<const FaceDecl*, 6> last{};
    for (const FaceDecl& f : faces) {
        const std::size_t i = static_cast<std::size_t>(f.spec.face);
        if (last[i] == nullptr || f.spec.order >= last[i]->spec.order) last[i] = &f;
    }
    std::array<bool, 3> p{true, true, true};
    for (std::size_t i = 0; i < 6; ++i)
        if (last[i] != nullptr && last[i]->spec.cond != geo::Condition::periodic) p[i / 2] = false;
    return p;
}

std::vector<std::shared_ptr<turbolbm::backend::Device>> Simulation::Impl::open_engine_devices() {
    if (opt.blocks == std::array<std::uint32_t, 3>{1, 1, 1}) return {open_one_device()};
    std::string fallback;
    std::vector<std::shared_ptr<turbolbm::backend::Device>> out = sa::open_devices(opt.devices, &fallback);
    warn_processor(fallback);
    return out;
}

std::shared_ptr<turbolbm::backend::Device> Simulation::Impl::open_one_device() {
    std::string fallback;
    std::shared_ptr<turbolbm::backend::Device> out = sa::open_device(opt.devices, &fallback);
    warn_processor(fallback);
    return out;
}

void Simulation::Impl::warn_processor(const std::string& text) {
    for (const turbolbm::sim::Warning& w : own_warnings)
        if (w.subject == "device") return;   /* a second try to finalize */
    if (!text.empty()) own_warnings.push_back(turbolbm::sim::Warning{"ARCH-49", "device", text, 0});
}

turbolbm::sim::DriverOptions Simulation::Impl::driver_options() const {
    turbolbm::sim::DriverOptions d;
    d.read_policy = opt.policy == "strict" ? turbolbm::sim::ReadPolicy::strict : turbolbm::sim::ReadPolicy::automatic;
    d.periodic = periodic_axes();
    d.allow_lagrangian = !opt.particles.empty();
    d.fs_init_promote = opt.free_surface && opt.free_surface->init_repair == "promote";
    if (lower(opt.collision.kind) == "mrt" && turbolbm::model::mrt_preset(opt.collision.preset) == turbolbm::model::MrtPreset::trt)
        d.mrt_trt = turbolbm::sim::OddRate{opt.collision.magic.value_or(turbolbm::model::MrtRates{}.lambda), opt.collision.viscosity};
    return d;
}

void Simulation::Impl::check_thermal_particles() const {
    const auto refuse = [](const std::string& msg) { throw Error(ErrorKind::Configuration, msg); };
    const bool th = thermal_on();
    if (th) {
        const Thermal& t = *opt.thermal;
        if (t.alpha && t.tau) refuse("IO-29: Thermal gives both alpha and tau; exactly one of them is allowed (EXT-18)");
        if (!t.alpha && !t.tau) refuse("IO-29: Thermal needs exactly one of alpha and tau (EXT-18)");
        const double cs2 = turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7").cs2;
        const double tau = t.tau ? *t.tau : (std::isfinite(*t.alpha) ? *t.alpha / cs2 + 0.5 : *t.alpha);
        if (!(std::isfinite(tau) && tau > 0.5))
            refuse("EXT-18: tau^T = " + std::to_string(tau) + " is not above 1/2" + (t.alpha ? " (alpha = " + std::to_string(*t.alpha) + " must be positive and finite)" : std::string()) + " (IO-29)");
        if (!std::isfinite(t.beta) || !std::isfinite(t.T0) || (t.T_ref && !std::isfinite(*t.T_ref))) refuse("IO-29: beta, T0 and T_ref of Thermal must be finite");
        for (const double g : t.gravity)
            if (!std::isfinite(g)) refuse("IO-29: the gravity of Thermal must be finite");
        if (t.storage && *t.storage != "f32" && *t.storage != "f16s" && *t.storage != "f16c") refuse("IO-29: the storage " + *t.storage + " of Thermal is none of f32, f16s, f16c (EXT-36)");
        if (opt.wall_mode == "implicit") refuse("EXT-37: the wall mode implicit (reflect = implicit) cannot be used with the thermal module; use one_step (IO-29)");
    }
    for (const FaceDecl& f : faces) {
        if (!f.cond.temperature) continue;
        const std::string k = lower(f.cond.kind);
        if (!th) refuse("IO-29: the boundary condition " + f.cond.kind + " on face " + f.face + " has a temperature but the model has no Thermal declaration");
        if (k == "pressureoutlet") refuse("EXT-38: a pressure outlet takes no temperature (face " + f.face + "): its temperature is the zero-gradient outflow of thermal.outlet (IO-29)");
        if (k == "periodic") refuse("IO-29: a periodic face takes no temperature (face " + f.face + ")");
        if (!std::isfinite(*f.cond.temperature)) refuse("IO-29: the temperature of face " + f.face + " must be finite");
    }
    if (th)
        for (const FaceDecl& f : faces) {
            const std::string k = lower(f.cond.kind);
            if ((k == "velocityinlet" || k == "equilibriumboundary") && !f.cond.temperature)
                refuse("EXT-39: the " + f.cond.kind + " on face " + f.face + " needs a temperature when Thermal is declared (IO-29)");
        }
    for (const GeomDecl& g : geoms)
        if (g.temperature && !th) refuse("IO-29: a body has a temperature but the model has no Thermal declaration");
    if (opt.particles.size() > 1) refuse("IO-29: one particle set per model (" + std::to_string(opt.particles.size()) + " Particles declarations)");
    for (const Particles& p : opt.particles) {
        const auto in = [](const std::string& v, std::initializer_list<const char*> list) {
            for (const char* e : list)
                if (v == e) return true;
            return false;
        };
        if (p.name.empty()) refuse("IO-29: the name of a Particles declaration must not be empty");
        if (!in(p.kernel, {"phi2", "phi3", "phi4", "phi4c"})) refuse("IO-29: the particle kernel " + p.kernel + " is none of phi2, phi3, phi4, phi4c");
        if (!in(p.integrator, {"euler", "adams_bashforth"})) refuse("IO-29: the particle integrator " + p.integrator + " is none of euler, adams_bashforth");
        if (!in(p.coupling, {"one_way", "two_way"})) refuse("IO-29: the particle coupling " + p.coupling + " is none of one_way, two_way");
    }
}

void Simulation::Impl::check_wale_declarations() const {
    if (!subgrid_cs || subgrid_model != "wale") return;
    const auto refuse = [](const std::string& what) { throw Error(ErrorKind::Configuration, "WALE-12: the WALE subgrid model cannot be used with " + what + " (version 1)"); };
    if (opt.blocks[0] * opt.blocks[1] * opt.blocks[2] != 1) refuse("more than one block (" + std::to_string(opt.blocks[0]) + " x " + std::to_string(opt.blocks[1]) + " x " + std::to_string(opt.blocks[2]) + ")");
    if (lower(opt.collision.kind) == "mrt") refuse("the MRT collision");
    if (opt.free_surface) refuse("free surface");
    if (thermal_on()) refuse("thermal (a second population set)");
    if (!opt.particles.empty()) refuse("particles");
    if (!moving.empty()) refuse("moving bodies");
}

void Simulation::Impl::check_reg_declarations() const {
    const std::string kind = lower(opt.collision.kind);
    if (kind != "rr" && kind != "hrr") return;
    const auto refuse = [](const std::string& what) { throw Error(ErrorKind::Configuration, "REG-13: the regularised collision (RR, HRR) cannot be used with " + what + " (version 1)"); };
    if (lat->name != "d3q19" && lat->name != "d2q9") refuse("the lattice " + opt.lattice + " (D3Q19 and D2Q9 only)");
    if (kind == "hrr" && opt.blocks[0] * opt.blocks[1] * opt.blocks[2] != 1) refuse("more than one block with HRR (" + std::to_string(opt.blocks[0]) + " x " + std::to_string(opt.blocks[1]) + " x " + std::to_string(opt.blocks[2]) + ")");
    if (const std::string st = lower(opt.storage); st == "f16s" || st == "f16c") refuse("the 16-bit population storage " + st + " (round-to-nearest 16-bit storage freezes regularised collisions; use f32, or " + st + "_sr for stochastic rounding)");
    if (opt.free_surface) refuse("free surface");
    if (thermal_on()) refuse("thermal (a second population set)");
    if (!opt.particles.empty()) refuse("particles");
    if (!moving.empty()) refuse("moving bodies");
}

void Simulation::Impl::check_cum_declarations() const {
    if (lower(opt.collision.kind) != "cumulant") return;
    const auto refuse = [](const std::string& what) { throw Error(ErrorKind::Configuration, "CUM-8: the cumulant collision (CUMULANT) cannot be used with " + what + " (version 1)"); };
    if (lat->name != "d3q27" && lat->name != "d3q19") refuse("the lattice " + opt.lattice + " (D3Q27 and D3Q19 only)");
    if (const std::string st = lower(opt.storage); st == "f16s" || st == "f16c") refuse("the 16-bit population storage " + st + " without stochastic rounding (use f32, or " + st + "_sr)");
    if (opt.free_surface) refuse("free surface");
    if (thermal_on()) refuse("thermal (a second population set)");
    if (!opt.particles.empty()) refuse("particles");
    if (!moving.empty()) refuse("moving bodies");
}

void Simulation::Impl::finalize() {
    if (finalized) return;
    check_cum_declarations();
    check_reg_declarations();
    check_wale_declarations();
    check_bnd_declarations();
    check_wall_function();
    check_open_declarations();
    check_thermal_particles();
    if (n_force > 3) throw Error(ErrorKind::Configuration, "IO-13: more than 3 force bodies are not supported yet (" + std::to_string(n_force) + " declared)");
    check_script();
    check_output_fields();
    fs_check_declarations();
    pf_check_declarations();
    if (refined()) {
        const std::size_t n_warn = own_warnings.size();
        try {
            amr_advise([&] { finalize_refined(); });
        } catch (...) {
            own_warnings.resize(n_warn);
            throw;
        }
        return;
    }
    const Needs need = needs();
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const std::size_t D = static_cast<std::size_t>(dim);

    geo::Grid grid;
    grid.shape = S;
    grid.dim = static_cast<std::uint32_t>(dim);
    grid.kind.assign(N, 0);
    grid.user.assign(N, 0);
    if (need.open) grid.open.assign(N, 0);
    if (need.wet) grid.wet.assign(N, 0);
    if (need.outflow) grid.outflow.assign(N, 0);
    std::vector<std::int32_t> ibb_src(need.ibb ? N : 0, -1);
    grid.rho.assign(N, 1.0f);
    grid.u.assign(D * N, 0.0f);
    std::vector<std::uint8_t> owner(moving.empty() ? 0 : N, 0);
    const bool thermal = thermal_on();
    std::vector<float> Tfield(thermal ? N : 0, thermal ? static_cast<float>(opt.thermal->T0) : 0.0f);
    std::vector<std::int32_t> gsrc(thermal ? N : 0, -1);
    std::vector<float> fill_level;
    if (fs_on()) fill_level.assign(N, 0.0f);
    const bool fs_types = fs_on() && std::any_of(inits.begin(), inits.end(), [](const InitDecl& d) { return d.field == "phase"; });
    std::vector<float> phase_in(fs_types ? N : 0, 0.0f);
    std::vector<float> phi_field(pf_on() ? N : 0, 0.0f);

    std::vector<geo::MeshNote> mesh_notes;
    const auto shape_cells = [&](const GeomDecl& g, bool with_velocity, std::array<double, 3>& vel) {
        const geo::ShapePtr shape = g.motion ? posed_shape(moving[*g.motion], 0.0) : g.built;
        vel = {};
        if (with_velocity) vel = *g.velocity;
        if (with_velocity && g.shape.si)
            for (double& v : vel) v = units->to_lattice(v, turbolbm::sim::kVelocity);
        return g.motion ? raster_moving_full(moving[*g.motion])
                        : geo::rasterise_mapped(*shape, S, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, g.shape.si ? std::optional<double>(units->m()) : std::nullopt, 0, &mesh_notes);
    };
    std::vector<Op> inits_first = ops;
    std::stable_partition(inits_first.begin(), inits_first.end(), [](const Op& op) { return !op.geometry; });
    for (const Op& op : inits_first) {
        if (op.fill) {
            fs_fill_one(fills[op.index], fill_level);
            continue;
        }
        if (op.geometry) {
            const GeomDecl& g = geoms[op.index];
            if (g.kind == "equilibrium") continue;
            const bool is_moving = g.kind == "moving_wall";
            std::array<double, 3> vel{};
            const std::vector<std::uint8_t> mask = shape_cells(g, is_moving, vel);
            for (std::size_t n = 0; n < N; ++n) {
                if (!mask[n]) continue;
                grid.kind[n] = is_moving ? 2 : 1;
                if (!owner.empty()) owner[n] = g.motion ? static_cast<std::uint8_t>(g.motion.value() + 1) : 0;
                grid.user[n] = static_cast<std::uint8_t>(g.force_user);
                if (thermal) gsrc[n] = static_cast<std::int32_t>(op.index);
                if (need.ibb) ibb_src[n] = static_cast<std::int32_t>(op.index);
                if (is_moving)
                    for (std::size_t a = 0; a < D; ++a) grid.u[a * N + n] = static_cast<float>(vel[a]);
            }
        } else {
            const InitDecl& d = inits[op.index];
            const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(d.expression, d.constants, true);
            std::span<float> out = d.field == "rho" ? std::span<float>(grid.rho) : d.field == "T" ? std::span<float>(Tfield) : d.field == "fill_level" ? std::span<float>(fill_level) : d.field == "phase" ? std::span<float>(phase_in) : d.field == "phi" ? std::span<float>(phi_field) : std::span<float>(grid.u);
            std::optional<std::array<double, 3>> si;
            if (d.si) si = std::array<double, 3>{units->m(), units->s(), d.field == "fill_level" || d.field == "phase" || d.field == "phi" ? 1.0 : units->factor(d.field == "rho" ? turbolbm::sim::kDensity : turbolbm::sim::kVelocity)};
            turbolbm::sim::expr::fill(c, S, 0.0, out, si);
        }
    }

    for (std::size_t n = 0; n < phase_in.size(); ++n)
        if (!(phase_in[n] == 0.0f || phase_in[n] == 1.0f || phase_in[n] == 2.0f || phase_in[n] == 3.0f))
            throw Error(ErrorKind::Configuration, "FS-4 S1 path B: init('phase') gives " + std::to_string(phase_in[n]) + " at cell (" + std::to_string(n % S[0]) + ", " + std::to_string((n / S[0]) % S[1]) + ", " +
                                                      std::to_string(n / (static_cast<std::size_t>(S[0]) * S[1])) + "); the types are 0 (unset, gas), 1 (F), 2 (I), 3 (G)");

    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    const std::vector<std::uint8_t> kind_before = grid.kind;
    geo::apply_faces(grid, specs);
    const std::vector<std::uint8_t> kind_faced = grid.kind;
    for (const Op& op : ops) {
        if (op.fill || !op.geometry || geoms[op.index].kind != "equilibrium") continue;
        const GeomDecl& g = geoms[op.index];
        std::array<double, 3> vel{};
        const std::vector<std::uint8_t> mask = shape_cells(g, true, vel);
        for (std::size_t n = 0; n < N; ++n) {
            if (!mask[n]) continue;
            grid.kind[n] = 3;
            if (!grid.outflow.empty()) grid.outflow[n] = 0;
            for (std::size_t a = 0; a < D; ++a) grid.u[a * N + n] = static_cast<float>(vel[a]);
        }
    }
    if (need.ibb) {
        const auto eff = geo::detail::effective_faces_pos(specs);
        geo::detail::for_each_layer_cell(S, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
            if (geo::detail::resolve_cell(eff, geo::detail::faces_at(S, i, j, k)) != nullptr) ibb_src[c] = -1;
        });
        check_ibb_cells(grid, ibb_src);
    }
    std::vector<std::uint8_t> tfixed(thermal ? N : 0, 0);
    if (thermal) {
        for (std::size_t n = 0; n < N; ++n) {
            if (grid.kind[n] != 1 && grid.kind[n] != 2) continue;
            const std::int32_t g = gsrc[n];
            if (g >= 0 && geoms[static_cast<std::size_t>(g)].temperature) {
                tfixed[n] = 1;
                Tfield[n] = static_cast<float>(*geoms[static_cast<std::size_t>(g)].temperature);
            }
        }
        const auto eff = geo::detail::effective_faces_pos(specs);
        geo::detail::for_each_layer_cell(S, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
            const geo::FaceSpec* best = geo::detail::resolve_cell(eff, geo::detail::faces_at(S, i, j, k));
            if (best == nullptr) return;
            const FaceDecl& fd = faces[best->order];
            tfixed[c] = 0;
            if (!fd.cond.temperature) return;
            if (grid.kind[c] == 1 || grid.kind[c] == 2) tfixed[c] = 1;
            Tfield[c] = static_cast<float>(*fd.cond.temperature);
        });
    }
    if (!moving.empty()) moving_finalise(owner, grid.kind, kind_before);
    std::vector<turbolbm::sim::Warning> found;
    for (const geo::MeshNote& note : mesh_notes) {
        if (note.columns == 0) continue;
        turbolbm::sim::Warning w;
        w.requirement = "IO-5";
        w.subject = "mesh";
        w.text = note.text() + " (patch 0)";
        found.push_back(std::move(w));
    }
    {
        std::uint64_t replaced = 0;
        std::size_t first = 0;
        for (std::size_t n = 0; n < N; ++n)
            if (kind_before[n] != 0 && kind_faced[n] != kind_before[n]) {
                if (replaced == 0) first = n;
                ++replaced;
            }
        if (replaced > 0) {
            turbolbm::sim::Warning w;
            w.requirement = "IO-8";
            w.subject = "faces over shapes";
            w.text = "IO-8: faces are applied after all shapes; " + std::to_string(replaced) + " shape cell(s) of another kind were replaced by a face; first cell (" + std::to_string(first % S[0]) + ", " +
                     std::to_string((first / S[0]) % S[1]) + ", " + std::to_string(first / (static_cast<std::size_t>(S[0]) * S[1])) + ")";
            found.push_back(std::move(w));
        }
    }
    {
        const std::array<bool, 5> enabled = {true, true, need.moving, need.equilibrium, need.pressure};
        for (const geo::Issue& issue : geo::consistency(grid, specs, enabled)) {
            if (issue.requirement == "IO-3") throw Error(ErrorKind::Configuration, "IO-3: " + issue.text);
            turbolbm::sim::Warning w;
            w.requirement = issue.requirement;
            w.subject = "outermost layer";
            w.text = issue.requirement + ": " + issue.text;
            found.push_back(std::move(w));
        }
    }
    if (units)
        if (const std::optional<turbolbm::sim::Warning> w = turbolbm::sim::reference_velocity_warning(*units)) found.push_back(*w);

    std::vector<std::array<double, 3>> new_R(bodies.size());
    for (std::size_t i = 0; i < bodies.size(); ++i) new_R[i] = bodies[i].R;
    {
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
        for (std::size_t i = 0; i < bodies.size(); ++i) {
            const BodyInfo& b = bodies[i];
            if (b.user == 0 || count[b.user] == 0) continue;
            for (std::size_t a = 0; a < 3; ++a) new_R[i][a] = sum[b.user][a] / static_cast<double>(count[b.user]);
        }
    }

    const std::vector<std::shared_ptr<turbolbm::backend::Device>> owned_devs = open_engine_devices();
    std::vector<turbolbm::backend::Device*> devs;
    for (const auto& d : owned_devs) devs.push_back(d.get());
    std::shared_ptr<turbolbm::backend::Device> dev = owned_devs.front();
    std::filesystem::path mpath;
    const turbolbm::model::ModuleRegistry& mreg = sa::module_registry(opt.modules_dir, &mpath);
    const md::ModelConfig model_cfg = build_config();
    check_images_model(model_cfg, mreg);
    check_bnd_model(model_cfg, mreg);
    std::unique_ptr<sa::Engine> eng = sa::make_engine(opt.blocks, periodic_axes(), devs, mreg, model_cfg, driver_options());

    const md::CelltypeLayout& layout = eng->celltypes();
    const md::BitGroup* kg = layout.find("kind");
    const md::BitGroup* ug = layout.find("user");
    const md::BitGroup* tkg = thermal ? layout.find("thermal_kind") : nullptr;
    const md::BitGroup* og = need.open ? layout.find("open") : nullptr;
    const md::BitGroup* wg = need.wet ? layout.find("wet_face") : nullptr;
    const md::BitGroup* pog = need.outflow ? layout.find("pf_outflow") : nullptr;
    const md::BitGroup* phg = fs_types ? layout.find("phase") : nullptr;
    if (fs_types && phg == nullptr) throw Error(ErrorKind::Internal, "FS-4: the model has no cell-type group `phase`");
    if (need.outflow && pog == nullptr) throw Error(ErrorKind::Internal, "PF-17: the model has no cell-type group `pf_outflow`");
    if (need.wet && wg == nullptr) throw Error(ErrorKind::Internal, "BND-2: the model has no cell-type group `wet_face`");
    if (thermal && tkg == nullptr) throw Error(ErrorKind::Internal, "IO-29: the thermal model has no cell-type group `thermal_kind`");
    if (kg == nullptr) throw Error(ErrorKind::Internal, "ARCH-10: the model has no cell-type group `kind`");
    if (need.open && og == nullptr) throw Error(ErrorKind::Internal, "OPEN-1: the model has no cell-type group `open`");
    const std::uint32_t kind_code[5] = {0u, kg->code("wall"), kg->code("moving_wall"), kg->code("equilibrium"), kg->code("pressure")};
    std::uint32_t user_code[4] = {0u, 0u, 0u, 0u};
    if (ug != nullptr)
        for (unsigned u = 1; u <= 3; ++u) user_code[u] = ug->code("u" + std::to_string(u));
    const std::size_t w = md::elem_bytes(layout.elem());
    std::vector<std::byte> words(N * w);
    for (std::size_t n = 0; n < N; ++n) {
        std::uint32_t word = kind_code[grid.kind[n]];
        if (og != nullptr && grid.open[n] != 0) word |= og->code("set");
        if (wg != nullptr && grid.wet[n] != 0) word |= wg->code(grid.wet[n] == 1 ? "velocity" : grid.wet[n] == 2 ? "pressure" : "slip");
        if (pog != nullptr && grid.outflow[n] != 0) word |= pog->code("set");
        if (thermal) word |= tkg->code(tfixed[n] != 0 ? "fixed" : "adiabatic");
        if (fs_types && grid.kind[n] == 0) word |= phg->code(phase_in[n] == 1.0f ? "F" : phase_in[n] == 2.0f ? "I" : "G");
        if (grid.user[n] != 0) {
            if (ug == nullptr) throw Error(ErrorKind::Configuration, "IO-13: the model has no `user` cell-type group for a force body");
            word |= user_code[grid.user[n]];
        }
        std::memcpy(&words[n * w], &word, w);
    }
    eng->upload_initial("celltype", words);
    eng->upload_initial("rho", std::as_bytes(std::span<const float>(grid.rho)));
    eng->upload_initial("u", std::as_bytes(std::span<const float>(grid.u)));
    if (thermal) eng->upload_initial("T", std::as_bytes(std::span<const float>(Tfield)));
    if (fs_on()) eng->upload_initial("fill_level", std::as_bytes(std::span<const float>(fill_level)));
    if (fs_types) eng->set_fs_user_types();
    if (pf_on()) eng->upload_initial("phi", std::as_bytes(std::span<const float>(phi_field)));
    if (!moving.empty()) moving_lists(grid.kind, *eng);
    const std::uint64_t ibb_count = need.ibb ? ibb_list(grid, ibb_src, *eng) : 0;
    wm_text.clear();
    if (need.wall_function) {
        WmRows r = wm_rows(grid, ibb_src, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {true, true, true});
        wm_note(0, r);
        std::vector<std::byte> payload = wm_payload(r);
        eng->set_sparse_list("wm_st", r.cells, std::vector<std::byte>(r.cells.size() * 27 * sizeof(float)));
        eng->set_sparse_list("wm_geo", std::move(r.cells), std::move(payload));
        std::vector<std::byte> layer = wm_layer_payload(r);
        eng->set_sparse_list("wm_lay", std::move(r.layer_cells), std::move(layer));
    }
    eng->setup();

    const std::vector<BodyInfo> saved_bodies = bodies;
    const std::size_t n_warn = own_warnings.size();
    device = std::move(dev);
    engine = std::move(eng);
    modules_path = mpath;
    for (std::size_t i = 0; i < bodies.size(); ++i) bodies[i].R = new_R[i];
    ibb_entries = ibb_count;
    for (turbolbm::sim::Warning& w2 : found) own_warnings.push_back(std::move(w2));
    std::vector<std::pair<Path, std::pair<bool, bool>>> before;
    for (const Path& d : manifest_dirs()) {
        std::error_code ec;
        before.push_back({d, {std::filesystem::exists(d, ec), std::filesystem::exists(d / "run_manifest.toml", ec)}});
    }
    try {
        for (const auto& p : params) engine->set_parameter(p.first, p.second);
        for (DiagDecl& d : diags) {
            turbolbm::sim::ForceSeries fs;
            fs.bodies.push_back(force_body_of(bodies[d.body - 1]));
            fs.start = d.start;
            fs.every = d.every;
            fs.flush = d.flush;
            d.series = engine->add_force_series(std::move(fs));
        }
        apply_pending_particles();
        open_particle_samplers();
        if (ckpt) turbolbm::sim::ckpt::refuse_used_root(ckpt->path);
        open_images();
        after_open();
        finalized = true;
        pending_particles.clear();
    } catch (...) {
        undo_open();
        for (const auto& b : before) {
            std::error_code ec;
            if (!b.second.second) std::filesystem::remove(b.first / "run_manifest.toml", ec);
            if (!b.second.first) std::filesystem::remove(b.first, ec);
        }
        bodies = saved_bodies;
        own_warnings.resize(n_warn);
        throw;
    }
}

void Simulation::Impl::undo_open() {
    window_rt.reset();
    image_rt.clear();
    for (DiagDecl& d : diags) d.series = npos;
    for (OutputDecl& o : outs) o.writer.reset();
    for (ParticleOutDecl& o : pouts) {
        o.writer.reset();
        o.sampler = npos;
    }
    engine.reset();
    device.reset();
    modules_path.clear();
    started_utc.clear();
    ended_utc.clear();
    status = "running";
    finalized = false;
}

void Simulation::Impl::after_open() {
    for (OutputDecl& o : outs) {
        const bool hdf = std::find(o.formats.begin(), o.formats.end(), "vtkhdf") != o.formats.end();
        const bool legacy = std::find(o.formats.begin(), o.formats.end(), "vtk") != o.formats.end();
        o.writer = std::make_unique<turbolbm::sim::out::FieldOutput>(o.path, o.series, hdf, legacy);
    }
    for (ParticleOutDecl& o : pouts) {
        const bool hdf = std::find(o.formats.begin(), o.formats.end(), "vtkhdf") != o.formats.end();
        const bool legacy = std::find(o.formats.begin(), o.formats.end(), "vtk") != o.formats.end();
        o.writer = std::make_unique<turbolbm::sim::out::ParticleOutput>(o.path, o.series, hdf, legacy);
    }
    started_utc = sa::utc_now_iso();
    status = "running";
    ended_utc.clear();
    write_manifests("running", std::nullopt, true);
}

}
