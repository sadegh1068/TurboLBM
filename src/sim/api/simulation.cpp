#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <set>
#include <utility>

#include "base/error.hpp"
#include "model/boundary_open/open_ref.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/stg/stg.hpp"
#include "sim/geometry/expr/expr.hpp"
#include "sim/geometry/shapes.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace geo = turbolbm::sim::geo;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}

std::optional<std::array<int, 3>> output_dim(const std::string& f) {
    if (f == "rho") return std::array<int, 3>{-3, 1, 0};
    if (f == "u") return std::array<int, 3>{1, 0, -1};
    if (f == "fill_level") return std::array<int, 3>{0, 0, 0};
    if (f == "curvature") return std::array<int, 3>{-1, 0, 0};
    if (f == "mass" || f == "excess_mass") return std::array<int, 3>{-3, 1, 0};
    if (f == "force_static") return std::array<int, 3>{-2, 1, -2};
    if (f == "nu_t") return std::array<int, 3>{2, 0, -1};
    if (f == "phi") return std::array<int, 3>{0, 0, 0};
    if (f == "p") return std::array<int, 3>{-1, 1, -2};
    if (f == "T") return std::array<int, 3>{0, 0, 0};
    return std::nullopt;
}

turbolbm::model::Elem elem_parse(const std::string& s) {
    if (const std::optional<turbolbm::model::Elem> e = turbolbm::model::elem_from(s)) return *e;
    bad("ARCH-25: unknown element type '" + s + "'");
}

Simulation::Impl::Impl(Options o) : opt(std::move(o)) {
    for (const std::uint32_t b : opt.blocks)
        if (b == 0) bad("DEV-1: every entry of Options::blocks must be at least 1");
    for (const std::uint32_t n : opt.shape)
        if (n == 0) bad("IO-1: every extent of the shape must be at least 1");
    opt.lattice = lower(opt.lattice);
    lat = &turbolbm::lattice(opt.lattice);
    if (turbolbm::lattice_kind(*lat) != turbolbm::LatticeKind::hydrodynamic) bad("IO-1: lattice '" + opt.lattice + "' is not a hydrodynamic lattice");
    dim = lat->dim;
    if (dim == 2 && opt.shape[2] != 1) bad("IO-1: a two-dimensional lattice needs Nz = 1");
    const std::string ck = lower(opt.collision.kind);
    if (ck != "srt" && ck != "trt" && ck != "mrt" && ck != "rr" && ck != "hrr" && ck != "srt_projected" && ck != "trt_projected" && ck != "cumulant") bad("CORE-7: collision kind '" + opt.collision.kind + "' is none of SRT, TRT, MRT, RR, HRR, SRT_PROJECTED, TRT_PROJECTED, CUMULANT");
    if (ck == "cumulant" && opt.collision.bulk_rate && !(std::isfinite(*opt.collision.bulk_rate) && *opt.collision.bulk_rate > 0.0 && *opt.collision.bulk_rate < 2.0)) bad("CUM-4: bulk_rate of the collision CUMULANT must satisfy 0 < bulk_rate < 2 (got " + std::to_string(*opt.collision.bulk_rate) + ")");
    if (ck == "rr" && opt.collision.sigma) bad("REG-11: the collision RR has no sigma (use HRR; sigma = 1 of the hybrid scheme is RR)");
    if (ck == "hrr" && opt.collision.sigma && !(std::isfinite(*opt.collision.sigma) && *opt.collision.sigma > 0.0 && *opt.collision.sigma <= 1.0)) bad("REG-6: sigma of the collision HRR must satisfy 0 < sigma <= 1 (got " + std::to_string(*opt.collision.sigma) + ")");
    if (!(std::isfinite(opt.collision.viscosity) && opt.collision.viscosity > 0.0)) bad("CORE-7: the viscosity must be finite and positive");
    if (opt.storage != "f32" && opt.storage != "f16s" && opt.storage != "f16c" && opt.storage != "f16s_sr" && opt.storage != "f16c_sr") bad("MEM-12: storage '" + opt.storage + "' is none of f32, f16s, f16c, f16s_sr, f16c_sr");
    if (opt.wall_mode != "one_step" && opt.wall_mode != "implicit") bad("IO-6: wall_mode '" + opt.wall_mode + "' is none of one_step, implicit");
    if (opt.policy != "auto" && opt.policy != "strict") bad("ARCH-9: policy '" + opt.policy + "' is none of auto, strict");
    if (opt.units) units.emplace(opt.units->at(0), opt.units->at(1), opt.units->at(2));
}

void Simulation::Impl::require_open(const char* call) const {
    if (finalized) bad(std::string("IO-1: ") + call + " after finalisation");
}

void Simulation::Impl::add_body_force(std::array<double, 3> f) {
    require_open("add_body_force");
    for (const double v : f)
        if (!std::isfinite(v)) bad("CORE-11: the body force must be finite");
    if (!body_force) body_force = std::array<double, 3>{0, 0, 0};
    for (std::size_t a = 0; a < 3; ++a) (*body_force)[a] += f[a];
}

void Simulation::Impl::add_subgrid(std::string model, double constant) {
    require_open("add_subgrid");
    const std::string m = lower(model);
    if (m != "smagorinsky" && m != "wale") bad("CORE-29: subgrid model '" + model + "' is not available (smagorinsky, wale)");
    if (m == "wale") {
        if (!(std::isfinite(constant) && constant >= 0.0 && constant <= 4.0)) bad("WALE-3: the WALE constant C_w must lie in [0, 4]");
    } else if (!(std::isfinite(constant) && constant >= 0.0 && constant <= 1.0)) {
        bad("CORE-29: the Smagorinsky constant must lie in [0, 1]");
    }
    if (subgrid_cs && subgrid_model != m) bad("WALE-12: the models smagorinsky and wale cannot be used in one configuration (one subgrid model per simulation)");
    subgrid_model = m;
    subgrid_cs = constant;
}

void Simulation::Impl::add_synthetic_turbulence(const SyntheticTurbulence& spec) {
    require_open("add_synthetic_turbulence");
    const turbolbm::sim::stg::PreparedStg prep =
        turbolbm::sim::stg::build_stg_params(spec, dim, opt.shape, periodic_axes(), 1.0);
    if (prep.is_force) {
        if (stg_force) bad("SyntheticTurbulence: a 'force' STG is already declared");
        stg_force = spec;
    } else {
        if (stg_velocity) bad("SyntheticTurbulence: a 'velocity' STG is already declared");
        stg_velocity = spec;
    }
}

Body Simulation::Impl::geometry_add(const ShapeSpec& shape, std::string kind, std::optional<std::array<double, 3>> velocity, bool force_body, std::optional<double> temperature) {
    require_open("geometry_add");
    kind = lower(kind);
    if (kind != "wall" && kind != "moving_wall" && kind != "equilibrium") bad("IO-1: geometry kind '" + kind + "' is none of wall, moving_wall, equilibrium");
    if (kind == "moving_wall" && !velocity) bad("IO-1: a moving_wall shape needs a velocity");
    if (kind == "equilibrium" && !pf_on()) bad("PF-13: a shape of kind equilibrium needs the phase-field model (PhaseField)");
    if (kind == "equilibrium" && (!velocity || force_body || shape.interpolated || temperature)) bad("PF-13: a shape of kind equilibrium needs a velocity and takes no force, temperature or interpolation");
    if (velocity)
        for (const double v : *velocity)
            if (!std::isfinite(v)) bad("IO-1: the velocity of a shape must be finite");
    if (shape.si && !units) bad("IO-2: a shape given in SI units needs the units option");
    if (temperature && !std::isfinite(*temperature)) bad("IO-29: the temperature of a shape must be finite");
    GeomDecl g;
    g.built = build_shape(shape);
    g.shape = shape;
    g.kind = std::move(kind);
    g.velocity = velocity;
    g.temperature = temperature;
    BodyInfo info;
    if (force_body) {
        ++n_force;
        g.force_user = n_force;
        info.user = n_force;
    }
    geoms.push_back(std::move(g));
    bodies.push_back(info);
    ops.push_back(Op{true, geoms.size() - 1});
    Body b;
    b.id = static_cast<std::uint32_t>(bodies.size());
    return b;
}

void Simulation::Impl::boundary(std::string face, const FaceCondition& c) {
    require_open("boundary");
    FaceDecl d;
    d.face = face;
    d.cond = c;
    d.spec.face = geo::parse_face(face);
    const std::string k = lower(c.kind);
    if (k == "wall") d.spec.cond = geo::Condition::wall;
    else if (k == "movingwall" || k == "velocityinlet") d.spec.cond = geo::Condition::moving_wall;
    else if (k == "equilibriumboundary") d.spec.cond = geo::Condition::equilibrium;
    else if (k == "pressureoutlet") d.spec.cond = geo::Condition::pressure;
    else if (k == "periodic") d.spec.cond = geo::Condition::periodic;
    else if (k == "characteristicboundary") d.spec.cond = geo::Condition::open;
    else if (k == "regularisedinlet") d.spec.cond = geo::Condition::wet_velocity;
    else if (k == "regularisedoutlet") d.spec.cond = geo::Condition::wet_pressure;
    else if (k == "freeslip") d.spec.cond = geo::Condition::slip;
    else if (k == "outflow") d.spec.cond = geo::Condition::outflow;
    else bad("IO-8: unknown boundary condition '" + c.kind + "' (Wall, MovingWall, VelocityInlet, EquilibriumBoundary, PressureOutlet, CharacteristicBoundary, RegularisedInlet, RegularisedOutlet, FreeSlip, Outflow, Periodic)");
    if (d.spec.cond == geo::Condition::open) {
        namespace ob = turbolbm::model::open_bc;
        ob::FaceParams p;
        p.sigma = c.sigma;
        p.length = c.length;
        p.mach = c.mach;
        p.density = c.density;
        p.tangential_rate = c.tangential_rate;
        const double extent = static_cast<double>(opt.shape[static_cast<std::size_t>(d.spec.face) / 2]);
        (void)ob::k1(p, extent);
        (void)ob::kt(p, extent);
        d.spec.sigma = c.sigma;
        d.spec.length = c.length;
        d.spec.mach = c.mach;
        d.spec.tangential_rate = c.tangential_rate;
    }
    for (const double v : c.velocity)
        if (!std::isfinite(v)) bad("IO-8: the velocity of a boundary condition must be finite");
    if (!(std::isfinite(c.density) && c.density > 0.0)) bad("IO-8: the density of a boundary condition must be finite and positive");
    d.spec.velocity = c.velocity;
    d.spec.density = c.density;
    d.spec.order = static_cast<std::uint32_t>(faces.size());
    faces.push_back(std::move(d));
}

void Simulation::Impl::init(std::string field, std::string expression, std::map<std::string, double> constants, bool si) {
    require_open("init");
    if (field != "rho" && field != "u" && field != "T" && field != "fill_level" && field != "phi" && field != "phase") bad("IO-28: init supports the fields rho, u, T (with Thermal), fill_level (with FreeSurface) and phi (with PhaseField), not '" + field + "'");
    if (field == "T" && !thermal_on()) bad("IO-29: init of the field T needs the thermal declaration (Options::thermal, lb.Thermal)");
    if (si && !units) bad("IO-2: an expression in SI units needs the units option");
    if (si && field == "T") bad("IO-29: the temperature has no SI scale in the unit system of the options: give the expression for T in lattice units");
    const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(expression, constants, true);
    const std::size_t want = field == "u" ? static_cast<std::size_t>(dim) : 1;
    if (c.components != want) bad("IO-28: field '" + field + "' has " + std::to_string(want) + " component(s), the expression has " + std::to_string(c.components));
    InitDecl d;
    d.field = std::move(field);
    d.expression = std::move(expression);
    d.constants = std::move(constants);
    d.si = si;
    inits.push_back(std::move(d));
    ops.push_back(Op{false, inits.size() - 1});
}

void Simulation::Impl::diagnostic_force(std::string name, Body b, std::uint64_t every, std::uint32_t flush, std::uint64_t start) {
    require_open("diagnostic_force");
    if (name.empty()) bad("IO-13: a diagnostic needs a name");
    for (const DiagDecl& d : diags)
        if (d.name == name) bad("IO-13: a diagnostic named '" + name + "' exists already");
    if (b.id == 0 || b.id > bodies.size() || !bodies[b.id - 1].is_force()) bad("IO-13: body " + std::to_string(b.id) + " is not a force body (geometry_add with force_body = true)");
    if (every == 0) bad("IO-13: every must be at least 1");
    if (flush == 0) bad("IO-13: flush must be at least 1");
    DiagDecl d;
    d.name = std::move(name);
    d.body = b.id;
    d.every = every;
    d.flush = flush;
    d.start = start;
    diags.push_back(std::move(d));
}

void Simulation::Impl::output_fields(std::string path, std::vector<std::string> fields, std::uint64_t every, std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box, std::uint32_t stride,
                                     std::vector<std::string> formats, const std::string& levels) {
    require_open("output_fields");
    if (path.empty()) bad("IO-16: an output needs a directory");
    if (fields.empty()) bad("IO-16: an output needs at least one field");
    if (every == 0) bad("IO-16: every must be at least 1");
    if (stride == 0) bad("IO-16: stride must be at least 1");
    if (formats.empty()) bad("IO-15: an output needs at least one format");
    for (const std::string& f : formats)
        if (f != "vtkhdf" && f != "vtk") bad("IO-15: format '" + f + "' is none of vtkhdf, vtk");
    if (levels != "root" && levels != "all") bad("IO-16: levels '" + levels + "' is none of root, all");
    if (levels == "all") {
        if (box || stride != 1) bad("IO-16: levels = 'all' writes every level whole; box and stride do not apply to it");
        for (const std::string& f : formats)
            if (f != "vtkhdf") bad("IO-15: levels = 'all' is written as vtkhdf only; format '" + f + "' cannot hold levels");
    }
    if (box) {
        for (std::size_t a = 0; a < 3; ++a)
            if (!((*box)[0][a] < (*box)[1][a] && (*box)[1][a] <= opt.shape[a])) bad("IO-16: the box must satisfy lo < hi <= shape on every axis");
    }
    OutputDecl o;
    o.path = std::filesystem::absolute(sa::path_from_utf8(path));
    o.fields = std::move(fields);
    o.every = every;
    o.box = box;
    o.stride = stride;
    o.formats = std::move(formats);
    o.all_levels = levels == "all";
    std::size_t same = 0;
    for (const OutputDecl& e : outs) same += e.path == o.path;
    o.series = same == 0 ? std::string("fields") : "fields_" + std::to_string(same);
    outs.push_back(std::move(o));
}

void Simulation::Impl::checkpoint(std::filesystem::path path, std::uint64_t every, std::uint32_t keep) {
    require_open("checkpoint");
    if (path.empty()) bad("IO-22: a checkpoint needs a directory");
    if (keep == 0) bad("IO-22: keep must be at least 1");
    CheckpointDecl c;
    c.path = std::filesystem::absolute(path);
    c.every = every;
    c.keep = keep;
    ckpt = std::move(c);
}

void Simulation::Impl::set_parameter(std::string name, std::vector<double> value) {
    if (name.empty()) bad("ARCH-16: a parameter needs a name");
    if (name == "cum_omega_bulk" && lower(opt.collision.kind) == "cumulant" && !(value.size() == 1 && std::isfinite(value[0]) && value[0] > 0.0 && value[0] < 2.0)) bad("CUM-4: the run parameter cum_omega_bulk must be one number with 0 < omega_2 < 2");
    if (name == "reg_sigma" && lower(opt.collision.kind) == "hrr" && !(value.size() == 1 && std::isfinite(value[0]) && value[0] > 0.0 && value[0] <= 1.0)) bad("REG-6: the run parameter reg_sigma must be one number with 0 < sigma <= 1");
    if (name == "reg_sigma" && !wall_function_sigma_ok(value) && wall_function_on()) bad("BND-21: with a wall function the run parameter reg_sigma can be at most 0.9");
    if (name == "init_repair") bad("FS-4: there is no parameter 'init_repair': version 1 has path A and the repair `demote` only");
    if (pf_on()) pf_check_parameter(name, value);
    if (thermal_on() && (name == "alpha" || name == "tau")) {
        if (value.size() != 1 || !std::isfinite(value[0])) bad("IO-29: the run parameter " + name + " is one finite number");
        const double cs2 = turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7").cs2;
        const double tau = name == "alpha" ? value[0] / cs2 + 0.5 : value[0];
        if (!(tau > 0.5)) throw Error(ErrorKind::Configuration, "EXT-18: tau^T = " + std::to_string(tau) + " from the run parameter " + name + " is not above 1/2 (IO-29)");
        name = "tau_T";
        value = {tau};
    }
    if (finalized && ml_engine && (name == "beta" || name == "gravity") && buoyancy_active(name, value)) {
        throw Error(ErrorKind::Configuration, "refinement: thermal with buoyancy (beta != 0 and a non-zero gravity) is not supported with mesh refinement; a passive scalar (beta = 0 or zero gravity) is (EXT-51, NEW-16)");
    }
    if (finalized) {
        if (ml_engine) ml_engine->set_parameter(name, value);
        else engine->set_parameter(name, value);
    }
    for (auto& p : params)
        if (p.first == name) {
            p.second = std::move(value);
            return;
        }
    params.emplace_back(std::move(name), std::move(value));
}

std::vector<std::array<double, 7>> Simulation::Impl::diagnostic_values(const std::string& name) {
    finalize();
    for (DiagDecl& d : diags)
        if (d.name == name) {
            flush_diagnostic(d);
            return d.rows;
        }
    bad("IO-13: no diagnostic named '" + name + "'");
}

Simulation::ForceValue Simulation::Impl::forces(Body b) {
    finalize();
    if (ml_engine) return forces_refined(b);
    if (b.id == 0 || b.id > bodies.size() || !bodies[b.id - 1].is_force()) bad("IO-13: body " + std::to_string(b.id) + " is not a force body (geometry_add with force_body = true)");
    const BodyInfo& info = bodies[b.id - 1];
    const turbolbm::sim::ForceResult r = engine->force(force_body_of(info));
    ForceValue v;
    v.force = r.force;
    v.torque = info.slot != 0 ? shifted_torque(moving[info.slot - 1], r) : r.torque;
    v.links = r.links;
    v.step = r.step;
    return v;
}

std::vector<std::string> Simulation::Impl::field_names() {
    finalize();
    std::vector<std::string> out;
    const turbolbm::model::FieldRegistry& reg = ml_engine ? ml_engine->built_model(0).registry.fields : engine->registry();
    for (const turbolbm::model::FieldSpec& f : reg.fields())
        if (f.name == "celltype" || f.kind == turbolbm::model::FieldKind::scalar || f.kind == turbolbm::model::FieldKind::vector) out.push_back(f.name);
    if (fs_on()) out.push_back("phase");
    return out;
}

FieldArray Simulation::Impl::field_host(const std::string& name) {
    finalize();
    if (ml_engine) return field_host_patch(name, 0);
    if (fs_on() && name == "phase") return fs_phase_view();
    fs_prepare_read(name);
    turbolbm::sim::HostArray h = engine->host(name);
    read_at[name] = h.step;
    FieldArray a;
    a.field = std::move(h.field);
    a.element = elem_name(h.elem);
    a.shape = h.shape;
    a.components = h.components;
    a.bytes = std::move(h.bytes);
    a.valid_time = h.valid_time;
    return a;
}

void Simulation::Impl::field_upload(const std::string& name, const FieldArray& base, const FieldArray& edited) {
    finalize();
    if (ml_engine) throw Error(ErrorKind::Configuration, "refinement: field_upload is not yet supported with mesh refinement");
    fs_refuse_host_write(name);
    const auto convert = [&](const FieldArray& a, std::uint64_t step) {
        turbolbm::sim::HostArray h;
        h.field = a.field.empty() ? name : a.field;
        h.elem = elem_parse(a.element);
        h.shape = a.shape;
        h.components = a.components;
        h.bytes = a.bytes;
        h.valid_time = a.valid_time;
        h.step = step;
        return h;
    };
    std::uint64_t base_step = engine->step();
    if (base.valid_time) base_step = *base.valid_time;
    else if (const auto it = read_at.find(name); it != read_at.end()) base_step = it->second;
    engine->upload(name, convert(base, base_step), convert(edited, engine->step()));
}

std::string Simulation::Impl::describe() {
    finalize();
    std::string text = ml_engine ? ml_engine->describe() : engine->describe();
    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    const std::string face_lines = geo::describe_faces(specs, opt.shape, static_cast<std::uint32_t>(dim));
    if (!face_lines.empty()) {
        if (!text.empty() && text.back() != '\n') text += '\n';
        const std::size_t at = text.find("storage self-test:");
        if (at != std::string::npos) text.insert(at, face_lines);
        else text += face_lines;
    }
    if (const std::string open_lines = open_describe(); !open_lines.empty()) {
        if (!text.empty() && text.back() != '\n') text += '\n';
        const std::size_t at = text.find("storage self-test:");
        if (at != std::string::npos) text.insert(at, open_lines);
        else text += open_lines;
    }
    if (const std::string bnd_lines = bnd_describe(); !bnd_lines.empty()) {
        if (!text.empty() && text.back() != '\n') text += '\n';
        const std::size_t at = text.find("storage self-test:");
        if (at != std::string::npos) text.insert(at, bnd_lines);
        else text += bnd_lines;
    }
    if (!text.empty() && text.back() != '\n') text += '\n';
    text += amr_describe();
    text += images_describe();
    text += "modules: " + sa::path_to_utf8(modules_path) + "\n";
    return text;
}

std::vector<std::string> Simulation::Impl::warnings() {
    finalize();
    std::vector<std::string> out;
    const std::vector<turbolbm::sim::Warning> ew = ml_engine ? ml_engine->warnings() : engine->warnings();
    for (const turbolbm::sim::Warning& w : ew) out.push_back(w.text);
    for (const turbolbm::sim::Warning& w : own_warnings) out.push_back(w.text);
    return out;
}

Simulation::Simulation(Options o) : impl_(std::make_unique<Impl>(std::move(o))) {}
Simulation::~Simulation() = default;
Simulation::Simulation(Simulation&&) noexcept = default;
Simulation& Simulation::operator=(Simulation&&) noexcept = default;

Simulation Simulation::restart(const std::filesystem::path& path, const std::filesystem::path& script, const RestartOptions& options) {
    turbolbm::sim::ckpt::Loaded loaded = turbolbm::sim::ckpt::read(path);
    Options o = options_from_front_end(loaded.meta.front_end_table);
    {
        std::array<std::uint32_t, 3> stored{1, 1, 1};
        for (std::size_t a = 0; a < 3; ++a) {
            std::set<std::uint32_t> origins;
            for (const turbolbm::sim::ckpt::BlockPlace& p : loaded.meta.partition) origins.insert(p.offset[a]);
            stored[a] = static_cast<std::uint32_t>(std::max<std::size_t>(origins.size(), 1));
        }
        if (stored != o.blocks)
            throw Error(ErrorKind::InvalidArgument, "IO-19: the front-end table of the checkpoint says blocks = [" + std::to_string(o.blocks[0]) + ", " + std::to_string(o.blocks[1]) + ", " + std::to_string(o.blocks[2]) +
                                                        "], its block files hold [" + std::to_string(stored[0]) + ", " + std::to_string(stored[1]) + ", " + std::to_string(stored[2]) + "] blocks per axis: an inconsistent checkpoint");
    }
    if (options.blocks) o.blocks = *options.blocks;
    o.modules_dir = options.modules_dir;
    const std::pair<std::string, std::string> stored = script_from_front_end(loaded.meta.front_end_table);
    std::optional<std::pair<std::string, std::string>> record_only;
    std::string warning;
    if (!script.empty()) {
        o.script = script;
    } else if (!stored.first.empty()) {
        const std::filesystem::path original = sa::path_from_utf8(stored.first), name = original.filename();
        o.script.clear();
        for (const std::filesystem::path& cand : {original, path / "case" / name, path.parent_path() / "case" / name}) {
            const std::optional<std::string> sha = sa::file_sha256(cand);
            if (sha && (stored.second.empty() || *sha == stored.second)) {
                o.script = cand;
                break;
            }
        }
        if (o.script.empty()) {
            record_only = stored;
            warning = "IO-25: the script " + sa::path_to_utf8(name) + " of this run (SHA-256 " + stored.second + ") is neither at " + stored.first + " nor in a case/ folder next to the checkpoint with those bytes; the manifest keeps the stored name and hash with copy = false";
        }
    }
    Simulation s(std::move(o));
    s.impl_->script_record_only = record_only;
    if (options.window) s.impl_->live_window(*options.window);
    s.impl_->restart_from(std::move(loaded), options.motions, options.blocks.has_value(), options.images);
    if (!warning.empty()) {
        turbolbm::sim::Warning w;
        w.requirement = "IO-25";
        w.subject = "script";
        w.text = warning;
        s.impl_->own_warnings.push_back(std::move(w));
    }
    return s;
}

std::pair<std::string, std::string> Simulation::stored_script(const std::filesystem::path& path) {
    const turbolbm::sim::ckpt::Loaded loaded = turbolbm::sim::ckpt::read(path);
    const std::pair<std::string, std::string> stored = script_from_front_end(loaded.meta.front_end_table);
    if (stored.first.empty()) return {};
    return {sa::path_to_utf8(sa::path_from_utf8(stored.first).filename()), stored.second};
}

void Simulation::add_body_force(std::array<double, 3> f) { impl_->add_body_force(f); }
void Simulation::add_subgrid(std::string model, double constant) { impl_->add_subgrid(std::move(model), constant); }
void Simulation::add_synthetic_turbulence(const SyntheticTurbulence& spec) { impl_->add_synthetic_turbulence(spec); }
Body Simulation::geometry_add(const ShapeSpec& s, std::string kind, std::optional<std::array<double, 3>> velocity, bool force_body, std::optional<double> temperature) {
    return impl_->geometry_add(s, std::move(kind), velocity, force_body, temperature);
}
Body Simulation::geometry_add_moving(const ShapeSpec& s, const Motion& m, bool force_body, std::optional<double> temperature) { return impl_->geometry_add_moving(s, m, force_body, temperature); }
void Simulation::output_particles(std::string path, std::string set, std::vector<std::string> attributes, std::uint64_t every, std::uint32_t flush, std::vector<std::string> formats) {
    impl_->output_particles(std::move(path), std::move(set), std::move(attributes), every, flush, std::move(formats));
}
ParticleHandle Simulation::particles(std::string name) {
    (void)impl_->particle_decl(name);
    return ParticleHandle(impl_.get(), std::move(name));
}
void Simulation::boundary(std::string face, const FaceCondition& c) { impl_->boundary(std::move(face), c); }
void Simulation::init(std::string field, std::string expression, std::map<std::string, double> constants, bool si) { impl_->init(std::move(field), std::move(expression), std::move(constants), si); }
std::uint32_t Simulation::add_refinement(std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t parent) { return impl_->add_refinement(lo, hi, parent); }
void Simulation::amr(const Amr& settings) { impl_->amr_declare(settings); }
void Simulation::amr_regrid(const std::optional<std::map<std::uint32_t, std::vector<std::array<std::uint32_t, 3>>>>& tiles) { impl_->amr_regrid(tiles); }
std::vector<std::array<std::uint32_t, 3>> Simulation::amr_tiles(std::uint32_t level) { return impl_->amr_tiles(level); }
AmrInfo Simulation::amr_info() { return impl_->amr_info(); }
AmrField Simulation::amr_field(std::string name, std::uint32_t level) { return impl_->amr_field(name, level); }
FieldArray Simulation::amr_composite(std::string name, std::optional<std::uint32_t> level) { return impl_->amr_composite(name, level); }
std::size_t Simulation::patch_count() const { return impl_->patch_count(); }
RefinementPatch Simulation::patch_info(std::size_t patch) const { return impl_->patch_info(patch); }
WallFunctionData Simulation::wall_function_data(std::size_t patch) { return impl_->wall_function_data(patch); }
FieldArray Simulation::field_host_patch(std::string name, std::size_t patch) { return impl_->field_host_patch(name, patch); }
FieldArray Simulation::field_slice(std::string name, std::vector<std::uint32_t> z_indices, std::size_t patch,
                                   std::optional<std::array<std::uint32_t, 4>> xy_box) {
    return impl_->field_slice(name, z_indices, patch, xy_box);
}
ProbeLines Simulation::probe_lines_z(std::string name, std::vector<std::array<std::uint32_t, 2>> ij_list, std::size_t patch) {
    return impl_->probe_lines_z(name, ij_list, patch);
}
void Simulation::spanwise_stats_reset(std::size_t patch) { impl_->spanwise_stats_reset(patch); }
void Simulation::spanwise_stats_accum(std::size_t patch) { impl_->spanwise_stats_accum(patch); }
SpanwiseStats Simulation::spanwise_stats_read(std::size_t patch) { return impl_->spanwise_stats_read(patch); }
std::uint64_t Simulation::patch_time(std::size_t patch) const { return impl_->patch_time(patch); }
void Simulation::diagnostic_force(std::string name, Body b, std::uint64_t every, std::uint32_t flush, std::uint64_t start) { impl_->diagnostic_force(std::move(name), b, every, flush, start); }
std::vector<std::array<double, 7>> Simulation::diagnostic_values(std::string name) { return impl_->diagnostic_values(name); }
Simulation::ForceValue Simulation::forces(Body b) { return impl_->forces(b); }
void Simulation::output_fields(std::string path, std::vector<std::string> fields, std::uint64_t every, std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box, std::uint32_t stride,
                               std::vector<std::string> formats, const std::string& levels) {
    impl_->output_fields(std::move(path), std::move(fields), every, box, stride, std::move(formats), levels);
}
void Simulation::checkpoint(std::filesystem::path path, std::uint64_t every, std::uint32_t keep) { impl_->checkpoint(std::move(path), every, keep); }
void Simulation::write_checkpoint() {
    impl_->finalize();
    impl_->require_own_ckpt_root();
    impl_->write_checkpoint();
}
void Simulation::set_parameter(std::string name, std::vector<double> value) { impl_->set_parameter(std::move(name), std::move(value)); }
void Simulation::finalize() { impl_->finalize(); }
void Simulation::run(std::uint64_t steps) { impl_->run(steps); }
void Simulation::run_until(std::uint64_t end_step) { impl_->run_until(end_step); }
bool Simulation::stopped() const { return impl_->stopped_flag; }
StopReason Simulation::stop_reason() const { return impl_->stop_why; }
std::uint64_t Simulation::time() const {
    if (impl_->ml_engine) impl_->ml_engine->check_usable();
    return impl_->time();
}
std::vector<std::string> Simulation::field_names() { return impl_->field_names(); }
FieldArray Simulation::field_host(std::string name) { return impl_->field_host(name); }
void Simulation::field_upload(std::string name, const FieldArray& base, const FieldArray& edited) { impl_->field_upload(name, base, edited); }
std::string Simulation::describe() { return impl_->describe(); }
std::vector<std::string> Simulation::warnings() { return impl_->warnings(); }
std::optional<std::array<double, 3>> Simulation::units_m_kg_s() const {
    if (!impl_->units) return std::nullopt;
    return std::array<double, 3>{impl_->units->m(), impl_->units->kg(), impl_->units->s()};
}

}
