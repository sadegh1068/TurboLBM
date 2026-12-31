#include <algorithm>
#include <cstring>
#include <utility>

#include <toml++/toml.hpp>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/io/checkpoint/config_toml.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace ck = turbolbm::sim::ckpt;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

[[noreturn]] void bad(const std::string& what) { throw Error(ErrorKind::InvalidArgument, "IO-19: the front-end table of the checkpoint " + what); }

std::string q(const std::string& s) { return ck::quote_toml(s); }
std::string hx(double v) { return q(sa::double_bits(v)); }
std::string u3(const std::array<std::uint32_t, 3>& v) { return "[" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + "]"; }
std::string d3(const std::array<double, 3>& v) { return "[" + hx(v[0]) + ", " + hx(v[1]) + ", " + hx(v[2]) + "]"; }
std::string strs(const std::vector<std::string>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + q(v[i]);
    return s + "]";
}

const toml::table& table_of(const toml::table& t, const char* key) {
    const toml::table* r = t.get_as<toml::table>(key);
    if (r == nullptr) bad(std::string("has no [") + key + "] table");
    return *r;
}
std::string str_of(const toml::table& t, const char* key) {
    const toml::value<std::string>* v = t.get_as<std::string>(key);
    if (v == nullptr) bad(std::string("has no string '") + key + "'");
    return v->get();
}
std::int64_t int_of(const toml::table& t, const char* key) {
    const toml::value<std::int64_t>* v = t.get_as<std::int64_t>(key);
    if (v == nullptr) bad(std::string("has no integer '") + key + "'");
    return v->get();
}
bool bool_of(const toml::table& t, const char* key) {
    const toml::value<bool>* v = t.get_as<bool>(key);
    if (v == nullptr) bad(std::string("has no boolean '") + key + "'");
    return v->get();
}
double dbl_of(const toml::node* n) {
    const toml::value<std::string>* v = n != nullptr ? n->as_string() : nullptr;
    if (v == nullptr) bad("has a stored number that is not a string of hex digits");
    return sa::double_from_bits(v->get());
}
double dbl_of(const toml::table& t, const char* key) { return dbl_of(t.get(key)); }
const toml::array& arr_of(const toml::table& t, const char* key) {
    const toml::array* a = t.get_as<toml::array>(key);
    if (a == nullptr) bad(std::string("has no array '") + key + "'");
    return *a;
}
std::vector<std::string> strs_of(const toml::table& t, const char* key) {
    std::vector<std::string> v;
    for (const toml::node& n : arr_of(t, key)) {
        const toml::value<std::string>* s = n.as_string();
        if (s == nullptr) bad(std::string("has a non-string entry in '") + key + "'");
        v.push_back(s->get());
    }
    return v;
}
std::array<double, 3> d3_of(const toml::table& t, const char* key) {
    const toml::array& a = arr_of(t, key);
    if (a.size() != 3) bad(std::string("has an array '") + key + "' that is not of length 3");
    return {dbl_of(a.get(0)), dbl_of(a.get(1)), dbl_of(a.get(2))};
}
std::array<std::uint32_t, 3> u3_of(const toml::array& a) {
    if (a.size() != 3) bad("has an array that is not of length 3");
    std::array<std::uint32_t, 3> r{};
    for (std::size_t i = 0; i < 3; ++i) {
        const toml::value<std::int64_t>* v = a.get(i)->as_integer();
        if (v == nullptr || v->get() < 0) bad("has a stored extent that is not an integer");
        r[i] = static_cast<std::uint32_t>(v->get());
    }
    return r;
}

std::string dbls(const std::vector<double>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + hx(v[i]);
    return s + "]";
}

std::string shape_text(const turbolbm::ShapeSpec& s) {
    std::string t = "{ type = " + q(s.type) + ", op = " + q(s.op) + ", si = " + (s.si ? "true" : "false") + ", args = { ";
    bool first = true;
    for (const auto& [k, v] : s.args) {
        t += (first ? "" : ", ") + q(k) + " = " + dbls(v);
        first = false;
    }
    t += " }, with = [";
    for (std::size_t i = 0; i < s.with.size(); ++i) t += (i ? ", " : "") + shape_text(s.with[i]);
    return t + "] }";
}

std::vector<double> dbls_of(const toml::table& t, const char* key) {
    std::vector<double> v;
    for (const toml::node& n : arr_of(t, key)) v.push_back(dbl_of(&n));
    return v;
}

turbolbm::ShapeSpec shape_from(const toml::table& t) {
    turbolbm::ShapeSpec s;
    s.type = str_of(t, "type");
    s.op = str_of(t, "op");
    s.si = bool_of(t, "si");
    for (const auto& [k, v] : table_of(t, "args")) {
        const toml::array* a = v.as_array();
        if (a == nullptr) bad("has a shape argument that is not an array");
        std::vector<double> d;
        for (const toml::node& n : *a) d.push_back(dbl_of(&n));
        s.args[std::string(k.str())] = std::move(d);
    }
    for (const toml::node& n : arr_of(t, "with")) {
        const toml::table* w = n.as_table();
        if (w == nullptr) bad("has a shape operand that is not a table");
        s.with.push_back(shape_from(*w));
    }
    return s;
}

toml::table parse_table(const std::string& text) {
    try {
        return toml::parse(text);
    } catch (const toml::parse_error& e) {
        bad(std::string("is not valid TOML: ") + std::string(e.description()));
    }
}

turbolbm::Images image_from(const toml::table& t, const std::string& path) {
    turbolbm::Images i;
    i.path = path;
    i.name = str_of(t, "name");
    i.format = str_of(t, "format");
    i.mode = str_of(t, "mode");
    i.every = static_cast<std::uint64_t>(int_of(t, "every"));
    const toml::array& sz = arr_of(t, "size");
    if (sz.size() != 2 || !sz.get(0)->is_integer() || !sz.get(1)->is_integer()) bad("has an image size that is not a pair of integers");
    i.size = {static_cast<std::uint32_t>(sz.get(0)->as_integer()->get()), static_cast<std::uint32_t>(sz.get(1)->as_integer()->get())};
    if (t.contains("scalar")) i.scalar = str_of(t, "scalar");
    if (t.contains("tracers")) i.tracers = str_of(t, "tracers");
    if (t.contains("colour_by")) i.colour_by = str_of(t, "colour_by");
    i.iso = dbl_of(t, "iso");
    i.walls = bool_of(t, "walls");
    const std::vector<double> r = dbls_of(t, "range");
    if (r.size() != 2) bad("has an image range that is not of length 2");
    i.range = {r[0], r[1]};
    i.depth = static_cast<std::uint32_t>(int_of(t, "depth"));
    i.refractive_index = dbl_of(t, "refractive_index");
    i.surface_colour = d3_of(t, "surface_colour");
    i.wall_colour = d3_of(t, "wall_colour");
    i.tracer_colour = d3_of(t, "tracer_colour");
    i.terminal_colour = d3_of(t, "terminal_colour");
    const toml::array& sky = arr_of(t, "sky");
    if (sky.size() != 2 || !sky.get(0)->is_array() || !sky.get(1)->is_array()) bad("has a sky that is not a pair of colours");
    for (std::size_t k = 0; k < 2; ++k) {
        const toml::array& c = *sky.get(k)->as_array();
        if (c.size() != 3) bad("has a sky colour that is not of length 3");
        i.sky[k] = {dbl_of(c.get(0)), dbl_of(c.get(1)), dbl_of(c.get(2))};
    }
    i.smooth_bodies = !t.contains("smooth_bodies") || bool_of(t, "smooth_bodies");
    if (t.contains("q_value")) {
        turbolbm::QCriterion qc;
        qc.value = dbl_of(t, "q_value");
        qc.colormap = str_of(t, "q_colormap");
        if (t.contains("q_range")) {
            const std::vector<double> r2 = dbls_of(t, "q_range");
            if (r2.size() != 2) bad("has a q_criterion range that is not of length 2");
            qc.range = std::array<double, 2>{r2[0], r2[1]};
        }
        i.q_criterion = std::move(qc);
    }
    for (const toml::node& n : arr_of(t, "camera")) {
        const toml::table& c = *n.as_table();
        turbolbm::Camera cam;
        cam.name = str_of(c, "name");
        cam.position = d3_of(c, "position");
        cam.look_at = d3_of(c, "look_at");
        cam.up = d3_of(c, "up");
        cam.fov = dbl_of(c, "fov");
        cam.near_distance = dbl_of(c, "near");
        i.cameras.push_back(std::move(cam));
    }
    if (const toml::array* sl = t.get_as<toml::array>("slice")) {
        for (const toml::node& n : *sl) {
            const toml::table& c = *n.as_table();
            turbolbm::Slice s;
            s.axis = str_of(c, "axis");
            s.position = dbl_of(c, "position");
            s.fraction = bool_of(c, "fraction");
            s.field = str_of(c, "field");
            if (c.contains("range")) {
                const std::vector<double> r2 = dbls_of(c, "range");
                if (r2.size() != 2) bad("has a slice range that is not of length 2");
                s.range = std::array<double, 2>{r2[0], r2[1]};
            }
            s.colormap = str_of(c, "colormap");
            s.opacity = dbl_of(c, "opacity");
            i.slices.push_back(std::move(s));
        }
    }
    return i;
}

}

std::string Simulation::Impl::images_text() const {
    std::string t;
    if (!images.empty())
        for (const ShapeSpec& s : smooth_shapes()) t += "[[smooth_shape]]\nshape = " + shape_text(s) + "\n\n";
    for (const Images& i : images) {
        t += "[[image_output]]\npath = " + q(i.path) + "\nname = " + q(i.name) + "\nformat = " + q(i.format) + "\nmode = " + q(i.mode) + "\nsize = [" + std::to_string(i.size[0]) + ", " + std::to_string(i.size[1]) + "]\nevery = " +
             std::to_string(i.every) + "\n";
        if (i.scalar) t += "scalar = " + q(*i.scalar) + "\n";
        if (i.tracers) t += "tracers = " + q(*i.tracers) + "\n";
        if (i.colour_by) t += "colour_by = " + q(*i.colour_by) + "\n";
        t += "iso = " + hx(i.iso) + "\nwalls = " + (i.walls ? "true" : "false") + "\nrange = " + dbls({i.range[0], i.range[1]}) + "\ndepth = " + std::to_string(i.depth) + "\nrefractive_index = " + hx(i.refractive_index) + "\n";
        t += "surface_colour = " + d3(i.surface_colour) + "\nwall_colour = " + d3(i.wall_colour) + "\ntracer_colour = " + d3(i.tracer_colour) + "\nterminal_colour = " + d3(i.terminal_colour) + "\n";
        t += "sky = [" + d3(i.sky[0]) + ", " + d3(i.sky[1]) + "]\n";
        if (!i.smooth_bodies) t += "smooth_bodies = false\n";
        if (i.q_criterion) {
            const QCriterion& qc = *i.q_criterion;
            t += "q_value = " + hx(qc.value) + "\nq_colormap = " + q(qc.colormap) + "\n";
            if (qc.range) t += "q_range = " + dbls({(*qc.range)[0], (*qc.range)[1]}) + "\n";
        }
        if (ckpt) {
            const std::filesystem::path rel = sa::path_from_utf8(i.path).lexically_relative(ckpt->path);
            if (!rel.empty()) t += "rel = " + q(sa::path_to_utf8(rel)) + "\n";
        }
        t += "\n";
        for (const Camera& c : i.cameras)
            t += "[[image_output.camera]]\nname = " + q(c.name) + "\nposition = " + d3(c.position) + "\nlook_at = " + d3(c.look_at) + "\nup = " + d3(c.up) + "\nfov = " + hx(c.fov) + "\nnear = " + hx(c.near_distance) + "\n\n";
        for (const Slice& s : i.slices) {
            t += "[[image_output.slice]]\naxis = " + q(s.axis) + "\nposition = " + hx(s.position) + "\nfraction = " + (s.fraction ? "true" : "false") + "\nfield = " + q(s.field) + "\ncolormap = " + q(s.colormap) +
                 "\nopacity = " + hx(s.opacity) + "\n";
            if (s.range) t += "range = " + dbls({(*s.range)[0], (*s.range)[1]}) + "\n";
            t += "\n";
        }
    }
    return t;
}

std::string Simulation::Impl::front_end_text() const {
    std::string t = images.empty() ? "version = 1\n" : "version = 2\n";
    if (!moving.empty()) t += "empty_activations = " + std::to_string(empty_total()) + "\njump_warned = " + (jump_warned ? "true" : "false") + "\nbody_moves = " + std::to_string(body_moves) + "\nbody_move_seconds = " + hx(body_move_seconds) + "\n";
    t += "\n[options]\n";
    t += "shape = " + u3(opt.shape) + "\n";
    t += "lattice = " + q(opt.lattice) + "\n";
    t += "collision_kind = " + q(opt.collision.kind) + "\n";
    t += "viscosity = " + hx(opt.collision.viscosity) + "\n";
    if (opt.collision.magic) t += "magic = " + hx(*opt.collision.magic) + "\n";
    t += "preset = " + q(opt.collision.preset) + "\n";
    if (opt.collision.bulk_viscosity) t += "bulk_viscosity = " + hx(*opt.collision.bulk_viscosity) + "\n";
    t += "storage = " + q(opt.storage) + "\n";
    t += "devices = " + q(opt.devices) + "\n";
    if (opt.blocks != std::array<std::uint32_t, 3>{1, 1, 1}) t += "blocks = " + u3(opt.blocks) + "\n";
    t += "wall_mode = " + q(opt.wall_mode) + "\n";
    t += "policy = " + q(opt.policy) + "\n";
    t += std::string("health = ") + (opt.health ? "true" : "false") + "\n";
    t += "streaming = " + q(opt.streaming) + "\n";
    if (!opt.script.empty()) {
        t += "script = " + q(sa::path_to_utf8(std::filesystem::absolute(opt.script))) + "\n";
        t += "script_sha256 = " + q(script_sha) + "\n";
    } else if (script_record_only) {
        t += "script = " + q(script_record_only->first) + "\n";
        t += "script_sha256 = " + q(script_record_only->second) + "\n";
    }
    if (opt.units) {
        t += "units = [";
        for (std::size_t a = 0; a < 3; ++a) t += (a ? ", " : "") + hx((*opt.units)[a].first) + ", " + hx((*opt.units)[a].second);
        t += "]\n";
    }
    if (opt.free_surface) {
        const FreeSurface& f = *opt.free_surface;
        t += "free_surface = { sigma = " + hx(f.sigma) + ", mark_epsilon = " + hx(f.mark_epsilon) + ", velocity_clamp = " + hx(f.velocity_clamp) + ", curvature = " + (f.curvature ? "true" : "false") +
             (f.init_repair == "demote" ? std::string() : ", init_repair = " + q(f.init_repair)) + " }\n";
    }
    if (opt.sponge) {
        const Sponge& sp = *opt.sponge;
        t += "sponge = { faces = " + strs(sp.faces) + ", thickness = " + std::to_string(sp.thickness) + ", strength = " + hx(sp.strength) + ", density = " + hx(sp.density) + ", velocity = " + d3(sp.velocity) + " }\n";
    }
    if (ibb_entries != 0) t += "ibb_entries = " + std::to_string(ibb_entries) + "\n";
    if (!wm_text.empty()) t += "wall_function = " + q(wm_text) + "\n";
    if (opt.phase_field) {
        const PhaseField& p = *opt.phase_field;
        t += "phase_field = { rho_light = " + hx(p.rho_light) + ", rho_heavy = " + hx(p.rho_heavy) + ", nu_light = " + hx(p.nu_light) + ", nu_heavy = " + hx(p.nu_heavy) + ", sigma = " + hx(p.sigma) +
             ", xi = " + hx(p.xi) + ", mobility = " + hx(p.mobility) + ", gravity = [" + hx(p.gravity[0]) + ", " + hx(p.gravity[1]) + ", " + hx(p.gravity[2]) + "] }\n";
    }
    t += "\n";
    t += particles_text();
    for (const auto& p : params) {
        t += "[[parameter]]\nname = " + q(p.first) + "\nvalues = [";
        for (std::size_t i = 0; i < p.second.size(); ++i) t += (i ? ", " : "") + hx(p.second[i]);
        t += "]\n\n";
    }
    for (std::size_t i = 0; i < bodies.size(); ++i) {
        if (bodies[i].user == 0) continue;
        t += "[[body]]\nid = " + std::to_string(i + 1) + "\nuser = " + std::to_string(bodies[i].user) + "\nR = " + d3(bodies[i].R) + "\n\n";
    }
    t += motion_text();
    for (const FaceDecl& f : faces)
        t += "[[face]]\nface = " + q(f.face) + "\nkind = " + q(f.cond.kind) + "\nvelocity = " + d3(f.cond.velocity) + "\ndensity = " + hx(f.cond.density) + "\n" +
             (f.cond.temperature ? "temperature = " + hx(*f.cond.temperature) + "\n" : std::string()) +
             (f.cond.kind == "CharacteristicBoundary"
                  ? "sigma = " + hx(f.cond.sigma) + "\nmach = " + hx(f.cond.mach) + "\n" + (f.cond.length ? "length = " + hx(*f.cond.length) + "\n" : std::string()) +
                        (f.cond.tangential_rate ? "tangential_rate = " + hx(*f.cond.tangential_rate) + "\n" : std::string())
                  : std::string()) +
             "\n";
    for (const turbolbm::sim::refine::PatchDecl& r : refinements)
        t += "[[refinement]]\nparent = " + std::to_string(r.parent) + "\nlo = " + u3(r.lo) + "\nhi = " + u3(r.hi) + "\n\n";
    t += amr_text();
    for (const DiagDecl& d : diags) {
        t += "[[diagnostic]]\nname = " + q(d.name) + "\nbody = " + std::to_string(d.body) + "\nevery = " + std::to_string(d.every) + "\nstart = " + std::to_string(d.start) + "\nflush = " + std::to_string(d.flush) + "\n";
        t += "rows = [";
        for (std::size_t r = 0; r < d.rows.size(); ++r) {
            t += r ? ", [" : "[";
            for (std::size_t c = 0; c < 7; ++c) t += (c ? ", " : "") + hx(d.rows[r][c]);
            t += "]";
        }
        t += "]\n\n";
    }
    for (const OutputDecl& o : outs) {
        t += "[[output]]\npath = " + q(sa::path_to_utf8(o.path)) + "\nfields = " + strs(o.fields) + "\nevery = " + std::to_string(o.every) + "\nstride = " + std::to_string(o.stride) + "\nformats = " + strs(o.formats) + "\n";
        if (ckpt) {
            const std::filesystem::path rel = o.path.lexically_relative(ckpt->path);
            if (!rel.empty()) t += "rel = " + q(sa::path_to_utf8(rel)) + "\n";
        }
        if (o.box) t += "box = [" + u3((*o.box)[0]) + ", " + u3((*o.box)[1]) + "]\n";
        if (o.all_levels) t += "levels = \"all\"\n";
        t += "\n";
    }
    t += images_text();
    if (ckpt) t += "[checkpoint]\npath = " + q(sa::path_to_utf8(ckpt->path)) + "\nevery = " + std::to_string(ckpt->every) + "\nkeep = " + std::to_string(ckpt->keep) + "\n";
    return t;
}

/* The settings of the adaptive refinement and, per level, the form of storage, the room for tiles, the tile of every slot in use, the evaluations in a row that found it idle, and the blocks that can be refined (lengths of runs, the first one of blocks
   that cannot). */
std::string Simulation::Impl::amr_text() const {
    if (!amr_state) return {};
    const AmrState& s = *amr_state;
    const Amr& o = s.opt;
    const auto list = [](const auto& v) {
        std::string r = "[";
        bool first = true;
        for (const auto x : v) {
            r += (first ? "" : ", ") + std::to_string(x);
            first = false;
        }
        return r + "]";
    };
    std::string t = "[amr]\nlevels = " + std::to_string(o.levels) + "\nblock = " + std::to_string(o.block) + "\nsensor = " + q(o.sensor) + "\nu_ref = " + hx(o.u_ref) + "\nrefine = " + hx(o.refine) + "\ncoarsen = " + hx(*o.coarsen) +
                    "\nevery = " + std::to_string(*o.every) + "\nbuffer = " + std::to_string(o.buffer) + "\ndwell = " + std::to_string(o.dwell) + "\nmax_tiles = " + list(o.max_tiles) + "\n";
    t += std::string("fill = ") + (o.fill ? "true" : "false") + "\nkept_cells = " + (s.kept_cells ? "true" : "false") + "\n";
    if (o.region) t += "region = [" + u3((*o.region)[0]) + ", " + u3((*o.region)[1]) + "]\n";
    t += "last_step = " + std::to_string(s.last_step) + "\nregrids = " + std::to_string(s.count.regrids) + "\nadded = " + std::to_string(s.count.added) + "\nremoved = " + std::to_string(s.count.removed) +
         "\ndropped = " + std::to_string(s.count.dropped) + "\nblocked = " + std::to_string(s.count.blocked) +
         "\nseconds = " + d3({s.count.seconds_sensor, s.count.seconds_plan, s.count.seconds_change}) + "\n\n";
    for (std::uint32_t l = 1; l <= o.levels; ++l) {
        const std::vector<std::uint32_t>& slots = ml_engine->tile_grid(l).slots();
        std::vector<std::uint32_t> idle;
        for (const std::uint32_t id : slots) idle.push_back(s.tiles[l - 1].at(id));
        t += std::string("[[amr_level]]\nwhole = ") + (s.specs[l - 1].whole ? "true" : "false") + "\ncapacity = " + std::to_string(s.specs[l - 1].capacity) + "\nslots = " + list(slots) + "\nidle = " + list(idle) + "\n";
        if (l <= s.plan.eligible.size() && !s.plan.eligible[l - 1].empty()) {
            std::vector<std::uint64_t> runs{0};
            std::uint8_t now = 0;
            for (const std::uint8_t e : s.plan.eligible[l - 1]) {
                if (e != now) {
                    runs.push_back(0);
                    now = e;
                }
                ++runs.back();
            }
            t += "eligible = " + list(runs) + "\n";
        }
        t += "\n";
    }
    return t;
}

/* The declaration and the state of amr_text(), without the walls. Returns the tiles by level and slot. */
std::vector<std::vector<std::uint32_t>> Simulation::Impl::amr_restore(const void* root_ptr) {
    const toml::table& root = *static_cast<const toml::table*>(root_ptr);
    const toml::table& a = table_of(root, "amr");
    const auto ints = [](const toml::table& t, const char* key) {
        std::vector<std::uint32_t> v;
        for (const toml::node& n : arr_of(t, key)) {
            const toml::value<std::int64_t>* x = n.as_integer();
            if (x == nullptr || x->get() < 0 || x->get() > 0xffffffffll) bad(std::string("has a list '") + key + "' with an entry that is not valid");
            v.push_back(static_cast<std::uint32_t>(x->get()));
        }
        return v;
    };
    const auto count = [&](const char* key) {
        const std::int64_t v = int_of(a, key);
        if (v < 0) bad(std::string("has a negative '") + key + "' in [amr]");
        return static_cast<std::uint64_t>(v);
    };
    const auto small = [&](const char* key) {
        const std::uint64_t v = count(key);
        if (v > 0xffffffffull) bad(std::string("has a value of '") + key + "' in [amr] that is not valid");
        return static_cast<std::uint32_t>(v);
    };
    Amr o;
    o.levels = small("levels");
    o.block = small("block");
    o.sensor = str_of(a, "sensor");
    o.u_ref = dbl_of(a, "u_ref");
    o.refine = dbl_of(a, "refine");
    o.coarsen = dbl_of(a, "coarsen");
    o.every = count("every");
    o.buffer = small("buffer");
    o.dwell = small("dwell");
    o.max_tiles = ints(a, "max_tiles");
    o.fill = bool_of(a, "fill");
    if (a.contains("region")) {
        const toml::array& r = arr_of(a, "region");
        if (r.size() != 2 || !r.get(0)->is_array() || !r.get(1)->is_array()) bad("has a region in [amr] that is not a pair");
        o.region = {u3_of(*r.get(0)->as_array()), u3_of(*r.get(1)->as_array())};
    }
    amr_declare(o);
    amr_plan_spec();
    AmrState& s = *amr_state;
    s.kept_cells = bool_of(a, "kept_cells");
    const toml::array& levels = arr_of(root, "amr_level");
    if (levels.size() != o.levels) bad("has " + std::to_string(levels.size()) + " [[amr_level]] tables for " + std::to_string(o.levels) + " level(s)");
    std::vector<std::vector<std::uint32_t>> slots;
    s.plan.eligible.assign(o.levels, {});
    for (std::uint32_t l = 1; l <= o.levels; ++l) {
        const toml::table* e = levels.get(l - 1)->as_table();
        if (e == nullptr) bad("has an [[amr_level]] entry that is not a table");
        const std::string which = " of level " + std::to_string(l);
        const std::uint64_t total = turbolbm::sim::refine::TileGrid(s.specs[l - 1]).candidate_count();
        const std::int64_t room = int_of(*e, "capacity");
        if (room < 0 || static_cast<std::uint64_t>(room) > total) bad("has room for " + std::to_string(room) + " of " + std::to_string(total) + " tiles" + which);
        s.stored.emplace_back(bool_of(*e, "whole"), static_cast<std::uint32_t>(room));
        slots.push_back(ints(*e, "slots"));
        const std::vector<std::uint32_t> idle = ints(*e, "idle");
        if (idle.size() != slots.back().size()) bad("has lists of tiles" + which + " that do not fit");
        for (std::size_t i = 0; i < idle.size(); ++i)
            if (slots.back()[i] >= total || !s.tiles[l - 1].emplace(slots.back()[i], idle[i]).second) bad("has an unknown or repeated tile" + which);
        if (!e->contains("eligible")) continue;
        std::vector<std::uint8_t>& ok = s.plan.eligible[l - 1];
        std::uint8_t now = 0;
        for (const std::uint32_t run : ints(*e, "eligible")) {
            if (run > total - ok.size()) bad("has more eligible blocks" + which + " than there are");
            ok.insert(ok.end(), run, now);
            now ^= 1;
        }
        if (ok.size() != total) bad("does not say for every block" + which + " whether it is eligible");
        for (const std::uint32_t id : slots.back())
            if (ok[id] == 0) bad("has a tile" + which + " in a block that is not eligible");
    }
    s.last_step = count("last_step");
    s.count.regrids = count("regrids");
    s.count.added = count("added");
    s.count.removed = count("removed");
    s.count.dropped = count("dropped");
    s.count.blocked = count("blocked");
    const std::array<double, 3> sec = d3_of(a, "seconds");
    s.count.seconds_sensor = sec[0];
    s.count.seconds_plan = sec[1];
    s.count.seconds_change = sec[2];
    s.count.seconds = sec[0] + sec[1] + sec[2];
    return slots;
}

std::string Simulation::Impl::motion_text() const {
    std::string t;
    for (const MovingBody& b : moving) {
        const Motion& m = b.motion;
        t += "[[motion]]\nbody = " + std::to_string(b.body) + "\nslot = " + std::to_string(b.slot) + "\nforce = " + (b.force ? "true" : "false") + "\nscale = " + hx(b.scale) + "\naxis = " + std::to_string(m.axis) + "\n";
        t += "point = " + d3(m.point) + "\nthreshold = " + hx(m.threshold) + "\ntime_unit = " + hx(m.time_unit) + "\nlength_unit = " + hx(m.length_unit) + "\nr_max = " + hx(b.r_max) + "\nxv = " + d3(b.Xv) + "\nthv = " + hx(b.thv) + "\ntv = " + std::to_string(b.tv) + "\nctr = " + d3(b.ctr) + "\n";
        t += "torque_point = " + d3(bodies.at(b.body - 1).R) + "\n";
        if (b.temperature) t += "temperature = " + hx(*b.temperature) + "\n";
        t += "times = " + dbls(m.times) + "\nposition = [";
        for (std::size_t i = 0; i < m.position.size(); ++i) t += (i ? ", " : "") + d3(m.position[i]);
        t += "]\nangle = " + dbls(m.angle) + "\nposition_name = " + q(m.position_fn ? m.position_name : std::string()) + "\nangle_name = " + q(m.angle_fn ? m.angle_name : std::string()) + "\n";
        t += "shape = " + shape_text(b.shape) + "\nruns = [";
        bool first = true;
        for (std::size_t i = 0; i < b.cells.size();) {
            std::size_t j = i + 1;
            while (j < b.cells.size() && b.cells[j] == b.cells[j - 1] + 1) ++j;
            t += (first ? "" : ", ") + std::to_string(b.cells[i]) + ", " + std::to_string(j - i);
            first = false;
            i = j;
        }
        t += "]\n\n";
    }
    return t;
}

void Simulation::Impl::motion_restore(const void* root_ptr, const MotionFunctions& fns) {
    const toml::table& root = *static_cast<const toml::table*>(root_ptr);
    moving.clear();
    const toml::array* a = root.get_as<toml::array>("motion");
    if (a == nullptr) return;
    jump_warned = root.contains("jump_warned") && bool_of(root, "jump_warned");
    empty_base = root.contains("empty_activations") ? static_cast<std::uint64_t>(int_of(root, "empty_activations")) : 0;
    empty_logged = empty_base;
    body_moves = root.contains("body_moves") ? static_cast<std::uint64_t>(int_of(root, "body_moves")) : 0;
    body_move_seconds = root.contains("body_move_seconds") ? dbl_of(root, "body_move_seconds") : 0.0;
    for (const toml::node& n : *a) {
        const toml::table& t = *n.as_table();
        MovingBody b;
        b.body = static_cast<std::uint32_t>(int_of(t, "body"));
        b.slot = static_cast<std::uint32_t>(int_of(t, "slot"));
        if (b.slot != moving.size() + 1 || b.slot > 3 || b.body == 0 || b.body > 100000) bad("has a moving body out of order or out of range");
        b.force = bool_of(t, "force");
        b.scale = dbl_of(t, "scale");
        Motion& m = b.motion;
        m.axis = static_cast<int>(int_of(t, "axis"));
        m.point = d3_of(t, "point");
        m.threshold = dbl_of(t, "threshold");
        m.time_unit = dbl_of(t, "time_unit");
        m.length_unit = dbl_of(t, "length_unit");
        b.r_max = dbl_of(t, "r_max");
        b.Xv = d3_of(t, "xv");
        b.thv = dbl_of(t, "thv");
        b.tv = static_cast<std::uint64_t>(int_of(t, "tv"));
        b.ctr = d3_of(t, "ctr");
        if (t.contains("temperature")) b.temperature = dbl_of(t, "temperature");
        m.times = dbls_of(t, "times");
        for (const toml::node& p : arr_of(t, "position")) {
            const toml::array* v = p.as_array();
            if (v == nullptr || v->size() != 3) bad("has a stored position that is not of length 3");
            m.position.push_back({dbl_of(v->get(0)), dbl_of(v->get(1)), dbl_of(v->get(2))});
        }
        m.angle = dbls_of(t, "angle");
        m.position_name = str_of(t, "position_name");
        m.angle_name = str_of(t, "angle_name");
        if (!m.position_name.empty()) {
            const auto it = fns.position.find(m.position_name);
            if (it == fns.position.end())
                throw Error(ErrorKind::InvalidArgument, "IO-19: moving body " + std::to_string(b.body) + " moves by the callable position '" + m.position_name + "', which the restart does not supply (RestartOptions::motions.position, Python motions={name: fn})");
            m.position_fn = it->second;
        }
        if (!m.angle_name.empty()) {
            const auto it = fns.angle.find(m.angle_name);
            if (it == fns.angle.end())
                throw Error(ErrorKind::InvalidArgument, "IO-19: moving body " + std::to_string(b.body) + " moves by the callable angle '" + m.angle_name + "', which the restart does not supply (RestartOptions::motions.angle, Python motions={name: fn})");
            m.angle_fn = it->second;
        }
        b.shape = shape_from(table_of(t, "shape"));
        b.declared = build_shape(b.shape);
        const toml::array& runs = arr_of(t, "runs");
        if (runs.size() % 2 != 0) bad("has a list of runs of odd length");
        for (std::size_t i = 0; i < runs.size(); i += 2) {
            const std::int64_t start = runs.get(i)->as_integer()->get(), len = runs.get(i + 1)->as_integer()->get();
            for (std::int64_t k = 0; k < len; ++k) b.cells.push_back(static_cast<std::uint64_t>(start + k));
        }
        if (bodies.size() < b.body) bodies.resize(b.body);
        BodyInfo& info = bodies[b.body - 1];
        info.slot = b.slot;
        info.force = b.force;
        info.user = 0;
        info.R = d3_of(t, "torque_point");
        moving.push_back(std::move(b));
    }
}

Options options_from_front_end(const std::string& text) {
    const toml::table root = parse_table(text);
    if (int_of(root, "version") != 1 && int_of(root, "version") != 2) bad("has a version this code does not read");
    const toml::table& o = table_of(root, "options");
    Options opt;
    opt.shape = u3_of(arr_of(o, "shape"));
    opt.lattice = str_of(o, "lattice");
    opt.collision.kind = str_of(o, "collision_kind");
    opt.collision.viscosity = dbl_of(o, "viscosity");
    if (o.contains("magic")) opt.collision.magic = dbl_of(o, "magic");
    opt.collision.preset = str_of(o, "preset");
    if (o.contains("bulk_viscosity")) opt.collision.bulk_viscosity = dbl_of(o, "bulk_viscosity");
    opt.storage = str_of(o, "storage");
    opt.devices = str_of(o, "devices");
    if (o.contains("blocks")) opt.blocks = u3_of(arr_of(o, "blocks"));
    opt.wall_mode = str_of(o, "wall_mode");
    opt.policy = str_of(o, "policy");
    opt.health = bool_of(o, "health");
    opt.streaming = str_of(o, "streaming");
    if (o.contains("script")) opt.script = sa::path_from_utf8(str_of(o, "script"));
    if (o.contains("units")) {
        const toml::array& a = arr_of(o, "units");
        if (a.size() != 6) bad("has a units array that is not of length 6");
        std::array<std::pair<double, double>, 3> u;
        for (std::size_t i = 0; i < 3; ++i) u[i] = {dbl_of(a.get(2 * i)), dbl_of(a.get(2 * i + 1))};
        opt.units = u;
    }
    if (const toml::table* th = root.get_as<toml::table>("thermal")) {
        Thermal t;
        if (th->contains("alpha")) t.alpha = dbl_of(*th, "alpha");
        if (th->contains("tau")) t.tau = dbl_of(*th, "tau");
        t.beta = dbl_of(*th, "beta");
        t.T0 = dbl_of(*th, "T0");
        if (th->contains("T_ref")) t.T_ref = dbl_of(*th, "T_ref");
        t.gravity = d3_of(*th, "gravity");
        if (th->contains("storage")) t.storage = str_of(*th, "storage");
        opt.thermal = t;
    }
    if (const toml::array* a = root.get_as<toml::array>("particles_set"))
        for (const toml::node& n : *a) {
            const toml::table& p = *n.as_table();
            Particles ps;
            ps.name = str_of(p, "name");
            ps.kernel = str_of(p, "kernel");
            ps.integrator = str_of(p, "integrator");
            ps.coupling = str_of(p, "coupling");
            ps.capacity = static_cast<std::uint32_t>(int_of(p, "capacity"));
            opt.particles.push_back(ps);
        }
    if (const toml::table* f = o.get_as<toml::table>("free_surface")) {
        FreeSurface fs;
        fs.sigma = dbl_of(*f, "sigma");
        fs.mark_epsilon = dbl_of(*f, "mark_epsilon");
        fs.velocity_clamp = dbl_of(*f, "velocity_clamp");
        fs.curvature = bool_of(*f, "curvature");
        if (f->contains("init_repair")) fs.init_repair = str_of(*f, "init_repair");
        opt.free_surface = fs;
    }
    if (const toml::table* f = o.get_as<toml::table>("sponge")) {
        Sponge sp;
        sp.faces = strs_of(*f, "faces");
        sp.thickness = static_cast<std::uint32_t>(int_of(*f, "thickness"));
        sp.strength = dbl_of(*f, "strength");
        sp.density = dbl_of(*f, "density");
        sp.velocity = d3_of(*f, "velocity");
        opt.sponge = sp;
    }
    if (const toml::table* f = o.get_as<toml::table>("phase_field")) {
        PhaseField p;
        p.rho_light = dbl_of(*f, "rho_light");
        p.rho_heavy = dbl_of(*f, "rho_heavy");
        p.nu_light = dbl_of(*f, "nu_light");
        p.nu_heavy = dbl_of(*f, "nu_heavy");
        p.sigma = dbl_of(*f, "sigma");
        p.xi = dbl_of(*f, "xi");
        p.mobility = dbl_of(*f, "mobility");
        p.gravity = d3_of(*f, "gravity");
        opt.phase_field = p;
    }
    return opt;
}

std::pair<std::string, std::string> script_from_front_end(const std::string& text) {
    const toml::table root = parse_table(text);
    const toml::table& o = table_of(root, "options");
    if (!o.contains("script")) return {};
    return {str_of(o, "script"), o.contains("script_sha256") ? str_of(o, "script_sha256") : std::string()};
}

void Simulation::Impl::restart_from(turbolbm::sim::ckpt::Loaded&& loaded, const MotionFunctions& fns, bool repartition_asked, const std::optional<std::vector<Images>>& image_decls) {
    try {
        restart_impl(std::move(loaded), fns, repartition_asked, image_decls);
    } catch (...) {
        ml_engine.reset();
        refinements.clear();
        amr_state.reset();
        refine_geoms.clear();
        ibb_patch_entries.clear();
        undo_open();
        bodies.clear();
        n_force = 0;
        faces.clear();
        diags.clear();
        outs.clear();
        pouts.clear();
        images.clear();
        window.reset();
        restore_halo_only = false;
        pending_particles.clear();
        ckpt.reset();
        params.clear();
        moving.clear();
        restored_smooth.clear();
        own_warnings.clear();
        throw;
    }
}

void Simulation::Impl::restart_impl(turbolbm::sim::ckpt::Loaded&& loaded, const MotionFunctions& fns, bool repartition_asked, const std::optional<std::vector<Images>>& image_decls) {
    const toml::table root = parse_table(loaded.meta.front_end_table);
    if (loaded.meta.shape != opt.shape) throw Error(ErrorKind::InvalidArgument, "IO-19: the grid of the checkpoint differs from the grid of its front-end table");
    const toml::array* refined = root.get_as<toml::array>("refinement");
    if (root.contains("amr") != loaded.meta.adaptive) bad(loaded.meta.adaptive ? "has no [amr] table, which format_version 4 needs" : "has an [amr] table, which belongs to format_version 4");
    if (loaded.meta.adaptive && refined != nullptr) bad("has [[refinement]] tables beside [amr]");
    if (!loaded.meta.adaptive && (refined != nullptr ? refined->size() : 0) != loaded.meta.patches.size())
        throw Error(ErrorKind::InvalidArgument, "IO-19: the front-end table of the checkpoint declares " + std::to_string(refined != nullptr ? refined->size() : 0) + " refinement(s), checkpoint.toml holds " + std::to_string(loaded.meta.patches.size()) + " patch(es)");
    if (!loaded.meta.patches.empty()) {
        if (repartition_asked) throw Error(ErrorKind::InvalidArgument, "IO-31: a refined checkpoint restarts on its stored root block; a partition (blocks) cannot be given at restart");
        if (image_decls && !image_decls->empty()) throw Error(ErrorKind::Configuration, "refinement: image outputs are not yet supported with mesh refinement");
        if (window) throw Error(ErrorKind::Configuration, "GFX-35: the live window is not supported with mesh refinement");
        const toml::array none;   // adaptive tiles have no boxes
        for (const toml::node& n : refined != nullptr ? *refined : none) {
            const toml::table* r = n.as_table();
            if (r == nullptr) bad("has a [[refinement]] entry that is not a table");
            turbolbm::sim::refine::PatchDecl d;
            d.parent = static_cast<std::uint32_t>(int_of(*r, "parent"));
            d.lo = u3_of(arr_of(*r, "lo"));
            d.hi = u3_of(arr_of(*r, "hi"));
            refinements.push_back(d);
        }
    }

    if (const toml::array* a = root.get_as<toml::array>("body")) {
        for (const toml::node& n : *a) {
            const toml::table& b = *n.as_table();
            const std::size_t id = static_cast<std::size_t>(int_of(b, "id"));
            if (id == 0 || id > 100000) bad("has a body id out of range");
            if (bodies.size() < id) bodies.resize(id);
            bodies[id - 1].user = static_cast<std::uint32_t>(int_of(b, "user"));
            bodies[id - 1].R = d3_of(b, "R");
            n_force = std::max(n_force, bodies[id - 1].user);
        }
    }
    motion_restore(&root, fns);
    restored_smooth.clear();
    if (const toml::array* a = root.get_as<toml::array>("smooth_shape"))
        for (const toml::node& n : *a) restored_smooth.push_back(shape_from(table_of(*n.as_table(), "shape")));
    if (const toml::table* o = root.get_as<toml::table>("options"); o != nullptr && o->contains("ibb_entries")) ibb_entries = static_cast<std::uint64_t>(int_of(*o, "ibb_entries"));
    if (const toml::table* o = root.get_as<toml::table>("options"); o != nullptr && o->contains("wall_function")) wm_text = str_of(*o, "wall_function");
    if (const toml::array* a = root.get_as<toml::array>("face")) {
        for (const toml::node& n : *a) {
            const toml::table& f = *n.as_table();
            FaceCondition c;
            c.kind = str_of(f, "kind");
            c.velocity = d3_of(f, "velocity");
            c.density = dbl_of(f, "density");
            if (f.contains("temperature")) c.temperature = dbl_of(f, "temperature");
            if (f.contains("sigma")) c.sigma = dbl_of(f, "sigma");
            if (f.contains("mach")) c.mach = dbl_of(f, "mach");
            if (f.contains("length")) c.length = dbl_of(f, "length");
            if (f.contains("tangential_rate")) c.tangential_rate = dbl_of(f, "tangential_rate");
            boundary(str_of(f, "face"), c);
        }
    }
    if (const toml::array* a = root.get_as<toml::array>("diagnostic")) {
        for (const toml::node& n : *a) {
            const toml::table& d = *n.as_table();
            diagnostic_force(str_of(d, "name"), Body{static_cast<std::uint32_t>(int_of(d, "body"))}, static_cast<std::uint64_t>(int_of(d, "every")), static_cast<std::uint32_t>(int_of(d, "flush")),
                             static_cast<std::uint64_t>(int_of(d, "start")));
            if (const toml::array* rows = d.get_as<toml::array>("rows"))
                for (const toml::node& rn : *rows) {
                    const toml::array* ra = rn.as_array();
                    if (ra == nullptr || ra->size() != 7) bad("has a stored force row that is not of length 7");
                    std::array<double, 7> row{};
                    for (std::size_t c = 0; c < 7; ++c) row[c] = dbl_of(ra->get(c));
                    diags.back().rows.push_back(row);
                }
        }
    }
    const toml::table* stored_ckpt = root.get_as<toml::table>("checkpoint");
    const std::filesystem::path restart_root = [&] {
        std::filesystem::path r = std::filesystem::absolute(loaded.dir.parent_path()).lexically_normal();
        if (!r.has_filename()) r = r.parent_path();
        return r;
    }();
    bool same_root = true;
    std::filesystem::path stored_root;
    if (stored_ckpt != nullptr) {
        stored_root = sa::path_from_utf8(str_of(*stored_ckpt, "path")).lexically_normal();
        if (!stored_root.has_filename()) stored_root = stored_root.parent_path();
        std::error_code ec;
        same_root = stored_root == restart_root || std::filesystem::equivalent(stored_root, restart_root, ec);
    }
    if (const toml::array* a = root.get_as<toml::array>("output")) {
        for (const toml::node& n : *a) {
            const toml::table& o = *n.as_table();
            std::string out_path = str_of(o, "path");
            if (!same_root) {
                const toml::value<std::string>* rel = o.get_as<std::string>("rel");
                if (rel == nullptr)
                    throw Error(ErrorKind::InvalidArgument, "IO-19: the output directory " + out_path + " has no path relative to the checkpoint root " + sa::path_to_utf8(stored_root) +
                                                                ", and the run is restarted from " + sa::path_to_utf8(restart_root));
                std::filesystem::path p = (restart_root / sa::path_from_utf8(rel->get())).lexically_normal();
                if (!p.has_filename()) p = p.parent_path();
                out_path = sa::path_to_utf8(p);
            }
            std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box;
            if (o.contains("box")) {
                const toml::array& b = arr_of(o, "box");
                if (b.size() != 2 || !b.get(0)->is_array() || !b.get(1)->is_array()) bad("has a box that is not a pair of triples");
                box = std::array<std::array<std::uint32_t, 3>, 2>{u3_of(*b.get(0)->as_array()), u3_of(*b.get(1)->as_array())};
            }
            output_fields(out_path, strs_of(o, "fields"), static_cast<std::uint64_t>(int_of(o, "every")), box, static_cast<std::uint32_t>(int_of(o, "stride")), strs_of(o, "formats"),
                          o.contains("levels") ? str_of(o, "levels") : "root");
        }
    }
    if (const toml::array* a = root.get_as<toml::array>("particles_output")) {
        for (const toml::node& n : *a) {
            const toml::table& o = *n.as_table();
            std::string out_path = str_of(o, "path");
            if (!same_root) {
                const toml::value<std::string>* rel = o.get_as<std::string>("rel");
                if (rel == nullptr)
                    throw Error(ErrorKind::InvalidArgument, "IO-19: the particle output directory " + out_path + " has no path relative to the checkpoint root " + sa::path_to_utf8(stored_root) + ", and the run is restarted from " + sa::path_to_utf8(restart_root));
                std::filesystem::path p = (restart_root / sa::path_from_utf8(rel->get())).lexically_normal();
                if (!p.has_filename()) p = p.parent_path();
                out_path = sa::path_to_utf8(p);
            }
            output_particles(out_path, str_of(o, "set"), strs_of(o, "attributes"), static_cast<std::uint64_t>(int_of(o, "every")), static_cast<std::uint32_t>(int_of(o, "flush")), strs_of(o, "formats"));
        }
    }
    if (image_decls) {
        for (const Images& i : *image_decls) output_images(i);
    } else if (const toml::array* a = root.get_as<toml::array>("image_output")) {
        for (const toml::node& n : *a) {
            const toml::table& o = *n.as_table();
            std::string out_path = str_of(o, "path");
            if (!same_root) {
                const toml::value<std::string>* rel = o.get_as<std::string>("rel");
                if (rel == nullptr)
                    throw Error(ErrorKind::InvalidArgument, "IO-19: the image directory " + out_path + " has no path relative to the checkpoint root " + sa::path_to_utf8(stored_root) + ", and the run is restarted from " + sa::path_to_utf8(restart_root));
                std::filesystem::path p = (restart_root / sa::path_from_utf8(rel->get())).lexically_normal();
                if (!p.has_filename()) p = p.parent_path();
                out_path = sa::path_to_utf8(p);
            }
            output_images(image_from(o, out_path));
        }
    }
    has_ckpt = true;
    if (stored_ckpt != nullptr) checkpoint(restart_root, static_cast<std::uint64_t>(int_of(*stored_ckpt, "every")), static_cast<std::uint32_t>(int_of(*stored_ckpt, "keep")));
    std::vector<std::pair<std::string, std::vector<double>>> stored;
    if (const toml::array* a = root.get_as<toml::array>("parameter")) {
        for (const toml::node& n : *a) {
            const toml::table& p = *n.as_table();
            std::vector<double> v;
            for (const toml::node& e : arr_of(p, "values")) v.push_back(dbl_of(&e));
            stored.emplace_back(str_of(p, "name"), std::move(v));
        }
    }
    const std::vector<std::string>& mods = loaded.meta.config.modules;
    if (std::find(mods.begin(), mods.end(), "boundary.wall_function") != mods.end())
        for (const auto& p : stored)
            if (p.first == "reg_sigma" && !wall_function_sigma_ok(p.second)) throw Error(ErrorKind::Configuration, "BND-21: the checkpoint holds a wall function and the run parameter reg_sigma above 0.9; above that the friction is far too high");

    check_script();
    std::vector<std::vector<std::uint32_t>> amr_slots;
    if (loaded.meta.adaptive) {   // after the faces, which decide the periodic axes
        amr_slots = amr_restore(&root);
        if (amr_state->opt.levels != loaded.meta.patches.size()) bad("has " + std::to_string(amr_state->opt.levels) + " level(s) of tiles, checkpoint.toml holds " + std::to_string(loaded.meta.patches.size()));
    }
    if (this->refined()) {
        amr_advise([&] { restart_refined(loaded, amr_slots); });
        finalized = true;
        params = std::move(stored);
        for (const bool zero : {true, false})   // zeros first: beta and gravity never act together on the way to a state in which one of them is 0
            for (const auto& p : params)
                if (std::all_of(p.second.begin(), p.second.end(), [](double v) { return v == 0.0; }) == zero) ml_engine->set_parameter(p.first, p.second);
        after_open();
        for (OutputDecl& o : outs) o.writer->drop_after(time());
        return;
    }
    const std::vector<std::shared_ptr<turbolbm::backend::Device>> owned_devs = open_engine_devices();
    std::vector<turbolbm::backend::Device*> devs;
    for (const auto& d : owned_devs) devs.push_back(d.get());
    device = owned_devs.front();
    turbolbm::model::ModelConfig model_cfg = loaded.meta.config;
    if (n_force > 0 && moving.empty() && refinements.empty()) {
        std::vector<std::string>& ms = model_cfg.modules;
        const auto force = std::find(ms.begin(), ms.end(), "observe.force");
        if (force != ms.end() && std::find(ms.begin(), ms.end(), "observe.force_wall") == ms.end()) ms.insert(force + 1, "observe.force_wall");
    }
    model_cfg.component_halos = sa::image_halo_requests(image_views(), fs_on());
    check_images_model(model_cfg, sa::module_registry(opt.modules_dir, &modules_path));
    engine = sa::make_engine(opt.blocks, periodic_axes(), devs, sa::module_registry(opt.modules_dir, &modules_path), model_cfg, driver_options());

    bool same_partition = true;
    {
        const std::vector<ck::BlockPlace> now = engine->partition();
        same_partition = now.size() == loaded.meta.partition.size();
        for (std::size_t b = 0; same_partition && b < now.size(); ++b)
            same_partition = now[b].owned == loaded.meta.partition[b].owned && now[b].offset == loaded.meta.partition[b].offset && now[b].split == loaded.meta.partition[b].split && now[b].halo == loaded.meta.partition[b].halo;
        bool halo_only = false;
        if (!same_partition && now.size() == loaded.meta.partition.size()) {
            bool same_cells = true, halo_differs = false;
            for (std::size_t b = 0; b < now.size(); ++b) {
                same_cells = same_cells && now[b].owned == loaded.meta.partition[b].owned && now[b].offset == loaded.meta.partition[b].offset && now[b].split == loaded.meta.partition[b].split;
                halo_differs = halo_differs || now[b].halo != loaded.meta.partition[b].halo;
            }
            halo_only = same_cells && halo_differs;
        }
        restore_halo_only = halo_only;
        if (!same_partition && !repartition_asked && !halo_only)
            throw Error(ErrorKind::InvalidArgument, "IO-19: the checkpoint holds " + std::to_string(loaded.meta.partition.size()) + " block(s) that are not the " + std::to_string(now.size()) + " block(s) of the equal split of this run; ask for a partition at restart (IO-20)");
    }
    ck::check_same_config(loaded.meta.config, engine->config(), sa::module_registry(opt.modules_dir, &modules_path));
    ck::check_same_storage(engine->config(), loaded.meta);
    ck::check_same_celltype(engine->celltypes(), loaded.meta);
    if (same_partition) engine->restore(loaded.states);
    else engine->restore(engine->repartition(loaded));
    finalized = true;
    params = std::move(stored);
    for (const auto& p : params) engine->set_parameter(p.first, p.second);
    const std::uint64_t step = engine->step();
    if (!moving.empty()) set_wall_tables(step, 1);
    engine->require_healthy();
    for (DiagDecl& d : diags) {
        turbolbm::sim::ForceSeries fs;
        fs.bodies.push_back(force_body_of(bodies.at(d.body - 1)));
        fs.start = d.start > step ? d.start : d.start + ((step - d.start) / d.every + 1) * d.every;
        fs.every = d.every;
        fs.flush = d.flush;
        d.series = engine->add_force_series(std::move(fs));
    }
    if (units)
        if (const std::optional<turbolbm::sim::Warning> w = turbolbm::sim::reference_velocity_warning(*units)) own_warnings.push_back(*w);
    open_particle_samplers();
    open_images();
    for (const std::unique_ptr<sa::ImageRuntime>& r : image_rt) r->drop_after(step);
    after_open();
    for (OutputDecl& o : outs) o.writer->drop_after(step);
    for (ParticleOutDecl& o : pouts) o.writer->drop_after(step);
}

}
