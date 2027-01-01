#include "sim/case/case.hpp"

#include <toml++/toml.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>

#include "base/error.hpp"
#include "sim/api/images.hpp"
#include "sim/api/support.hpp"

namespace turbolbm::sim::cases {

namespace {

namespace fs = std::filesystem;
namespace sa = turbolbm::sim::api;
using turbolbm::Body;
using turbolbm::FaceCondition;
using turbolbm::Options;
using turbolbm::ShapeSpec;
using turbolbm::Simulation;

enum class T {
    Str,
    Bool,
    UInt,
    UInt32,
    Num,
    NumVec,
    NumPair,
    UIntVec,
    UInt3,
    StrList,
    StrOrList,
    Axis,
    StrOrUInt,
    Box,
    Points,
    PointsOrStr,
    Table,
    Consts,
    TableArray,
    Any
};

struct KeyDef {
    const char* name;
    T type;
    bool required = false;
};

const std::vector<KeyDef>& simulation_keys() {
    static const std::vector<KeyDef> k = {{"shape", T::UIntVec, true}, {"lattice", T::Str}, {"storage", T::Str},    {"devices", T::Str},   {"wall_mode", T::Str}, {"policy", T::Str},       {"collision", T::Table},
                                          {"units", T::Table},         {"steps", T::UInt}, {"modules", T::TableArray}, {"health", T::Bool},   {"streaming", T::Str}, {"blocks", T::UInt3}, {"modules_dir", T::Str}};
    return k;
}
const std::vector<KeyDef>& collision_keys() {
    static const std::vector<KeyDef> k = {{"kind", T::Str, true}, {"viscosity", T::Num}, {"magic", T::Num}, {"preset", T::Str}, {"bulk_viscosity", T::Num}, {"sigma", T::Num}, {"bulk_rate", T::Num}};
    return k;
}
const std::vector<KeyDef>& units_keys() {
    static const std::vector<KeyDef> k = {{"length", T::NumPair, true}, {"velocity", T::NumPair, true}, {"density", T::NumPair, true}};
    return k;
}
const std::vector<KeyDef>& module_keys() {
    static const std::vector<KeyDef> k = {{"kind", T::Str, true}, {"vector", T::NumVec}, {"model", T::Str}, {"constant", T::Num},
                                          {"alpha", T::Num},     {"tau", T::Num},      {"beta", T::Num},  {"gravity", T::NumVec}, {"T0", T::Num}, {"T_ref", T::Num}, {"storage", T::Str},
                                          {"name", T::Str},      {"kernel", T::Str},   {"integrator", T::Str}, {"coupling", T::Str}, {"capacity", T::UInt32},
                                          {"sigma", T::Num},     {"mark_epsilon", T::Num}, {"velocity_clamp", T::Num}, {"curvature", T::Bool}, {"init_repair", T::Str},
                                          {"rho_light", T::Num}, {"rho_heavy", T::Num}, {"nu_light", T::Num}, {"nu_heavy", T::Num}, {"xi", T::Num}, {"mobility", T::Num}};
    return k;
}

const std::vector<KeyDef>& shape_arg_keys() {
    static const std::vector<KeyDef> k = {{"center", T::NumVec}, {"radius", T::Num}, {"axis", T::Axis},  {"length", T::Num}, {"lo", T::NumVec},    {"hi", T::NumVec}, {"base", T::NumVec},
                                          {"height", T::Num},    {"major", T::Num},  {"minor", T::Num}, {"point", T::NumVec}, {"normal", T::NumVec}};
    return k;
}
struct ShapeDef {
    const char* type;
    std::vector<const char*> required, optional;
};
const std::vector<ShapeDef>& shape_defs() {
    static const std::vector<ShapeDef> d = {{"Sphere", {"center", "radius"}, {}},
                                            {"Box", {"lo", "hi"}, {}},
                                            {"Cylinder", {"center", "radius"}, {"axis", "length"}},
                                            {"Cone", {"base", "axis", "radius", "height"}, {}},
                                            {"Torus", {"center", "axis", "major", "minor"}, {}},
                                            {"HalfSpace", {"point", "normal"}, {}},
                                            {"Mesh", {"path"}, {"repair", "transforms"}}};
    return d;
}
const std::vector<KeyDef>& mesh_keys() {
    static const std::vector<KeyDef> k = {{"path", T::Str}, {"repair", T::Bool}, {"transforms", T::TableArray}};
    return k;
}
const std::vector<KeyDef>& transform_keys() {
    static const std::vector<KeyDef> k = {{"scale", T::Num}, {"fit", T::Num}, {"axis", T::Axis}, {"rotate", T::NumVec}, {"angle", T::Num}, {"at", T::NumVec}};
    return k;
}
std::vector<KeyDef> with_keys(bool meshes) {
    std::vector<KeyDef> k = {{"shape", T::Str, true}};
    for (const KeyDef& a : shape_arg_keys()) k.push_back(a);
    if (meshes)
        for (const KeyDef& a : mesh_keys()) k.push_back(a);
    k.push_back({"op", T::Str});
    k.push_back({"with", T::TableArray});
    return k;
}
std::vector<KeyDef> fill_keys() {
    std::vector<KeyDef> k = {{"shape", T::Str, true}};
    for (const KeyDef& a : shape_arg_keys()) k.push_back(a);
    for (const KeyDef& a : std::vector<KeyDef>{{"op", T::Str}, {"with", T::TableArray}, {"si", T::Bool}}) k.push_back(a);
    return k;
}
std::vector<KeyDef> geometry_keys() {
    std::vector<KeyDef> k = {{"shape", T::Str, true}};
    for (const KeyDef& a : shape_arg_keys()) k.push_back(a);
    for (const KeyDef& a : mesh_keys()) k.push_back(a);
    for (const KeyDef& a : std::vector<KeyDef>{{"op", T::Str}, {"with", T::TableArray}, {"kind", T::Str}, {"velocity", T::NumVec}, {"name", T::Str}, {"si", T::Bool}, {"force", T::Bool}, {"temperature", T::Num},
                                               {"interpolated", T::Bool}}) k.push_back(a);
    return k;
}
const std::vector<KeyDef>& init_keys() {
    static const std::vector<KeyDef> k = {{"field", T::Str, true}, {"expression", T::Str, true}, {"constants", T::Consts}, {"si", T::Bool}};
    return k;
}
const std::vector<KeyDef>& boundary_keys() {
    static const std::vector<KeyDef> k = {{"face", T::Str, true}, {"condition", T::Str, true}, {"velocity", T::NumVec}, {"density", T::Num}, {"temperature", T::Num},
                                          {"sigma", T::Num}, {"length", T::Num}, {"mach", T::Num}, {"tangential_rate", T::Num}};
    return k;
}
const std::vector<KeyDef>& particles_keys() {
    static const std::vector<KeyDef> k = {{"set", T::Str}, {"positions", T::PointsOrStr, true}, {"kind", T::Str}, {"force", T::Points}, {"si", T::Bool}};
    return k;
}
const std::vector<KeyDef>& diagnostic_keys() {
    static const std::vector<KeyDef> k = {{"kind", T::Str, true}, {"name", T::Str}, {"body", T::StrOrUInt}, {"every", T::UInt}, {"flush", T::UInt32}, {"start", T::UInt}};
    return k;
}
const std::vector<KeyDef>& output_keys() {
    static const std::vector<KeyDef> k = {{"kind", T::Str},  {"path", T::Str, true}, {"fields", T::StrList}, {"every", T::UInt, true}, {"box", T::Box},
                                          {"stride", T::UInt32}, {"format", T::StrOrList}, {"formats", T::StrList}, {"levels", T::Str},
                                          {"particles", T::Str}, {"attributes", T::StrList}, {"flush", T::UInt32},
                                          {"name", T::Str}, {"size", T::UIntVec}, {"mode", T::Str}, {"scalar", T::Str}, {"iso", T::Num}, {"walls", T::Bool}, {"tracers", T::Str}, {"colour_by", T::Str},
                                          {"range", T::NumVec}, {"depth", T::UInt}, {"refractive_index", T::Num}, {"surface_colour", T::NumVec}, {"wall_colour", T::NumVec}, {"tracer_colour", T::NumVec},
                                          {"terminal_colour", T::NumVec}, {"sky", T::Any}, {"cameras", T::TableArray}, {"outline", T::Any}, {"slices", T::Any}};
    return k;
}
const std::vector<KeyDef>& camera_keys() {
    static const std::vector<KeyDef> k = {{"name", T::Str, true}, {"position", T::NumVec, true}, {"look_at", T::NumVec, true}, {"up", T::NumVec}, {"fov", T::Num}, {"near", T::Num}};
    return k;
}
const std::vector<KeyDef>& sponge_keys() {
    static const std::vector<KeyDef> k = {{"faces", T::StrOrList, true}, {"thickness", T::UInt32, true}, {"strength", T::Num}, {"density", T::Num}, {"velocity", T::NumVec}};
    return k;
}
const std::vector<KeyDef>& checkpoint_keys() {
    static const std::vector<KeyDef> k = {{"path", T::Str, true}, {"every", T::UInt, true}, {"keep", T::UInt32}};
    return k;
}

std::uint32_t line_of(const toml::node& n) {
    const toml::source_region& s = n.source();
    return s.begin ? static_cast<std::uint32_t>(s.begin.line) : 0;
}

std::string cut(const std::string& s) {
    if (s.size() <= 80) return s;
    std::size_t n = 80;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
    return s.substr(0, n) + "...";
}
void append_value(std::string& out, const toml::node& n) {
    if (out.size() > 80) return;
    if (const auto* s = n.as_string()) out += "\"" + cut(s->get()) + "\"";
    else if (const auto* i = n.as_integer()) out += std::to_string(i->get());
    else if (const auto* d = n.as_floating_point()) {
        char buf[40];
        std::snprintf(buf, sizeof buf, "%.17g", d->get());
        out += buf;
    } else if (const auto* b = n.as_boolean()) out += b->get() ? "true" : "false";
    else if (const auto* a = n.as_array()) {
        out += "[";
        bool first = true;
        for (const toml::node& e : *a) {
            if (!first) out += ", ";
            first = false;
            append_value(out, e);
            if (out.size() > 80) break;
        }
        out += "]";
    } else if (const auto* tb = n.as_table()) {
        out += "{";
        bool first = true;
        for (auto&& [k, v] : *tb) {
            out += first ? " " : ", ";
            first = false;
            out += cut(std::string(k.str())) + " = ";
            append_value(out, v);
            if (out.size() > 80) break;
        }
        out += " }";
    } else {
        out += "?";
    }
}
std::string value_text(const toml::node& n) {
    std::string out;
    append_value(out, n);
    return cut(out);
}
const char* type_name(const toml::node& n) {
    switch (n.type()) {
        case toml::node_type::table: return "a table";
        case toml::node_type::array: return n.is_array_of_tables() ? "an array of tables" : "an array";
        case toml::node_type::string: return "a string";
        case toml::node_type::integer: return "an integer";
        case toml::node_type::floating_point: return "a float";
        case toml::node_type::boolean: return "a boolean";
        default: return "a date or time";
    }
}

const char* expected_name(T t) {
    switch (t) {
        case T::Str: return "a string";
        case T::Bool: return "a boolean";
        case T::UInt: return "an integer >= 0";
        case T::UInt32: return "an integer from 0 to 4294967295";
        case T::Num: return "a finite number (an integer must be exactly representable in binary64)";
        case T::NumVec: return "an array of 2 or 3 finite numbers";
        case T::NumPair: return "an array [si, lattice] of 2 finite numbers";
        case T::UIntVec: return "an array of 2 or 3 integers from 0 to 4294967295";
        case T::UInt3: return "an array of 3 integers from 0 to 4294967295";
        case T::StrList: return "an array of strings";
        case T::StrOrList: return "a string or an array of strings";
        case T::Axis: return "0, 1, 2 or \"x\", \"y\", \"z\"";
        case T::StrOrUInt: return "a string or an integer >= 0";
        case T::Box: return "an array of 2 corners, each an array of 3 integers from 0 to 4294967295";
        case T::Points: return "an array of points, each an array of 2 or 3 finite numbers";
        case T::PointsOrStr: return "an array of points (each an array of 2 or 3 finite numbers) or the name of a .npy file";
        case T::Table: return "a table";
        case T::Consts: return "a table of finite numbers";
        case T::TableArray: return "an array of tables";
        case T::Any: return "any value";
    }
    return "?";
}

constexpr std::int64_t kMaxU32 = 4294967295LL, kMaxExactDouble = 9007199254740992LL;
bool is_uint(const toml::node& n, std::int64_t limit = INT64_MAX) { return n.is_integer() && n.as_integer()->get() >= 0 && n.as_integer()->get() <= limit; }
bool is_u32(const toml::node& n) { return is_uint(n, kMaxU32); }
bool is_num(const toml::node& n) {
    if (const auto* i = n.as_integer()) return i->get() >= -kMaxExactDouble && i->get() <= kMaxExactDouble;
    if (const auto* d = n.as_floating_point()) return std::isfinite(d->get());
    return false;
}
bool nums_in(const toml::node& n, std::initializer_list<std::size_t> sizes, bool want_u32) {
    const toml::array* a = n.as_array();
    if (!a || std::find(sizes.begin(), sizes.end(), a->size()) == sizes.end()) return false;
    for (const toml::node& e : *a)
        if (want_u32 ? !is_u32(e) : !is_num(e)) return false;
    return true;
}
bool axis_ok(const toml::node& n) {
    if (const auto* i = n.as_integer()) return i->get() >= 0 && i->get() <= 2;
    if (const auto* s = n.as_string()) return s->get().size() == 1 && std::string("xyzXYZ").find(s->get()[0]) != std::string::npos;
    return false;
}

bool type_ok(const toml::node& n, T t) {
    switch (t) {
        case T::Str: return n.is_string();
        case T::Bool: return n.is_boolean();
        case T::UInt: return is_uint(n);
        case T::UInt32: return is_u32(n);
        case T::Num: return is_num(n);
        case T::NumVec: return nums_in(n, {2, 3}, false);
        case T::NumPair: return nums_in(n, {2}, false);
        case T::UIntVec: return nums_in(n, {2, 3}, true);
        case T::UInt3: return nums_in(n, {3}, true);
        case T::StrList:
        case T::StrOrList: {
            if (t == T::StrOrList && n.is_string()) return true;
            const toml::array* a = n.as_array();
            if (!a) return false;
            for (const toml::node& e : *a)
                if (!e.is_string()) return false;
            return true;
        }
        case T::Axis: return axis_ok(n);
        case T::StrOrUInt: return n.is_string() || is_uint(n);
        case T::Box: {
            const toml::array* a = n.as_array();
            if (!a || a->size() != 2) return false;
            for (const toml::node& e : *a)
                if (!nums_in(e, {3}, true)) return false;
            return true;
        }
        case T::Points:
        case T::PointsOrStr: {
            if (t == T::PointsOrStr && n.is_string()) return true;
            const toml::array* a = n.as_array();
            if (!a) return false;
            for (const toml::node& e : *a)
                if (!nums_in(e, {2, 3}, false)) return false;
            return true;
        }
        case T::Table: return n.is_table();
        case T::Consts: {
            const toml::table* c = n.as_table();
            if (!c) return false;
            for (auto&& [k, v] : *c) {
                (void)k;
                if (!is_num(v)) return false;
            }
            return true;
        }
        case T::TableArray: {
            const toml::array* a = n.as_array();
            if (!a) return false;
            for (const toml::node& e : *a)
                if (!e.is_table()) return false;
            return true;
        }
        case T::Any: return true;
    }
    return false;
}

struct Plan {
    Options opt;
    std::uint64_t steps = 0;

    struct Module {
        bool force = true;
        std::array<double, 3> vector{};
        std::string model;
        double constant = 0.1;
        std::uint32_t line = 0;
    };
    std::vector<Module> modules;

    struct Geo {
        ShapeSpec spec;
        std::string kind = "wall", name;
        std::optional<std::array<double, 3>> velocity;
        bool force = false;
        std::optional<double> temperature;
        std::uint32_t line = 0;
    };
    std::vector<Geo> geos;
    struct Part {
        std::string set = "particles", kind = "tracer";
        std::vector<std::array<double, 3>> positions, force;
        bool si = false;
        std::uint32_t line = 0;
    };
    std::vector<Part> parts;
    bool have_thermal = false;
    struct Init {
        std::string field, expression;
        std::map<std::string, double> constants;
        bool si = false;
        std::uint32_t line = 0;
    };
    std::vector<Init> inits;
    struct Step {
        bool geometry;
        std::size_t index;
        std::uint32_t line;
        bool fill = false;
    };
    std::vector<Geo> fills;
    std::vector<Step> order;

    struct Face {
        std::string face;
        FaceCondition cond;
        std::uint32_t line = 0;
    };
    std::vector<Face> faces;
    struct Diag {
        std::string name;
        std::size_t geo = 0;
        std::uint64_t every = 100, start = 0;
        std::uint32_t flush = 1000, line = 0;
    };
    std::vector<Diag> diags;
    struct POut {
        std::string path, set = "particles";
        std::vector<std::string> attributes = {"id"}, formats = {"vtkhdf"};
        std::uint64_t every = 1;
        std::uint32_t flush = 1000, line = 0;
    };
    std::vector<POut> pouts;
    struct Out {
        std::string path;
        std::vector<std::string> fields, formats;
        std::string levels = "root";
        std::uint64_t every = 0;
        std::optional<std::array<std::array<std::uint32_t, 3>, 2>> box;
        std::uint32_t stride = 1, line = 0;
    };
    std::vector<Out> outs;
    struct Img {
        turbolbm::Images decl;
        std::uint32_t line = 0;
    };
    std::vector<Img> imgs;
    struct Ckpt {
        fs::path path;
        std::uint64_t every = 0;
        std::uint32_t keep = 2;
        std::uint32_t line = 0;
    };
    std::optional<Ckpt> ckpt;
};

class Parser {
public:
    explicit Parser(const fs::path& file) {
        std::error_code ec;
        abs_ = fs::absolute(file, ec);
        if (ec) abs_ = file;
        dir_ = abs_.parent_path();
        name_ = sa::path_to_utf8(file);
    }

    CaseRun run_info() const {
        CaseRun r;
        r.steps = plan.steps;
        r.case_file = abs_;
        return r;
    }

    void parse() {
        std::ifstream in(abs_, std::ios::binary);
        if (!in) throw Error(ErrorKind::Io, "ARCH-26: cannot read the case file '" + name_ + "'");
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        toml::table root;
        try {
            root = toml::parse(text, name_);
        } catch (const toml::parse_error& e) {
            const toml::source_position p = e.source().begin;
            throw Error(ErrorKind::Configuration, "ARCH-26: " + name_ + ": is not valid TOML: " + std::string(e.description()) + (p ? " at line " + std::to_string(p.line) : std::string()));
        }
        read_root(root);
    }

    Plan plan;

private:
    fs::path abs_, dir_;
    std::string name_;

    [[noreturn]] void fail(const std::string& what, std::uint32_t line = 0) const {
        throw Error(ErrorKind::Configuration, "ARCH-26: " + name_ + ": " + what + (line ? " at line " + std::to_string(line) : std::string()));
    }

    void validate(const toml::table& t, const std::string& path, const std::vector<KeyDef>& defs) const {
        for (auto&& [k, v] : t) {
            const std::string key(k.str());
            if (std::none_of(defs.begin(), defs.end(), [&](const KeyDef& d) { return key == d.name; })) fail("unknown key '" + path + "." + cut(key) + "'", line_of(v));
        }
        for (const KeyDef& d : defs) {
            const toml::node* n = t.get(d.name);
            if (n && !type_ok(*n, d.type))
                fail(std::string("wrong type for '") + path + "." + d.name + "': expected " + expected_name(d.type) + ", found " + type_name(*n) + " " + value_text(*n), line_of(*n));
        }
        for (const KeyDef& d : defs)
            if (d.required && !t.get(d.name)) fail(std::string("missing required key '") + path + "." + d.name + "'", line_of(t));
    }
    void restrict_keys(const toml::table& t, const std::string& path, const std::string& owner, const std::vector<std::string>& universe, const std::vector<std::string>& allowed) const {
        for (auto&& [k, v] : t) {
            const std::string key(k.str());
            if (std::find(universe.begin(), universe.end(), key) != universe.end() && std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                fail("key '" + path + "." + cut(key) + "' does not apply to " + owner, line_of(v));
        }
    }
    void require_keys(const toml::table& t, const std::string& path, const std::string& owner, const std::vector<std::string>& names) const {
        for (const std::string& n : names)
            if (!t.get(n)) fail("missing required key '" + path + "." + n + "' for " + owner, line_of(t));
    }
    [[noreturn]] void bad_value(const std::string& path, const toml::node& n, const std::string& what) const { fail("bad value for '" + path + "': " + what, line_of(n)); }

    static double num(const toml::node& n) { return n.value<double>().value_or(0.0); }
    static std::vector<double> nums(const toml::node& n) {
        std::vector<double> v;
        for (const toml::node& e : *n.as_array()) v.push_back(num(e));
        return v;
    }
    static std::array<double, 3> vec3(const toml::node& n) {
        const std::vector<double> v = nums(n);
        return {v[0], v[1], v.size() > 2 ? v[2] : 0.0};
    }
    static std::string str(const toml::node& n) { return n.value<std::string>().value_or(std::string()); }
    static std::uint64_t uint(const toml::node& n) { return static_cast<std::uint64_t>(n.value<std::int64_t>().value_or(0)); }
    std::string string_or(const toml::table& t, const char* key, const std::string& dflt) const {
        const toml::node* n = t.get(key);
        return n ? str(*n) : dflt;
    }
    fs::path resolve(const std::string& utf8) const {
        const fs::path p = sa::path_from_utf8(utf8);
        return p.is_absolute() ? p : dir_ / p;
    }

    void read_root(const toml::table& root) {
        static const std::map<std::string, T> tops = {{"simulation", T::Table}, {"geometry", T::TableArray}, {"fill", T::TableArray}, {"init", T::TableArray}, {"boundary", T::TableArray},
                                                      {"diagnostic", T::TableArray}, {"output", T::TableArray}, {"checkpoint", T::Table}, {"particles", T::TableArray},
                                                      {"sponge", T::Table}};
        for (auto&& [k, v] : root)
            if (!tops.count(std::string(k.str()))) fail("unknown table '" + cut(std::string(k.str())) + "'", line_of(v));
        for (auto&& [k, v] : root) {
            const std::string key(k.str());
            const auto it = tops.find(key);
            if (!type_ok(v, it->second)) fail("wrong type for '" + cut(key) + "': expected " + expected_name(it->second) + ", found " + type_name(v) + " " + value_text(v), line_of(v));
        }
        const toml::table* sim = root.get_as<toml::table>("simulation");
        if (!sim) fail("missing required table 'simulation'");
        read_simulation(*sim);

        if (const toml::array* a = root.get_as<toml::array>("geometry"))
            for (const toml::node& e : *a) read_geometry(*e.as_table());
        if (const toml::array* a = root.get_as<toml::array>("fill"))
            for (const toml::node& e : *a) read_fill(*e.as_table());
        if (const toml::array* a = root.get_as<toml::array>("init"))
            for (const toml::node& e : *a) read_init(*e.as_table());
        std::stable_sort(plan.order.begin(), plan.order.end(), [](const Plan::Step& x, const Plan::Step& y) { return x.line < y.line; });
        if (const toml::array* a = root.get_as<toml::array>("boundary"))
            for (const toml::node& e : *a) read_boundary(*e.as_table());
        if (const toml::array* a = root.get_as<toml::array>("diagnostic"))
            for (const toml::node& e : *a) read_diagnostic(*e.as_table());
        if (const toml::array* a = root.get_as<toml::array>("output"))
            for (const toml::node& e : *a) read_output(*e.as_table());
        if (const toml::table* c = root.get_as<toml::table>("checkpoint")) read_checkpoint(*c);
        if (const toml::table* c = root.get_as<toml::table>("sponge")) read_sponge(*c);
        if (const toml::array* a = root.get_as<toml::array>("particles"))
            for (const toml::node& e : *a) read_particles(*e.as_table());
    }

    void read_simulation(const toml::table& t) {
        validate(t, "simulation", simulation_keys());
        Options& o = plan.opt;
        const std::vector<double> sh = nums(*t.get("shape"));
        o.shape = {static_cast<std::uint32_t>(sh[0]), static_cast<std::uint32_t>(sh[1]), sh.size() > 2 ? static_cast<std::uint32_t>(sh[2]) : 1u};
        o.lattice = string_or(t, "lattice", o.lattice);
        o.storage = string_or(t, "storage", o.storage);
        o.devices = string_or(t, "devices", o.devices);
        o.wall_mode = string_or(t, "wall_mode", o.wall_mode);
        o.policy = string_or(t, "policy", o.policy);
        o.streaming = string_or(t, "streaming", o.streaming);
        if (const toml::node* n = t.get("health")) o.health = n->value<bool>().value_or(true);
        if (const toml::node* n = t.get("blocks")) {
            const std::vector<double> b = nums(*n);
            o.blocks = {static_cast<std::uint32_t>(b[0]), static_cast<std::uint32_t>(b[1]), static_cast<std::uint32_t>(b[2])};
        }
        if (const toml::node* n = t.get("modules_dir")) o.modules_dir = resolve(str(*n));
        if (const toml::node* n = t.get("steps")) plan.steps = uint(*n);

        if (const toml::table* c = t.get_as<toml::table>("collision")) {
            validate(*c, "simulation.collision", collision_keys());
            const std::string kind = str(*c->get("kind"));
            if (kind != "SRT" && kind != "TRT" && kind != "MRT" && kind != "RR" && kind != "HRR" && kind != "SRT_PROJECTED" && kind != "TRT_PROJECTED" && kind != "CUMULANT") bad_value("simulation.collision.kind", *c->get("kind"), "CORE-7: '" + cut(kind) + "' is none of SRT, TRT, MRT, RR, HRR, SRT_PROJECTED, TRT_PROJECTED, CUMULANT");
            o.collision.kind = kind;
            if (const toml::node* n = c->get("viscosity")) o.collision.viscosity = num(*n);
            if (const toml::node* n = c->get("magic")) o.collision.magic = num(*n);
            if (const toml::node* n = c->get("preset")) o.collision.preset = str(*n);
            if (const toml::node* n = c->get("bulk_viscosity")) o.collision.bulk_viscosity = num(*n);
            if (const toml::node* n = c->get("sigma")) o.collision.sigma = num(*n);
            if (const toml::node* n = c->get("bulk_rate")) o.collision.bulk_rate = num(*n);
        }
        if (const toml::table* u = t.get_as<toml::table>("units")) {
            validate(*u, "simulation.units", units_keys());
            std::array<std::pair<double, double>, 3> p{};
            const char* names[3] = {"length", "velocity", "density"};
            for (int i = 0; i < 3; ++i) {
                const std::vector<double> v = nums(*u->get(names[i]));
                p[static_cast<std::size_t>(i)] = {v[0], v[1]};
            }
            o.units = p;
        }
        if (const toml::array* a = t.get_as<toml::array>("modules"))
            for (const toml::node& e : *a) read_module(*e.as_table());
    }

    static const std::map<std::string, std::vector<std::string>>& module_own_keys() {
        static const std::map<std::string, std::vector<std::string>> own = {{"BodyForce", {"vector"}},
                                                                            {"Subgrid", {"model", "constant"}},
                                                                            {"Thermal", {"alpha", "tau", "beta", "gravity", "T0", "T_ref", "storage"}},
                                                                            {"Particles", {"name", "kernel", "integrator", "coupling", "capacity"}},
                                                                            {"FreeSurface", {"sigma", "mark_epsilon", "velocity_clamp", "curvature", "init_repair"}},
                                                                            {"PhaseField", {"rho_light", "rho_heavy", "nu_light", "nu_heavy", "sigma", "xi", "mobility", "gravity"}}};
        return own;
    }

    void read_module(const toml::table& t) {
        validate(t, "simulation.modules", module_keys());
        const std::string kind = str(*t.get("kind"));
        const auto own = module_own_keys().find(kind);
        if (own == module_own_keys().end()) {
            std::string names;
            for (const auto& [k, v] : module_own_keys()) names += (names.empty() ? "" : ", ") + k;
            bad_value("simulation.modules.kind", *t.get("kind"), "unknown module '" + cut(kind) + "' (" + names + ")");
        }
        std::vector<std::string> universe;
        for (const KeyDef& d : module_keys())
            if (std::string(d.name) != "kind") universe.push_back(d.name);
        restrict_keys(t, "simulation.modules", "module '" + kind + "'", universe, own->second);
        Plan::Module m;
        m.line = line_of(t);
        if (kind == "FreeSurface") {
            if (plan.opt.free_surface) bad_value("simulation.modules.kind", *t.get("kind"), "the module 'FreeSurface' is declared twice");
            turbolbm::FreeSurface f;
            if (const toml::node* n = t.get("sigma")) f.sigma = num(*n);
            if (const toml::node* n = t.get("mark_epsilon")) f.mark_epsilon = num(*n);
            if (const toml::node* n = t.get("velocity_clamp")) f.velocity_clamp = num(*n);
            if (const toml::node* n = t.get("curvature")) f.curvature = n->value<bool>().value_or(false);
            if (const toml::node* n = t.get("init_repair")) {
                f.init_repair = str(*n);
                if (f.init_repair != "demote" && f.init_repair != "promote") bad_value("simulation.modules.init_repair", *n, "'" + cut(f.init_repair) + "' (demote, promote)");
            }
            plan.opt.free_surface = f;
            return;
        }
        if (kind == "PhaseField") {
            if (plan.opt.phase_field) bad_value("simulation.modules.kind", *t.get("kind"), "the module 'PhaseField' is declared twice");
            require_keys(t, "simulation.modules", "module 'PhaseField'", {"rho_light", "rho_heavy", "nu_light", "nu_heavy", "sigma", "xi", "mobility"});
            turbolbm::PhaseField p;
            p.rho_light = num(*t.get("rho_light"));
            p.rho_heavy = num(*t.get("rho_heavy"));
            p.nu_light = num(*t.get("nu_light"));
            p.nu_heavy = num(*t.get("nu_heavy"));
            p.sigma = num(*t.get("sigma"));
            p.xi = num(*t.get("xi"));
            p.mobility = num(*t.get("mobility"));
            if (const toml::node* n = t.get("gravity")) p.gravity = vec3(*n);
            plan.opt.phase_field = p;
            return;
        }
        if (kind == "BodyForce") {
            require_keys(t, "simulation.modules", "module 'BodyForce'", {"vector"});
            m.force = true;
            m.vector = vec3(*t.get("vector"));
        } else if (kind == "Subgrid") {
            m.force = false;
            m.model = string_or(t, "model", "smagorinsky");
            std::string lowered = m.model;
            for (char& c : lowered) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            m.constant = lowered == "wale" ? 0.5 : 0.1;
            if (const toml::node* n = t.get("constant")) m.constant = num(*n);
        } else if (kind == "Thermal") {
            if (plan.have_thermal) fail("module 'Thermal' declared twice (one thermal declaration per simulation)", line_of(t));
            plan.have_thermal = true;
            turbolbm::Thermal th;
            if (const toml::node* n = t.get("alpha")) th.alpha = num(*n);
            if (const toml::node* n = t.get("tau")) th.tau = num(*n);
            if (const toml::node* n = t.get("beta")) th.beta = num(*n);
            if (const toml::node* n = t.get("gravity")) th.gravity = vec3(*n);
            if (const toml::node* n = t.get("T0")) th.T0 = num(*n);
            if (const toml::node* n = t.get("T_ref")) th.T_ref = num(*n);
            if (const toml::node* n = t.get("storage")) th.storage = str(*n);
            plan.opt.thermal = th;
            return;
        } else if (kind == "Particles") {
            if (!plan.opt.particles.empty()) fail("module 'Particles' declared twice (one particle set per simulation)", line_of(t));
            turbolbm::Particles p;
            p.name = string_or(t, "name", p.name);
            p.kernel = string_or(t, "kernel", p.kernel);
            p.integrator = string_or(t, "integrator", p.integrator);
            p.coupling = string_or(t, "coupling", p.coupling);
            if (const toml::node* n = t.get("capacity")) p.capacity = static_cast<std::uint32_t>(uint(*n));
            plan.opt.particles.push_back(p);
            return;
        }
        plan.modules.push_back(std::move(m));
    }

    static std::vector<std::string> arg_names() {
        std::vector<std::string> v;
        for (const KeyDef& d : shape_arg_keys()) v.push_back(d.name);
        return v;
    }

    ShapeSpec read_shape(const toml::table& t, const std::string& path, bool si) const {
        const toml::node& shape_node = *t.get("shape");
        const std::string type = str(shape_node);
        const auto it = std::find_if(shape_defs().begin(), shape_defs().end(), [&](const ShapeDef& d) { return type == d.type; });
        if (it == shape_defs().end()) bad_value(path + ".shape", shape_node, "unknown shape '" + cut(type) + "' (Sphere, Box, Cylinder, Cone, Torus, HalfSpace, Mesh)");
        std::vector<std::string> allowed;
        for (const char* r : it->required) allowed.push_back(r);
        for (const char* o : it->optional) allowed.push_back(o);
        const std::string owner = "shape '" + type + "'";
        std::vector<std::string> universe = arg_names();
        for (const KeyDef& d : mesh_keys()) universe.push_back(d.name);
        restrict_keys(t, path, owner, universe, allowed);
        std::vector<std::string> req;
        for (const char* r : it->required) req.push_back(r);
        require_keys(t, path, owner, req);

        ShapeSpec s;
        s.type = type;
        s.si = si;
        if (type == "Mesh") read_mesh(t, path, s);
        else for (const std::string& a : allowed) {
            const toml::node* n = t.get(a);
            if (!n) {
                if (a == "axis") s.args["axis"] = {2.0};
                continue;
            }
            if (a == "axis") {
                if (const auto* i = n->as_integer()) s.args[a] = {static_cast<double>(i->get())};
                else s.args[a] = {static_cast<double>(std::string("xyz").find(static_cast<char>(std::tolower(static_cast<unsigned char>(str(*n)[0]))))) };
            } else if (n->is_array()) {
                const std::array<double, 3> v = vec3(*n);
                s.args[a] = {v[0], v[1], v[2]};
            } else {
                s.args[a] = {num(*n)};
            }
        }
        if (const toml::node* n = t.get("op")) {
            const std::string op = str(*n);
            if (op != "union" && op != "subtract" && op != "intersect") bad_value(path + ".op", *n, "'" + cut(op) + "' is none of union, subtract, intersect");
            const toml::array* w = t.get_as<toml::array>("with");
            if (op != "union" && (w == nullptr || w->empty()))
                fail("key '" + path + ".op' needs a list '" + path + ".with': put `op = \"" + op + "\"` on the outer shape and the second shape into [[" + path + ".with]]", line_of(*n));
            s.op = op;
        }
        if (const toml::array* w = t.get_as<toml::array>("with"))
            for (const toml::node& e : *w) {
                const toml::table& wt = *e.as_table();
                const std::string wpath = path.substr(0, path.find('.')) + ".with";
                validate(wt, wpath, with_keys(wpath == "geometry.with"));
                s.with.push_back(read_shape(wt, wpath, si));
            }
        return s;
    }

    void read_mesh(const toml::table& t, const std::string& path, ShapeSpec& s) const {
        s.path = sa::path_to_utf8(resolve(str(*t.get("path"))));
        if (const toml::node* n = t.get("repair")) s.repair = n->value<bool>().value_or(false);
        const toml::array* tr = t.get_as<toml::array>("transforms");
        if (tr == nullptr) return;
        const std::string tpath = path + ".transforms";
        const std::vector<std::string> ops = {"scale", "fit", "rotate", "at"};
        std::vector<std::string> universe;
        for (const KeyDef& d : transform_keys()) universe.push_back(d.name);
        for (const toml::node& e : *tr) {
            const toml::table& tt = *e.as_table();
            validate(tt, tpath, transform_keys());
            std::vector<std::string> given;
            for (const std::string& o : ops)
                if (tt.get(o)) given.push_back(o);
            if (given.size() != 1) fail("a table of '" + tpath + "' needs exactly one of scale, fit, rotate, at", line_of(tt));
            const std::string& op = given[0];
            const std::string owner = "transform '" + op + "'";
            restrict_keys(tt, tpath, owner, universe, op == "fit" ? std::vector<std::string>{"fit", "axis"} : op == "rotate" ? std::vector<std::string>{"rotate", "angle"} : std::vector<std::string>{op});
            const toml::node& v = *tt.get(op);
            if (op == "scale") {
                s.transforms.push_back({op, {num(v)}});
            } else if (op == "fit") {
                double axis = 2.0;
                if (const toml::node* a = tt.get("axis")) {
                    if (const auto* i = a->as_integer()) axis = static_cast<double>(i->get());
                    else axis = static_cast<double>(std::string("xyz").find(static_cast<char>(std::tolower(static_cast<unsigned char>(str(*a)[0])))));
                }
                s.transforms.push_back({op, {axis, num(v)}});
            } else if (op == "rotate") {
                require_keys(tt, tpath, owner, {"angle"});
                const std::array<double, 3> ax = vec3(v);
                s.transforms.push_back({op, {ax[0], ax[1], ax[2], num(*tt.get("angle"))}});
            } else {
                const std::array<double, 3> c = vec3(v);
                s.transforms.push_back({op, {c[0], c[1], c[2]}});
            }
        }
    }

    void read_geometry(const toml::table& t) {
        validate(t, "geometry", geometry_keys());
        Plan::Geo g;
        g.line = line_of(t);
        const toml::node* si = t.get("si");
        g.spec = read_shape(t, "geometry", si && si->value<bool>().value_or(false));
        if (const toml::node* n = t.get("kind")) g.kind = str(*n);
        if (const toml::node* n = t.get("velocity")) g.velocity = vec3(*n);
        if (const toml::node* n = t.get("name")) {
            g.name = str(*n);
            for (const Plan::Geo& o : plan.geos)
                if (o.name == g.name) bad_value("geometry.name", *n, "the name '" + cut(g.name) + "' is used by the geometry at line " + std::to_string(o.line));
        }
        if (const toml::node* n = t.get("force")) g.force = n->value<bool>().value_or(false);
        if (const toml::node* n = t.get("temperature")) g.temperature = num(*n);
        if (const toml::node* n = t.get("interpolated")) g.spec.interpolated = n->value<bool>().value_or(false);
        plan.order.push_back({true, plan.geos.size(), g.line});
        plan.geos.push_back(std::move(g));
    }

    void read_fill(const toml::table& t) {
        validate(t, "fill", fill_keys());
        if (const toml::node* op = t.get("op"); op != nullptr) {
            const toml::array* w = t.get_as<toml::array>("with");
            if (w == nullptr || w->empty()) fail("key 'fill.op' needs a list 'fill.with': `op` combines the shapes of `with` with the shape of the entry", line_of(*op));
        }
        Plan::Geo g;
        g.line = line_of(t);
        const toml::node* si = t.get("si");
        g.spec = read_shape(t, "fill", si && si->value<bool>().value_or(false));
        plan.order.push_back({false, plan.fills.size(), g.line, true});
        plan.fills.push_back(std::move(g));
    }

    void read_init(const toml::table& t) {
        validate(t, "init", init_keys());
        Plan::Init i;
        i.line = line_of(t);
        i.field = str(*t.get("field"));
        i.expression = str(*t.get("expression"));
        if (const toml::table* c = t.get_as<toml::table>("constants"))
            for (auto&& [k, v] : *c) i.constants[std::string(k.str())] = num(v);
        if (const toml::node* n = t.get("si")) i.si = n->value<bool>().value_or(false);
        plan.order.push_back({false, plan.inits.size(), i.line});
        plan.inits.push_back(std::move(i));
    }

    void read_boundary(const toml::table& t) {
        validate(t, "boundary", boundary_keys());
        Plan::Face f;
        f.line = line_of(t);
        f.face = str(*t.get("face"));
        static const std::set<std::string> faces = {"x-", "x+", "y-", "y+", "z-", "z+"};
        if (!faces.count(f.face)) bad_value("boundary.face", *t.get("face"), "'" + cut(f.face) + "' is none of x-, x+, y-, y+, z-, z+");
        const toml::node& cn = *t.get("condition");
        const std::string cond = str(cn);
        const std::vector<std::string> universe = {"velocity", "density", "temperature", "sigma", "length", "mach", "tangential_rate"};
        const std::string owner = "condition '" + cond + "'";
        if (cond == "Wall") {
            restrict_keys(t, "boundary", owner, universe, {"temperature"});
        } else if (cond == "Periodic") {
            restrict_keys(t, "boundary", owner, universe, {});
        } else if (cond == "MovingWall" || cond == "VelocityInlet") {
            restrict_keys(t, "boundary", owner, universe, {"velocity", "temperature"});
            require_keys(t, "boundary", owner, {"velocity"});
        } else if (cond == "EquilibriumBoundary") {
            restrict_keys(t, "boundary", owner, universe, {"density", "velocity", "temperature"});
            require_keys(t, "boundary", owner, {"density", "velocity"});
        } else if (cond == "PressureOutlet") {
            if (const toml::node* tn = t.get("temperature")) fail("EXT-38: key 'boundary.temperature' does not apply to condition 'PressureOutlet' (a pressure outlet takes no temperature)", line_of(*tn));
            restrict_keys(t, "boundary", owner, universe, {"density"});
        } else if (cond == "CharacteristicBoundary") {
            restrict_keys(t, "boundary", owner, universe, {"sigma", "length", "mach", "density", "tangential_rate"});
        } else if (cond == "RegularisedInlet") {
            restrict_keys(t, "boundary", owner, universe, {"velocity"});
            require_keys(t, "boundary", owner, {"velocity"});
        } else if (cond == "RegularisedOutlet") {
            restrict_keys(t, "boundary", owner, universe, {"density"});
        } else if (cond == "FreeSlip") {
            restrict_keys(t, "boundary", owner, universe, {});
        } else {
            bad_value("boundary.condition", cn, "unknown condition '" + cut(cond) + "' (Wall, MovingWall, VelocityInlet, EquilibriumBoundary, PressureOutlet, CharacteristicBoundary, RegularisedInlet, RegularisedOutlet, FreeSlip, Periodic)");
        }
        f.cond.kind = cond;
        if (const toml::node* n = t.get("velocity")) f.cond.velocity = vec3(*n);
        if (const toml::node* n = t.get("density")) f.cond.density = num(*n);
        if (const toml::node* n = t.get("temperature")) f.cond.temperature = num(*n);
        if (const toml::node* n = t.get("sigma")) f.cond.sigma = num(*n);
        if (const toml::node* n = t.get("length")) f.cond.length = num(*n);
        if (const toml::node* n = t.get("mach")) f.cond.mach = num(*n);
        if (const toml::node* n = t.get("tangential_rate")) f.cond.tangential_rate = num(*n);
        plan.faces.push_back(std::move(f));
    }

    std::vector<std::array<double, 3>> read_npy(const std::string& name, const toml::node& at) const {
        const fs::path p = resolve(name);
        std::ifstream in(p, std::ios::binary);
        if (!in) bad_value("particles.positions", at, "cannot read the .npy file '" + cut(name) + "'");
        const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto u8 = [&](std::size_t i) { return static_cast<unsigned char>(raw[i]); };
        if (raw.size() < 10 || raw.compare(0, 6, "\x93NUMPY") != 0) bad_value("particles.positions", at, "'" + cut(name) + "' is not a .npy file");
        const unsigned major = u8(6);
        std::size_t hlen = 0, hstart = 0;
        if (major == 1) {
            hlen = u8(8) | (static_cast<std::size_t>(u8(9)) << 8);
            hstart = 10;
        } else if (major == 2 || major == 3) {
            if (raw.size() < 12) bad_value("particles.positions", at, "'" + cut(name) + "' is truncated");
            hlen = u8(8) | (static_cast<std::size_t>(u8(9)) << 8) | (static_cast<std::size_t>(u8(10)) << 16) | (static_cast<std::size_t>(u8(11)) << 24);
            hstart = 12;
        } else {
            bad_value("particles.positions", at, "the .npy format version of '" + cut(name) + "' is not 1, 2 or 3");
        }
        if (raw.size() < hstart + hlen) bad_value("particles.positions", at, "'" + cut(name) + "' is truncated");
        const std::string head = raw.substr(hstart, hlen);
        const bool f8 = head.find("'<f8'") != std::string::npos, f4 = head.find("'<f4'") != std::string::npos;
        if (!f8 && !f4) bad_value("particles.positions", at, "the .npy file '" + cut(name) + "' is not little-endian float32 or float64");
        if (head.find("'fortran_order': False") == std::string::npos) bad_value("particles.positions", at, "the .npy file '" + cut(name) + "' is not in C order");
        const std::size_t sp = head.find("'shape': (");
        std::size_t rows = 0, cols = 0;
        bool shape_ok = sp != std::string::npos;
        if (shape_ok) {
            const char* q = head.c_str() + sp + 10;
            char* end = nullptr;
            rows = static_cast<std::size_t>(std::strtoull(q, &end, 10));
            shape_ok = end != q && *end == ',';
            if (shape_ok) {
                q = end + 1;
                cols = static_cast<std::size_t>(std::strtoull(q, &end, 10));
                shape_ok = end != q && *end == ')';
            }
        }
        if (!shape_ok || (cols != 2 && cols != 3))
            bad_value("particles.positions", at, "the .npy file '" + cut(name) + "' must hold an array of shape (n, 2) or (n, 3)");
        const std::size_t width = f8 ? 8 : 4;
        if (raw.size() != hstart + hlen + rows * cols * width) bad_value("particles.positions", at, "the .npy file '" + cut(name) + "' has " + std::to_string(raw.size() - hstart - hlen) + " data bytes, not " + std::to_string(rows * cols * width));
        std::vector<std::array<double, 3>> pts(rows);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t c = 0; c < cols; ++c) {
                const char* q = raw.data() + hstart + hlen + (i * cols + c) * width;
                double v = 0.0;
                if (f8) std::memcpy(&v, q, 8);
                else {
                    float f = 0.0f;
                    std::memcpy(&f, q, 4);
                    v = static_cast<double>(f);
                }
                if (!std::isfinite(v)) bad_value("particles.positions", at, "the .npy file '" + cut(name) + "' holds a value that is not finite");
                pts[i][c] = v;
            }
        return pts;
    }
    static std::vector<std::array<double, 3>> points(const toml::node& n) {
        std::vector<std::array<double, 3>> v;
        for (const toml::node& e : *n.as_array()) v.push_back(vec3(e));
        return v;
    }

    void read_particles(const toml::table& t) {
        validate(t, "particles", particles_keys());
        Plan::Part p;
        p.line = line_of(t);
        p.set = string_or(t, "set", p.set);
        p.kind = string_or(t, "kind", p.kind);
        const toml::node& pn = *t.get("positions");
        p.positions = pn.is_string() ? read_npy(str(pn), pn) : points(pn);
        if (const toml::node* n = t.get("force")) p.force = points(*n);
        if (const toml::node* n = t.get("si")) p.si = n->value<bool>().value_or(false);
        plan.parts.push_back(std::move(p));
    }

    void read_diagnostic(const toml::table& t) {
        const toml::node* kn = t.get("kind");
        if (kn && kn->is_string()) {
            const std::string kind = str(*kn);
            static const std::map<std::string, std::string> reserved = {{"Probes", "IO-11"}, {"PlaneSample", "IO-11"}, {"Reduce", "IO-10"}, {"RunningStatistics", "IO-12"}};
            const auto r = reserved.find(kind);
            if (r != reserved.end()) fail(r->second + ": diagnostic '" + cut(kind) + "' (key 'diagnostic.kind'): not supported yet", line_of(*kn));
        }
        validate(t, "diagnostic", diagnostic_keys());
        const std::string kind = str(*t.get("kind"));
        if (kind != "BodyForce") bad_value("diagnostic.kind", *t.get("kind"), "unknown diagnostic '" + cut(kind) + "' (BodyForce; Probes, PlaneSample, Reduce and RunningStatistics are not supported yet)");
        require_keys(t, "diagnostic", "diagnostic 'BodyForce'", {"body"});
        Plan::Diag d;
        d.line = line_of(t);
        const toml::node& bn = *t.get("body");
        if (bn.is_string()) {
            const std::string name = str(bn);
            const auto it = std::find_if(plan.geos.begin(), plan.geos.end(), [&](const Plan::Geo& g) { return !g.name.empty() && g.name == name; });
            if (it == plan.geos.end()) bad_value("diagnostic.body", bn, "no geometry is named '" + cut(name) + "'");
            d.geo = static_cast<std::size_t>(it - plan.geos.begin());
        } else {
            const std::uint64_t id = uint(bn);
            if (id < 1 || id > plan.geos.size()) bad_value("diagnostic.body", bn, "body " + std::to_string(id) + " does not exist (the bodies are the geometry entries, numbered from 1 in the order of the file)");
            d.geo = static_cast<std::size_t>(id - 1);
        }
        plan.geos[d.geo].force = true;
        d.name = string_or(t, "name", "force_" + std::to_string(d.geo + 1));
        if (const toml::node* n = t.get("every")) d.every = uint(*n);
        if (const toml::node* n = t.get("flush")) d.flush = static_cast<std::uint32_t>(uint(*n));
        if (const toml::node* n = t.get("start")) d.start = uint(*n);
        plan.diags.push_back(std::move(d));
    }

    void read_output(const toml::table& t) {
        if (const toml::node* kn = t.get("kind"); kn && kn->is_string() && str(*kn) == "Mesh") fail("IO-4: output 'Mesh' (key 'output.kind'): not supported yet", line_of(*kn));
        if (const toml::node* kn = t.get("kind"); kn && kn->is_string() && str(*kn) == "Images") {
            try {
                sa::require_graphics();
            } catch (const Error& e) {
                fail(e.what(), line_of(*kn));
            }
        }
        validate(t, "output", output_keys());
        if (const toml::node* kn = t.get("kind"); kn && str(*kn) != "Fields" && str(*kn) != "ParticlesOutput" && str(*kn) != "Images")
            bad_value("output.kind", *kn, "unknown output '" + cut(str(*kn)) + "' (Fields, ParticlesOutput, Images)");
        const bool particles_out = t.get("kind") && str(*t.get("kind")) == "ParticlesOutput";
        const bool images_out = t.get("kind") && str(*t.get("kind")) == "Images";
        {
            const std::vector<std::string> universe = {"fields", "box", "stride", "format", "formats", "levels", "particles", "attributes", "flush", "name", "size", "mode", "scalar", "iso", "walls", "tracers", "colour_by", "range", "depth",
                                                       "refractive_index", "surface_colour", "wall_colour", "tracer_colour", "terminal_colour", "sky", "cameras", "outline", "slices"};
            if (images_out) {
                restrict_keys(t, "output", "output 'Images'", universe, {"name", "size", "mode", "scalar", "iso", "walls", "tracers", "colour_by", "range", "depth", "refractive_index", "surface_colour", "wall_colour", "tracer_colour",
                                                                          "terminal_colour", "sky", "cameras", "outline", "slices", "format"});
                read_images_output(t);
                return;
            }
            if (particles_out) {
                restrict_keys(t, "output", "output 'ParticlesOutput'", universe, {"particles", "attributes", "flush", "formats", "format"});
                read_particles_output(t);
                return;
            }
            restrict_keys(t, "output", "output 'Fields'", universe, {"fields", "box", "stride", "format", "formats", "levels"});
            require_keys(t, "output", "output 'Fields'", {"fields"});
        }
        Plan::Out o;
        o.line = line_of(t);
        o.path = sa::path_to_utf8(resolve(str(*t.get("path"))));
        for (const toml::node& e : *t.get("fields")->as_array()) o.fields.push_back(str(e));
        o.every = uint(*t.get("every"));
        if (const toml::node* n = t.get("box")) {
            std::array<std::array<std::uint32_t, 3>, 2> b{};
            for (std::size_t c = 0; c < 2; ++c) {
                const std::vector<double> v = nums((*n->as_array())[c]);
                for (std::size_t k = 0; k < 3; ++k) b[c][k] = static_cast<std::uint32_t>(v[k]);
            }
            o.box = b;
        }
        if (const toml::node* n = t.get("stride")) o.stride = static_cast<std::uint32_t>(uint(*n));
        if (t.get("format") && t.get("formats")) fail("'output.format' and 'output.formats' are both given; use one of them", line_of(t));
        const toml::node* fn = t.get("format") ? t.get("format") : t.get("formats");
        if (fn) {
            if (fn->is_string()) o.formats.push_back(str(*fn));
            else
                for (const toml::node& e : *fn->as_array()) o.formats.push_back(str(e));
            for (const std::string& f : o.formats)
                if (f != "vtkhdf" && f != "vtk") bad_value(t.get("format") ? "output.format" : "output.formats", *fn, "unknown format '" + cut(f) + "' (vtkhdf, vtk)");
        } else {
            o.formats = {"vtkhdf"};
        }
        if (const toml::node* n = t.get("levels")) o.levels = str(*n);
        plan.outs.push_back(std::move(o));
    }

    void read_images_output(const toml::table& t) {
        Plan::Img g;
        g.line = line_of(t);
        turbolbm::Images& im = g.decl;
        if (const toml::node* n = t.get("outline"))
            bad_value("output.outline", *n, "the outline of the domain and the blocks is deferred (GFX-33)");
        if (const toml::node* n = t.get("slices"))
            bad_value("output.slices", *n, "slices in a case file are deferred (GFX-33); they are declared from Python (lb.Slice) or C++ (turbolbm::Slice), GFX-34");
        im.path = sa::path_to_utf8(resolve(str(*t.get("path"))));
        im.every = uint(*t.get("every"));
        if (const toml::node* n = t.get("name")) im.name = str(*n);
        if (const toml::node* n = t.get("size")) {
            const std::vector<double> v = nums(*n);
            if (v.size() != 2) bad_value("output.size", *n, "needs 2 integers [width, height]");
            im.size = {static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1])};
        }
        if (const toml::node* n = t.get("mode")) im.mode = str(*n);
        if (const toml::node* n = t.get("scalar")) im.scalar = str(*n);
        if (const toml::node* n = t.get("tracers")) im.tracers = str(*n);
        if (const toml::node* n = t.get("colour_by")) im.colour_by = str(*n);
        if (const toml::node* n = t.get("iso")) im.iso = num(*n);
        if (const toml::node* n = t.get("walls")) im.walls = n->value<bool>().value_or(true);
        if (const toml::node* n = t.get("range")) {
            const std::vector<double> v = nums(*n);
            if (v.size() != 2) bad_value("output.range", *n, "needs 2 numbers [lower, upper]");
            im.range = {v[0], v[1]};
        }
        if (const toml::node* n = t.get("depth")) im.depth = static_cast<std::uint32_t>(std::min<std::uint64_t>(uint(*n), 4294967295ULL));
        if (const toml::node* n = t.get("refractive_index")) im.refractive_index = num(*n);
        const auto colour = [&](const char* key, std::array<double, 3>& out) {
            if (const toml::node* n = t.get(key)) {
                const std::vector<double> v = nums(*n);
                if (v.size() != 3) bad_value(std::string("output.") + key, *n, "needs 3 numbers [r, g, b]");
                out = {v[0], v[1], v[2]};
            }
        };
        colour("surface_colour", im.surface_colour);
        colour("wall_colour", im.wall_colour);
        colour("tracer_colour", im.tracer_colour);
        colour("terminal_colour", im.terminal_colour);
        if (const toml::node* n = t.get("sky")) {
            if (n->is_string()) bad_value("output.sky", *n, "a sky given as an image path is deferred (GFX-33); the procedural sky takes two colours [[r, g, b], [r, g, b]]");
            const toml::array* a = n->as_array();
            bool ok = a != nullptr && a->size() == 2;
            for (std::size_t k = 0; ok && k < 2; ++k) ok = (*a)[k].is_array() && nums_in((*a)[k], {3}, false);
            if (!ok) bad_value("output.sky", *n, "needs two colours [[r, g, b], [r, g, b]] (nadir, zenith)");
            im.sky = {vec3((*a)[0]), vec3((*a)[1])};
        }
        if (const toml::node* n = t.get("format")) {
            if (!n->is_string()) bad_value("output.format", *n, "an image output takes one format name, png or qoi");
            im.format = str(*n);
        }
        const toml::node* cn = t.get("cameras");
        if (cn == nullptr) fail("IO-30: missing required key 'output.cameras' for output 'Images' (one [[output.cameras]] table per camera)", line_of(t));
        std::vector<const toml::table*> tables;
        for (const toml::node& e : *cn->as_array()) {
            const toml::table& c = *e.as_table();
            validate(c, "output.cameras", camera_keys());
            turbolbm::Camera cam;
            cam.name = str(*c.get("name"));
            const auto vec = [&](const char* key, std::array<double, 3>& out) {
                if (const toml::node* n = c.get(key)) {
                    const std::vector<double> v = nums(*n);
                    if (v.size() != 3) bad_value(std::string("output.cameras.") + key, *n, "needs 3 numbers");
                    out = {v[0], v[1], v[2]};
                }
            };
            vec("position", cam.position);
            vec("look_at", cam.look_at);
            vec("up", cam.up);
            if (const toml::node* n = c.get("fov")) cam.fov = num(*n);
            if (const toml::node* n = c.get("near")) cam.near_distance = num(*n);
            im.cameras.push_back(std::move(cam));
            tables.push_back(&c);
        }
        if (const std::optional<sa::ImagesProblem> p = sa::check_images(im)) {
            const toml::node* at = &t;
            if (p->camera < tables.size()) {
                at = tables[p->camera];
                const std::string sub = p->key.substr(p->key.find('.') + 1);
                if (const toml::node* n = tables[p->camera]->get(sub)) at = n;
            } else if (const toml::node* n = t.get(p->key)) {
                at = n;
            }
            bad_value("output." + p->key, *at, p->text);
        }
        plan.imgs.push_back(std::move(g));
    }

    void read_particles_output(const toml::table& t) {
        if (t.get("format") && t.get("formats")) fail("'output.format' and 'output.formats' are both given; use one of them", line_of(t));
        Plan::POut o;
        o.line = line_of(t);
        o.path = sa::path_to_utf8(resolve(str(*t.get("path"))));
        o.every = uint(*t.get("every"));
        o.set = string_or(t, "particles", o.set);
        if (const toml::node* n = t.get("attributes")) {
            o.attributes.clear();
            for (const toml::node& e : *n->as_array()) o.attributes.push_back(str(e));
        }
        if (const toml::node* n = t.get("flush")) o.flush = static_cast<std::uint32_t>(uint(*n));
        if (const toml::node* fn = t.get("format") ? t.get("format") : t.get("formats")) {
            o.formats.clear();
            if (fn->is_string()) o.formats.push_back(str(*fn));
            else
                for (const toml::node& e : *fn->as_array()) o.formats.push_back(str(e));
            for (const std::string& f : o.formats)
                if (f != "vtkhdf" && f != "vtk") bad_value(t.get("format") ? "output.format" : "output.formats", *fn, "unknown format '" + cut(f) + "' (vtkhdf, vtk)");
        }
        plan.pouts.push_back(std::move(o));
    }

    void read_sponge(const toml::table& t) {
        validate(t, "sponge", sponge_keys());
        turbolbm::Sponge sp;
        const toml::node& fn = *t.get("faces");
        if (fn.is_string()) sp.faces = {str(fn)};
        else
            for (const toml::node& e : *fn.as_array()) sp.faces.push_back(str(e));
        sp.thickness = static_cast<std::uint32_t>(uint(*t.get("thickness")));
        if (const toml::node* n = t.get("strength")) sp.strength = num(*n);
        if (const toml::node* n = t.get("density")) sp.density = num(*n);
        if (const toml::node* n = t.get("velocity")) sp.velocity = vec3(*n);
        plan.opt.sponge = sp;
    }

    void read_checkpoint(const toml::table& t) {
        validate(t, "checkpoint", checkpoint_keys());
        Plan::Ckpt c;
        c.line = line_of(t);
        c.path = resolve(str(*t.get("path")));
        c.every = uint(*t.get("every"));
        if (const toml::node* n = t.get("keep")) c.keep = static_cast<std::uint32_t>(uint(*n));
        plan.ckpt = std::move(c);
    }

public:
    template <class F>
    void api(const std::string& what, std::uint32_t line, F&& f) const {
        try {
            f();
        } catch (const Error& e) {
            throw Error(e.kind(), "ARCH-26: " + name_ + ": " + what + " at line " + std::to_string(line) + ": " + e.what());
        }
    }

    Simulation build() const {
        Simulation* made = nullptr;
        std::optional<Simulation> sim;
        api("[simulation]", 1, [&] { sim.emplace(plan.opt); });
        made = &*sim;
        for (const Plan::Module& m : plan.modules)
            api("[[simulation.modules]]", m.line, [&] {
                if (m.force) made->add_body_force(m.vector);
                else made->add_subgrid(m.model, m.constant);
            });
        std::vector<Body> bodies(plan.geos.size());
        for (const Plan::Step& s : plan.order) {
            if (s.fill) {
                const Plan::Geo& g = plan.fills[s.index];
                api("[[fill]]", g.line, [&] { made->fill(g.spec); });
            } else if (s.geometry) {
                const Plan::Geo& g = plan.geos[s.index];
                api("[[geometry]]", g.line, [&] { bodies[s.index] = made->geometry_add(g.spec, g.kind, g.velocity, g.force, g.temperature); });
            } else {
                const Plan::Init& i = plan.inits[s.index];
                api("[[init]]", i.line, [&] { made->init(i.field, i.expression, i.constants, i.si); });
            }
        }
        for (const Plan::Face& f : plan.faces) api("[[boundary]]", f.line, [&] { made->boundary(f.face, f.cond); });
        for (const Plan::Diag& d : plan.diags) api("[[diagnostic]]", d.line, [&] { made->diagnostic_force(d.name, bodies[d.geo], d.every, d.flush, d.start); });
        for (const Plan::Out& o : plan.outs) api("[[output]]", o.line, [&] { made->output_fields(o.path, o.fields, o.every, o.box, o.stride, o.formats, o.levels); });
        for (const Plan::POut& o : plan.pouts) api("[[output]]", o.line, [&] { made->output_particles(o.path, o.set, o.attributes, o.every, o.flush, o.formats); });
        for (const Plan::Img& g : plan.imgs) api("[[output]]", g.line, [&] { made->output_images(g.decl); });
        for (const Plan::Part& p : plan.parts) api("[[particles]]", p.line, [&] { made->particles(p.set).add(p.positions, p.kind, p.force, p.si); });
        if (plan.ckpt) api("[checkpoint]", plan.ckpt->line, [&] { made->checkpoint(plan.ckpt->path, plan.ckpt->every, plan.ckpt->keep); });
        return std::move(*sim);
    }
};

std::vector<std::string> make_schema_keys() {
    std::vector<std::string> v;
    const auto add = [&](const std::string& table, const std::vector<KeyDef>& defs) {
        for (const KeyDef& d : defs) v.push_back(table + "." + d.name);
    };
    add("simulation", simulation_keys());
    add("simulation.collision", collision_keys());
    add("simulation.units", units_keys());
    add("simulation.modules", module_keys());
    add("geometry", geometry_keys());
    add("geometry.with", with_keys(true));
    add("geometry.transforms", transform_keys());
    add("geometry.with.transforms", transform_keys());
    add("fill", fill_keys());
    add("fill.with", with_keys(false));
    add("init", init_keys());
    add("boundary", boundary_keys());
    add("diagnostic", diagnostic_keys());
    add("output", output_keys());
    add("output.cameras", camera_keys());
    add("checkpoint", checkpoint_keys());
    add("sponge", sponge_keys());
    add("particles", particles_keys());
    return v;
}

}

const std::vector<std::string>& schema_keys() {
    static const std::vector<std::string> keys = make_schema_keys();
    return keys;
}

CaseRun read_case(const fs::path& file) {
    Parser p(file);
    p.parse();
    return p.run_info();
}

std::pair<Simulation, CaseRun> load_case(const fs::path& file, const std::string& device) {
    Parser p(file);
    p.parse();
    if (!device.empty()) p.plan.opt.devices = device;
    p.plan.opt.script = p.run_info().case_file;
    CaseRun info = p.run_info();
    Simulation sim = p.build();
    return {std::move(sim), std::move(info)};
}

}
