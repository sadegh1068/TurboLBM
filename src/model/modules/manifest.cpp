#include "model/modules/manifest.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iterator>
#include <set>
#include <utility>

#include "base/util.hpp"

namespace turbolbm::model {

namespace {

namespace fs = std::filesystem;

struct Ctx {
    std::string file;
    std::string module;
    SrcPos pos(uint32_t line) const { return SrcPos{file, line}; }
    [[noreturn]] void fail(uint32_t line, const std::string& detail, ErrorCode code = ErrorCode::E_MANIFEST) const {
        throw AssemblyError(code, "6.1", module, pos(line), detail);
    }
};

uint32_t line_of(const toml::node& n) { return static_cast<uint32_t>(n.source().begin.line); }
uint32_t line_of(const toml::key& k) { return static_cast<uint32_t>(k.source().begin.line); }

uint32_t table_line(const toml::node& n) {
    if (const toml::array* a = n.as_array(); a && !a->empty()) return line_of(*a->get(0));
    return line_of(n);
}

template <class E>
struct NameValue {
    const char* name;
    E value;
};

constexpr NameValue<Stage> kStages[] = {
    {"guard", Stage::guard},       {"load", Stage::load},         {"incoming", Stage::incoming},
    {"moments", Stage::moments},   {"force", Stage::force},       {"velocity", Stage::velocity},
    {"equilibrium", Stage::equilibrium}, {"observe", Stage::observe}, {"relaxation", Stage::relaxation},
    {"collide", Stage::collide},   {"outgoing", Stage::outgoing}, {"store", Stage::store}};
constexpr NameValue<Flavour> kFlavours[] = {
    {"lean", Flavour::lean}, {"writing", Flavour::writing}, {"moments-only", Flavour::moments_only}};
constexpr NameValue<Elem> kElems[] = {{"f32", Elem::f32},   {"f16s", Elem::f16s}, {"f16c", Elem::f16c},
                                      {"f64", Elem::f64},   {"u8", Elem::u8},     {"u16", Elem::u16},
                                      {"u32", Elem::u32},   {"i32", Elem::i32},   {"i64", Elem::i64},
                                      {"u64", Elem::u64}};
constexpr NameValue<PassPhase> kPassPhases[] = {
    {"finalise", PassPhase::finalise}, {"step", PassPhase::step}, {"geometry", PassPhase::geometry}};
constexpr NameValue<Mirror> kMirrors[] = {{"device_only", Mirror::device_only}, {"mirrored", Mirror::mirrored}};
constexpr NameValue<HaloMode> kHaloModes[] = {
    {"none", HaloMode::none}, {"read", HaloMode::read}, {"ddf", HaloMode::ddf}, {"sum", HaloMode::sum}};
constexpr NameValue<HaloShape> kHaloShapes[] = {
    {"faces", HaloShape::faces}, {"faces+edges", HaloShape::faces_edges}, {"full", HaloShape::full}};
constexpr NameValue<Persistence> kPersistence[] = {{"checkpointed", Persistence::checkpointed},
                                                   {"derived", Persistence::derived},
                                                   {"scratch", Persistence::scratch}};
constexpr NameValue<ClassUse> kClassUse[] = {
    {"input", ClassUse::input}, {"output", ClassUse::output}, {"unused", ClassUse::unused}};

const char* stage_name(Stage s) {
    for (const auto& e : kStages)
        if (e.value == s) return e.name;
    return "?";
}

[[noreturn]] void wrong_type(const Ctx& c, uint32_t line, const std::string& key, const char* expected) {
    c.fail(line, "key '" + key + "' must be " + expected);
}

std::string get_string(const Ctx& c, const toml::key& k, const toml::node& v) {
    if (!v.is_string()) wrong_type(c, line_of(k), std::string(k.str()), "a string");
    return v.as_string()->get();
}

bool get_bool(const Ctx& c, const toml::key& k, const toml::node& v) {
    if (!v.is_boolean()) wrong_type(c, line_of(k), std::string(k.str()), "a boolean");
    return v.as_boolean()->get();
}

int64_t get_int(const Ctx& c, const toml::key& k, const toml::node& v) {
    if (!v.is_integer()) wrong_type(c, line_of(k), std::string(k.str()), "an integer");
    return v.as_integer()->get();
}

double number_of(const Ctx& c, const toml::key& k, const toml::node& v) {
    if (const auto* i = v.as_integer()) return static_cast<double>(i->get());
    if (const auto* f = v.as_floating_point()) return f->get();
    wrong_type(c, line_of(k), std::string(k.str()), "a number or an array of numbers");
}

std::vector<std::string> get_strings(const Ctx& c, const toml::key& k, const toml::node& v) {
    const toml::array* a = v.as_array();
    if (!a) wrong_type(c, line_of(k), std::string(k.str()), "an array of strings");
    std::vector<std::string> out;
    for (const toml::node& e : *a) {
        if (!e.is_string()) wrong_type(c, line_of(k), std::string(k.str()), "an array of strings");
        out.push_back(e.as_string()->get());
    }
    return out;
}

template <class E, size_t N>
E lookup(const Ctx& c, const NameValue<E> (&table)[N], const std::string& s, uint32_t line, const char* what) {
    for (const auto& e : table)
        if (s == e.name) return e.value;
    c.fail(line, std::string("unknown ") + what + " '" + s + "'");
}

template <class E, size_t N>
E get_enum(const Ctx& c, const NameValue<E> (&table)[N], const toml::key& k, const toml::node& v, const char* what) {
    return lookup(c, table, get_string(c, k, v), line_of(k), what);
}

template <class F>
void each_table(const Ctx& c, const toml::key& k, const toml::node& v, F&& f) {
    const toml::array* a = v.as_array();
    if (!a) c.fail(line_of(v), "'" + std::string(k.str()) + "' must be an array of tables ([[" + std::string(k.str()) + "]])");
    for (const toml::node& e : *a) {
        const toml::table* t = e.as_table();
        if (!t) c.fail(line_of(e), "'" + std::string(k.str()) + "' must be an array of tables ([[" + std::string(k.str()) + "]])");
        f(*t);
    }
}

Access parse_access(const Ctx& c, const std::string& text, uint32_t line) {
    Access a;
    a.text = text;
    a.pos = c.pos(line);
    if (text.empty()) c.fail(line, "empty access entry");
    if (text == "F") {
        a.kind = Access::Kind::force;
    } else if (text.rfind("P.", 0) == 0) {
        a.kind = Access::Kind::param;
        a.name = text.substr(2);
        if (a.name.empty()) c.fail(line, "access entry '" + text + "' names no parameter");
    } else if (text == "nb" || text.rfind("nb[", 0) == 0) {
        a.kind = Access::Kind::nb;
    } else if (text == "celltype" || text.rfind("celltype:", 0) == 0) {
        a.kind = Access::Kind::celltype;
        if (text.size() > 8) {
            a.part = text.substr(9);
            if (a.part.empty()) c.fail(line, "access entry '" + text + "' has an empty part");
        }
    } else if (text == "celltype_out" || text.rfind("celltype_out:", 0) == 0) {
        a.kind = Access::Kind::celltype_out;
        if (text.size() > 12) {
            a.part = text.substr(13);
            if (a.part.empty()) c.fail(line, "access entry '" + text + "' has an empty part");
        }
    } else if (const size_t dot = text.find('.'); dot != std::string::npos && text.find(':') == std::string::npos) {
        a.kind = Access::Kind::local;
        a.set = text.substr(0, dot);
        a.name = text.substr(dot + 1);
        if (a.set.empty() || a.name.empty()) c.fail(line, "access entry '" + text + "' is not <set>.<name>");
    } else {
        a.kind = Access::Kind::field;
        const size_t colon = text.find(':');
        a.name = text.substr(0, colon);
        if (colon != std::string::npos) a.part = text.substr(colon + 1);
        if (a.name.empty() || (colon != std::string::npos && a.part.empty()))
            c.fail(line, "access entry '" + text + "' is not <field>[:<part>]");
    }
    return a;
}

std::vector<Access> get_accesses(const Ctx& c, const toml::key& k, const toml::node& v) {
    std::vector<Access> out;
    for (const std::string& s : get_strings(c, k, v)) out.push_back(parse_access(c, s, line_of(k)));
    return out;
}

std::string get_when(const Ctx& c, const toml::key& k, const toml::node& v) {
    const std::string s = get_string(c, k, v);
    const std::string_view cap = (!s.empty() && s[0] == '!') ? std::string_view(s).substr(1) : std::string_view(s);
    bool ok = !cap.empty();
    for (const char ch : cap)
        if (std::isspace(static_cast<unsigned char>(ch)) || ch == '!') ok = false;
    if (!ok) c.fail(line_of(k), "bad `when` '" + s + "': expected \"<capability>\" or \"!<capability>\"");
    return s;
}

void load_file(const Ctx& c, Module& m, const std::string& name, uint32_t line) {
    if (m.fragment_text.count(name)) return;
    const fs::path p = m.dir / path_from_utf8(name);
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) c.fail(line, "file '" + name + "' does not exist (looked for " + utf8(p) + ")", ErrorCode::E_FILE_MISSING);
    std::ifstream in(p, std::ios::binary);
    if (!in) c.fail(line, "file '" + name + "' cannot be read", ErrorCode::E_FILE_MISSING);
    m.fragment_text.emplace(name, std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
}

void check_file(const Ctx& c, Module& m, const std::optional<std::string>& file, uint32_t file_line,
                uint32_t table_ln, const char* what, const std::optional<std::string>& pass_generator = std::nullopt,
                const std::string& pass_name = std::string()) {
    if (pass_generator) {
        if (file) c.fail(file_line, "pass '" + pass_name + "' gives `generator` ('" + *pass_generator + "') and `file`; a generated pass has no `file` (6.1A)");
        return;
    }
    if (m.generator) {
        if (file) c.fail(file_line, std::string("a generator module ('") + *m.generator + "') must not give `file` in a " + what);
    } else {
        if (!file)
            c.fail(table_ln, std::string("a module without `generator` must give `file` in every ") + what +
                                 (pass_name.empty() ? std::string() : " ('" + pass_name + "'), or `generator` in a pass"));
        load_file(c, m, *file, file_line);
    }
}

void check_name(const Ctx& c, const std::string& name, uint32_t line, const char* what) {
    if (name.empty() || name.find_first_of(".:") != std::string::npos)
        c.fail(line, std::string(what) + " name '" + name + "' must be non-empty and contain neither '.' nor ':'");
}

[[noreturn]] void unknown_key(const Ctx& c, const toml::key& k, const char* table) {
    c.fail(line_of(k), "unknown key '" + std::string(k.str()) + "' in [" + table + "]");
}

void require(const Ctx& c, bool present, uint32_t table_ln, const char* key, const char* table) {
    if (!present) c.fail(table_ln, std::string("[") + table + "] needs the key '" + key + "'");
}

void parse_module_table(const Ctx& c, const toml::table& t, Module& m, bool& has_name) {
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { m.name = get_string(c, k, v); has_name = true; }
        else if (key == "requires") m.requires_ = get_strings(c, k, v);
        else if (key == "conflicts") m.conflicts = get_strings(c, k, v);
        else if (key == "provides") m.provides = get_strings(c, k, v);
        else if (key == "generator") m.generator = get_string(c, k, v);
        else unknown_key(c, k, "module");
    }
}

bool all_digits(std::string_view s) {
    if (s.empty()) return false;
    for (const char ch : s)
        if (ch < '0' || ch > '9') return false;
    return true;
}

void parse_param_type(const Ctx& c, const std::string& s, uint32_t line, ParamDecl& p) {
    if (s == "f32") { p.type = ParamType::f32; p.len = 1; }
    else if (s == "i32") { p.type = ParamType::i32; p.len = 1; }
    else if (s == "vec3") { p.type = ParamType::vec3; p.len = 3; }
    else if (s.size() > 5 && s.rfind("f32[", 0) == 0 && s.back() == ']' && all_digits(std::string_view(s).substr(4, s.size() - 5))) {
        const unsigned long n = std::stoul(s.substr(4, s.size() - 5));
        if (n == 0 || n > 4096) c.fail(line, "parameter type '" + s + "' has an unsupported length");
        p.type = ParamType::f32_array;
        p.len = static_cast<uint32_t>(n);
    } else {
        c.fail(line, "unknown parameter type '" + s + "'");
    }
}

ParamDecl parse_param(const Ctx& c, const toml::table& t) {
    ParamDecl p;
    p.pos = c.pos(line_of(t));
    bool has_name = false, has_type = false;
    const toml::key* def_key = nullptr;
    const toml::node* def_node = nullptr;
    uint32_t range_open_line = 0, force_line = 0, warn_range_line = 0, warn_req_line = 0, shear_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { p.name = get_string(c, k, v); check_name(c, p.name, line_of(k), "parameter"); has_name = true; }
        else if (key == "type") { parse_param_type(c, get_string(c, k, v), line_of(k), p); has_type = true; }
        else if (key == "default") { def_key = &k; def_node = &v; }
        else if (key == "range") {
            const toml::array* a = v.as_array();
            if (!a || a->size() != 2) wrong_type(c, line_of(k), "range", "an array of two numbers [min, max]");
            std::array<double, 2> r{};
            for (size_t i = 0; i < 2; ++i) {
                const toml::node& e = *a->get(i);
                if (!e.is_number()) wrong_type(c, line_of(k), "range", "an array of two numbers [min, max]");
                r[i] = e.is_integer() ? static_cast<double>(e.as_integer()->get()) : e.as_floating_point()->get();
            }
            if (r[0] > r[1]) c.fail(line_of(k), "range minimum exceeds maximum");
            p.range = r;
        }
        else if (key == "range_open") { p.range_open = get_bool(c, k, v); range_open_line = line_of(k); }
        else if (key == "doc") p.doc = get_string(c, k, v);
        else if (key == "force") { p.force = get_bool(c, k, v); force_line = line_of(k); }
        else if (key == "warn_range") {
            const toml::array* a = v.as_array();
            if (!a || a->size() != 2) wrong_type(c, line_of(k), "warn_range", "an array of two finite numbers [min, max]");
            std::array<double, 2> r{};
            for (size_t i = 0; i < 2; ++i) {
                const toml::node& e = *a->get(i);
                if (!e.is_number()) wrong_type(c, line_of(k), "warn_range", "an array of two finite numbers [min, max]");
                r[i] = e.is_integer() ? static_cast<double>(e.as_integer()->get()) : e.as_floating_point()->get();
                if (!std::isfinite(r[i])) wrong_type(c, line_of(k), "warn_range", "an array of two finite numbers [min, max]");
            }
            if (r[0] > r[1]) c.fail(line_of(k), "warn_range minimum exceeds maximum");
            p.warn_range = r;
            warn_range_line = line_of(k);
        }
        else if (key == "warn_requirement") {
            p.warn_requirement = get_string(c, k, v);
            warn_req_line = line_of(k);
            const std::string& s = p.warn_requirement;
            const size_t dash = s.find('-');
            bool ok = dash != std::string::npos && dash > 0 && all_digits(std::string_view(s).substr(dash + 1));
            for (size_t i = 0; ok && i < dash; ++i) ok = s[i] >= 'A' && s[i] <= 'Z';
            if (!ok) c.fail(line_of(k), "`warn_requirement` '" + s + "' does not match [A-Z]+-[0-9]+");
        }
        else if (key == "shear_rate") { p.shear_rate = get_bool(c, k, v); shear_line = line_of(k); }
        else unknown_key(c, k, "param");
    }
    require(c, has_name, line_of(t), "name", "param");
    require(c, has_type, line_of(t), "type", "param");
    if (p.force && p.type != ParamType::vec3)
        c.fail(force_line, "`force` is only valid on a vec3 parameter (CORE-10), parameter '" + p.name + "'");
    if (p.range_open && !p.range) c.fail(range_open_line, "`range_open` needs `range`");
    if (p.warn_range && p.warn_requirement.empty()) c.fail(warn_range_line, "`warn_range` needs `warn_requirement` (ARCH-29), parameter '" + p.name + "'");
    if (!p.warn_range && warn_req_line != 0) c.fail(warn_req_line, "`warn_requirement` needs `warn_range` (ARCH-29), parameter '" + p.name + "'");
    if (p.warn_range && p.type != ParamType::f32 && p.type != ParamType::i32)
        c.fail(warn_range_line, "`warn_range` is only valid on an f32 or i32 scalar parameter (ARCH-29), parameter '" + p.name + "'");
    if (p.shear_rate && p.type != ParamType::f32) c.fail(shear_line, "`shear_rate` is only valid on an f32 scalar parameter (ARCH-29), parameter '" + p.name + "'");
    if (def_key) {
        const uint32_t dl = line_of(*def_key);
        const bool scalar = p.type == ParamType::f32 || p.type == ParamType::i32;
        if (scalar) {
            if (p.type == ParamType::i32) {
                if (!def_node->is_integer()) wrong_type(c, dl, "default", "an integer");
                p.def.push_back(static_cast<double>(def_node->as_integer()->get()));
            } else {
                p.def.push_back(number_of(c, *def_key, *def_node));
            }
        } else {
            const toml::array* a = def_node->as_array();
            if (!a) wrong_type(c, dl, "default", "an array of numbers");
            if (a->size() != p.len)
                c.fail(dl, "default has " + std::to_string(a->size()) + " entries, the type needs " + std::to_string(p.len));
            for (const toml::node& e : *a) {
                if (!e.is_number()) wrong_type(c, dl, "default", "an array of numbers");
                p.def.push_back(e.is_integer() ? static_cast<double>(e.as_integer()->get()) : e.as_floating_point()->get());
            }
        }
        if (p.range)
            for (const double d : p.def)
                if (range_violation(p, d) != nullptr)
                    c.fail(dl, "default " + std::to_string(d) + " lies outside the range [" + std::to_string((*p.range)[0]) +
                                   ", " + std::to_string((*p.range)[1]) + "]");
    }
    return p;
}

void parse_field_kind(const Ctx& c, const std::string& s, uint32_t line, FieldDecl& f) {
    const size_t open = s.find('(');
    const bool paren = open != std::string::npos && s.back() == ')';
    const std::string head = paren ? s.substr(0, open) : s;
    const std::string arg = paren ? s.substr(open + 1, s.size() - open - 2) : std::string();
    if (head == "scalar" && !paren) { f.kind = FieldKind::scalar; f.components = 1; }
    else if (head == "sparse" && !paren) { f.kind = FieldKind::sparse; f.components = 1; }
    else if (head == "sparse" && paren && all_digits(arg) && std::stoul(arg) >= 1 && std::stoul(arg) <= 27) {
        f.kind = FieldKind::sparse;
        f.components = static_cast<uint32_t>(std::stoul(arg));
    }
    else if (head == "vector" && paren && all_digits(arg) && std::stoul(arg) >= 1 && std::stoul(arg) <= 64) {
        f.kind = FieldKind::vector;
        f.components = static_cast<uint32_t>(std::stoul(arg));
    }
    else if (head == "lagrangian" && paren && !arg.empty())
        c.fail(line, "a [[field]] of kind '" + s + "' is refused: declare the particle set with [[lagrangian]] (6.1A)");
    else if (head == "ddf" && paren && !arg.empty()) {
        f.kind = FieldKind::ddf;
        f.kind_arg = arg;
    }
    else c.fail(line, "unknown field kind '" + s + "'");
}

NeighbourRuleDecl parse_neighbour_rule(const Ctx& c, const toml::key& k, const toml::node& v, bool allow_user = false) {
    const toml::table* t = v.as_table();
    if (!t) wrong_type(c, line_of(k), std::string(k.str()), "an inline table { class = \"..\", near = \"..\", stencil = \"..\" }");
    NeighbourRuleDecl r;
    r.pos = c.pos(line_of(k));
    bool has_class = false, has_near = false, has_stencil = false;
    for (const auto& [ik, iv] : *t) {
        const std::string_view key = ik.str();
        if (key == "class") { r.cls = get_string(c, ik, iv); has_class = true; }
        else if (key == "near") { r.near = get_string(c, ik, iv); has_near = true; }
        else if (key == "stencil") { r.stencil = get_string(c, ik, iv); has_stencil = true; }
        else if (key == "user" && allow_user) r.user = get_bool(c, ik, iv);
        else if (key == "user") c.fail(line_of(ik), "the key 'user' is only valid in `entries` of a sparse field (ARCH-47), not in `" + std::string(k.str()) + "`");
        else c.fail(line_of(ik), "unknown key '" + std::string(key) + "' in the table `" + std::string(k.str()) + "`");
    }
    if (!has_class) c.fail(line_of(k), "the table `" + std::string(k.str()) + "` needs the key 'class'");
    if (has_near != has_stencil) c.fail(line_of(k), "the table `" + std::string(k.str()) + "` needs 'near' and 'stencil' together");
    if (r.user && has_near) c.fail(line_of(k), "a user-written list (`user = true`) has no 'near' and no 'stencil' (ARCH-47)");
    return r;
}

FieldDecl parse_field(const Ctx& c, const toml::table& t) {
    FieldDecl f;
    f.pos = c.pos(line_of(t));
    bool has_name = false, has_elem = false, has_kind = false;
    uint32_t initial_line = 0, entries_line = 0, force_line = 0, per_direction_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { f.name = get_string(c, k, v); check_name(c, f.name, line_of(k), "field"); has_name = true; }
        else if (key == "element") { f.element = get_enum(c, kElems, k, v, "element type"); has_elem = true; }
        else if (key == "kind") { parse_field_kind(c, get_string(c, k, v), line_of(k), f); has_kind = true; }
        else if (key == "mirror") f.mirror = get_enum(c, kMirrors, k, v, "mirror mode");
        else if (key == "halo") f.halo = get_enum(c, kHaloModes, k, v, "halo mode");
        else if (key == "halo_width") {
            const int64_t w = get_int(c, k, v);
            if (w != 1 && w != 2) c.fail(line_of(k), "halo_width must be 1 or 2");
            f.halo_width = static_cast<uint32_t>(w);
        }
        else if (key == "halo_shape") f.halo_shape = get_enum(c, kHaloShapes, k, v, "halo shape");
        else if (key == "persistence") f.persistence = get_enum(c, kPersistence, k, v, "persistence");
        else if (key == "classes") {
            const toml::table* ct = v.as_table();
            if (!ct) wrong_type(c, line_of(k), "classes", "an inline table of class name to \"input\", \"output\" or \"unused\"");
            for (const auto& [ck, cv] : *ct) f.classes[std::string(ck.str())] = get_enum(c, kClassUse, ck, cv, "class use");
        }
        else if (key == "si_exponents") {
            const toml::array* a = v.as_array();
            if (!a || a->size() != 4) wrong_type(c, line_of(k), "si_exponents", "an array of four integers");
            for (size_t i = 0; i < 4; ++i) {
                if (!a->get(i)->is_integer()) wrong_type(c, line_of(k), "si_exponents", "an array of four integers");
                f.si_exponents[i] = static_cast<int32_t>(a->get(i)->as_integer()->get());
            }
        }
        else if (key == "output") f.output = get_bool(c, k, v);
        else if (key == "entries") { f.entries = parse_neighbour_rule(c, k, v, true); entries_line = line_of(k); }
        else if (key == "initial") { f.initial = get_string(c, k, v); initial_line = line_of(k); }
        else if (key == "per_direction") { f.per_direction = get_bool(c, k, v); per_direction_line = line_of(k); }
        else if (key == "force") { f.force = get_bool(c, k, v); force_line = line_of(k); }
        else unknown_key(c, k, "field");
    }
    require(c, has_name, line_of(t), "name", "field");
    require(c, has_elem, line_of(t), "element", "field");
    require(c, has_kind, line_of(t), "kind", "field");
    if (f.element == Elem::u64) c.fail(line_of(t), "field '" + f.name + "' has element u64, which exists for the id attribute of a [[lagrangian]] set only (EXT-48); a [[field]] is f32, f16s, f16c, f64, u8, u16, u32, i32 or i64");
    if (f.force && !(f.element == Elem::f32 && f.kind == FieldKind::vector && f.components == 3))
        c.fail(force_line, "`force` is only valid on an f32 field of kind vector(3) (CORE-10), field '" + f.name + "'");
    if (f.entries && f.entries->user && initial_line != 0) c.fail(initial_line, "`initial` is not valid with a user-written list (`user = true`, ARCH-47), field '" + f.name + "'");
    if (f.kind != FieldKind::sparse) {
        if (f.entries) c.fail(entries_line, "`entries` is only valid on a sparse field");
        if (initial_line != 0) c.fail(initial_line, "`initial` is only valid on a sparse field");
        if (f.per_direction) c.fail(per_direction_line, "`per_direction` is only valid on a sparse field");
    } else {
        if (!f.entries) c.fail(line_of(t), "a sparse field needs the key 'entries'");
        if (f.element != Elem::f32 && f.element != Elem::u32 && f.element != Elem::i32)
            c.fail(line_of(t), "the element of a sparse field is f32, u32 or i32");
    }
    return f;
}

SetReference parse_reference(const Ctx& c, const toml::key& k, const toml::node& v) {
    if (v.is_string()) {
        const std::string& s = v.as_string()->get();
        if (s.size() < 3 || s.rfind("P.", 0) != 0)
            c.fail(line_of(k), "key 'reference' must be a number or \"P.<name>\", the name of an f32 parameter of the module, not '" + s + "'");
        return SetReference(s);
    }
    if (v.is_integer() || v.is_floating_point()) return SetReference(number_of(c, k, v));
    wrong_type(c, line_of(k), "reference", "a number or \"P.<name>\"");
}

SetDecl parse_set(const Ctx& c, const toml::table& t) {
    SetDecl s;
    s.pos = c.pos(line_of(t));
    bool has_name = false, has_lattice = false, has_elem = false;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { s.name = get_string(c, k, v); check_name(c, s.name, line_of(k), "population set"); has_name = true; }
        else if (key == "lattice") { s.lattice = get_string(c, k, v); has_lattice = true; }
        else if (key == "element") { s.elem = get_enum(c, kElems, k, v, "element type"); has_elem = true; }
        else if (key == "reference") s.reference = parse_reference(c, k, v);
        else unknown_key(c, k, "population_set");
    }
    require(c, has_name, line_of(t), "name", "population_set");
    require(c, has_lattice, line_of(t), "lattice", "population_set");
    require(c, has_elem, line_of(t), "element", "population_set");
    return s;
}

BitGroupDecl parse_celltype(const Ctx& c, const toml::table& t) {
    BitGroupDecl b;
    b.pos = c.pos(line_of(t));
    bool has_name = false, has_width = false, has_values = false;
    uint32_t wl_line = 0, nu_line = 0, rule_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { b.name = get_string(c, k, v); check_name(c, b.name, line_of(k), "bit group"); has_name = true; }
        else if (key == "width") {
            const int64_t w = get_int(c, k, v);
            if (w < 1 || w > 32) c.fail(line_of(k), "celltype width must be between 1 and 32");
            b.width = static_cast<uint32_t>(w);
            has_width = true;
        }
        else if (key == "values") {
            b.values = get_strings(c, k, v);
            for (const std::string& n : b.values) check_name(c, n, line_of(k), "value");
            has_values = true;
        }
        else if (key == "wall_like") { b.wall_like = get_strings(c, k, v); wl_line = line_of(k); }
        else if (key == "not_updated") { b.not_updated = get_strings(c, k, v); nu_line = line_of(k); }
        else if (key == "rule") { b.rule = parse_neighbour_rule(c, k, v); rule_line = line_of(k); }
        else unknown_key(c, k, "celltype");
    }
    require(c, has_name, line_of(t), "name", "celltype");
    require(c, has_width, line_of(t), "width", "celltype");
    require(c, has_values, line_of(t), "values", "celltype");
    const auto in_values = [&](const std::string& n) {
        return std::find(b.values.begin(), b.values.end(), n) != b.values.end();
    };
    for (const std::string& n : b.wall_like)
        if (!in_values(n)) c.fail(wl_line, "wall_like names '" + n + "', which is not in `values`");
    for (const std::string& n : b.not_updated)
        if (!in_values(n)) c.fail(nu_line, "not_updated names '" + n + "', which is not in `values`");
    for (const std::string& n : b.wall_like)
        if (std::find(b.not_updated.begin(), b.not_updated.end(), n) == b.not_updated.end())
            c.fail(wl_line, "wall_like name '" + n + "' must also be in not_updated");
    if (b.rule && (b.width != 1 || b.values.size() != 2))
        c.fail(rule_line, "`rule` is only valid on a group of width 1 with two values");
    return b;
}

void parse_fragment(const Ctx& c, const toml::table& t, Module& m) {
    FragmentDecl f;
    f.pos = c.pos(line_of(t));
    bool has_stage = false;
    uint32_t file_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "stage") { f.stage = get_enum(c, kStages, k, v, "stage"); has_stage = true; }
        else if (key == "set") f.set = get_string(c, k, v);
        else if (key == "file") { f.file = get_string(c, k, v); file_line = line_of(k); }
        else if (key == "after") f.after = get_strings(c, k, v);
        else if (key == "before") f.before = get_strings(c, k, v);
        else if (key == "when") f.when = get_when(c, k, v);
        else if (key == "flavours") {
            f.flavours.reset();
            const std::vector<std::string> names = get_strings(c, k, v);
            if (names.empty()) c.fail(line_of(k), "`flavours` must not be empty");
            for (const std::string& s : names)
                f.flavours.set(static_cast<size_t>(lookup(c, kFlavours, s, line_of(k), "flavour")));
        }
        else if (key == "reads") f.reads = get_accesses(c, k, v);
        else if (key == "writes") f.writes = get_accesses(c, k, v);
        else unknown_key(c, k, "fragment");
    }
    require(c, has_stage, line_of(t), "stage", "fragment");
    check_file(c, m, f.file, file_line, line_of(t), "fragment");
    f.id = m.name + "/" + (f.file ? utf8(path_from_utf8(*f.file).stem())
                                  : std::string(stage_name(f.stage)) + (f.set.empty() ? "" : "." + f.set) +
                                        (f.when ? "[" + *f.when + "]" : std::string()));
    m.fragments.push_back(std::move(f));
}

bool parse_small_int(const std::string& s, int32_t& out) {
    const size_t digits = (!s.empty() && s[0] == '-') ? 1 : 0;
    if (s.size() == digits || s.size() - digits > 9 || !all_digits(std::string_view(s).substr(digits))) return false;
    out = static_cast<int32_t>(std::stol(s));
    return true;
}

std::array<int32_t, 2> parse_box(const Ctx& c, uint32_t line, const std::string& text) {
    std::string s;
    for (const char ch : text)
        if (!std::isspace(static_cast<unsigned char>(ch))) s += ch;
    const size_t comma = s.find(',');
    std::array<int32_t, 2> b{};
    const bool shaped = s.rfind("box(", 0) == 0 && s.back() == ')' && comma != std::string::npos && s.find(',', comma + 1) == std::string::npos;
    if (!shaped || !parse_small_int(s.substr(4, comma - 4), b[0]) || !parse_small_int(s.substr(comma + 1, s.size() - comma - 2), b[1]))
        c.fail(line, "[[uses]] where '" + text + "' is malformed: expected box(<lo>,<hi>) with two integers");
    if (b[0] < -2 || b[1] > 2 || b[0] > b[1])
        c.fail(line, "[[uses]] where '" + text + "': the bounds of a box must satisfy -2 <= lo <= hi <= 2");
    return b;
}

UseDecl parse_uses(const Ctx& c, const toml::table& t) {
    UseDecl u;
    bool has_field = false;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "field") { u.field = get_string(c, k, v); has_field = true; }
        else if (key == "part") u.part = get_string(c, k, v);
        else if (key == "where") {
            if (v.is_string()) {
                u.where = v.as_string()->get();
                const bool lattice_form = u.where.size() > 9 && u.where.rfind("lattice(", 0) == 0 && u.where.back() == ')';
                if (u.where.rfind("box", 0) == 0) {
                    u.box = parse_box(c, line_of(k), u.where);
                    u.where = "box";
                } else if (u.where != "own" && u.where != "faces" && u.where != "full" && !lattice_form) {
                    c.fail(line_of(k), "[[uses]] where: unknown stencil '" + u.where + "' (expected own, faces, full, lattice(<set>), box(<lo>,<hi>) or an array of offsets)");
                }
            } else if (const toml::array* a = v.as_array()) {
                u.where = "offsets";
                for (const toml::node& e : *a) {
                    const toml::array* o = e.as_array();
                    if (!o || o->size() != 3) wrong_type(c, line_of(k), "where", "\"own\", \"faces\", \"full\" or an array of [dx,dy,dz]");
                    std::array<int32_t, 3> off{};
                    for (size_t i = 0; i < 3; ++i) {
                        if (!o->get(i)->is_integer()) wrong_type(c, line_of(k), "where", "\"own\", \"faces\", \"full\" or an array of [dx,dy,dz]");
                        off[i] = static_cast<int32_t>(o->get(i)->as_integer()->get());
                    }
                    u.offsets.push_back(off);
                }
            } else {
                wrong_type(c, line_of(k), "where", "\"own\", \"faces\", \"full\" or an array of [dx,dy,dz]");
            }
        }
        else if (key == "classes") u.classes = get_strings(c, k, v);
        else if (key == "by") u.by = get_strings(c, k, v);
        else unknown_key(c, k, "uses");
    }
    require(c, has_field, line_of(t), "field", "uses");
    u.pos = c.pos(line_of(t));
    return u;
}

void parse_pass(const Ctx& c, const toml::table& t, Module& m) {
    PassDecl p;
    p.pos = c.pos(line_of(t));
    bool has_name = false, has_domain = false;
    uint32_t file_line = 0, initialises_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { p.name = get_string(c, k, v); has_name = true; }
        else if (key == "domain") { p.domain = get_string(c, k, v); has_domain = true; }
        else if (key == "file") { p.file = get_string(c, k, v); file_line = line_of(k); }
        else if (key == "generator") {
            p.generator = get_string(c, k, v);
            if (p.generator->empty()) c.fail(line_of(k), "`generator` must not be empty");
            if (file_line == 0) file_line = line_of(k);
        }
        else if (key == "after") p.after = get_strings(c, k, v);
        else if (key == "before") p.before = get_strings(c, k, v);
        else if (key == "reads") p.reads = get_accesses(c, k, v);
        else if (key == "writes") p.writes = get_accesses(c, k, v);
        else if (key == "order_independent") p.order_independent = get_bool(c, k, v);
        else if (key == "write_in_from") p.write_in_from = get_string(c, k, v);
        else if (key == "initialises") { p.initialises = get_strings(c, k, v); initialises_line = line_of(k); }
        else if (key == "when") p.when = get_when(c, k, v);
        else if (key == "phase") {
            p.phases.clear();
            const std::vector<std::string> names = get_strings(c, k, v);
            if (names.empty()) c.fail(line_of(k), "`phase` must not be empty");
            for (const std::string& s : names) {
                const PassPhase ph = lookup(c, kPassPhases, s, line_of(k), "phase");
                if (std::find(p.phases.begin(), p.phases.end(), ph) != p.phases.end())
                    c.fail(line_of(k), "`phase` names '" + s + "' twice");
                p.phases.push_back(ph);
            }
        }
        else unknown_key(c, k, "pass");
    }
    for (const std::string& f : p.initialises) {
        const bool written = std::any_of(p.writes.begin(), p.writes.end(), [&](const Access& a) { return a.kind == Access::Kind::field && a.name == f && a.part.empty(); });
        if (!written) c.fail(initialises_line, "pass '" + p.name + "': `initialises` names '" + f + "', which the pass does not declare under `writes`");
    }
    require(c, has_name, line_of(t), "name", "pass");
    require(c, has_domain, line_of(t), "domain", "pass");
    check_file(c, m, p.file, file_line, line_of(t), "pass", p.generator, p.name);
    m.passes.push_back(std::move(p));
}

void parse_library(const Ctx& c, const toml::table& t, Module& m) {
    LibraryDecl l;
    l.pos = c.pos(line_of(t));
    bool has_file = false;
    uint32_t file_line = 0;
    for (const auto& [k, v] : t) {
        if (k.str() == "file") { l.file = get_string(c, k, v); file_line = line_of(k); has_file = true; }
        else unknown_key(c, k, "library");
    }
    require(c, has_file, line_of(t), "file", "library");
    load_file(c, m, l.file, file_line);
    m.libraries.push_back(std::move(l));
}

void parse_lagrangian(const Ctx& c, const toml::table& t, Module& m) {
    LagrangianDecl d;
    d.pos = c.pos(line_of(t));
    bool has_name = false;
    uint32_t ghost_line = 0;
    for (const auto& [k, v] : t) {
        const std::string_view key = k.str();
        if (key == "name") { d.name = get_string(c, k, v); check_name(c, d.name, line_of(k), "lagrangian set"); has_name = true; }
        else if (key == "attributes") {
            const toml::array* a = v.as_array();
            if (!a) wrong_type(c, line_of(k), "attributes", "an array of inline tables { name, type, components }");
            for (const toml::node& e : *a) {
                const toml::table* at = e.as_table();
                if (!at) wrong_type(c, line_of(k), "attributes", "an array of inline tables { name, type, components }");
                LagrangianDecl::Attr attr;
                bool has_aname = false, has_type = false;
                for (const auto& [ak, av] : *at) {
                    const std::string_view akey = ak.str();
                    if (akey == "name") { attr.name = get_string(c, ak, av); check_name(c, attr.name, line_of(ak), "attribute"); has_aname = true; }
                    else if (akey == "type") {
                        attr.type = get_string(c, ak, av);
                        if (attr.type != "i32" && attr.type != "u32" && attr.type != "u64" && attr.type != "f32" && attr.type != "u8")
                            c.fail(line_of(ak), "attribute '" + attr.name + "' has type '" + attr.type + "'; an attribute type is i32, u32, u64, f32 or u8");
                        has_type = true;
                    }
                    else if (akey == "components") {
                        const int64_t n = get_int(c, ak, av);
                        if (n < 1 || n > 4) c.fail(line_of(ak), "`components` of attribute '" + attr.name + "' must be 1 to 4");
                        attr.components = static_cast<uint32_t>(n);
                    }
                    else c.fail(line_of(ak), "unknown key '" + std::string(akey) + "' in an attribute of [lagrangian] (name, type, components)");
                }
                if (!has_aname) c.fail(line_of(e), "an attribute of [lagrangian] needs the key 'name'");
                if (!has_type) c.fail(line_of(e), "attribute '" + attr.name + "' of [lagrangian] needs the key 'type'");
                for (const LagrangianDecl::Attr& o : d.attributes)
                    if (o.name == attr.name) c.fail(line_of(e), "duplicate attribute '" + attr.name + "' in [lagrangian]");
                d.attributes.push_back(std::move(attr));
            }
        }
        else if (key == "ghost_attributes") { d.ghost_attributes = get_strings(c, k, v); ghost_line = line_of(k); }
        else if (key == "ghost_reach") {
            const int64_t r = get_int(c, k, v);
            if (r != 1 && r != 2) c.fail(line_of(k), "`ghost_reach` must be 1 or 2");
            d.ghost_reach = static_cast<uint32_t>(r);
        }
        else if (key == "capacity") {
            const std::string s = get_string(c, k, v);
            if (s.size() < 3 || s.rfind("P.", 0) != 0)
                c.fail(line_of(k), "`capacity` must be \"P.<name>\", the name of an i32 parameter of the module, not '" + s + "'");
            d.capacity_param = s.substr(2);
        }
        else if (key == "overflow") {
            d.overflow = get_string(c, k, v);
            if (d.overflow != "stop") c.fail(line_of(k), "`overflow` is 'stop' in version 1, not '" + d.overflow + "'");
        }
        else if (key == "persistence") {
            const std::string s = get_string(c, k, v);
            if (s == "checkpointed") d.persistence = Persistence::checkpointed;
            else if (s == "scratch") d.persistence = Persistence::scratch;
            else c.fail(line_of(k), "`persistence` of a [lagrangian] is checkpointed or scratch, not '" + s + "'");
        }
        else unknown_key(c, k, "lagrangian");
    }
    require(c, has_name, line_of(t), "name", "lagrangian");
    for (const std::string& g : d.ghost_attributes)
        if (std::none_of(d.attributes.begin(), d.attributes.end(), [&](const LagrangianDecl::Attr& a) { return a.name == g; }))
            c.fail(ghost_line, "ghost attribute '" + g + "' is not in `attributes` of [lagrangian] '" + d.name + "'");
    m.lagrangian_pos.push_back(d.pos);
    m.lagrangian.push_back(std::move(d));
}

void parse_state(const Ctx& c, const toml::table& t, Module& m) {
    bool has_name = false;
    for (const auto& [k, v] : t) {
        if (k.str() == "name") { m.state.push_back(get_string(c, k, v)); has_name = true; }
        else unknown_key(c, k, "state");
    }
    require(c, has_name, line_of(t), "name", "state");
}

}

const char* elem_name(Elem e) {
    for (const auto& n : kElems)
        if (n.value == e) return n.name;
    return "?";
}

std::optional<Elem> elem_from(std::string_view s) {
    for (const auto& n : kElems)
        if (s == n.name) return n.value;
    return std::nullopt;
}

Module parse_manifest(const fs::path& path) {
    Ctx c;
    c.file = utf8(path);
    {
        std::error_code ec;
        const fs::path abs = fs::absolute(path, ec);
        c.module = utf8((ec ? path : abs).parent_path().filename());
    }
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) c.fail(0, "manifest does not exist", ErrorCode::E_FILE_MISSING);

    std::ifstream in(path, std::ios::binary);
    if (!in) c.fail(0, "manifest cannot be read", ErrorCode::E_FILE_MISSING);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    toml::table root;
    try {
        root = toml::parse(text, c.file);
    } catch (const toml::parse_error& e) {
        c.fail(static_cast<uint32_t>(e.source().begin.line), std::string("TOML syntax error: ") + std::string(e.description()));
    }

    Module m;
    m.dir = path.has_parent_path() ? path.parent_path() : fs::path(".");

    bool has_name = false;
    uint32_t module_line = 1;
    if (const toml::node* mn = root.get("module")) {
        const toml::table* mt = mn->as_table();
        if (!mt) c.fail(line_of(*mn), "'module' must be a table ([module])");
        module_line = line_of(*mt);
        if (const toml::node* n = mt->get("name"); n && n->is_string()) c.module = n->as_string()->get();
        parse_module_table(c, *mt, m, has_name);
        if (has_name) c.module = m.name;
    }

    for (const auto& [k, v] : root) {
        const std::string_view key = k.str();
        if (key == "module") continue;
        if (key == "param") each_table(c, k, v, [&](const toml::table& t) { m.params.push_back(parse_param(c, t)); });
        else if (key == "field") each_table(c, k, v, [&](const toml::table& t) { m.fields.push_back(parse_field(c, t)); });
        else if (key == "population_set") each_table(c, k, v, [&](const toml::table& t) { m.sets.push_back(parse_set(c, t)); });
        else if (key == "celltype") each_table(c, k, v, [&](const toml::table& t) { m.celltypes.push_back(parse_celltype(c, t)); });
        else if (key == "fragment") each_table(c, k, v, [&](const toml::table& t) { parse_fragment(c, t, m); });
        else if (key == "uses") each_table(c, k, v, [&](const toml::table& t) { m.uses.push_back(parse_uses(c, t)); });
        else if (key == "pass") each_table(c, k, v, [&](const toml::table& t) { parse_pass(c, t, m); });
        else if (key == "library") each_table(c, k, v, [&](const toml::table& t) { parse_library(c, t, m); });
        else if (key == "lagrangian") each_table(c, k, v, [&](const toml::table& t) { parse_lagrangian(c, t, m); });
        else if (key == "state") each_table(c, k, v, [&](const toml::table& t) { parse_state(c, t, m); });
        else c.fail(table_line(v), "unknown table or key '" + std::string(key) + "'");
    }

    if (!has_name) c.fail(module_line, "[module] needs the key 'name'");
    if (m.name.empty() || m.name.find(':') != std::string::npos)
        c.fail(module_line, "module name '" + m.name + "' must be non-empty and must not contain ':'");

    const auto unique = [&](const auto& items, auto name_of, const char* what) {
        std::set<std::string> seen;
        for (const auto& it : items)
            if (!seen.insert(name_of(it)).second)
                c.fail(it.pos.line, std::string("duplicate ") + what + " '" + name_of(it) + "'");
    };
    unique(m.params, [](const ParamDecl& x) { return x.name; }, "parameter");
    unique(m.fields, [](const FieldDecl& x) { return x.name; }, "field");
    unique(m.sets, [](const SetDecl& x) { return x.name; }, "population set");
    unique(m.celltypes, [](const BitGroupDecl& x) { return x.name; }, "bit group");
    {
        for (std::size_t i = 0; i < m.passes.size(); ++i)
            for (std::size_t j = 0; j < i; ++j) {
                const PassDecl& a = m.passes[i];
                const PassDecl& b = m.passes[j];
                if (a.name != b.name) continue;
                const bool distinct = a.when && b.when && *a.when != *b.when;
                if (!distinct) c.fail(a.pos.line, "duplicate pass '" + a.name + "'");
            }
    }
    unique(m.lagrangian, [](const LagrangianDecl& x) { return x.name; }, "lagrangian set");
    unique(m.fragments, [](const FragmentDecl& x) { return x.id; }, "fragment id");
    m.manifest = path;
    m.pos = c.pos(module_line);
    return m;
}

}
