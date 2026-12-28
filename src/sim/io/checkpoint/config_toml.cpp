#include "sim/io/checkpoint/config_toml.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include "base/error.hpp"

namespace turbolbm::sim::ckpt {

/* Not stored and not compared: block (stored as the partition), edge_axes and edge_bands (follow from the patch geometry; scale_model_config and MultiLevelEngine set them in every run and restart). */
#if defined(_MSC_VER) || defined(__GLIBCXX__)
#ifdef _MSC_VER
constexpr std::size_t kModelConfigSize = 256;
#else
constexpr std::size_t kModelConfigSize = 352;
#endif
static_assert(sizeof(model::ModelConfig) == kModelConfigSize, "ModelConfig changed: add the new member to to_toml, from_toml, check_same_config and the config_diff of the tests");
#endif

namespace {

using model::Elem;
using model::F16sVariant;
using model::Flavour;
using model::LaunchShape;
using model::WallMode;

[[noreturn]] void refuse(const std::string& message) { throw Error(ErrorKind::InvalidArgument, "IO-19: " + message); }

template <class E, std::size_t N>
using NameTable = std::array<std::pair<E, std::string_view>, N>;

constexpr NameTable<Elem, 10> kElem{{{Elem::f32, "f32"}, {Elem::f16s, "f16s"}, {Elem::f16c, "f16c"}, {Elem::f64, "f64"}, {Elem::u8, "u8"}, {Elem::u16, "u16"}, {Elem::u32, "u32"}, {Elem::i32, "i32"}, {Elem::i64, "i64"}, {Elem::u64, "u64"}}};
constexpr NameTable<WallMode, 2> kWall{{{WallMode::one_step, "one_step"}, {WallMode::implicit, "implicit"}}};
constexpr NameTable<Flavour, 3> kFlavour{{{Flavour::lean, "lean"}, {Flavour::writing, "writing"}, {Flavour::moments_only, "moments_only"}}};
constexpr NameTable<LaunchShape, 2> kShape{{{LaunchShape::linear, "linear"}, {LaunchShape::grid3d, "grid3d"}}};
constexpr NameTable<F16sVariant, 2> kF16s{{{F16sVariant::hardware, "hardware"}, {F16sVariant::software, "software"}}};

template <class E, std::size_t N>
std::string_view name_of(const NameTable<E, N>& table, E e) {
    for (const auto& [value, name] : table)
        if (value == e) return name;
    throw Error(ErrorKind::Internal, "IO-19: an enumerator without a name");
}

template <class E, std::size_t N>
E parse_enum(const NameTable<E, N>& table, const toml::node& n, const std::string& where) {
    const auto s = n.value<std::string>();
    if (!s) refuse(where + " is not a string");
    for (const auto& [value, name] : table)
        if (name == *s) return value;
    refuse(where + " has the unknown name '" + *s + "'");
}

void put_double(std::string& o, double v) {
    if (std::isnan(v)) { o += "nan"; return; }
    if (std::isinf(v)) { o += v < 0 ? "-inf" : "inf"; return; }
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    std::string s(buf, r.ptr);
    if (s.find_first_of(".en") == std::string::npos) s += ".0";
    o += s;
}

void put_strings(std::string& o, const std::vector<std::string>& v) {
    o += '[';
    for (std::size_t i = 0; i < v.size(); ++i) o += (i ? ", " : "") + quote_toml(v[i]);
    o += ']';
}

void expect_keys(const toml::table& t, std::initializer_list<std::string_view> keys, const std::string& where) {
    for (const std::string_view k : keys)
        if (!t.contains(k)) refuse(where + " misses the key '" + std::string(k) + "'");
    for (const auto& kv : t) {
        bool known = false;
        for (const std::string_view k : keys) known = known || k == kv.first.str();
        if (!known) refuse(where + " has the unknown key '" + std::string(kv.first.str()) + "'");
    }
}

const toml::table& table_of(const toml::node& n, const std::string& where) {
    const toml::table* t = n.as_table();
    if (t == nullptr) refuse(where + " is not a table");
    return *t;
}

const toml::array& array_of(const toml::node& n, const std::string& where) {
    const toml::array* a = n.as_array();
    if (a == nullptr) refuse(where + " is not an array");
    return *a;
}

std::string string_of(const toml::node& n, const std::string& where) {
    const auto s = n.value<std::string>();
    if (!s) refuse(where + " is not a string");
    return *s;
}

std::vector<std::string> strings_of(const toml::node& n, const std::string& where) {
    std::vector<std::string> v;
    for (const toml::node& e : array_of(n, where)) v.push_back(string_of(e, where + " entry"));
    return v;
}

double double_of(const toml::node& n, const std::string& where) {
    if (n.is_floating_point()) return *n.value<double>();
    if (n.is_integer()) return static_cast<double>(*n.value<std::int64_t>());
    refuse(where + " is not a number");
}

bool bool_of(const toml::node& n, const std::string& where) {
    const auto b = n.value<bool>();
    if (!b) refuse(where + " is not a boolean");
    return *b;
}

}

std::string quote_toml(std::string_view s) {
    std::string o = "\"";
    for (const char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
                    static constexpr char hex[] = "0123456789abcdef";
                    o += "\\u00";
                    o += hex[(c >> 4) & 15];
                    o += hex[c & 15];
                } else {
                    o += c;
                }
        }
    }
    return o + '"';
}

std::string to_toml(const model::ModelConfig& c) {
    std::string o;
    o += "modules = ";
    put_strings(o, c.modules);
    o += "\nstorage = {";
    bool first = true;
    for (const auto& [set, elem] : c.storage) {
        o += (first ? " " : ", ") + quote_toml(set) + " = " + quote_toml(name_of(kElem, elem));
        first = false;
    }
    o += first ? "}" : " }";
    o += "\nstreaming = {";
    first = true;
    for (const auto& [set, gen] : c.streaming) {
        o += (first ? " " : ", ") + quote_toml(set) + " = " + quote_toml(gen);
        first = false;
    }
    o += first ? "}" : " }";
    o += "\nwall = " + quote_toml(name_of(kWall, c.wall));
    o += "\ninstances = [";
    for (std::size_t i = 0; i < c.instances.size(); ++i) {
        o += (i ? ", " : " ") + std::string("{ name = ") + quote_toml(c.instances[i].name) + ", sets = ";
        put_strings(o, c.instances[i].sets);
        o += " }";
    }
    o += c.instances.empty() ? "]" : " ]";
    o += "\nflavours = [";
    for (std::size_t i = 0; i < c.flavours.size(); ++i) o += (i ? ", " : "") + quote_toml(name_of(kFlavour, c.flavours[i]));
    o += "]\nderived_outputs = ";
    put_strings(o, c.derived_outputs);
    o += "\nshape = " + quote_toml(name_of(kShape, c.shape));
    o += "\nf16s = " + quote_toml(name_of(kF16s, c.f16s));
    o += std::string("\ndeterministic = ") + (c.deterministic ? "true" : "false");
    if (c.stochastic_rounding) o += "\nstochastic_rounding = true";
    o += "\nparams = {";
    first = true;
    for (const auto& [name, p] : c.params) {
        o += (first ? " " : ", ") + quote_toml(name) + " = { values = [";
        for (std::size_t i = 0; i < p.v.size(); ++i) {
            if (i) o += ", ";
            put_double(o, p.v[i]);
        }
        o += std::string("], fold = ") + (p.fold ? "true" : "false") + " }";
        first = false;
    }
    o += first ? "}\n" : " }\n";
    return o;
}

model::ModelConfig from_toml_table(const toml::table& t) {
    model::ModelConfig c;
    toml::table keys = t;
    if (const toml::node* n = t.get("stochastic_rounding")) c.stochastic_rounding = bool_of(*n, "model.stochastic_rounding");
    keys.erase("stochastic_rounding");
    expect_keys(keys, {"modules", "storage", "streaming", "wall", "instances", "flavours", "derived_outputs", "shape", "f16s", "deterministic", "params"}, "[model]");
    c.modules = strings_of(*t.get("modules"), "model.modules");
    for (const auto& [k, v] : table_of(*t.get("storage"), "model.storage")) c.storage[std::string(k.str())] = parse_enum(kElem, v, "model.storage." + std::string(k.str()));
    for (const auto& [k, v] : table_of(*t.get("streaming"), "model.streaming")) c.streaming[std::string(k.str())] = string_of(v, "model.streaming." + std::string(k.str()));
    c.wall = parse_enum(kWall, *t.get("wall"), "model.wall");
    for (const toml::node& n : array_of(*t.get("instances"), "model.instances")) {
        const toml::table& e = table_of(n, "model.instances entry");
        expect_keys(e, {"name", "sets"}, "model.instances entry");
        c.instances.push_back({string_of(*e.get("name"), "model.instances name"), strings_of(*e.get("sets"), "model.instances sets")});
    }
    for (const toml::node& n : array_of(*t.get("flavours"), "model.flavours")) c.flavours.push_back(parse_enum(kFlavour, n, "model.flavours entry"));
    c.derived_outputs = strings_of(*t.get("derived_outputs"), "model.derived_outputs");
    c.shape = parse_enum(kShape, *t.get("shape"), "model.shape");
    c.f16s = parse_enum(kF16s, *t.get("f16s"), "model.f16s");
    c.deterministic = bool_of(*t.get("deterministic"), "model.deterministic");
    for (const auto& [k, v] : table_of(*t.get("params"), "model.params")) {
        const std::string where = "model.params." + std::string(k.str());
        const toml::table& e = table_of(v, where);
        expect_keys(e, {"values", "fold"}, where);
        model::ParamValue p;
        for (const toml::node& n : array_of(*e.get("values"), where + ".values")) p.v.push_back(double_of(n, where + ".values entry"));
        p.fold = bool_of(*e.get("fold"), where + ".fold");
        c.params[std::string(k.str())] = std::move(p);
    }
    return c;
}

model::ModelConfig from_toml(std::string_view text) {
    toml::table t;
    try {
        t = toml::parse(text);
    } catch (const toml::parse_error& e) {
        refuse("the [model] table is not valid TOML: " + std::string(e.description()));
    }
    return from_toml_table(t);
}

}
