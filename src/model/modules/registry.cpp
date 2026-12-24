#include "model/modules/registry.hpp"

#include <algorithm>
#include <utility>

#include "base/util.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

namespace {

std::string manifest_path(const Module& m) { return utf8(m.manifest); }

SrcPos module_pos(const Module& m) { return m.pos; }

void check_parameter_reference(const Module& m, const std::string& name, ParamType want, const char* want_text, const std::string& what, const SrcPos& pos) {
    const auto it = std::find_if(m.params.begin(), m.params.end(), [&](const ParamDecl& p) { return p.name == name; });
    if (it == m.params.end())
        throw AssemblyError(ErrorCode::E_MANIFEST, "6.1A", m.name, pos, what + " names the parameter '" + name + "', which module '" + m.name + "' does not declare");
    if (it->type != want)
        throw AssemblyError(ErrorCode::E_MANIFEST, "6.1A", m.name, pos, what + " names the parameter '" + name + "', which is not " + want_text + " (6.1A)");
}

void check_parameter_references(const Module& m) {
    for (const SetDecl& s : m.sets)
        if (const auto* ref = std::get_if<std::string>(&s.reference))
            check_parameter_reference(m, ref->substr(2), ParamType::f32, "an f32 parameter", "population set '" + s.name + "': `reference` '" + *ref + "'", s.pos);
    for (const LagrangianDecl& l : m.lagrangian)
        if (!l.capacity_param.empty())
            check_parameter_reference(m, l.capacity_param, ParamType::i32, "an i32 parameter", "[[lagrangian]] '" + l.name + "': `capacity` 'P." + l.capacity_param + "'", l.pos);
}

}

void ModuleRegistry::load_tree(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(root, ec))
        throw AssemblyError(ErrorCode::E_FILE_MISSING, "6.1", "", SrcPos{utf8(root), 0},
                            "module tree root is not a directory");
    std::vector<fs::path> manifests;
    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec))
        if (it->is_regular_file(ec) && it->path().filename() == "module.toml") manifests.push_back(it->path());
    std::sort(manifests.begin(), manifests.end());
    for (const fs::path& p : manifests) add(parse_manifest(p));
}

void ModuleRegistry::add(Module m) {
    for (const std::string& p : m.provides)
        if (p.rfind("one_step:", 0) == 0)
            throw AssemblyError(ErrorCode::E_MANIFEST, "MEM-24", m.name, m.pos,
                                "provides '" + p + "', but capability names beginning with 'one_step:' are reserved for the framework");
    check_parameter_references(m);
    const auto it = modules_.find(m.name);
    if (it != modules_.end()) {
        const std::string first = manifest_path(it->second), second = manifest_path(m);
        throw AssemblyError(ErrorCode::E_MANIFEST, "6.1", m.name, m.pos.file.empty() ? SrcPos{second, 0} : m.pos,
                            "module name defined twice: first in '" + first + "', again in '" + second + "'");
    }
    std::string name = m.name;
    modules_.emplace(std::move(name), std::move(m));
}

const Module* ModuleRegistry::find(std::string_view name) const {
    const auto it = modules_.find(name);
    return it == modules_.end() ? nullptr : &it->second;
}

std::vector<std::string> ModuleRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(modules_.size());
    for (const auto& kv : modules_) out.push_back(kv.first);
    return out;
}

bool ActiveSet::provides(std::string_view capability) const {
    return capabilities.find(std::string(capability)) != capabilities.end();
}

std::vector<const FragmentDecl*> ActiveSet::fragments(Stage stage) const {
    std::vector<const FragmentDecl*> out;
    for (const Module* m : modules)
        for (const FragmentDecl& f : m->fragments) {
            if (f.stage != stage) continue;
            if (f.when) {
                std::string_view w = *f.when;
                const bool negated = !w.empty() && w.front() == '!';
                if (negated) w.remove_prefix(1);
                if (provides(w) == negated) continue;
            }
            out.push_back(&f);
        }
    return out;
}

bool pass_selected(const ActiveSet& set, const PassDecl& p) {
    if (!p.when) return true;
    std::string_view w = *p.when;
    const bool negated = !w.empty() && w.front() == '!';
    if (negated) w.remove_prefix(1);
    return set.provides(w) != negated;
}

bool writes_prescribed(const ActiveSet& active, const std::string& set) {
    for (const Module* m : active.modules)
        for (const FragmentDecl& f : m->fragments)
            for (const Access& a : f.writes)
                if (a.kind == Access::Kind::local && a.set == set && a.name == "prescribed") return true;
    return false;
}

namespace {

std::string moment_of(const ActiveSet& a, const std::string& set) {
    for (const Module* m : a.modules)
        for (const FragmentDecl& f : m->fragments) {
            if (f.stage != Stage::moments || f.set != set) continue;
            for (const Access& w : f.writes)
                if (w.kind == Access::Kind::local && w.set == set && w.name != "update" && w.name != "pop" && w.name != "feq" && w.name != "omega") return w.name;
        }
    return "";
}

Access field_access(const std::string& name) {
    Access x;
    x.kind = Access::Kind::field;
    x.name = name;
    x.text = name;
    return x;
}

void add_scalar_init_pass(ActiveSet& a, Module& syn, const std::string& set, const Module& stream) {
    const std::string moment = moment_of(a, set);
    if (moment.empty()) return;
    PassDecl p;
    p.name = "init_" + set;
    p.domain = "cells";
    p.generator = "scalar.init";
    p.pos = stream.pos;
    p.reads.push_back(field_access(moment));
    p.reads.push_back(field_access("u"));
    p.writes.push_back(field_access(set));
    for (const Module* m : a.modules)
        for (const BitGroupDecl& g : m->celltypes)
            if (!g.wall_like.empty() || !g.not_updated.empty()) {
                Access c;
                c.kind = Access::Kind::celltype;
                c.part = g.name;
                c.text = "celltype:" + g.name;
                p.reads.push_back(c);
            }
    bool prepared = false;
    for (const Module* m : a.modules)
        for (const PassDecl& q : m->passes)
            if (q.name == "prepare" && pass_selected(a, q)) prepared = true;
    p.before = {prepared ? "prepare" : "init"};
    for (const Access& r : p.reads) {
        if (r.kind == Access::Kind::celltype && r.part.empty()) continue;
        UseDecl u;
        u.field = r.kind == Access::Kind::celltype ? "celltype" : r.name;
        u.part = r.part;
        u.where = "lattice(" + set + ")";
        u.by = {p.name};
        u.pos = stream.pos;
        syn.uses.push_back(std::move(u));
    }
    syn.passes.push_back(std::move(p));
}

bool streamed_by_fragment(const ActiveSet& a, const std::string& set) {
    for (const Module* m : a.modules)
        for (const FragmentDecl& f : m->fragments)
            if (f.stage == Stage::load && f.set == set) return true;
    return false;
}

void add_set_streaming(ActiveSet& a) {
    const auto it = std::find_if(a.modules.begin(), a.modules.end(), [](const Module* m) { return m->generator && m->generator->rfind("streaming.", 0) == 0; });
    if (it == a.modules.end()) return;
    const Module* stream = *it;
    std::vector<std::string> missing;
    for (const Module* m : a.modules)
        for (const SetDecl& s : m->sets)
            if (!a.provides("store:" + s.name) && !a.provides("velocity:" + s.name) && !streamed_by_fragment(a, s.name)) missing.push_back(s.name);
    std::size_t at = static_cast<std::size_t>(it - a.modules.begin());
    for (const std::string& set : missing) {
        auto syn = std::make_unique<Module>();
        syn->name = stream->name + "." + set;
        syn->generator = stream->generator;
        syn->provides = {"load:" + set, "store:" + set};
        syn->dir = stream->dir;
        syn->manifest = stream->manifest;
        syn->pos = stream->pos;
        std::string source;
        for (const std::string& p : stream->provides)
            if (p.rfind("store:", 0) == 0) source = p.substr(6);
        for (const FragmentDecl& f : stream->fragments) {
            if ((f.stage != Stage::load && f.stage != Stage::store) || f.set != source) continue;
            FragmentDecl d = f;
            d.id = stream->name + "/" + (f.stage == Stage::load ? "load." : "store.") + set;
            d.set = set;
            for (auto* list : {&d.reads, &d.writes})
                for (Access& x : *list)
                    if (x.kind == Access::Kind::local && x.set == source) {
                        x.set = set;
                        x.text = set + "." + x.name;
                    }
            syn->fragments.push_back(std::move(d));
        }
        add_scalar_init_pass(a, *syn, set, *stream);
        a.capabilities.insert(syn->name);
        a.capabilities.insert(syn->provides.begin(), syn->provides.end());
        a.synthesised->push_back(std::move(syn));
        a.modules.insert(a.modules.begin() + static_cast<std::ptrdiff_t>(++at), a.synthesised->back().get());
    }
}

ActiveSet resolve_impl(const ModuleRegistry& reg, std::span<const std::string> enabled, bool one_step, std::span<const std::string> faults = {}) {
    ActiveSet a;
    for (const std::string& name : enabled) {
        const Module* m = reg.find(name);
        if (!m)
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", name, SrcPos{},
                                "enabled module '" + name + "' is not in the registry");
        if (std::find(a.modules.begin(), a.modules.end(), m) != a.modules.end())
            throw AssemblyError(ErrorCode::E_MANIFEST, "ARCH-28", name, module_pos(*m),
                                "module '" + name + "' is enabled twice");
        a.modules.push_back(m);
        a.capabilities.insert(m->name);
        a.capabilities.insert(m->provides.begin(), m->provides.end());
        if (one_step)
            for (const SetDecl& s : m->sets) a.capabilities.insert("one_step:" + s.name);
    }
    for (const std::string& f : faults) {
        const std::string cap = "test_fault:" + f;
        bool known = false;
        for (const Module* mp : a.modules) {
            const Module& m = *mp;
            const auto mentions = [&](const std::optional<std::string>& w) { return w && (*w == cap || *w == "!" + cap); };
            for (const FragmentDecl& fr : m.fragments) known = known || mentions(fr.when);
            for (const PassDecl& p : m.passes) known = known || mentions(p.when);
        }
        known = known || f == "refine_g_neq_unscaled";
        known = known || f == "refine_trace_shear_ratio";
        known = known || f == "spread_plain_add";
        if (!known) throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", f, SrcPos{}, "test fault '" + f + "' is not named by any manifest `when`");
        a.capabilities.insert(cap);
    }
    add_set_streaming(a);
    for (const Module* m : a.modules)
        for (const std::string& r : m->requires_)
            if (!a.provides(r))
                throw AssemblyError(ErrorCode::E_REQUIRES, "ARCH-28", m->name, module_pos(*m),
                                    "requires '" + r + "', which is neither an enabled module nor a provided capability");
    for (const Module* m : a.modules)
        for (const std::string& c : m->conflicts)
            for (const Module* other : a.modules) {
                if (other == m) continue;
                const bool hit = other->name == c ||
                                 std::find(other->provides.begin(), other->provides.end(), c) != other->provides.end();
                if (hit)
                    throw AssemblyError(ErrorCode::E_CONFLICT, "ARCH-28", m->name, module_pos(*m),
                                        "conflicts with '" + c + "', which module '" + other->name +
                                            "' is or provides");
            }
    for (const Module* m : a.modules)
        for (std::size_t i = 0; i < m->passes.size(); ++i)
            for (std::size_t j = 0; j < i; ++j)
                if (m->passes[i].name == m->passes[j].name && pass_selected(a, m->passes[i]) && pass_selected(a, m->passes[j]))
                    throw AssemblyError(ErrorCode::E_MANIFEST, "ARCH-12", m->name, module_pos(*m), "pass '" + m->passes[i].name + "' has two rows that are both selected by the capabilities of the model");
    return a;
}

}

ActiveSet resolve(const ModuleRegistry& reg, std::span<const std::string> enabled) { return resolve_impl(reg, enabled, false); }

ActiveSet resolve(const ModuleRegistry& reg, const ModelConfig& cfg) {
    ActiveSet a = resolve_impl(reg, cfg.modules, cfg.wall == WallMode::one_step, cfg.test_faults);
    if (spreading_fast(a, cfg)) a.capabilities.insert("spreading:fast");
    return a;
}

bool spreading_fast(const ActiveSet& active, const ModelConfig& cfg) {
    if (!active.provides("particles")) return false;
    const auto it = cfg.params.find("spreading");
    return it != cfg.params.end() && !it->second.v.empty() && it->second.v[0] == 1.0;
}

}

namespace turbolbm::model {

double resolved_reference(const SetDecl& s, const Module& owner, const ModelConfig& cfg) {
    if (const double* number = std::get_if<double>(&s.reference)) return *number;
    const std::string name = std::get<std::string>(s.reference).substr(2);
    const auto given = cfg.params.find(name);
    if (given != cfg.params.end() && !given->second.v.empty()) return given->second.v[0];
    for (const ParamDecl& p : owner.params)
        if (p.name == name && !p.def.empty()) return p.def[0];
    return 0.0;
}

}
