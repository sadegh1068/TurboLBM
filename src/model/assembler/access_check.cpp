#include <algorithm>
#include <cctype>
#include <functional>
#include <set>

#include "base/util.hpp"
#include "model/assembler/access.hpp"
#include "model/assembler/access_util.hpp"
#include "model/assembler/lexer.hpp"
#include "model/assembler/module_pass.hpp"
#include "model/assembler/stage.hpp"
#include "model/program/prepare.hpp"

namespace turbolbm::model {

namespace {

constexpr const char* kReq = "ARCH-42";

std::string occ_text(const Occurrence& o) {
    switch (o.kind) {
        case Access::Kind::local: return o.set + "." + o.name;
        case Access::Kind::force: return "F";
        case Access::Kind::param: return "P." + o.name;
        case Access::Kind::nb: return "nb";
        case Access::Kind::celltype: return o.part.empty() ? "celltype" : "celltype:" + o.part;
        case Access::Kind::celltype_out: return o.part.empty() ? "celltype_out" : "celltype_out:" + o.part;
        case Access::Kind::field: return o.part.empty() ? o.name : o.name + ":" + o.part;
    }
    return o.name;
}

bool covers(const Access& a, const Occurrence& o) {
    if (a.kind != o.kind) return false;
    switch (o.kind) {
        case Access::Kind::local: return a.set == o.set && a.name == o.name;
        case Access::Kind::param: return a.name == o.name;
        case Access::Kind::force:
        case Access::Kind::nb: return true;
        case Access::Kind::celltype_out:
        case Access::Kind::celltype: return a.part.empty() || a.part == o.part;
        case Access::Kind::field: return a.name == o.name && (a.part.empty() || a.part == o.part);
    }
    return false;
}

bool listed(const std::vector<Access>& v, const Occurrence& o) {
    return std::any_of(v.begin(), v.end(), [&](const Access& a) { return covers(a, o); });
}

std::string file_label(const Module& m, const std::string& file) {
    if (m.dir.empty()) return file;
    return generic_utf8(m.dir / path_from_utf8(file));
}

std::string pos_text(const SrcPos& p) { return p.file + ":" + std::to_string(p.line); }

[[noreturn]] void err(ErrorCode code, const char* req, const std::string& module, const SrcPos& pos, const std::string& detail) {
    throw AssemblyError(code, req, module, pos, detail);
}

struct Subject {
    std::string where;
    const std::vector<Access>& reads;
    const std::vector<Access>& writes;
    std::function<bool(const UseDecl&)> names;
    bool pass = false;
    bool load_out_admitted = false;
};

bool has_neighbour_use(const ProgramPlan& plan, const Module& m, const Subject& d, const Occurrence& o) {
    const std::string field = o.kind == Access::Kind::celltype ? "celltype" : o.name;
    for (const UseDecl& u : m.uses) {
        if (u.field != field || !(u.part.empty() || u.part == o.part)) continue;
        if (!d.names(u)) continue;
        if (parse_stencil(u, plan, m.name).neighbours) return true;
    }
    return false;
}

std::uint32_t own_cell_violation(const std::string& s) {
    const auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    const auto blank = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    for (std::size_t p = s.find('n'); p != std::string::npos; p = s.find('n', p + 1)) {
        const std::size_t end = p + 1;
        if (p > 0 && (ident(s[p - 1]) || s[p - 1] == '.' || (s[p - 1] == '>' && p > 1 && s[p - 2] == '-'))) continue;
        if (end < s.size() && ident(s[end])) continue;
        const std::uint32_t line = 1 + static_cast<std::uint32_t>(std::count(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(p), '\n'));
        std::size_t b = p;
        while (b > 0 && blank(s[b - 1])) --b;
        if (b >= 2 && ((s[b - 1] == '+' && s[b - 2] == '+') || (s[b - 1] == '-' && s[b - 2] == '-'))) return line;
        if (b > 0 && ident(s[b - 1])) {
            std::size_t w = b;
            while (w > 0 && ident(s[w - 1])) --w;
            const std::string word = s.substr(w, b - w);
            if (word != "return" && word != "else" && word != "case" && word != "sizeof" && word != "do" && word != "goto") return line;
        }
        std::size_t a = end;
        while (a < s.size() && blank(s[a])) ++a;
        if (a >= s.size()) continue;
        const std::string two = s.substr(a, 2), three = s.substr(a, 3);
        if (two == "++" || two == "--" || three == "<<=" || three == ">>=") return line;
        if (s[a] == '=' && two != "==") return line;
        if (two.size() == 2 && two[1] == '=' && std::string("+-*/%&|^").find(two[0]) != std::string::npos) return line;
    }
    return 0;
}

bool entry_identifier(const std::string& s, const std::string& e, const std::string& F) {
    const auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    const auto blank = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
    int finds = 0;
    for (std::size_t p = s.find(e); p != std::string::npos; p = s.find(e, p + 1)) {
        const std::size_t end = p + e.size();
        if (p > 0 && (ident(s[p - 1]) || s[p - 1] == '.' || (s[p - 1] == '>' && p > 1 && s[p - 2] == '-'))) continue;
        if (end < s.size() && ident(s[end])) continue;
        std::size_t b = p;
        while (b > 0 && blank(s[b - 1])) --b;
        if (b >= 2 && ((s[b - 1] == '+' && s[b - 2] == '+') || (s[b - 1] == '-' && s[b - 2] == '-'))) return false;
        if (b >= 1 && s[b - 1] == '&') {
            std::size_t q = b - 1;
            while (q > 0 && blank(s[q - 1])) --q;
            if (q == 0 || !(ident(s[q - 1]) || s[q - 1] == ')' || s[q - 1] == ']' || s[q - 1] == '&')) return false;
        }
        std::size_t a = end;
        while (a < s.size() && blank(s[a])) ++a;
        if (a >= s.size()) continue;
        const std::string two = s.substr(a, 2), three = s.substr(a, 3);
        if (two == "++" || two == "--") return false;
        if (s[a] != '=' || two == "==") {
            const bool compound = (two.size() == 2 && two[1] == '=' && std::string("+-*/%&|^").find(two[0]) != std::string::npos) || three == "<<=" || three == ">>=";
            if (compound) return false;
            continue;
        }
        std::string rhs;
        int depth = 0;
        for (std::size_t i = a + 1; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '(' || c == '[' || c == '{') ++depth;
            else if (c == ')' || c == ']' || c == '}') {
                if (--depth < 0) break;
            } else if ((c == ';' || c == ',') && depth == 0) break;
            if (!blank(c)) rhs += c;
        }
        if (rhs == "sparse_find(" + F + ",n)") {
            ++finds;
            continue;
        }
        if (rhs != "-1") return false;
    }
    return finds > 0;
}

void check_text(const ProgramPlan& plan, const Module& m, const Subject& d, const std::string& text, const std::string& file,
                bool generated, const std::set<std::string>& sets) {
    LexedAccess lx = lex_access(text, sets, !generated, d.pass, false, d.load_out_admitted);
    const std::string& where = d.where;
    if (d.pass)
        for (Occurrence& o : lx.occurrences)
            if (o.kind == Access::Kind::celltype_out) o.kind = Access::Kind::celltype;

    const auto sparse_field = [&](const Occurrence& o) {
        const FieldSpec* fs = o.kind == Access::Kind::field ? plan.registry.fields.find(o.name) : nullptr;
        return fs != nullptr && fs->kind == FieldKind::sparse;
    };
    const std::string stripped = strip_comments_and_strings(text);
    const auto one_identifier = [](const std::string& s) {
        return !s.empty() && (std::isalpha(static_cast<unsigned char>(s[0])) != 0 || s[0] == '_') &&
               std::all_of(s.begin(), s.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; });
    };
    const auto own_entry = [&](const Occurrence& o) { return !o.lookup && sparse_field(o) && one_identifier(o.cell) && o.cell != "n" && entry_identifier(stripped, o.cell, o.name); };

    struct Violation { std::string requirement, detail; std::uint32_t line = 0; };
    std::vector<Violation> forms;
    for (const FormViolation& v : lx.form) forms.push_back({kReq, v.detail, v.line});
    if (!generated)
        if (const std::uint32_t line = own_cell_violation(stripped); line != 0)
            forms.push_back({"ARCH-21", "a fragment may not declare an identifier n or assign to n: n is its own cell [ARCH-21]", line});
    for (const Occurrence& o : lx.occurrences) {
        if (o.cell.empty()) continue;
        if (o.lookup) {
            if (!sparse_field(o))
                forms.push_back({"ARCH-47", "sparse_find of '" + o.name + "', which is not a sparse field [ARCH-47]", o.line});
        } else if (sparse_field(o)) {
            if (!own_entry(o))
                forms.push_back({"ARCH-47", "access to the entries of sparse field '" + o.name + "' at cell '" + o.cell +
                                                "': the entry must be one identifier other than n, assigned only sparse_find(" + o.name + ", n) or an integer literal [ARCH-47]", o.line});
        } else if (o.write && o.cell != "n") {
            forms.push_back({"ARCH-21", "FIELD_WRITE at cell '" + o.cell + "': a fragment writes only its own cell n [ARCH-21]", o.line});
        }
    }
    std::stable_sort(forms.begin(), forms.end(), [](const Violation& a, const Violation& b) { return a.line < b.line; });
    for (const Violation& v : forms) err(ErrorCode::E_ACCESS_FORM, v.requirement.c_str(), m.name, SrcPos{file, v.line}, where + ": " + v.detail);
    for (const Occurrence& o : lx.occurrences) {
        const std::string name = occ_text(o);
        const bool in_r = listed(d.reads, o), in_w = listed(d.writes, o);
        if (o.write) {
            if (!in_w) {
                if (in_r)
                    err(ErrorCode::E_ACCESS_READONLY, kReq, m.name, SrcPos{file, o.line},
                        where + ": '" + name + "' is written but declared only under reads");
                err(ErrorCode::E_ACCESS_UNDECLARED, kReq, m.name, SrcPos{file, o.line}, where + ": '" + name + "' is written (write) but not declared under writes");
            }
        } else if (!in_r && !in_w) {
            err(ErrorCode::E_ACCESS_UNDECLARED, kReq, m.name, SrcPos{file, o.line}, where + ": '" + name + "' is read (read) but not declared under reads or writes");
        }
        if (!o.write && !o.cell.empty() && o.cell != "n" && !own_entry(o) && !has_neighbour_use(plan, m, d, o))
            err(ErrorCode::E_ACCESS_UNDECLARED, kReq, m.name, SrcPos{file, o.line},
                where + ": '" + name + "' is read (read) at cell '" + o.cell + "' but no [[uses]] entry with a neighbour stencil names this fragment");
    }
    if (generated) return;
    for (const auto* list : {&d.reads, &d.writes})
        for (const Access& a : *list) {
            const bool must_write = d.pass && list == &d.writes;
            const bool used = std::any_of(lx.occurrences.begin(), lx.occurrences.end(), [&](const Occurrence& o) { return covers(a, o) && (!must_write || o.write); });
            if (!used)
                err(ErrorCode::E_ACCESS_UNUSED, kReq, m.name, a.pos,
                    where + ": '" + a.text + "' is declared under " + (list == &d.reads ? "reads" : "writes") + " but does not occur in " + file);
        }
}

void check_stream_contract(const Module& m, const FragmentDecl& d) {
    const bool load = d.stage == Stage::load;
    const std::string pop = d.set + ".pop";
    const std::string what = std::string("fragment '") + d.id + "' (stage " + stage_label(d.stage) + ", generated): its declaration must be the contract, " +
                             (load ? "reads nothing and writes exactly '" + pop + "'" : "reads exactly '" + pop + "' and writes nothing");
    const auto is_pop = [&](const Access& a) { return a.kind == Access::Kind::local && a.set == d.set && a.name == "pop"; };
    const auto check = [&](const std::vector<Access>& must_be_pop, const std::vector<Access>& must_be_empty, const char* pop_key, const char* empty_key) {
        for (const Access& a : must_be_empty)
            err(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, a.pos, what + "; it declares '" + a.text + "' under " + empty_key);
        for (const Access& a : must_be_pop)
            if (!is_pop(a)) err(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, a.pos, what + "; it declares '" + a.text + "' under " + pop_key);
        if (must_be_pop.empty()) err(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, d.pos, what + "; it does not declare '" + pop + "' under " + pop_key);
        if (must_be_pop.size() > 1) err(ErrorCode::E_STAGE_EXCLUSIVE, "ARCH-12", m.name, must_be_pop[1].pos, what + "; it declares '" + must_be_pop[1].text + "' twice under " + pop_key);
    };
    if (load) check(d.writes, d.reads, "writes", "reads");
    else check(d.reads, d.writes, "reads", "writes");
}

std::string group_or_component_known(const ModuleRegistry& reg, const ProgramPlan& plan, const FieldSpec& f, const std::string& part) {
    if (f.name == "celltype") {
        if (plan.registry.celltypes.find(part) != nullptr) return "";
        for (const std::string& mn : reg.names())
            if (const Module* m = reg.find(mn))
                for (const BitGroupDecl& g : m->celltypes)
                    if (g.name == part) return "";
    }
    if (!part.empty() && std::all_of(part.begin(), part.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }) &&
        part.size() < 6 && std::stoul(part) < f.components)
        return "";
    return "part '" + part + "' of field '" + f.name + "' is neither a bit group known to the module registry nor a component below " + std::to_string(f.components);
}

void check_use(const ModuleRegistry& reg, const ProgramPlan& plan, const Module& m, const UseDecl& u, const std::set<const FragmentDecl*>& placed) {
    const FieldSpec* f = plan.registry.fields.find(u.field);
    if (f == nullptr) err(ErrorCode::E_UNKNOWN_NAME, kReq, m.name, u.pos, "[[uses]] names field '" + u.field + "', which is not in the field registry");
    if (!u.part.empty()) {
        const std::string bad = group_or_component_known(reg, plan, *f, u.part);
        if (!bad.empty()) err(ErrorCode::E_UNKNOWN_NAME, kReq, m.name, u.pos, "[[uses]] " + bad);
    }
    (void)parse_stencil(u, plan, m.name);
    const ClassScope scope{reg, plan.registry.celltypes, plan.registry.kinds};
    for (const std::string& c : u.classes) (void)parse_class(c, scope, m.name, u.pos);

    const auto reads_field = [&](const std::vector<Access>& r, const std::vector<Access>& w) {
        return std::any_of(r.begin(), r.end(), [&](const Access& a) { return entry_covers(a, u); }) ||
               std::any_of(w.begin(), w.end(), [&](const Access& a) { return entry_covers(a, u); });
    };
    const std::string what = "[[uses]] of '" + u.field + (u.part.empty() ? "" : ":" + u.part) + "'";
    if (!u.by.empty()) {
        for (const std::string& b : u.by) {
            bool found = false;
            for (const FragmentDecl& d : m.fragments) {
                if (!by_names_fragment(b, d)) continue;
                found = true;
                if (placed.count(&d) != 0 && !reads_field(d.reads, d.writes))
                    err(ErrorCode::E_ACCESS_UNDECLARED, kReq, m.name, u.pos, what + " is bound by '" + b + "', which does not read it");
            }
            for (const PassDecl& p : m.passes) {
                if (b != p.name && b != m.name + "/" + p.name) continue;
                found = true;
                if (!pass_selected(plan.active, p)) continue;
                if (!reads_field(p.reads, p.writes))
                    err(ErrorCode::E_ACCESS_UNDECLARED, kReq, m.name, u.pos, what + " is bound by '" + b + "', which does not read it");
            }
            if (!found)
                err(ErrorCode::E_UNKNOWN_NAME, kReq, m.name, u.pos, what + ": by names '" + b + "', which is no fragment or pass of module '" + m.name + "'");
        }
        return;
    }
    const bool any = std::any_of(m.fragments.begin(), m.fragments.end(), [&](const FragmentDecl& d) { return reads_field(d.reads, d.writes); }) ||
                     std::any_of(m.passes.begin(), m.passes.end(), [&](const PassDecl& p) { return pass_selected(plan.active, p) && reads_field(p.reads, p.writes); });
    if (!any) err(ErrorCode::E_ACCESS_UNUSED, kReq, m.name, u.pos, what + " has no `by` and no fragment or pass of the module reads that field");
}

void check_group_names(const ModuleRegistry& reg, const ProgramPlan& plan, const std::set<const FragmentDecl*>& placed, const std::set<std::string>& sets) {
    const auto unknown = [&](const std::string& part) {
        if (part.empty() || plan.registry.celltypes.find(part) != nullptr) return false;
        for (const std::string& mn : reg.names())
            if (const Module* m = reg.find(mn))
                for (const BitGroupDecl& g : m->celltypes)
                    if (g.name == part) return false;
        return true;
    };
    std::set<const FragmentDecl*> seen;
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    const FragmentDecl& d = *pf.decl;
                    if (!d.file || !seen.insert(&d).second) continue;
                    const auto it = pf.module->fragment_text.find(*d.file);
                    if (it == pf.module->fragment_text.end()) continue;
                    const LexedAccess lx = lex_access(normalise_fragment_text(it->second), sets, true);
                    for (const Occurrence& o : lx.occurrences)
                        if ((o.kind == Access::Kind::celltype || o.kind == Access::Kind::celltype_out) && unknown(o.part))
                            err(ErrorCode::E_UNKNOWN_NAME, kReq, pf.module->name, SrcPos{file_label(*pf.module, *d.file), o.line},
                                "fragment '" + d.id + "' ([[fragment]] at " + pos_text(d.pos) + "): '" + occ_text(o) + "' names group '" + o.part + "', which no module declares as a bit group of the cell-type word");
                }
    const auto entries = [&](const Module& m, const std::string& owner, const std::vector<Access>& r, const std::vector<Access>& w) {
        for (const auto* list : {&r, &w})
            for (const Access& a : *list)
                if ((a.kind == Access::Kind::celltype || a.kind == Access::Kind::celltype_out) && unknown(a.part))
                    err(ErrorCode::E_UNKNOWN_NAME, kReq, m.name, a.pos, owner + ": '" + a.text + "' names group '" + a.part + "', which no module declares as a bit group of the cell-type word");
    };
    for (const FragmentDecl* d : placed) {
        for (const Module* m : plan.active.modules)
            for (const FragmentDecl& f : m->fragments)
                if (&f == d) entries(*m, "fragment '" + d->id + "'", d->reads, d->writes);
    }
    for (const Module* m : plan.active.modules)
        for (const PassDecl& p : m->passes)
            if (pass_selected(plan.active, p)) entries(*m, "pass '" + p.name + "'", p.reads, p.writes);
}

}

void check_host_rules(const ModuleRegistry& reg, const ProgramPlan& plan) {
    const ClassScope scope{reg, plan.registry.celltypes, plan.registry.kinds};
    const auto check = [&](const Module& m, const NeighbourRuleDecl& r) {
        (void)parse_class(r.cls, scope, m.name, r.pos);
        if (r.near.empty()) return;
        (void)parse_class(r.near, scope, m.name, r.pos);
        UseDecl u;
        u.where = r.stencil;
        u.pos = r.pos;
        if (r.stencil == "own" || r.stencil == "offsets")
            err(ErrorCode::E_CLASS, "ARCH-47", m.name, r.pos, "stencil '" + r.stencil + "' is not faces, full or lattice(<set>)");
        (void)parse_stencil(u, plan, m.name);
    };
    for (const Module* m : plan.active.modules) {
        for (const FieldDecl& f : m->fields) {
            if (!f.entries) continue;
            check(*m, *f.entries);
            if (!f.initial.empty() && plan.registry.fields.find(f.initial) == nullptr)
                err(ErrorCode::E_UNKNOWN_NAME, "ARCH-47", m->name, f.pos, "field '" + f.name + "': `initial` names '" + f.initial + "', which is not in the field registry");
        }
        for (const BitGroupDecl& g : m->celltypes)
            if (g.rule) check(*m, *g.rule);
    }
}

void check_declared_access(const ModuleRegistry& reg, const ProgramPlan& plan, const PlanExtra&, const AssemblerHooks& hooks) {
    check_host_rules(reg, plan);
    for (const auto& [name, sp] : plan.sets)
        if (has_prepare(plan, name)) (void)prepare_fragments(plan, name);
    std::set<const FragmentDecl*> placed;
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) placed.insert(pf.decl);

    std::set<std::string> sets;
    for (const auto& [name, sp] : plan.sets) sets.insert(name);
    check_group_names(reg, plan, placed, sets);
    check_libraries(plan, sets);

    for (const Module* m : plan.active.modules)
        for (const UseDecl& u : m->uses) check_use(reg, plan, *m, u, placed);

    std::set<const FragmentDecl*> seen;
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    const FragmentDecl& d = *pf.decl;
                    const Module& m = *pf.module;
                    if (d.file) {
                        if (!seen.insert(&d).second) continue;
                        const auto it = m.fragment_text.find(*d.file);
                        if (it == m.fragment_text.end()) continue;
                        const Subject sub{"fragment '" + d.id + "' ([[fragment]] at " + pos_text(d.pos) + ")", d.reads, d.writes, [&](const UseDecl& u) { return use_names_fragment(m, u, d); }, false,
                                           d.flavours[static_cast<std::size_t>(Flavour::moments_only)] && !d.flavours[static_cast<std::size_t>(Flavour::lean)] && !d.flavours[static_cast<std::size_t>(Flavour::writing)]};
                        check_text(plan, m, sub, normalise_fragment_text(it->second), file_label(m, *d.file), false, sets);
                    } else if (is_streaming_module(m) && is_stream_stage(d.stage)) {
                        if (seen.insert(&d).second) check_stream_contract(m, d);
                    } else {
                        const FragmentGenerator* gen = hooks.fragments && m.generator ? hooks.fragments(*m.generator) : nullptr;
                        if (gen == nullptr) continue;
                        const Subject sub{"fragment '" + d.id + "' ([[fragment]] at " + pos_text(d.pos) + ")", d.reads, d.writes, [&](const UseDecl& u) { return use_names_fragment(m, u, d); }};
                        check_text(plan, m, sub, normalise_fragment_text(gen->body(d, kp, plan)), "gen:" + *m.generator, true, sets);
                    }
                }

    for (const TextPass& tp : text_passes(plan.active)) {
        const Module& m = *tp.module;
        const PassDecl& p = *tp.decl;
        const Subject sub{"pass '" + p.name + "' ([[pass]] at " + pos_text(p.pos) + ")", p.reads, p.writes, [&](const UseDecl& u) { return use_names_pass(m, u, p); }, true};
        check_text(plan, m, sub, module_text(m, *p.file), file_label(m, *p.file), false, sets);
    }

    for (const KernelPlan& kp : plan.kernels) {
        if (kp.flavour != Flavour::moments_only) continue;
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments)
                    for (const Access& a : pf.decl->writes) {
                        const FieldSpec* fs = a.kind == Access::Kind::field ? plan.registry.fields.find(a.name) : nullptr;
                        const bool bad = a.kind == Access::Kind::celltype_out || a.kind == Access::Kind::celltype || a.kind == Access::Kind::nb ||
                                         (a.kind == Access::Kind::field && (fs == nullptr || fs->persistence != Persistence::derived));
                        if (bad)
                            err(ErrorCode::E_CONFLICT, "ARCH-19", pf.module->name, a.pos,
                                "fragment '" + pf.decl->id + "' writes '" + a.text + "', which is not a derived field, in the moments-only kernel '" + kp.name +
                                    "' (no side effects; list its flavours without moments-only)");
                    }
    }
}

}
