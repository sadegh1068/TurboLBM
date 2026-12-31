#include "model/assembler/module_pass.hpp"

#include <algorithm>
#include <cctype>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/access.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/lexer.hpp"
#include "model/assembler/signature.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "model/gen_streaming/calls.hpp"

namespace turbolbm::model {

namespace {

bool contains(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

std::string file_label(const Module& m, const std::string& file) { return m.dir.empty() ? file : generic_utf8(m.dir / path_from_utf8(file)); }

std::string class_expr(const CellClass& c, const CelltypeLayout& layout) {
    const auto join = [&](const char* sep, const char* empty) {
        std::string s;
        for (const CellClass& a : c.args) s += (s.empty() ? "" : sep) + class_expr(a, layout);
        return s.empty() ? std::string(empty) : "(" + s + ")";
    };
    switch (c.op) {
        case CellClass::Op::all: return "true";
        case CellClass::Op::none: return "false";
        case CellClass::Op::atom: {
            const BitGroup* g = layout.find(c.group);
            if (g == nullptr) return "false";
            if (c.value.empty()) return "(((uint)celltype & CT_MASK_" + g->name + ") == CT_MASK_" + g->name + ")";
            if (std::find(g->values.begin(), g->values.end(), c.value) == g->values.end()) return "false";
            return "(((uint)celltype & CT_MASK_" + g->name + ") == " + upper_ident(g->name) + "_" + upper_ident(c.value) + ")";
        }
        case CellClass::Op::not_: return "(!" + class_expr(c.args.at(0), layout) + ")";
        case CellClass::Op::and_: return join(" && ", "true");
        case CellClass::Op::or_: return join(" || ", "false");
    }
    return "false";
}

struct PopMacro {
    const char* name;
    Primitive prim;
    const char* params;
};
constexpr PopMacro kPopMacros[] = {
    {"LOAD_IN", Primitive::load_in, "m_n, m_parity, m_pop"},
    {"LOAD_OUT", Primitive::load_out, "m_n, m_parity, m_pop"},
    {"WRITE_IN", Primitive::write_in, "m_n, m_k, m_parity, m_value"},
    {"STORE_OUT", Primitive::store_out, "m_n, m_parity, m_pop"},
};

std::string index_literal(const BlockGeometry& b, std::uint64_t v) { return std::to_string(v) + (b.index64() ? "ul" : "u"); }

std::string nb_at_definition(const BlockGeometry& b) {
    if (has_bricks(b.brick)) return "#define nb_at(dx, dy, dz) ((index_t)brick_beside(xyz, (dx), (dy), (dz)))";
    const std::array<std::uint32_t, 3> pad = b.padded();
    const char axis[3] = {'x', 'y', 'z'};
    const char* const arg[3] = {"(dx)", "(dy)", "(dz)"};
    const std::uint64_t stride[3] = {1, pad[0], static_cast<std::uint64_t>(pad[0]) * pad[1]};
    std::string t = "#define nb_at(dx, dy, dz) ((index_t)(n";
    for (int a = 0; a < 3; ++a) {
        std::string d = arg[a];
        if (!b.split[static_cast<std::size_t>(a)]) {
            const std::string p = std::to_string(pad[static_cast<std::size_t>(a)]);
            const std::string at = std::string("(int)xyz.") + axis[a] + " + " + arg[a];
            d = "((" + at + " < 0) ? " + arg[a] + " + " + p + " : ((" + at + " >= " + p + ") ? " + arg[a] + " - " + p + " : " + arg[a] + "))";
        }
        t += " + (index_t)(" + d + ")" + (stride[a] == 1 ? "" : " * " + index_literal(b, stride[a]));
    }
    return t + "))";
}

void library_forms(const std::string& text, const std::set<std::string>& sets, LexedAccess& lx) {
    const std::string s = strip_comments_and_strings(text);
    std::uint32_t line = 1;
    std::size_t b = 0;
    const auto framework_name = [&](const std::string& n) {
        static const char* const exact[] = {"nb_at", "FIELD_READ", "FIELD_WRITE", "FIELD_READ_C", "FIELD_WRITE_C", "CELL_KIND", "CELL_HAS", "CELL_GROUP", "CELL_GROUP_AT", "CELL_HAS_AT", "CELL_SET", "sparse_find", "KERNEL", "GLOBAL", "Q", "DIM", "N_PAD"};
        for (const char* e : exact)
            if (n == e) return true;
        for (const char* pre : {"CT_MASK_", "FR_", "FW_", "FRC_", "FWC_", "fld_", "pop_", "TURBOLBM_"})
            if (n.rfind(pre, 0) == 0) return true;
        for (const std::string& set : sets)
            if (n.rfind(set + "_", 0) == 0) return true;
        return false;
    };
    while (b <= s.size()) {
        std::size_t e = s.find('\n', b);
        if (e == std::string::npos) e = s.size();
        const std::string l = s.substr(b, e - b);
        const std::size_t f = l.find_first_not_of(" \t\r");
        if (f != std::string::npos && l[f] == '#') {
            const std::size_t w = l.find_first_not_of(" \t", f + 1);
            const std::string word = w == std::string::npos ? "" : l.substr(w, l.find_first_of(" \t(", w) - w);
            if (word == "undef") lx.form.push_back({"'#undef' is not allowed in a library: it could remove a macro of the framework (ARCH-42 d)", line});
            if (word == "define") {
                const std::size_t n0 = l.find_first_not_of(" \t", w + 6);
                if (n0 != std::string::npos) {
                    std::size_t n1 = n0;
                    while (n1 < l.size() && (std::isalnum(static_cast<unsigned char>(l[n1])) != 0 || l[n1] == '_')) ++n1;
                    if (framework_name(l.substr(n0, n1 - n0))) lx.form.push_back({"'#define " + l.substr(n0, n1 - n0) + "' defines a name of the framework (ARCH-42 d)", line});
                }
            }
        }
        if (l.find("##") != std::string::npos) lx.form.push_back({"token pasting '##' is not allowed in a library: it can build the name of a generated macro (ARCH-42 d)", line});
        for (std::size_t p = 0; p < l.size();) {
            if (std::isalpha(static_cast<unsigned char>(l[p])) == 0 && l[p] != '_') {
                ++p;
                continue;
            }
            std::size_t q = p;
            while (q < l.size() && (std::isalnum(static_cast<unsigned char>(l[q])) != 0 || l[q] == '_')) ++q;
            const std::string id = l.substr(p, q - p);
            if (id == "global" || id == "__global" || id == "GLOBAL")
                lx.form.push_back({"a pointer into global memory ('" + id + "') is not allowed in a library: it could reach a buffer of the framework (ARCH-42)", line});
            p = q;
        }
        b = e + 1;
        ++line;
    }
}

}

bool pass_has_text(const Module& m, const PassDecl& p) {
    if (!p.file || p.generator) return false;
    const auto it = m.fragment_text.find(*p.file);
    if (it == m.fragment_text.end()) return false;
    return strip_comments_and_strings(it->second).find_first_not_of(" \t\r\n\f\v") != std::string::npos;
}

std::vector<TextPass> text_passes(const ActiveSet& active) {
    std::vector<TextPass> out;
    for (const Module* m : active.modules)
        for (const PassDecl& p : m->passes)
            if (pass_selected(active, p) && pass_has_text(*m, p)) out.push_back({m, &p});
    return out;
}

std::string module_text(const Module& m, const std::string& file) {
    const auto it = m.fragment_text.find(file);
    if (it == m.fragment_text.end()) throw AssemblyError(ErrorCode::E_FILE_MISSING, "ARCH-14", m.name, m.pos, "no text for file '" + file + "'");
    return normalise_fragment_text(it->second);
}

std::string module_pass_kernel_name(const Module& m, const PassDecl& p) {
    std::string name = m.name;
    std::replace(name.begin(), name.end(), '.', '_');
    return "mp_" + name + "_" + p.name;
}

std::set<std::string> module_text_tokens(const ActiveSet& active) {
    std::set<std::string> tokens;
    const auto add = [&](const Module& m, const std::string& file) {
        const auto it = m.fragment_text.find(file);
        if (it == m.fragment_text.end()) return;
        const auto ids = identifier_tokens(it->second);
        tokens.insert(ids.begin(), ids.end());
    };
    for (const TextPass& tp : text_passes(active)) add(*tp.module, *tp.decl->file);
    for (const Module* m : active.modules)
        for (const LibraryDecl& l : m->libraries) add(*m, l.file);
    return tokens;
}

std::vector<std::string> pass_sets(const ProgramPlan& plan, const PassDecl& p) {
    std::vector<std::string> out;
    for (const auto* list : {&p.reads, &p.writes})
        for (const Access& a : *list)
            if (a.kind == Access::Kind::field && plan.sets.count(a.name) != 0 && !contains(out, a.name)) out.push_back(a.name);
    return out;
}

void check_libraries(const ProgramPlan& plan, const std::set<std::string>& sets) {
    for (const Module* m : plan.active.modules)
        for (const LibraryDecl& l : m->libraries) {
            const auto it = m->fragment_text.find(l.file);
            if (it == m->fragment_text.end()) continue;
            const std::string text = normalise_fragment_text(it->second);
            LexedAccess lx = lex_access(text, sets, false, false, true);
            library_forms(text, sets, lx);
            std::uint32_t line = 0;
            std::string detail;
            for (const FormViolation& v : lx.form)
                if (line == 0 || v.line < line) {
                    line = v.line;
                    detail = v.detail;
                }
            for (const Occurrence& o : lx.occurrences)
                if (line == 0 || o.line < line) {
                    line = o.line;
                    switch (o.kind) {
                        case Access::Kind::local: detail = "the local '" + o.set + "." + o.name + "'"; break;
                        case Access::Kind::force: detail = "the force local 'F'"; break;
                        case Access::Kind::param: detail = "the parameter 'P." + o.name + "'"; break;
                        case Access::Kind::nb: detail = "'nb'"; break;
                        case Access::Kind::celltype: detail = o.part.empty() ? "'celltype'" : "'celltype:" + o.part + "'"; break;
                        case Access::Kind::celltype_out: detail = "'celltype_out'"; break;
                        case Access::Kind::field: detail = "the field '" + o.name + "'"; break;
                    }
                    detail += " is accessed";
                }
            if (line != 0)
                throw AssemblyError(ErrorCode::E_ACCESS_FORM, "ARCH-42", m->name, SrcPos{file_label(*m, l.file), line},
                                    "library '" + l.file + "' ([[library]] at " + l.pos.file + ":" + std::to_string(l.pos.line) + "): " + detail +
                                        "; a library may contain no reserved form, since it hides no access (ARCH-42)");
        }
}

void emit_module_macros(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const KernelFrontEnd& fe, const std::set<std::string>& tokens) {
    std::vector<std::string> lines;
    for (const std::string& s : x.used_sets) {
        const SetPlan& sp = plan.sets.at(s);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, fe.index(), plan.registry.celltypes, plan.config.block};
        for (const PopMacro& pm : kPopMacros) {
            const std::string name = s + "_" + pm.name;
            if (tokens.count(name) == 0) continue;
            CallArgs a;
            a.n = "m_n";
            a.k = "m_k";
            a.parity = pm.prim == Primitive::store_out ? "(1u - (m_parity))" : "m_parity";
            a.value = "m_value";
            a.pop = "m_pop";
            std::string call = primitive_call(sp.generator, ctx, pm.prim, a);
            if (!call.empty() && call.back() == ';') call.pop_back();
            lines.push_back("#define " + name + "(" + pm.params + ") " + call);
        }
    }
    for (const std::string& s : x.used_sets) {
        if (tokens.count(s + "_ROUND") == 0) continue;
        const SetPlan& sp = plan.sets.at(s);
        const std::string fn = round_trip_function(StorageBuffer{"pop_" + s, sp.storage}, plan.config.f16s);
        lines.push_back(fn);
        lines.push_back("#define " + s + "_ROUND(m_value) pop_" + s + "_rt(m_value)");
    }
    if (tokens.count("nb_at") != 0) lines.push_back(nb_at_definition(plan.config.block));
    if (lines.empty()) return;
    e.section("framework", "module_macros");
    for (const std::string& l : lines) e.line(l);
    e.line("");
}

void emit_libraries(Emitter& e, const ProgramPlan& plan) {
    for (const Module* m : plan.active.modules) {
        std::set<std::string> done;
        for (const LibraryDecl& l : m->libraries) {
            if (!done.insert(l.file).second) continue;
            e.section(m->name, "library");
            e.fragment(Origin{m->name, l.file, 1}, module_text(*m, l.file));
            e.section(m->name, "library");
            e.line("");
        }
    }
}

void emit_module_pass_kernels(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const KernelFrontEnd& fe, const std::vector<PassAccess>& accesses, std::vector<KernelInfo>& infos) {
    for (const TextPass& tp : text_passes(plan.active)) {
        const Module& m = *tp.module;
        const PassDecl& p = *tp.decl;
        const std::string text = module_text(m, *p.file);
        const std::set<std::string> ids = identifier_tokens(text);

        KernelPlan kp;
        kp.name = module_pass_kernel_name(m, p);
        kp.instance = p.name;
        kp.sets = pass_sets(plan, p);
        for (const std::string& s : kp.sets)
            if (!contains(x.used_sets, s))
                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-40", m.name, p.pos, "pass '" + p.name + "' names population set '" + s + "', which no fused instance of the program uses");
        std::set<std::string> fields;
        for (const bool write : {false, true})
            for (const Access& a : write ? p.writes : p.reads) {
                if (a.kind == Access::Kind::param && !contains(kp.params, a.name)) kp.params.push_back(a.name);
                if (a.kind != Access::Kind::field || plan.sets.count(a.name) != 0) continue;
                const FieldSpec* fs = plan.registry.fields.find(a.name);
                if (fs == nullptr || fs->kind == FieldKind::ddf) continue;
                fields.insert(a.name);
                if (write) kp.fields_written.insert(a.name);
            }
        kp.fields.assign(fields.begin(), fields.end());
        const bool writes_celltype = std::any_of(p.writes.begin(), p.writes.end(), [](const Access& a) { return a.kind == Access::Kind::celltype; });
        const bool word_out = writes_celltype && (ids.count("CELL_SET") != 0 || ids.count("celltype_out") != 0);

        KernelInfo info = fe.signature(kp, plan);
        info.role = KernelRole::pass;
        info.instance = p.name;
        if (writes_celltype)
            for (KernelArg& a : info.args)
                if (a.src.kind == ArgSource::Kind::field && a.src.name == "celltype") a.type = ArgType::buffer;

        const auto acc = std::find_if(accesses.begin(), accesses.end(), [&](const PassAccess& pa) { return !pa.fused && pa.module != nullptr && pa.module->name == m.name && pa.name == p.name; });
        const std::string domain = acc != accesses.end() ? class_expr(acc->domain, plan.registry.celltypes) : "true";

        e.section("framework", "locals");
        fe.emit_param_struct(e, kp, info);
        e.section("framework", "kernel");
        e.section("framework", "kernel_head");
        fe.emit_kernel_head(e, kp, info);
        e.section("framework", "kernel");
        e.indent(1);
        e.line("const celltype_t celltype = FIELD_READ(celltype, n);");
        if (word_out) e.line("celltype_t celltype_out = celltype;");
        if (domain != "true") e.line("if (!" + domain + ") return;");
        e.line("{ /* " + m.name + ": " + *p.file + " */");
        e.indent(1);
        e.fragment(Origin{m.name, *p.file, 1}, text);
        e.indent(-1);
        e.line("}");
        if (word_out) e.line("if (celltype_out != celltype) fld_celltype_st(fld_celltype, (ulong)n, celltype_out);");
        e.indent(-1);
        e.line("}");
        e.line("");
        infos.push_back(std::move(info));
    }
}

}
