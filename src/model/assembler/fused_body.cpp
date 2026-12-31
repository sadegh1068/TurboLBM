#include <algorithm>
#include <cctype>
#include <utility>
#include <vector>

#include "model/assembler/bricks.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/stage.hpp"
#include "model/modules/errors.hpp"

namespace turbolbm::model {

KernelTexts build_texts(const ProgramPlan& plan, const KernelPlan& kp, const AssemblerHooks& hooks) {
    KernelTexts out;
    for (const auto& groups : kp.stages)
        for (const StageGroup& g : groups)
            for (const PlacedFragment& pf : g.fragments) {
                const FragmentDecl& d = *pf.decl;
                if (is_streaming_module(*pf.module) && is_stream_stage(d.stage) && !d.file) continue;
                if (d.file) {
                    const auto it = pf.module->fragment_text.find(*d.file);
                    if (it == pf.module->fragment_text.end())
                        throw AssemblyError(ErrorCode::E_FILE_MISSING, "ARCH-14", pf.module->name, d.pos,
                                            "fragment '" + d.id + "': no text for file '" + *d.file + "'");
                    out[&d] = normalise_fragment_text(it->second);
                } else {
                    const FragmentGenerator* gen = hooks.fragments(*pf.module->generator);
                    out[&d] = normalise_fragment_text(gen->body(d, kp, plan));
                }
            }
    return out;
}

void emit_text_fragment(Emitter& e, const PlacedFragment& pf, const std::string& text) {
    const FragmentDecl& d = *pf.decl;
    const std::string& module = pf.module->name;
    if (d.file) {
        e.section("framework", "kernel");
        e.line("{ /* " + module + ": " + *d.file + " */");
        e.indent(1);
        e.fragment(Origin{module, *d.file, 1}, text);
        e.indent(-1);
        e.line("}");
    } else {
        e.section(module, *pf.module->generator);
        e.line("{ /* " + module + ": gen:" + *pf.module->generator + " */");
        e.indent(1);
        e.fragment(Origin{module, "gen:" + *pf.module->generator, 1}, text);
        e.indent(-1);
        e.line("}");
    }
    e.section("framework", "kernel");
}

namespace {

void emit_streaming_fragment(Emitter& e, const ProgramPlan& plan, const PlacedFragment& pf, const std::string& set,
                             const KernelFrontEnd& fe) {
    const SetPlan& sp = plan.sets.at(set);
    const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, fe.index(), plan.registry.celltypes, plan.config.block};
    e.section(pf.module->name, sp.generator);
    e.line("{ /* " + pf.module->name + ": gen:" + sp.generator + " */");
    e.indent(1);
    if (pf.decl->stage == Stage::load) sp.streaming->emit_load(e, ctx);
    else sp.streaming->emit_store(e, ctx);
    e.indent(-1);
    e.line("}");
    e.section("framework", "kernel");
}

std::string guard_condition(const KernelPlan& kp) {
    std::string c;
    for (const std::string& s : kp.sets) c += (c.empty() ? "!" : " && !") + s + ".update";
    return c;
}

bool writes_celltype_out(const KernelPlan& kp) {
    for (const auto& groups : kp.stages)
        for (const StageGroup& g : groups)
            for (const PlacedFragment& pf : g.fragments)
                for (const Access& a : pf.decl->writes)
                    if (a.kind == Access::Kind::celltype_out) return true;
    return false;
}

bool declares_nb(const KernelPlan& kp) {
    for (const auto& groups : kp.stages)
        for (const StageGroup& g : groups)
            for (const PlacedFragment& pf : g.fragments)
                for (const Access& a : pf.decl->reads)
                    if (a.kind == Access::Kind::nb) return true;
    return false;
}

std::vector<std::string> nb_expressions(const ProgramPlan& plan, const KernelPlan& kp, const KernelFrontEnd& fe) {
    const Lattice* first = nullptr;
    for (const std::string& s : kp.sets)
        if (first == nullptr && plan.sets.at(s).hydro) first = plan.sets.at(s).lat;
    for (const std::string& s : kp.sets)
        if (first == nullptr && lattice_kind(*plan.sets.at(s).lat) != LatticeKind::scalar) first = plan.sets.at(s).lat;
    const Lattice& lat = first != nullptr ? *first : *plan.sets.at(kp.sets.front()).lat;
    std::vector<std::string> out = {"n"};
    for (int k = 1; k < lat.q; ++k) {
        const auto& c = lat.c[static_cast<std::size_t>(k)];
        out.push_back(fe.index().neighbour(c[0], c[1], c[2]));
    }
    return out;
}

std::string unroll_neighbour_loops(std::string text, const std::string& nb_name) {
    if (text.find(nb_name + "(") == std::string::npos) return text;
    const std::string loop = "for (", order = "_Pragma(\"unroll\") ";
    for (std::size_t at = 0; (at = text.find(loop, at)) != std::string::npos; at += order.size() + loop.size()) text.insert(at, order);
    return text;
}

}

std::string emit_nb_function(Emitter& e, const std::vector<std::string>& exprs) {
    std::string key;
    for (const std::string& x : exprs) key += x + '\n';
    auto& names = e.helper_names();
    const auto it = names.find(key);
    if (it != names.end()) return it->second;
    const std::string name = names.empty() ? "neighbour_at" : "neighbour_at_" + std::to_string(names.size() + 1);
    names[key] = name;
    e.section("framework", "kernel");
    e.line("__attribute__((always_inline))");
    e.line("static inline index_t " + name + "(const index_t n, const uint4 xyz, const int k)");
    e.line("{");
    e.line("    switch (k) {");
    for (std::size_t k = 0; k < exprs.size(); ++k) e.line("        case " + std::to_string(k) + ": return " + exprs[k] + ";");
    e.line("        default: return n;");
    e.line("    }");
    e.line("}");
    e.line("");
    return name;
}

namespace {

bool nb_ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }
bool nb_blank(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

std::string last_punctuator(const std::string& s, std::size_t end) {
    std::size_t begin = end;
    while (begin > 0 && !nb_ident_char(s[begin - 1]) && !nb_blank(s[begin - 1])) --begin;
    static const char* const three[] = {"<<=", ">>=", "..."};
    static const char* const two[] = {"->", "++", "--", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "::"};
    std::string last;
    for (std::size_t i = begin; i < end;) {
        std::size_t n = 1;
        for (const char* p : three)
            if (s.compare(i, 3, p) == 0) n = 3;
        if (n == 1)
            for (const char* p : two)
                if (s.compare(i, 2, p) == 0) n = 2;
        last = s.substr(i, n);
        i += n;
    }
    return last;
}

std::string mask_for_nb(const std::string& text) {
    std::string plain = text;
    for (std::size_t i = 0; i < plain.size();) {
        const char c = plain[i];
        std::size_t end = i;
        if (c == '/' && i + 1 < plain.size() && plain[i + 1] == '/') {
            while (end < plain.size() && plain[end] != '\n') end += (plain[end] == '\\' && end + 1 < plain.size() && plain[end + 1] == '\n') ? 2 : 1;
        } else if (c == '/' && i + 1 < plain.size() && plain[i + 1] == '*') {
            const std::size_t close = plain.find("*/", i + 2);
            end = close == std::string::npos ? plain.size() : close + 2;
        } else if (c == '"' || c == '\'') {
            end = i + 1;
            while (end < plain.size() && plain[end] != c && plain[end] != '\n') end += (plain[end] == '\\' && end + 1 < plain.size()) ? 2 : 1;
            if (end < plain.size() && plain[end] == c) ++end;
        } else {
            ++i;
            continue;
        }
        for (std::size_t k = i; k < end; ++k)
            if (plain[k] != '\n') plain[k] = ' ';
        i = end;
    }
    struct Macro {
        const char* name;
        std::size_t group_arg;
    };
    static const Macro macros[] = {{"CELL_HAS", 1}, {"CELL_GROUP", 1}, {"CELL_GROUP_AT", 2}, {"CELL_HAS_AT", 2}, {"CELL_SET", 1}};
    for (const Macro& m : macros) {
        const std::string name = m.name;
        for (std::size_t at = plain.find(name); at != std::string::npos; at = plain.find(name, at + name.size())) {
            if ((at > 0 && nb_ident_char(plain[at - 1])) || (at + name.size() < plain.size() && nb_ident_char(plain[at + name.size()]))) continue;
            std::size_t p = at + name.size();
            while (p < plain.size() && nb_blank(plain[p])) ++p;
            if (p >= plain.size() || plain[p] != '(') continue;
            std::vector<std::pair<std::size_t, std::size_t>> args;
            std::size_t b = p + 1;
            int depth = 1;
            for (std::size_t k = p + 1; k < plain.size() && depth > 0; ++k) {
                const char d = plain[k];
                if (d == '(' || d == '[' || d == '{') ++depth;
                if (d == ')' || d == ']' || d == '}') {
                    if (--depth == 0) args.push_back({b, k});
                } else if (d == ',' && depth == 1) {
                    args.push_back({b, k});
                    b = k + 1;
                }
            }
            if (m.group_arg >= args.size()) continue;
            std::size_t gb = args[m.group_arg].first, ge = args[m.group_arg].second;
            while (gb < ge && nb_blank(plain[gb])) ++gb;
            while (ge > gb && nb_blank(plain[ge - 1])) --ge;
            if (plain.compare(gb, ge - gb, "nb") == 0 && ge - gb == 2) plain[gb] = plain[gb + 1] = ' ';
        }
    }
    return plain;
}

std::string substitute_nb_from(const std::string& text, const std::string& name, const std::string& module, const std::string& file, std::uint32_t first_line) {
    const std::string plain = mask_for_nb(text);
    const auto line_at = [&](std::size_t at) { return static_cast<std::uint32_t>(first_line + std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(at), '\n')); };
    const auto refuse = [&](std::size_t at, const std::string& what) {
        throw AssemblyError(ErrorCode::E_ACCESS_FORM, "ARCH-42", module, SrcPos{file, line_at(at)}, what);
    };
    std::string out;
    std::size_t i = 0;
    while (i < text.size()) {
        if (plain.compare(i, 2, "nb") != 0 || (i > 0 && nb_ident_char(plain[i - 1])) || (i + 2 < plain.size() && nb_ident_char(plain[i + 2]))) {
            out += text[i++];
            continue;
        }
        std::size_t back = i;
        while (back > 0 && nb_blank(plain[back - 1])) --back;
        const std::string before = last_punctuator(plain, back);
        if (before == "." || before == "->" || before == "::") {
            out += text.substr(i, 2);
            i += 2;
            continue;
        }
        std::size_t open = i + 2;
        while (open < plain.size() && nb_blank(plain[open])) ++open;
        if (open >= plain.size() || plain[open] != '[') refuse(i, "'nb' is used without an index; only nb[<index>] is a use of the neighbour array");
        int depth = 1;
        std::size_t j = open + 1;
        while (j < plain.size() && depth > 0) {
            if (plain[j] == '[') ++depth;
            if (plain[j] == ']') --depth;
            ++j;
        }
        if (depth != 0) refuse(i, "the index of 'nb' is not closed");
        if (before == "&") {
            std::size_t amp = back - 1;
            while (amp > 0 && nb_blank(plain[amp - 1])) --amp;
            bool unary = amp == 0;
            if (amp > 0) {
                const char q = plain[amp - 1];
                if (nb_ident_char(q)) {
                    std::size_t w = amp;
                    while (w > 0 && nb_ident_char(plain[w - 1])) --w;
                    unary = plain.compare(w, amp - w, "return") == 0;
                } else if (q == ')' || q == ']') {
                    unary = false;
                } else {
                    const std::string p = last_punctuator(plain, amp);
                    unary = p != "++" && p != "--";
                }
            }
            if (unary) refuse(i, "the address of 'nb[...]' is taken; the neighbour index is a value, not an array element");
        }
        const std::string inner = text.substr(open + 1, j - open - 2);
        const std::uint32_t inner_line = line_at(open + 1);
        out += name + "(" + text.substr(i + 2, open - i - 2) + "n, xyz, " + substitute_nb_from(inner, name, module, file, inner_line) + ")";
        i = j;
    }
    return out;
}

}

std::string substitute_nb(const std::string& text, const std::string& name, const std::string& module, const std::string& file) {
    return substitute_nb_from(text, name, module, file, 1);
}

void emit_kernel(Emitter& e, const ProgramPlan& plan, const KernelPlan& kp, const KernelInfo& info, const KernelTexts& texts,
                 const KernelFrontEnd& fe) {
    const bool nb = declares_nb(kp);
    const std::string nb_name = nb ? emit_nb_function(e, nb_expressions(plan, kp, fe)) : std::string();
    e.section("framework", "kernel");
    e.line("/* ==== kernel " + kp.name + " ==== */");
    e.section("framework", "kernel_head");
    fe.emit_kernel_head(e, kp, info);
    e.section("framework", "kernel");
    e.indent(1);
    if (plan.config.block.rows == 0) e.line("const celltype_t celltype = FIELD_READ(celltype, n);");
    else e.line("const celltype_t celltype = cell_rows[" + std::to_string(kRowsFluid) + "u] != 0u ? (celltype_t)" + std::to_string(plan.registry.celltypes.find("kind")->code("fluid")) + "u : FIELD_READ(celltype, n);");
    const bool out = writes_celltype_out(kp);
    if (out) e.line("celltype_t celltype_out = celltype;");
    for (const std::string& s : kp.sets) {
        e.line("struct locals_" + s + " " + s + ";");
        e.line(s + ".update = true;");
        if (plan.sets.at(s).hydro) e.line(s + ".prescribed = false;");
    }
    if (kp.force) e.line("float F[3] = { 0.0f, 0.0f, 0.0f };");

    const bool several = kp.sets.size() > 1;
    for (int st = 1; st <= static_cast<int>(kp.rule.last); ++st) {
        const auto& groups = kp.stages[static_cast<std::size_t>(st - 1)];
        const std::string label = std::to_string(st) + " " + stage_label(static_cast<Stage>(st));
        e.line("/* " + label + (groups.empty() ? ": none */" : " */"));
        for (const StageGroup& g : groups) {
            const bool wrap = several && st > 1 && !g.set.empty();
            if (wrap) {
                e.line("if (" + g.set + ".update) {");
                e.indent(1);
            }
            for (const PlacedFragment& pf : g.fragments) {
                if (is_streaming_module(*pf.module) && is_stream_stage(pf.decl->stage) && !pf.decl->file) {
                    emit_streaming_fragment(e, plan, pf, g.set, fe);
                } else {
                    std::string text = nb ? substitute_nb(texts.at(pf.decl), nb_name, pf.module->name, pf.decl->file ? *pf.decl->file : "gen:" + *pf.module->generator) : texts.at(pf.decl);
                    if (nb && has_bricks(plan.config.block.brick)) text = unroll_neighbour_loops(std::move(text), nb_name);
                    emit_text_fragment(e, pf, text);
                }
            }
            if (wrap) {
                e.indent(-1);
                e.line("}");
            }
        }
        if (st == 1) e.line("if (" + guard_condition(kp) + ") return;");
    }
    if (out) e.line("if (celltype_out != celltype) fld_celltype_st(fld_celltype, (ulong)n, celltype_out);");
    e.indent(-1);
    e.line("}");
    e.line("");
}

}
