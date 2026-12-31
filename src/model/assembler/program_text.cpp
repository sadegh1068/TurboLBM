#include <format>

#include <set>
#include <variant>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/locals.hpp"
#include "model/assembler/stage.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/tile_links.hpp"

namespace turbolbm::model {

namespace {

void header(Emitter& e, const std::string& title, const std::string& gen) {
    e.section("framework", gen);
    if (title == "equilibrium functions") e.line("/* ==== equilibrium functions ==== */");
}

template <class F>
std::string table(const char* type, const char* name, int q, F&& value) {
    std::string t = std::string("CONSTANT ") + type + " " + name + "[" + std::to_string(q) + "] = { ";
    for (int k = 0; k < q; ++k) t += (k ? ", " : "") + value(k);
    return t + " };";
}

}

std::string hex_float_literal(float v) {
    const std::string a = std::format("{:a}", v);
    return (a.front() == '-' ? "-0x" + a.substr(1) : "0x" + a) + "f";
}

void emit_portability(Emitter& e, const ProgramPlan& plan) {
    header(e, "portability", "portability.opencl");
    const std::string prologue(backend::portability_prologue(plan.config.deterministic));
    std::size_t b = 0;
    while (b < prologue.size()) {
        const auto n = prologue.find('\n', b);
        e.line(prologue.substr(b, n == std::string::npos ? std::string::npos : n - b));
        if (n == std::string::npos) break;
        b = n + 1;
    }
    e.line(std::string("typedef ") + (plan.config.block.index64() ? "ulong" : "uint") + " index_t;");
    e.line(std::string("typedef ") + celltype_c_type(plan.registry.celltypes.elem()) + " celltype_t;");
    e.line("");
    if (plan.config.block.tile != 0) emit_tile_links(e, plan.config.block);
    if (plan.config.block.rows != 0) emit_cell_rows(e, plan.config.block);
}

void emit_constants(Emitter& e, const ProgramPlan& plan, const std::set<std::string>& tokens) {
    header(e, "constants", "constants");
    if (!plan.sets.empty()) {
        const SetPlan* first = nullptr;
        for (const auto& [name, sp] : plan.sets)
            if (first == nullptr && sp.hydro) first = &sp;
        for (const auto& [name, sp] : plan.sets)
            if (first == nullptr && lattice_kind(*sp.lat) != LatticeKind::scalar) first = &sp;
        if (first == nullptr) first = &plan.sets.begin()->second;
        const auto tables = [&](const Lattice& lat, const std::string& prefix) {
            e.line("#define " + prefix + "Q " + std::to_string(lat.q));
            if (prefix.empty()) {
                if (tokens.count("DIM")) e.line("#define DIM " + std::to_string(lat.dim));
                e.line("#define N_PAD " + std::to_string(plan.config.block.cells_padded()) + (plan.config.block.index64() ? "ul" : "u"));
            }
            const auto comp = [&lat](int axis) { return [&lat, axis](int k) { return std::to_string(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(axis)]); }; };
            if (tokens.count(prefix + "CX")) e.line(table("int", (prefix + "CX").c_str(), lat.q, comp(0)));
            if (tokens.count(prefix + "CY")) e.line(table("int", (prefix + "CY").c_str(), lat.q, comp(1)));
            if (tokens.count(prefix + "CZ")) e.line(table("int", (prefix + "CZ").c_str(), lat.q, comp(2)));
            if (tokens.count(prefix + "W"))
                e.line(table("float", (prefix + "W").c_str(), lat.q, [&](int k) { return hex_float_literal(static_cast<float>(lat.w[static_cast<std::size_t>(k)])); }));
            if (tokens.count(prefix + "OPP"))
                e.line(table("int", (prefix + "OPP").c_str(), lat.q, [&](int k) { return std::to_string(lat.opp[static_cast<std::size_t>(k)]); }));
        };
        tables(*first->lat, "");
        for (const auto& [name, sp] : plan.sets) {
            if (&sp == first) continue;
            tables(*sp.lat, name + "_");
            if (lattice_kind(*sp.lat) == LatticeKind::scalar)
                e.line("#define " + name + "_REF " + hex_float_literal(static_cast<float>(resolved_reference(*sp.decl, *sp.owner, plan.config))));
        }
    }
    const CelltypeLayout& ct = plan.registry.celltypes;
    const Elem el = ct.elem();
    for (const BitGroup& g : ct.groups()) e.line("#define CT_MASK_" + g.name + " " + hex_literal(g.mask(), el));
    for (const BitGroup& g : ct.groups())
        for (const std::string& v : g.values) e.line("#define " + upper_ident(g.name) + "_" + upper_ident(v) + " " + hex_literal(g.code(v), el));
    e.line("#define CELL_KIND(ct) ((uint)(ct) & CT_MASK_kind)");
    e.line("#define CELL_HAS(ct, g) (((uint)(ct) & CT_MASK_##g) != 0u)");
    const bool group_at = tokens.count("CELL_GROUP_AT") != 0 || tokens.count("CELL_HAS_AT") != 0;
    if (tokens.count("CELL_GROUP") != 0 || group_at) e.line("#define CELL_GROUP(ct, g) ((uint)(ct) & CT_MASK_##g)");
    if (group_at) e.line("#define CELL_GROUP_AT(fld, cell, g) CELL_GROUP(fld_celltype_ld(fld_celltype, (ulong)(cell)), g)");
    if (tokens.count("CELL_HAS_AT") != 0) e.line("#define CELL_HAS_AT(fld, cell, g) (CELL_GROUP_AT(fld, cell, g) != 0u)");
    if (tokens.count("CELL_SET") != 0) e.line("#define CELL_SET(out, g, v) ((out) = (celltype_t)(((uint)(out) & ~(uint)CT_MASK_##g) | (uint)(v)))");
    for (const SetKinds& k : plan.registry.kinds) {
        const std::string src = predicate_source(k, ct);
        std::size_t b = 0;
        while (b < src.size()) {
            const auto n = src.find('\n', b);
            e.line(src.substr(b, n == std::string::npos ? std::string::npos : n - b));
            if (n == std::string::npos) break;
            b = n + 1;
        }
    }
    for (const auto& [s, sp] : plan.sets)
        if (tokens.count(s + "_wall_adjacent"))
            e.line("#define " + s + "_wall_adjacent(ct) " + (sp.generator == "streaming.inplace" ? "CELL_HAS(ct, wall_adjacent)" : "((void)(ct), true)"));
    e.line("");
}

void emit_streaming_sets(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const KernelFrontEnd& fe) {
    for (const std::string& s : x.used_sets) {
        const SetPlan& sp = plan.sets.at(s);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, fe.index(), plan.registry.celltypes, plan.config.block};
        e.section(x.loader.at(s)->name, sp.generator);
        sp.streaming->emit_functions(e, ctx);
        e.line("");
    }
}

void emit_locals(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const std::vector<KernelInfo>& infos, const KernelFrontEnd& fe) {
    header(e, "locals", "locals");
    for (const std::string& s : x.used_sets) {
        const auto sm = x.scalar_moments.find(s);
        e.line("struct locals_" + s + " {");
        e.indent(1);
        for (const LocalMember& m : local_members(plan.sets.at(s), sm == x.scalar_moments.end() ? std::vector<std::string>{} : sm->second))
            e.line(m.decl + ";");
        e.indent(-1);
        e.line("};");
    }
    for (std::size_t k = 0; k < plan.kernels.size(); ++k) {
        e.section("framework", "locals");
        fe.emit_param_struct(e, plan.kernels[k], infos[k]);
    }
    e.section("framework", "locals");
    e.line("");
}

namespace {

void emit_scalar_feq_function(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const std::vector<KernelTexts>& texts, const std::string& s) {
    const auto sm = x.scalar_moments.find(s);
    if (sm == x.scalar_moments.end() || sm->second.empty()) return;
    for (std::size_t k = 0; k < plan.kernels.size(); ++k) {
        const KernelPlan& kp = plan.kernels[k];
        if (kp.rule.last < Stage::equilibrium) continue;
        const PlacedFragment* eq = nullptr;
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::equilibrium) - 1])
            if (g.set == s && !g.fragments.empty()) eq = &g.fragments.front();
        if (eq == nullptr) continue;
        const SetPlan& sp = plan.sets.at(s);
        const std::string q = std::to_string(sp.lat->q);
        std::set<std::string> others, params;
        for (const Access& a : eq->decl->reads) {
            if (a.kind == Access::Kind::local && a.set != s) {
                if (a.name != "u") throw turbolbm::Error(turbolbm::ErrorKind::Internal, "feq function of set " + s + ": the fragment reads '" + a.text + "', only the velocity u of another set is available to the initial store");
                others.insert(a.set);
            } else if (a.kind == Access::Kind::param) {
                const auto* ref = std::get_if<std::string>(&sp.decl->reference);
                if (ref == nullptr || ref->substr(2) != a.name)
                    throw turbolbm::Error(turbolbm::ErrorKind::Internal, "feq function of set " + s + ": the fragment reads '" + a.text + "', only the shifting reference of the set is available to the initial store");
                params.insert(a.name);
            }
        }
        if (others.empty()) return;
        e.section("framework", "feq_function");
        e.line("__attribute__((always_inline))");
        e.line("static inline void " + s + "_feq_from_moments(const float rho, const float u[3], float feq[" + q + "])");
        e.line("{");
        e.indent(1);
        e.line("struct locals_" + s + " " + s + ";");
        e.line(s + "." + sm->second.front() + " = rho;");
        for (const std::string& o : others) {
            e.line("struct locals_" + o + " " + o + ";");
            for (int a = 0; a < 3; ++a) e.line(o + ".u[" + std::to_string(a) + "] = u[" + std::to_string(a) + "];");
        }
        for (const std::string& p : params) e.line("struct { float " + p + "; } P = { " + s + "_REF };");
        emit_text_fragment(e, *eq, texts[k].at(eq->decl));
        e.line("for (int k = 0; k < " + q + "; k++) feq[k] = " + s + ".feq[k];");
        e.indent(-1);
        e.line("}");
        e.line("");
        break;
    }
}

}

void emit_feq_functions(Emitter& e, const ProgramPlan& plan, const PlanExtra& x, const std::vector<KernelTexts>& texts) {
    header(e, "equilibrium functions", "feq_function");
    for (const std::string& s : x.used_sets) {
        if (!plan.sets.at(s).hydro) {
            emit_scalar_feq_function(e, plan, x, texts, s);
            continue;
        }
        for (std::size_t k = 0; k < plan.kernels.size(); ++k) {
            const KernelPlan& kp = plan.kernels[k];
            if (kp.rule.last < Stage::equilibrium) continue;
            const PlacedFragment* eq = nullptr;
            for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::equilibrium) - 1])
                if (g.set == s && !g.fragments.empty()) eq = &g.fragments.front();
            if (eq == nullptr) continue;
            const std::string q = std::to_string(plan.sets.at(s).lat->q);
            e.section("framework", "feq_function");
            e.line("__attribute__((always_inline))");
            e.line("static inline void " + s + "_feq_from_moments(const float rho, const float u[3], float feq[" + q + "])");
            e.line("{");
            e.indent(1);
            e.line("struct locals_" + s + " " + s + ";");
            e.line(s + ".rho = rho;");
            for (int a = 0; a < 3; ++a) e.line(s + ".u[" + std::to_string(a) + "] = u[" + std::to_string(a) + "];");
            for (const Access& a : eq->decl->reads)
                if (a.kind == Access::Kind::local && a.set == s && a.name == "p") e.line(s + ".p = 0.0f;");
            emit_text_fragment(e, *eq, texts[k].at(eq->decl));
            e.line("for (int k = 0; k < Q; k++) feq[k] = " + s + ".feq[k];");
            e.indent(-1);
            e.line("}");
            e.line("");
            break;
        }
    }
}

}
