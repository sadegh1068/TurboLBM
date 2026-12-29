#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/service_kernels.hpp"

namespace turbolbm::model {

namespace {

constexpr int kBodies = 3;

struct ArgLine {
    KernelArg arg;
    std::string text;
};

std::string head_text(const std::string& name, const std::vector<ArgLine>& args) {
    std::string head = "KERNEL void " + name + "(";
    for (std::size_t i = 0; i < args.size(); ++i) head += (i ? ", " : "") + (args[i].text.empty() ? kernel_arg_text(args[i].arg) : args[i].text);
    return head + ")";
}

KernelArg output_arg(const std::string& name, ArgType t, Elem elem) { return KernelArg{name, t, elem, {ArgSource::Kind::output, name, 0}}; }

void body_param_args(std::vector<ArgLine>& args) {
    for (int id = 1; id <= kBodies; ++id)
        for (const char* q : {"U", "Omega", "R"}) {
            const std::string param = "body" + std::to_string(id) + "_" + q;
            for (std::uint32_t c = 0; c < 3; ++c) args.push_back({KernelArg{"p_" + param + "_" + std::to_string(c), ArgType::f32, Elem::f32, {ArgSource::Kind::param, param, c}}, ""});
        }
}

void global_coordinates(Emitter& e, const BlockGeometry& block) {
    const std::array<std::uint32_t, 3> pad = block.pad();
    const char axis[3] = {'x', 'y', 'z'};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::string p = std::string("bv_o") + axis[a], g = std::string("bv_g") + axis[a];
        e.line(std::string("int i") + axis[a] + " = (int)xyz." + axis[a] + " - " + std::to_string(pad[a]) + " + " + p + ";");
        e.line(std::string("i") + axis[a] + " = ((i" + axis[a] + " % " + g + ") + " + g + ") % " + g + ";");
        e.line(std::string("const float g") + axis[a] + " = (float)i" + axis[a] + ";");
    }
}

void wall_velocity(Emitter& e, const std::string& id, int dim) {
    for (const char* q : {"U", "Omega", "R"})
        for (const char* a : {"x", "y", "z"}) e.line(std::string("float b") + q + a + " = 0.0f;");
    for (int b = 1; b <= kBodies; ++b) {
        std::string sel = std::string(b == 1 ? "if" : "else if") + " (" + id + " == " + std::to_string(b) + "u) {";
        e.line(sel);
        e.indent(1);
        for (const char* q : {"U", "Omega", "R"})
            for (int c = 0; c < 3; ++c) e.line(std::string("b") + q + "xyz"[c] + " = p_body" + std::to_string(b) + "_" + q + "_" + std::to_string(c) + ";");
        e.indent(-1);
        e.line("}");
    }
    e.line("else { return; }");
    e.line("const float hgx = (float)bv_gx, hgy = (float)bv_gy, hgz = (float)bv_gz;");
    for (const char* a : {"x", "y"}) {
        const std::string s = a;
        e.line("float r" + s + " = g" + s + " - bR" + s + ";");
        e.line("if (bv_p" + s + " != 0) {");
        e.line("    r" + s + " = g" + s + " - (bR" + s + " - hg" + s + " * floor(bR" + s + " / hg" + s + "));");
        e.line("    if (r" + s + " > hg" + s + " / 2.0f) r" + s + " -= hg" + s + ";");
        e.line("    if (r" + s + " < -(hg" + s + " / 2.0f)) r" + s + " += hg" + s + ";");
        e.line("}");
    }
    if (dim == 2) {
        e.line("const float wx = bUx - bOmegaz * ry;");
        e.line("const float wy = bUy + bOmegaz * rx;");
        e.line("const float wz = 0.0f;");
    } else {
        e.line("float rz = gz - bRz;");
        e.line("if (bv_pz != 0) {");
        e.line("    rz = gz - (bRz - hgz * floor(bRz / hgz));");
        e.line("    if (rz > hgz / 2.0f) rz -= hgz;");
        e.line("    if (rz < -(hgz / 2.0f)) rz += hgz;");
        e.line("}");
        e.line("const float wx = bUx + (bOmegay * rz - bOmegaz * ry);");
        e.line("const float wy = bUy + (bOmegaz * rx - bOmegax * rz);");
        e.line("const float wz = bUz + (bOmegax * ry - bOmegay * rx);");
    }
}
bool module_on(const ProgramPlan& plan, const char* name) {
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [&](const Module* m) { return m->name == name; });
}

}

KernelInfo emit_activation_density_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string cell = "act_cell_" + s, out = "act_rho_" + s, count = "act_count_" + s;
    const std::string parity = "parity_" + s;
    const std::string p0 = c.index.literal(c.block.padded()[0]), p1 = c.index.literal(c.block.padded()[1]);
    const std::string p01 = c.index.literal(static_cast<std::uint64_t>(c.block.padded()[0]) * c.block.padded()[1]);
    CallArgs a;
    a.parity = parity;
    const std::string call = primitive_call(generator, c, Primitive::load_out, a);
    const bool scalar = !c.scalar_field.empty();

    KernelInfo info;
    info.name = (scalar ? "activation_scalar_" : "activation_density_") + s;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    std::vector<ArgLine> args;
    args.push_back({KernelArg{cell, ArgType::buffer_const, c.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::output, cell, 0}}, "const GLOBAL index_t* restrict " + cell});
    args.push_back({output_arg(out, ArgType::buffer, Elem::f32), "GLOBAL float* restrict " + out});
    args.push_back({output_arg(count, ArgType::u32, Elem::u32), ""});
    args.push_back({KernelArg{pop, ArgType::buffer_const, c.storage, {ArgSource::Kind::population, s, 0}}, ""});
    args.push_back({KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}}, ""});
    args.push_back({KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}}, ""});

    e.section("framework", "geometry");
    e.line(head_text(info.name, args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)" + count + ") return;");
    e.line("const uint i = (uint)get_global_id(0);");
    e.line("const index_t n = " + cell + "[i];");
    e.line("const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("float pop[" + q + "];");
    e.line("for (int k = 0; k < " + q + "; k++) pop[k] = 0.0f;");
    e.line(call);
    e.line("float sum = pop[0];");
    e.line("for (int k = 1; k < " + q + "; k++) sum += pop[k];");
    e.line(out + "[i] = sum + " + (scalar ? s + "_REF" : std::string("1.0f")) + ";");
    e.indent(-1);
    e.line("}");
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

KernelInfo emit_activation_store_kernel(Emitter& e, const SetContext& c, std::string_view generator, const ProgramPlan& plan, const KernelFrontEnd& fe) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const int dim = c.lat.dim;
    const std::string pop = "pop_" + s;
    const std::string cell = "act_cell_" + s, rho = "act_rho_" + s, count = "act_count_" + s;
    const std::string parity = "parity_" + s;
    const std::string p0 = c.index.literal(c.block.padded()[0]), p1 = c.index.literal(c.block.padded()[1]);
    const std::string p01 = c.index.literal(static_cast<std::uint64_t>(c.block.padded()[0]) * c.block.padded()[1]);
    CallArgs a;
    a.parity = "1u - " + parity;
    const std::string call = primitive_call(generator, c, Primitive::store_out, a);

    std::vector<PlacedFragment> frags;
    const bool scalar = !c.scalar_field.empty();
    for (const KernelPlan& kp : plan.kernels) {
        if (scalar) break;
        if (std::find(kp.sets.begin(), kp.sets.end(), s) == kp.sets.end()) continue;
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::force) - 1])
            for (const PlacedFragment& pf : g.fragments) frags.push_back(pf);
        break;
    }
    KernelPlan kp;
    kp.name = "activation_store_" + s;
    kp.instance = "view";
    std::vector<std::string> fields;
    std::vector<std::string> texts;
    std::vector<std::pair<std::string, std::string>> temps;
    for (const PlacedFragment& pf : frags) {
        const FragmentDecl& d = *pf.decl;
        const auto it = d.file ? pf.module->fragment_text.find(*d.file) : pf.module->fragment_text.end();
        if (it == pf.module->fragment_text.end())
            throw Error(ErrorKind::Configuration, "IO-6 (b): the force fragment '" + d.id + "' of module '" + pf.module->name + "' has no file, and the activation of a moving body can only copy a fragment that has one");
        for (const Access& x : d.reads) {
            if (x.kind == Access::Kind::param) {
                if (std::find(kp.params.begin(), kp.params.end(), x.name) == kp.params.end()) kp.params.push_back(x.name);
            } else if (x.kind == Access::Kind::field) {
                if (std::find(fields.begin(), fields.end(), x.name) == fields.end()) fields.push_back(x.name);
            } else if (x.kind == Access::Kind::local && x.set != s && plan.sets.count(x.set) != 0 && !plan.sets.at(x.set).hydro && x.name == scalar_moment_field(plan, x.set)) {
                if (std::find(temps.begin(), temps.end(), std::make_pair(x.set, x.name)) == temps.end()) temps.emplace_back(x.set, x.name);
            } else if (x.kind != Access::Kind::celltype && x.kind != Access::Kind::force) {
                throw Error(ErrorKind::Configuration, "IO-6 (b): the force fragment '" + d.id + "' of module '" + pf.module->name + "' reads '" + x.text + "', which the activation of a moving body does not provide (celltype, F, P.*, fields at the own cell)");
            }
        }
        texts.push_back(normalise_fragment_text(it->second));
    }
    std::sort(fields.begin(), fields.end());
    kp.fields = fields;
    const KernelInfo sig = fe.signature(kp, plan);

    std::vector<ArgLine> args;
    args.push_back({KernelArg{cell, ArgType::buffer_const, c.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::output, cell, 0}}, "const GLOBAL index_t* restrict " + cell});
    args.push_back({output_arg(rho, ArgType::buffer_const, Elem::f32), "const GLOBAL float* restrict " + rho});
    const std::string temp = "act_temp_" + s;
    if (!temps.empty()) args.push_back({output_arg(temp, ArgType::buffer_const, Elem::f32), "const GLOBAL float* restrict " + temp});
    args.push_back({output_arg(count, ArgType::u32, Elem::u32), ""});
    args.push_back({output_arg("act_body_" + s, ArgType::u32, Elem::u32), ""});
    for (const char* n : {"bv_ox", "bv_oy", "bv_oz", "bv_gx", "bv_gy", "bv_gz", "bv_px", "bv_py", "bv_pz"}) args.push_back({output_arg(n, ArgType::i32, Elem::i32), ""});
    args.push_back({KernelArg{pop, ArgType::buffer, c.storage, {ArgSource::Kind::population, s, 0}}, ""});
    for (const KernelArg& x : sig.args) args.push_back({x, ""});
    args.push_back({KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}}, ""});
    body_param_args(args);

    std::string members, init;
    for (const std::string& n : kp.params) {
        const ParamDecl* decl = nullptr;
        for (const Module* m : plan.active.modules)
            for (const ParamDecl& p : m->params)
                if (p.name == n) decl = &p;
        const auto cfg = plan.config.params.find(n);
        if (decl == nullptr || decl->type == ParamType::f32_array || (cfg != plan.config.params.end() && cfg->second.fold))
            throw Error(ErrorKind::Configuration, "IO-6 (b): the force parameter '" + n + "' is an array or folded into the kernel text; the activation of a moving body does not support that");
        members += std::string(" ") + (decl->type == ParamType::i32 ? "int " : "float ") + n + (decl->type == ParamType::vec3 ? "[3]" : "") + ";";
        init += (init.empty() ? "" : ", ") + (decl->type == ParamType::vec3 ? "{ p_" + n + "_0, p_" + n + "_1, p_" + n + "_2 }" : "p_" + n);
    }

    e.section("framework", "geometry");
    if (!kp.params.empty()) e.line("struct params_" + kp.name + " {" + members + " };");
    e.line(head_text(kp.name, args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)" + count + ") return;");
    e.line("const uint i = (uint)get_global_id(0);");
    e.line("const index_t n = " + cell + "[i];");
    e.line("const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    if (!kp.params.empty()) e.line("const struct params_" + kp.name + " P = { " + init + " };");
    e.line("const celltype_t celltype = FIELD_READ(celltype, n);");
    e.line("const float rho_a = " + rho + "[i];");
    e.line("const uint body_id = act_body_" + s + ";");
    global_coordinates(e, c.block);
    wall_velocity(e, "body_id", dim);
    if (scalar) {
        e.line("float ua[3];");
        e.line("ua[0] = wx;");
        e.line("ua[1] = wy;");
        e.line(dim == 3 ? "ua[2] = wz;" : "ua[2] = 0.0f;");
        e.line("float pop[" + q + "];");
        e.line(s + "_feq_from_moments(rho_a, ua, pop);");
    } else {
        for (const auto& [tset, tname] : temps) {
            e.line("struct locals_" + tset + " " + tset + ";");
            e.line(tset + "." + tname + " = " + temp + "[i];");
        }
        e.line("float F[3] = { 0.0f, 0.0f, 0.0f };");
        for (std::size_t i = 0; i < frags.size(); ++i) emit_text_fragment(e, frags[i], texts[i]);
        e.line("float ut[3];");
        e.line("ut[0] = wx - F[0] / (2.0f * rho_a);");
        e.line("ut[1] = wy - F[1] / (2.0f * rho_a);");
        e.line(dim == 3 ? "ut[2] = wz - F[2] / (2.0f * rho_a);" : "ut[2] = 0.0f;");
        e.line("float pop[" + q + "];");
        e.line(s + "_feq_from_moments(rho_a, ut, pop);");
    }
    e.line(call);
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = kp.name;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

KernelInfo emit_activation_cover_kernel(Emitter& e, const SetContext& c, const ProgramPlan& plan) {
    const std::string& s = c.set.name;
    const std::string fld = "fld_" + c.scalar_field;
    const FieldSpec* f = plan.registry.fields.find(c.scalar_field);
    if (f == nullptr) throw Error(ErrorKind::Configuration, "EXT-50: the temperature field '" + c.scalar_field + "' of set '" + s + "' is not in the registry");
    const std::string cell = "cov_cell_" + s, count = "cov_count_" + s, value = "cov_value_" + s;
    std::vector<ArgLine> args;
    args.push_back({KernelArg{cell, ArgType::buffer_const, c.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::output, cell, 0}}, "const GLOBAL index_t* restrict " + cell});
    args.push_back({output_arg(count, ArgType::u32, Elem::u32), ""});
    args.push_back({output_arg(value, ArgType::f32, Elem::f32), ""});
    args.push_back({KernelArg{fld, ArgType::buffer, f->elem, {ArgSource::Kind::field, c.scalar_field, 0}}, ""});
    e.section("framework", "geometry");
    e.line(head_text("activation_cover_" + s, args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)" + count + ") return;");
    e.line("const index_t n = " + cell + "[get_global_id(0)];");
    e.line(fld + "_st(" + fld + ", (ulong)n, " + value + ");");
    e.indent(-1);
    e.line("}");
    KernelInfo info;
    info.name = "activation_cover_" + s;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

KernelInfo emit_activation_input_kernel(Emitter& e, const SetContext& c, const ProgramPlan& plan) {
    const std::string& s = c.set.name;
    const std::string fld = "fld_" + c.scalar_field;
    const FieldSpec* f = plan.registry.fields.find(c.scalar_field);
    if (f == nullptr) throw Error(ErrorKind::Configuration, "EXT-50: the temperature field '" + c.scalar_field + "' of set '" + s + "' is not in the registry");
    const std::string cell = "inp_cell_" + s, out = "inp_val_" + s, count = "inp_count_" + s;
    std::vector<ArgLine> args;
    args.push_back({KernelArg{cell, ArgType::buffer_const, c.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::output, cell, 0}}, "const GLOBAL index_t* restrict " + cell});
    args.push_back({output_arg(out, ArgType::buffer, Elem::f32), "GLOBAL float* restrict " + out});
    args.push_back({output_arg(count, ArgType::u32, Elem::u32), ""});
    args.push_back({KernelArg{fld, ArgType::buffer_const, f->elem, {ArgSource::Kind::field, c.scalar_field, 0}}, ""});
    e.section("framework", "geometry");
    e.line(head_text("activation_input_" + s, args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)" + count + ") return;");
    e.line("const uint i = (uint)get_global_id(0);");
    e.line(out + "[i] = " + fld + "_ld(" + fld + ", (ulong)" + cell + "[i]);");
    e.indent(-1);
    e.line("}");
    KernelInfo info;
    info.name = "activation_input_" + s;
    info.domain = c.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

bool has_body_moving(const ProgramPlan& plan) { return module_on(plan, "body.moving"); }

KernelInfo emit_body_velocity_kernel(Emitter& e, const ProgramPlan& plan, const std::string& velocity_set) {
    const SetPlan& sp = plan.sets.at(velocity_set);
    const int dim = sp.lat->dim;
    const BlockGeometry& block = plan.config.block;
    const FieldSpec* u = plan.registry.fields.find("u");
    if (u == nullptr) throw Error(ErrorKind::Configuration, "IO-6 (a): module body.moving needs the field u");
    const bool index64 = block.index64();

    std::vector<ArgLine> args;
    args.push_back({KernelArg{"fld_u", ArgType::buffer, u->elem, {ArgSource::Kind::field, "u", 0}}, ""});
    args.push_back({KernelArg{"fld_body_cells", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::field, "body_cells", 0}}, ""});
    args.push_back({KernelArg{"sp_body_cells_list", ArgType::buffer_const, index64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_list, "body_cells", 0}}, ""});
    args.push_back({KernelArg{"sp_body_cells_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "body_cells", 0}}, ""});
    for (const char* n : {"bv_ox", "bv_oy", "bv_oz", "bv_gx", "bv_gy", "bv_gz", "bv_px", "bv_py", "bv_pz"}) args.push_back({output_arg(n, ArgType::i32, Elem::i32), ""});
    body_param_args(args);

    const std::string p0 = std::to_string(block.padded()[0]) + (index64 ? "ul" : "u"), p1 = std::to_string(block.padded()[1]) + (index64 ? "ul" : "u");
    const std::string p01 = std::to_string(static_cast<std::uint64_t>(block.padded()[0]) * block.padded()[1]) + (index64 ? "ul" : "u");
    e.section("framework", "geometry");
    e.line(head_text("body_velocity", args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)sp_body_cells_count) return;");
    e.line("const uint entry = (uint)get_global_id(0);");
    e.line("const index_t n = sp_body_cells_list[entry];");
    e.line("const uint body_id = fld_body_cells_ld(fld_body_cells, (ulong)entry);");
    e.line("const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    global_coordinates(e, block);
    wall_velocity(e, "body_id", dim);
    e.line("fld_u_st(fld_u, (ulong)n, wx);");
    e.line("fld_u_st(fld_u, (ulong)N_PAD + (ulong)n, wy);");
    if (dim == 3) e.line("fld_u_st(fld_u, 2ul * (ulong)N_PAD + (ulong)n, wz);");
    e.indent(-1);
    e.line("}");

    KernelInfo info;
    info.name = "body_velocity";
    info.domain = block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

KernelInfo emit_scatter_celltype_kernel(Emitter& e, const ProgramPlan& plan) {
    const bool index64 = plan.config.block.index64();
    std::vector<ArgLine> args;
    args.push_back({KernelArg{"sc_dst", ArgType::buffer, plan.registry.celltypes.elem(), {ArgSource::Kind::output, "sc_dst", 0}}, "GLOBAL fld_celltype_t* restrict sc_dst"});
    args.push_back({KernelArg{"sc_pairs", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::output, "sc_pairs", 0}}, "const GLOBAL uint* restrict sc_pairs"});
    args.push_back({output_arg("sc_count", ArgType::u32, Elem::u32), ""});
    e.section("framework", "geometry");
    e.line(head_text("scatter_celltype", args));
    e.line("{");
    e.indent(1);
    e.line("if (get_global_id(0) >= (size_t)sc_count) return;");
    e.line("const uint i = (uint)get_global_id(0);");
    if (index64) {
        e.line("const ulong n = ((ulong)sc_pairs[3u * i + 1u] << 32) | (ulong)sc_pairs[3u * i];");
        e.line("const uint w = sc_pairs[3u * i + 2u];");
    } else {
        e.line("const ulong n = (ulong)sc_pairs[2u * i];");
        e.line("const uint w = sc_pairs[2u * i + 1u];");
    }
    e.line("fld_celltype_st(sc_dst, n, (celltype_t)w);");
    e.indent(-1);
    e.line("}");
    KernelInfo info;
    info.name = "scatter_celltype";
    info.domain = plan.config.block.owned;
    info.role = KernelRole::view;
    info.instance = "view";
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

}
