#include "model/program/force_pass.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <string>
#include <utility>

#include "model/assembler/bricks.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

namespace {

bool module_active(const ProgramPlan& plan, const char* name) {
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [&](const Module* m) { return m->name == name; });
}

[[noreturn]] void refuse(const Module& m, const FragmentDecl& d, const Access& a, const char* what) {
    throw AssemblyError(ErrorCode::E_ACCESS_FORM, "CORE-21", m.name, d.pos,
                        "fragment '" + d.id + "' of module '" + m.name + "' " + what + " '" + a.text +
                            "', which the force pass does not have when it recomputes the wall density (it provides celltype, nb, fields, <set>.pop and <set>.rho_w)");
}

bool writes_rho_w(const FragmentDecl& d, const std::string& set) {
    return std::any_of(d.writes.begin(), d.writes.end(), [&](const Access& a) { return a.kind == Access::Kind::local && a.set == set && a.name == "rho_w"; });
}

std::string fnum(int c) { return c == 0 ? "0.0f" : (c > 0 ? "1.0f" : "-1.0f"); }
std::string hnum(int c) { return c == 0 ? "0.0f" : (c > 0 ? "0.5f" : "-0.5f"); }

std::string limbs(std::uint32_t k) { return "&a" + std::to_string(k) + "_lo, &a" + std::to_string(k) + "_hi"; }

void acc(Emitter& e, std::uint32_t c, const std::string& value, const char* scale) {
    const std::string C = std::to_string(c);
    e.line("turbolbm_acc(&a" + C + "_lo, &a" + C + "_hi, turbolbm_fx(" + value + ", " + scale + ", &bad));");
}

void emit_link_blocks(Emitter& e, const Lattice& lat, const ModelConfig& cfg, const std::string& s, bool moving, bool ibb, bool body_moving, const std::string& nbf) {
    const auto nb_at = [&](const std::string& k) { return nbf + "(n, xyz, " + k + ")"; };
    const char* axis[3] = {"x", "y", "z"};
    const std::array<std::uint32_t, 3> pad = cfg.block.pad();
    for (int i = 1; i < lat.q; ++i) {
        const std::string I = std::to_string(i);
        const int c[3] = {lat.c[static_cast<std::size_t>(i)][0], lat.c[static_cast<std::size_t>(i)][1], lat.c[static_cast<std::size_t>(i)][2]};
        const float w = static_cast<float>(lat.w[static_cast<std::size_t>(i)]);
        std::string twow[3];
        for (int a = 0; a < 3; ++a) twow[a] = hex_float_literal(2.0f * w * static_cast<float>(c[a]));
        e.line("if (b" + I + ") {");
        e.indent(1);
        e.line("float ux = 0.0f, uy = 0.0f, uz = 0.0f;");
        if (moving) {
            e.line("if (CELL_KIND(w" + I + ") == KIND_MOVING_WALL) {");
            e.indent(1);
            for (int a = 0; a < lat.dim; ++a)
                e.line(std::string("u") + axis[a] + " = fld_u_ld(fld_u, (ulong)" + std::to_string(a) + " * N_PAD + (ulong)" + nb_at(I) + ");");
            e.indent(-1);
            e.line("}");
        }
        e.line(std::string(ibb ? "float" : "const float") + " fo = po[" + I + "];");
        e.line("const float cu = " + fnum(c[0]) + " * ux + " + fnum(c[1]) + " * uy + " + fnum(c[2]) + " * uz;");
        e.line(std::string(ibb ? "float" : "const float") + " fb = fo - 6.0f * " + hex_float_literal(w) + " * rw * cu;");
        if (ibb) {
            const std::string O = std::to_string(lat.opp[static_cast<std::size_t>(i)]);
            e.line("if (ie >= 0) {");
            e.indent(1);
            e.line("const float qq = FIELD_READ_C(ibb_q, ie, " + I + ");");
            e.line("const celltype_t cf = fld_celltype_ld(fld_celltype, (ulong)" + nb_at(O) + ");");
            e.line("if (qq != 0.5f && " + s + "_is_updated(cf) && !" + s + "_is_wall_like(cf)) {");
            e.indent(1);
            e.line("const float tq = 2.0f * qq;");
            e.line("if (qq < 0.5f) fb = tq * po[" + I + "] + (1.0f - tq) * pin[" + I + "];");
            e.line("else fo = tq * pin[" + O + "] - (tq - 1.0f) * po[" + O + "];");
            e.indent(-1);
            e.line("}");
            e.indent(-1);
            e.line("}");
        }
        e.line("const float sp = fo + fb;");
        e.line("const float dm = fo - fb;");
        for (int a = 0; a < 3; ++a) e.line(std::string("const float p") + axis[a] + " = sp * " + fnum(c[a]) + " - dm * u" + axis[a] + ";");
        for (int a = 0; a < 3; ++a) {
            std::string g = std::string("(int)xyz.") + axis[a] + " + fp_o" + axis[a];
            if (pad[static_cast<std::size_t>(a)] != 0) g += " - " + std::to_string(pad[static_cast<std::size_t>(a)]);
            e.line(std::string(body_moving ? "float r" : "const float r") + axis[a] + " = ((float)(" + g + ") + " + hnum(c[a]) + ") - fp_r" + axis[a] + ";");
        }
        if (body_moving)
            for (int a = 0; a < 3; ++a)
                e.line(std::string("if (fp_g") + axis[a] + " > 0) { const float gf = (float)fp_g" + axis[a] + "; r" + axis[a] + " -= gf * round(r" + axis[a] + " / gf); }");
        acc(e, 0, "px", "fp_sf");
        acc(e, 1, "py", "fp_sf");
        acc(e, 2, "pz", "fp_sf");
        acc(e, 3, "ry * pz - rz * py", "fp_st");
        acc(e, 4, "rz * px - rx * pz", "fp_st");
        acc(e, 5, "rx * py - ry * px", "fp_st");
        acc(e, 6, twow[0], "fp_sf");
        acc(e, 7, twow[1], "fp_sf");
        acc(e, 8, twow[2], "fp_sf");
        acc(e, 9, "ry * " + twow[2] + " - rz * " + twow[1], "fp_st");
        acc(e, 10, "rz * " + twow[0] + " - rx * " + twow[2], "fp_st");
        acc(e, 11, "rx * " + twow[1] + " - ry * " + twow[0], "fp_st");
        e.line("turbolbm_acc(" + limbs(12) + ", 1l);");
        e.indent(-1);
        e.line("}");
    }
}

}

bool has_force(const ProgramPlan& plan, const std::string& set) {
    if (!module_active(plan, "observe.force")) return false;
    const auto it = plan.sets.find(set);
    if (it == plan.sets.end() || !it->second.hydro) return false;
    const std::string& g = it->second.generator;
    return g == "streaming.inplace" || g == "streaming.two_array";
}

std::vector<PlacedFragment> rho_w_fragments(const ProgramPlan& plan, const std::string& set) {
    std::vector<PlacedFragment> all;
    for (const KernelPlan& kp : plan.kernels) {
        if (std::find(kp.sets.begin(), kp.sets.end(), set) == kp.sets.end()) continue;
        for (const StageGroup& g : kp.stages[static_cast<std::size_t>(Stage::incoming) - 1])
            for (const PlacedFragment& pf : g.fragments)
                if (pf.decl->set == set) all.push_back(pf);
        break;
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < all.size(); ++i)
        if (writes_rho_w(*all[i].decl, set)) count = i + 1;
    all.resize(count);
    for (const PlacedFragment& pf : all) {
        const Module& m = *pf.module;
        const FragmentDecl& d = *pf.decl;
        if (!d.file || m.fragment_text.find(*d.file) == m.fragment_text.end()) {
            Access none;
            none.text = d.file ? *d.file : "(generated)";
            throw AssemblyError(ErrorCode::E_ACCESS_FORM, "CORE-21", m.name, d.pos,
                                "fragment '" + d.id + "' of module '" + m.name + "' has no file; the force pass can only copy a fragment that has one (access '" + none.text + "')");
        }
        for (const Access& a : d.reads) {
            switch (a.kind) {
                case Access::Kind::celltype:
                case Access::Kind::nb:
                case Access::Kind::field: break;
                case Access::Kind::local:
                    if (a.set == set && (a.name == "pop" || a.name == "rho_w")) break;
                    refuse(m, d, a, "declares a read of");
                default: refuse(m, d, a, "declares a read of");
            }
        }
        for (const Access& a : d.writes)
            if (!(a.kind == Access::Kind::local && a.set == set && (a.name == "pop" || a.name == "rho_w"))) refuse(m, d, a, "declares a write of");
    }
    return all;
}

namespace {

struct ForceSetup {
    const ModelConfig& cfg;
    const Lattice& lat;
    const std::unique_ptr<IndexEmitter> linear;
    const SetContext ctx;
    const bool moving, body_ids, ibb;
    const std::string q, parity;
    std::vector<PlacedFragment> frags;
    std::vector<std::string> texts;
    std::string nbf, cell_test, load_out, load_in, load_ibb;
    KernelInfo info;

    ForceSetup(Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, const std::string& s, const std::string& kname)
        : cfg(plan.config), lat(*plan.sets.at(s).lat), linear(make_index_emitter(cfg.block, LaunchShape::linear)),
          ctx{*plan.sets.at(s).decl, lat, plan.sets.at(s).storage, cfg.wall, *linear, plan.registry.celltypes, cfg.block}, moving(module_active(plan, "boundary.moving_wall")),
          body_ids(module_active(plan, "observe.body_ids")), ibb(module_active(plan, "boundary.interpolated")), q(std::to_string(lat.q)), parity("parity_" + s) {
        const SetPlan& sp = plan.sets.at(s);
        frags = rho_w_fragments(plan, s);
        std::vector<std::string> nbx = {"n"};
        for (int k = 1; k < lat.q; ++k) {
            const auto& c = lat.c[static_cast<std::size_t>(k)];
            nbx.push_back(fe.index().neighbour(c[0], c[1], c[2]));
        }
        nbf = emit_nb_function(e, nbx);
        for (const PlacedFragment& pf : frags) texts.push_back(substitute_nb(normalise_fragment_text(pf.module->fragment_text.at(*pf.decl->file)), nbf, pf.module->name, *pf.decl->file));

        KernelPlan kp;
        kp.name = kname;
        kp.instance = "view";
        std::set<std::string> fields;
        if (moving) fields.insert("u");
        if (body_ids) fields.insert("body_id");
        if (ibb) fields.insert("ibb_q");
        for (const PlacedFragment& pf : frags)
            for (const Access& a : pf.decl->reads)
                if (a.kind == Access::Kind::field) fields.insert(a.name);
        kp.fields.assign(fields.begin(), fields.end());
        const KernelInfo sig = fe.signature(kp, plan);

        info = reduce_view_info(kname);
        info.domain = cfg.block.owned;
        info.args.push_back(KernelArg{"red_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "red_part", 0}});
        info.args.push_back(KernelArg{"pop_" + s, ArgType::buffer_const, sp.storage, {ArgSource::Kind::population, s, 0}});
        for (const KernelArg& a : sig.args) info.args.push_back(a);
        info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});

        CallArgs out_args;
        out_args.parity = parity;
        out_args.pop = "po";
        CallArgs in_args;
        in_args.parity = parity;
        in_args.pop = s + ".pop";
        load_out = primitive_call(sp.generator, ctx, Primitive::load_out, out_args);
        load_in = frags.empty() ? std::string() : primitive_call(sp.generator, ctx, Primitive::load_in, in_args);
        CallArgs ibb_args;
        ibb_args.parity = parity;
        ibb_args.pop = "pin";
        load_ibb = ibb ? primitive_call(sp.generator, ctx, Primitive::load_in, ibb_args) : std::string();
        const std::string updated = ctx.ct.find("phase") != nullptr ? " && " + s + "_is_updated(celltype)" : std::string();
        cell_test = sp.generator == "streaming.inplace" ? "if (CELL_KIND(celltype) == KIND_FLUID && CELL_HAS(celltype, wall_adjacent)" + updated + ") {" : "if (CELL_KIND(celltype) == KIND_FLUID" + updated + ") {";
    }

    std::string nb_at(const std::string& k) const { return nbf + "(n, xyz, " + k + ")"; }

    void emit_rho_w(Emitter& e, const std::string& s) const {
        if (frags.empty()) return;
        e.line("{");
        e.indent(1);
        e.line("struct locals_" + s + " " + s + ";");
        e.line(s + ".rho_w = 1.0f;");
        e.line(load_in);
        for (std::size_t i = 0; i < frags.size(); ++i) {
            emit_text_fragment(e, frags[i], texts[i]);
            e.section("framework", "reduce");
        }
        e.line("rw = " + s + ".rho_w;");
        e.indent(-1);
        e.line("}");
    }
};

}

KernelInfo emit_force_kernel(Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, const std::string& s) {
    ForceSetup f(e, plan, fe, s, "force_" + s);
    const bool body_moving = module_active(plan, "body.moving");
    const std::uint32_t nc = kForceComponents;
    const std::uint64_t owned = static_cast<std::uint64_t>(f.cfg.block.owned[0]) * f.cfg.block.owned[1] * f.cfg.block.owned[2];
    KernelInfo& info = f.info;
    const auto scalar = [&](const char* name, ArgType t) {
        info.args.push_back(KernelArg{name, t, t == ArgType::f32 ? Elem::f32 : (t == ArgType::i32 ? Elem::i32 : Elem::u32), {ArgSource::Kind::output, name, 0}});
    };
    for (const char* n : {"fp_body", "fp_mask", "fp_value"}) scalar(n, ArgType::u32);
    for (const char* n : {"fp_ox", "fp_oy", "fp_oz"}) scalar(n, ArgType::i32);
    for (const char* n : {"fp_rx", "fp_ry", "fp_rz"}) scalar(n, ArgType::f32);
    for (const char* n : {"fp_sf", "fp_st"}) scalar(n, ArgType::i32);
    if (body_moving)
        for (const char* n : {"fp_gx", "fp_gy", "fp_gz"}) scalar(n, ArgType::i32);

    e.section("framework", "reduce");
    std::string head = "KERNEL void force_" + s + "(";
    for (std::size_t i = 0; i < info.args.size(); ++i) {
        head += (i ? ", " : "") + (info.args[i].name == "red_part" ? std::string("GLOBAL ulong* restrict red_part") : kernel_arg_text(info.args[i]));
    }
    e.line(head + ")");
    e.line("{");
    e.indent(1);
    e.line("__local ulong red_lo[256];");
    e.line("__local ulong red_hi[256];");
    for (std::uint32_t c = 0; c < nc; ++c) e.line("ulong a" + std::to_string(c) + "_lo = 0ul, a" + std::to_string(c) + "_hi = 0ul;");
    e.line("uint bad = 0u;");
    e.line("const ulong gid = (ulong)get_global_id(0);");
    e.line("if (gid < " + std::to_string(owned) + "ul) {");
    e.indent(1);
    for (const std::string& l : reduce_cell_lines(f.ctx)) e.line(l);
    e.line("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line(f.cell_test);
    e.indent(1);
    for (int i = 1; i < f.lat.q; ++i) {
        const std::string I = std::to_string(i);
        const std::string sel = "(((uint)w" + I + " & fp_mask) == fp_value)";
        const std::string m = f.body_ids ? "(fp_mask != 0u ? " + sel + " : turbolbm_in_body(sp_body_id_key, sp_body_id_val, sp_body_id_bits, fld_body_id, " + f.nb_at(I) + ", fp_body))" : sel;
        e.line("const celltype_t w" + I + " = fld_celltype_ld(fld_celltype, (ulong)" + f.nb_at(I) + ");");
        e.line("const bool b" + I + " = (CELL_KIND(w" + I + ") == KIND_WALL || CELL_KIND(w" + I + ") == KIND_MOVING_WALL) && " + m + ";");
    }
    {
        std::string any = "if (b1";
        for (int i = 2; i < f.lat.q; ++i) any += " || b" + std::to_string(i);
        e.line(any + ") {");
    }
    e.indent(1);
    e.line("float po[" + f.q + "];");
    e.line(f.load_out);
    e.line("float rw = 1.0f;");
    f.emit_rho_w(e, s);
    if (f.ibb) {
        e.line("const int ie = sparse_find(ibb_q, n);");
        e.line("float pin[" + f.q + "];");
        e.line("if (ie >= 0) {");
        e.indent(1);
        e.line(f.load_ibb);
        e.indent(-1);
        e.line("}");
    }
    emit_link_blocks(e, f.lat, f.cfg, s, f.moving, f.ibb, body_moving, f.nbf);
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_acc(" + limbs(nc - 1) + ", (long)bad);");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    for (std::uint32_t c = 0; c < nc; ++c)
        e.line("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * (grp * " + std::to_string(nc) + "ul + " + std::to_string(c) + "ul));");
    e.indent(-1);
    e.line("}");
    return info;
}

bool has_fwall(const ProgramPlan& plan, const std::string& set) { return set == "f" && has_force(plan, set) && module_active(plan, "observe.force_wall"); }

KernelInfo emit_fwall_kernel(Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, const std::string& s) {
    ForceSetup f(e, plan, fe, s, "fwall_" + s);
    const std::uint32_t nc = kForceComponents;
    KernelInfo& info = f.info;
    info.args.push_back(KernelArg{"sp_force_cells_list", ArgType::buffer_const, f.cfg.block.index64() ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_list, "force_cells", 0}});
    info.args.push_back(KernelArg{"sp_force_cells_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "force_cells", 0}});
    info.args.push_back(KernelArg{"fw_bodies", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::output, "fw_bodies", 0}});
    info.args.push_back(KernelArg{"fw_nbody", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "fw_nbody", 0}});
    for (const char* n : {"fp_ox", "fp_oy", "fp_oz", "fp_sf"}) info.args.push_back(KernelArg{n, ArgType::i32, Elem::i32, {ArgSource::Kind::output, n, 0}});

    const auto body_test = [&](const std::string& I) {
        const std::string sel = "(((uint)w" + I + " & fp_mask) == fp_value)";
        return "l" + I + " && " + (f.body_ids ? "(fp_mask != 0u ? " + sel + " : d" + I + " == fp_body)" : sel);
    };
    const auto body_words = [&]() {
        if (f.body_ids) e.line("const uint fp_body = fw_bodies[8u * j];");
        e.line("const uint fp_mask = fw_bodies[8u * j + 1u];");
        e.line("const uint fp_value = fw_bodies[8u * j + 2u];");
    };

    const std::array<std::uint32_t, 3> padded = f.cfg.block.padded();
    const std::string sfx = f.cfg.block.index64() ? "ul" : "u";
    const std::string p0 = std::to_string(padded[0]) + sfx, p1 = std::to_string(padded[1]) + sfx, p01 = std::to_string(static_cast<std::uint64_t>(padded[0]) * padded[1]) + sfx;

    e.section("framework", "reduce");
    std::string head = "KERNEL void fwall_" + s + "(";
    for (std::size_t i = 0; i < info.args.size(); ++i) {
        const std::string& n = info.args[i].name;
        std::string t;
        if (n == "red_part") t = "GLOBAL ulong* restrict red_part";
        else if (n == "sp_force_cells_list") t = "const GLOBAL index_t* restrict sp_force_cells_list";
        else if (n == "fw_bodies") t = "const GLOBAL uint* restrict fw_bodies";
        else t = kernel_arg_text(info.args[i]);
        head += (i ? ", " : "") + t;
    }
    e.line(head + ")");
    e.line("{");
    e.indent(1);
    e.line("__local ulong red_lo[256];");
    e.line("__local ulong red_hi[256];");
    e.line("const ulong gid = (ulong)get_global_id(0);");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    if (f.body_ids) {
        e.line("bool by_id = false;");
        e.line("for (uint j = 0u; j < fw_nbody; j++) by_id = by_id || fw_bodies[8u * j + 1u] == 0u;");
    }
    e.line("index_t n = (index_t)0;");
    e.line("uint4 xyz = (uint4)(0u, 0u, 0u, 0u);");
    for (int i = 1; i < f.lat.q; ++i) {
        const std::string I = std::to_string(i);
        e.line("celltype_t w" + I + " = (celltype_t)0;");
        e.line("bool l" + I + " = false;");
        if (f.body_ids) e.line("uint d" + I + " = 0u;");
    }
    e.line("bool hit = false;");
    e.line("float po[" + f.q + "];");
    e.line("float rw = 1.0f;");
    if (f.ibb) {
        e.line("int ie = -1;");
        e.line("float pin[" + f.q + "];");
    }
    e.line("if (gid < (ulong)sp_force_cells_count) {");
    e.indent(1);
    e.line("n = sp_force_cells_list[gid];");
    if (has_bricks(f.cfg.block.brick)) e.line("xyz = brick_xyz((uint)n);");
    else e.line("xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    e.line("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line(f.cell_test);
    e.indent(1);
    for (int i = 1; i < f.lat.q; ++i) {
        const std::string I = std::to_string(i);
        e.line("w" + I + " = fld_celltype_ld(fld_celltype, (ulong)" + f.nb_at(I) + ");");
        e.line("l" + I + " = CELL_KIND(w" + I + ") == KIND_WALL || CELL_KIND(w" + I + ") == KIND_MOVING_WALL;");
        if (f.body_ids)
            e.line("if (l" + I + " && by_id) { const int de = turbolbm_sparse_find(sp_body_id_key, sp_body_id_val, sp_body_id_bits, " + f.nb_at(I) + "); d" + I + " = de >= 0 ? (uint)fld_body_id_ld(fld_body_id, (ulong)de) : 0u; }");
    }
    e.line("for (uint j = 0u; j < fw_nbody; j++) {");
    e.indent(1);
    body_words();
    {
        std::string any = "hit = hit || (" + body_test("1") + ")";
        for (int i = 2; i < f.lat.q; ++i) any += " || (" + body_test(std::to_string(i)) + ")";
        e.line(any + ";");
    }
    e.indent(-1);
    e.line("}");
    e.line("if (hit) {");
    e.indent(1);
    e.line(f.load_out);
    f.emit_rho_w(e, s);
    if (f.ibb) {
        e.line("ie = sparse_find(ibb_q, n);");
        e.line("if (ie >= 0) {");
        e.indent(1);
        e.line(f.load_ibb);
        e.indent(-1);
        e.line("}");
    }
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("for (uint j = 0u; j < fw_nbody; j++) {");
    e.indent(1);
    body_words();
    e.line("const int fp_st = (int)fw_bodies[8u * j + 3u];");
    e.line("const float fp_rx = as_float(fw_bodies[8u * j + 4u]);");
    e.line("const float fp_ry = as_float(fw_bodies[8u * j + 5u]);");
    e.line("const float fp_rz = as_float(fw_bodies[8u * j + 6u]);");
    for (std::uint32_t c = 0; c < nc; ++c) e.line("ulong a" + std::to_string(c) + "_lo = 0ul, a" + std::to_string(c) + "_hi = 0ul;");
    e.line("uint bad = 0u;");
    e.line("if (hit) {");
    e.indent(1);
    for (int i = 1; i < f.lat.q; ++i) {
        const std::string I = std::to_string(i);
        e.line("const bool b" + I + " = " + body_test(I) + ";");
    }
    emit_link_blocks(e, f.lat, f.cfg, s, f.moving, f.ibb, false, f.nbf);
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_acc(" + limbs(nc - 1) + ", (long)bad);");
    for (std::uint32_t c = 0; c < nc; ++c)
        e.line("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * ((grp * (ulong)fw_nbody + (ulong)j) * " + std::to_string(nc) + "ul + " +
               std::to_string(c) + "ul));");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    return info;
}

}
