#include "model/program/fs_kernels.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_streaming/pass_generators.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

namespace {

const Module* active_module(const ProgramPlan& plan, const char* name) {
    for (const Module* m : plan.active.modules)
        if (m->name == name) return m;
    return nullptr;
}

std::vector<std::string> cell_lines(const IndexEmitter& index) {
    Emitter scratch;
    index.emit_every_cell(scratch);
    const std::string text = scratch.text();
    std::vector<std::string> out;
    for (std::size_t b = 0; b < text.size();) {
        const std::size_t e = text.find('\n', b);
        const std::string l = text.substr(b, e == std::string::npos ? std::string::npos : e - b);
        if (l.find("return;") == std::string::npos) out.push_back(l);
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

KernelArg scalar_arg(const char* name, ArgType type, Elem elem) {
    KernelArg a;
    a.name = name;
    a.type = type;
    a.elem = elem;
    a.src = {ArgSource::Kind::output, name, 0};
    return a;
}

}

bool has_fs_curvature(const ProgramPlan& plan) {
    if (active_module(plan, "free_surface") == nullptr) return false;
    return plan.registry.fields.find("fill_level") != nullptr && plan.registry.celltypes.find("phase") != nullptr && plan.registry.celltypes.find("kind") != nullptr;
}

void emit_fs_kernels(Emitter& e, const ProgramPlan& plan, const IndexEmitter& linear, bool helpers, std::vector<KernelInfo>& infos) {
    const BlockGeometry& b = plan.config.block;
    const bool field = plan.registry.fields.find("curvature") != nullptr;
    const BitGroup& kind = *plan.registry.celltypes.find("kind");
    const auto has_kind = [&](const char* v) { return std::find(kind.values.begin(), kind.values.end(), v) != kind.values.end(); };
    const bool has_wall = has_kind("wall"), has_eq = has_kind("equilibrium");
    const std::uint64_t owned = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    const std::uint32_t nc = kFsCurvatureComponents;

    if (!helpers) {
        emit_reduce_helpers(e, plan);
    }

    KernelInfo info = reduce_view_info("fs_curvature");
    info.domain = b.owned;
    info.args.push_back(KernelArg{"red_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "red_part", 0}});
    if (field) info.args.push_back(KernelArg{"fld_curvature", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "curvature", 0}});
    info.args.push_back(KernelArg{"fld_fill_level", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "fill_level", 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(scalar_arg("fs_kt", ArgType::f32, Elem::f32));
    info.args.push_back(scalar_arg("fs_s_abs", ArgType::i32, Elem::i32));
    info.args.push_back(scalar_arg("fs_s_sum", ArgType::i32, Elem::i32));

    const auto lo = [](std::uint32_t k) { return "&a" + std::to_string(k) + "_lo, &a" + std::to_string(k) + "_hi"; };
    e.section("framework", "fs");
    std::string head = "KERNEL void fs_curvature(";
    for (std::size_t i = 0; i < info.args.size(); ++i)
        head += (i ? ", " : "") + (info.args[i].name == "red_part" ? std::string("GLOBAL ulong* restrict red_part") : kernel_arg_text(info.args[i]));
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
    for (const std::string& l : cell_lines(linear)) e.line(l);
    e.line("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("float kap = 0.0f;");
    e.line("if (((uint)celltype & CT_MASK_phase) == PHASE_I) {");
    e.indent(1);
    e.line("const float phi0 = fld_fill_level_ld(fld_fill_level, (ulong)n);");
    e.line("float phi[27];");
    e.line("uint cand = 0u;");
    e.line("phi[13] = phi0;");
    for (int i = 0; i < 27; ++i) {
        if (i == 13) continue;
        const std::string I = std::to_string(i);
        e.line("{");
        e.indent(1);
        e.line("const index_t m = " + linear.neighbour(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1) + ";");
        e.line("const uint kd = CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)m));");
        const std::string load = "fld_fill_level_ld(fld_fill_level, (ulong)m)";
        const std::string bit = "cand |= " + std::to_string(1u << i) + "u;";
        if (has_wall) e.line("if (kd == KIND_WALL) { phi[" + I + "] = phi0; } else {");
        else e.line("{");
        e.indent(1);
        if (has_eq) e.line("phi[" + I + "] = (kd == KIND_EQUILIBRIUM) ? 1.0f : " + load + ";");
        else e.line("phi[" + I + "] = " + load + ";");
        e.line(bit);
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
    }
    e.line("kap = fs_kappa(phi, cand);");
    e.line("turbolbm_acc(" + lo(0) + ", turbolbm_fx(fabs(kap - fs_kt), fs_s_abs, &bad));");
    e.line("turbolbm_acc(" + lo(1) + ", turbolbm_fx(kap, fs_s_sum, &bad));");
    e.line("turbolbm_acc(" + lo(2) + ", 1l);");
    e.indent(-1);
    e.line("}");
    if (field) e.line("fld_curvature_st(fld_curvature, (ulong)n, kap);");
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_acc(" + lo(nc - 1) + ", (long)bad);");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    for (std::uint32_t c = 0; c < nc; ++c)
        e.line("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * (grp * " + std::to_string(nc) + "ul + " + std::to_string(c) + "ul));");
    e.indent(-1);
    e.line("}");
    infos.push_back(std::move(info));

    if (plan.registry.fields.find("mass") != nullptr && plan.registry.fields.find("excess_mass") != nullptr && plan.registry.fields.find("rho") != nullptr && !plan.sets.empty()) {
        const Lattice& lat = *plan.sets.begin()->second.lat;
        const std::uint32_t mc = kFsMassComponents;
        KernelInfo mi = reduce_view_info("fs_mass_total");
        mi.domain = b.owned;
        mi.args.push_back(KernelArg{"red_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "red_part", 0}});
        for (const char* f : {"mass", "excess_mass", "rho", "fill_level"})
            mi.args.push_back(KernelArg{std::string("fld_") + f, ArgType::buffer_const, plan.registry.fields.find(f)->elem, {ArgSource::Kind::field, f, 0}});
        mi.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        mi.args.push_back(scalar_arg("fs_ms", ArgType::i32, Elem::i32));
        e.section("framework", "fs");
        std::string mh = "KERNEL void fs_mass_total(";
        for (std::size_t i = 0; i < mi.args.size(); ++i)
            mh += (i ? ", " : "") + (mi.args[i].name == "red_part" ? std::string("GLOBAL ulong* restrict red_part") : kernel_arg_text(mi.args[i]));
        e.line(mh + ")");
        e.line("{");
        e.indent(1);
        e.line("__local ulong red_lo[256];");
        e.line("__local ulong red_hi[256];");
        for (std::uint32_t c = 0; c < mc; ++c) e.line("ulong a" + std::to_string(c) + "_lo = 0ul, a" + std::to_string(c) + "_hi = 0ul;");
        e.line("uint bad = 0u;");
        e.line("const ulong gid = (ulong)get_global_id(0);");
        e.line("if (gid < " + std::to_string(owned) + "ul) {");
        e.indent(1);
        for (const std::string& l : cell_lines(linear)) e.line(l);
        e.line("const celltype_t celltype = fld_celltype_ld(fld_celltype, (ulong)n);");
        e.line("const uint ph = (uint)celltype & CT_MASK_phase;");
        e.line("turbolbm_acc(" + lo(0) + ", turbolbm_fx(fld_mass_ld(fld_mass, (ulong)n), fs_ms, &bad));");
        e.line("uint cnt = 0u;");
        e.line("bool next_to_eq = false;");
        e.line("if (ph != PHASE_NONE) {");
        e.indent(1);
        for (int k = 1; k < lat.q; ++k) {
            const auto& c = lat.c[static_cast<std::size_t>(k)];
            e.line("{");
            e.indent(1);
            e.line("const index_t m = " + linear.neighbour(c[0], c[1], c[2]) + ";");
            e.line("const celltype_t cm = fld_celltype_ld(fld_celltype, (ulong)m);");
            e.line("const uint pm = (uint)cm & CT_MASK_phase;");
            e.line("cnt += (pm == PHASE_F || pm == PHASE_I) ? 1u : 0u;");
            if (has_eq) e.line("next_to_eq = next_to_eq || CELL_KIND(cm) == KIND_EQUILIBRIUM;");
            e.indent(-1);
            e.line("}");
        }
        e.indent(-1);
        e.line("}");
        e.line("const long ex = turbolbm_fx(fld_excess_mass_ld(fld_excess_mass, (ulong)n), fs_ms, &bad);");
        e.line("for (uint i = 0u; i < cnt; i++) turbolbm_acc(" + lo(0) + ", ex);");
        e.line("const float phi = fld_fill_level_ld(fld_fill_level, (ulong)n);");
        e.line("if (ph == PHASE_F || ph == PHASE_I) turbolbm_acc(" + lo(1) + ", turbolbm_fx(phi * fld_rho_ld(fld_rho, (ulong)n), fs_ms, &bad));");
        e.line("if (ph == PHASE_F) turbolbm_acc(" + lo(2) + ", 1l);");
        e.line("if (ph == PHASE_I) turbolbm_acc(" + lo(3) + ", 1l);");
        e.line("if (ph == PHASE_G) turbolbm_acc(" + lo(4) + ", 1l);");
        e.line("if (ph == PHASE_I && phi == 0.0f && next_to_eq) turbolbm_acc(" + lo(5) + ", 1l);");
        e.indent(-1);
        e.line("}");
        e.line("turbolbm_acc(" + lo(mc - 1) + ", (long)bad);");
        e.line("const ulong grp = (ulong)get_group_id(0);");
        for (std::uint32_t c = 0; c < mc; ++c)
            e.line("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(c) + "_lo, a" + std::to_string(c) + "_hi, red_part, 2ul * (grp * " + std::to_string(mc) + "ul + " + std::to_string(c) + "ul));");
        e.indent(-1);
        e.line("}");
        infos.push_back(std::move(mi));
    }

    if (!helpers) {
        KernelInfo combine = emit_exact_combine_kernel(e);
        combine.domain = b.owned;
        infos.push_back(std::move(combine));
    }
}

namespace {

constexpr std::uint64_t kFsKappaTile = 1024;

class FsKappaPass final : public PassGenerator {
public:
    std::string_view name() const override { return "free_surface.kappa"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "free_surface.kappa: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string&, const PassDecl& pass) const override {
        const BlockGeometry& b = plan.config.block;
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(b, LaunchShape::linear);
        const BitGroup& kind = *plan.registry.celltypes.find("kind");
        const auto has_kind = [&](const char* v) { return std::find(kind.values.begin(), kind.values.end(), v) != kind.values.end(); };
        const bool has_wall = has_kind("wall"), has_eq = has_kind("equilibrium");
        const std::uint64_t owned = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
        const std::uint64_t tiles = (owned + kFsKappaTile - 1) / kFsKappaTile;
        const std::array<std::uint32_t, 3> pad = b.pad(), padded = b.padded();
        const auto pt = [&](int a) { return pad[static_cast<std::size_t>(a)] != 0 ? " + " + std::to_string(pad[static_cast<std::size_t>(a)]) + "u" : std::string(); };
        const std::string cell_xyz = "const uint4 xyz = (uint4)((uint)(id % " + std::to_string(b.owned[0]) + "ul)" + pt(0) + ", (uint)((id / " + std::to_string(b.owned[0]) + "ul) % " + std::to_string(b.owned[1]) + "ul)" + pt(1) +
                                 ", (uint)(id / " + std::to_string(static_cast<std::uint64_t>(b.owned[0]) * b.owned[1]) + "ul)" + pt(2) + ", 0u);";
        const std::string cell_n = "const index_t n = (index_t)xyz.x + " + index->literal(padded[0]) +
                                 " * ((index_t)xyz.y + " + index->literal(padded[1]) + " * (index_t)xyz.z);";

        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_fill_level", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "fill_level", 0}});
        args.push_back(KernelArg{"fld_surface_curvature", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "surface_curvature", 0}});
        const std::string sigma = gen_pass_scalar_param(plan, "sigma", args);

        KernelInfo info = emit_gen_pass_head(e, plan, "free_surface", pass, std::move(args));
        e.line("__local uint fsk_cell[" + std::to_string(kFsKappaTile) + "];");
        e.line("__local uint fsk_count;");
        e.line("if (" + sigma + " == 0.0f) return;");
        e.line("const uint lid = (uint)get_local_id(0), lsz = (uint)get_local_size(0);");
        e.line("for (ulong tile = (ulong)get_group_id(0); tile < " + std::to_string(tiles) + "ul; tile += (ulong)get_num_groups(0)) {");
        e.indent(1);
        e.line("if (lid == 0u) fsk_count = 0u;");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.line("for (uint c = lid; c < " + std::to_string(kFsKappaTile) + "u; c += lsz) {");
        e.indent(1);
        e.line("const ulong id = tile * " + std::to_string(kFsKappaTile) + "ul + (ulong)c;");
        e.line("if (id >= " + std::to_string(owned) + "ul) break;");
        e.line(cell_xyz);
        e.line(cell_n);
        e.line("if ((((uint)fld_celltype_ld(fld_celltype, (ulong)n)) & CT_MASK_phase) == PHASE_I) fsk_cell[atomic_inc(&fsk_count)] = c;");
        e.indent(-1);
        e.line("}");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.line("const uint cnt = fsk_count;");
        e.line("for (uint j = lid; j < cnt; j += lsz) {");
        e.indent(1);
        e.line("const ulong id = tile * " + std::to_string(kFsKappaTile) + "ul + (ulong)fsk_cell[j];");
        e.line(cell_xyz);
        e.line(cell_n);
        e.line("const float phi0 = fld_fill_level_ld(fld_fill_level, (ulong)n);");
        e.line("float phi[27];");
        e.line("uint cand = 0u;");
        e.line("phi[13] = phi0;");
        for (int i = 0; i < 27; ++i) {
            if (i == 13) continue;
            const std::string I = std::to_string(i);
            e.line("{");
            e.indent(1);
            e.line("const index_t m = " + index->neighbour(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1) + ";");
            e.line("const uint kd = CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)m));");
            const std::string load = "fld_fill_level_ld(fld_fill_level, (ulong)m)";
            if (has_wall) e.line("if (kd == KIND_WALL) { phi[" + I + "] = phi0; } else {");
            else e.line("{");
            e.indent(1);
            if (has_eq) e.line("phi[" + I + "] = (kd == KIND_EQUILIBRIUM) ? 1.0f : " + load + ";");
            else e.line("phi[" + I + "] = " + load + ";");
            e.line("cand |= " + std::to_string(1u << i) + "u;");
            e.indent(-1);
            e.line("}");
            e.indent(-1);
            e.line("}");
        }
        e.line("fld_surface_curvature_st(fld_surface_curvature, (ulong)n, fs_kappa(phi, cand));");
        e.indent(-1);
        e.line("}");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
        e.line("");
        info.domain = {static_cast<std::uint32_t>(tiles * 64u), 1u, 1u};
        return info;
    }
};

}

const PassGenerator& fs_kappa_pass_generator() {
    static const FsKappaPass g;
    return g;
}

}
