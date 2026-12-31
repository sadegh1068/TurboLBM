#include "model/program/diag_kernels.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "model/assembler/bricks.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

namespace {

bool module_active(const ProgramPlan& plan, const char* name) {
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [&](const Module* m) { return m->name == name; });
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

KernelArg out_arg(std::string name, ArgType type, Elem elem) {
    KernelArg a;
    a.name = name;
    a.type = type;
    a.elem = elem;
    a.src = {ArgSource::Kind::output, std::move(name), 0};
    return a;
}

void emit_helpers(Emitter& e) {
    e.section("framework", "diag");
    for (const char* op : {"min", "max"}) {
        e.line(std::string("static float turbolbm_group_f") + op + "(__local float* r, const float v)");
        e.line("{");
        e.indent(1);
        e.line("const uint lid = (uint)get_local_id(0);");
        e.line("r[lid] = v;");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.line("for (uint h = (uint)get_local_size(0) >> 1; h > 0u; h >>= 1) {");
        e.indent(1);
        e.line(std::string("if (lid < h) r[lid] = f") + op + "(r[lid], r[lid + h]);");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.indent(-1);
        e.line("}");
        e.line("const float t = r[0];");
        e.line("barrier(CLK_LOCAL_MEM_FENCE);");
        e.line("return t;");
        e.indent(-1);
        e.line("}");
    }
}

void emit_reduce_kernel(Emitter& e, const ProgramPlan& plan, const IndexEmitter& linear, const FieldSpec& f, std::vector<KernelInfo>& infos) {
    const BlockGeometry& b = plan.config.block;
    const std::uint32_t nc = f.components, slots = diag_slots(nc);
    const std::string fb = "fld_" + f.name;
    const std::string sfx = b.index64() ? "ul" : "u";
    const auto lit = [&](std::uint64_t v) { return std::to_string(v) + sfx; };
    const std::uint64_t owned = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    const BitGroup* kind = plan.registry.celltypes.find("kind");
    const std::string shift = kind != nullptr && kind->offset != 0 ? " >> " + std::to_string(kind->offset) + "u" : "";
    const auto idx = [](std::uint32_t k) { return std::to_string(k); };
    const auto acc = [&](std::uint32_t k) { return "&a" + idx(k) + "_lo, &a" + idx(k) + "_hi"; };

    e.section("framework", "diag");
    e.line("KERNEL void reduce_" + f.name + "(GLOBAL ulong* restrict red_part, GLOBAL float* restrict dg_mm, const GLOBAL " + fb + "_t* restrict " + fb +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint dg_x0, const uint dg_x1, const uint dg_y0, const uint dg_y1, const uint dg_z0, const uint dg_z1, const uint dg_mask, const int red_s, const int red_ssq)");
    e.line("{");
    e.indent(1);
    e.line("__local ulong red_lo[256];");
    e.line("__local ulong red_hi[256];");
    e.line("__local float dg_r[256];");
    for (std::uint32_t k = 0; k < slots; ++k) e.line("ulong a" + idx(k) + "_lo = 0ul, a" + idx(k) + "_hi = 0ul;");
    for (std::uint32_t c = 0; c < nc; ++c) e.line("float mn" + idx(c) + " = INFINITY, mx" + idx(c) + " = -INFINITY;");
    e.line("uint bad = 0u;");
    e.line("const ulong gid = (ulong)get_global_id(0);");
    e.line("if (gid < " + std::to_string(owned) + "ul) {");
    e.indent(1);
    for (const std::string& l : cell_lines(linear)) e.line(l);
    if (has_bricks(b.brick)) {
        e.line("const uint ox = xyz.x, oy = xyz.y, oz = xyz.z;");
    } else {
        e.line("const uint ox = (uint)(id % " + lit(b.owned[0]) + ");");
        e.line("const uint oy = (uint)((id / " + lit(b.owned[0]) + ") % " + lit(b.owned[1]) + ");");
        e.line("const uint oz = (uint)(id / " + lit(static_cast<std::uint64_t>(b.owned[0]) * b.owned[1]) + ");");
    }
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    if (kind != nullptr) e.line("const uint kd = CELL_KIND(c)" + shift + ";");
    else e.line("const uint kd = 0u;");
    e.line("if (ox >= dg_x0 && ox < dg_x1 && oy >= dg_y0 && oy < dg_y1 && oz >= dg_z0 && oz < dg_z1 && kd < 32u && ((dg_mask >> kd) & 1u) != 0u) {");
    e.indent(1);
    e.line("turbolbm_acc(" + acc(0) + ", 1l);");
    for (std::uint32_t c = 0; c < nc; ++c) {
        e.line("{");
        e.indent(1);
        e.line("const float v = " + fb + "_ld(" + fb + ", (ulong)" + idx(c) + "u * N_PAD + (ulong)n);");
        e.line("const float q = v * v;");
        e.line("turbolbm_acc(" + acc(2 + c) + ", turbolbm_fx(v, red_s, &bad));");
        e.line("turbolbm_acc(" + acc(2 + nc + c) + ", turbolbm_fx(q, red_ssq, &bad));");
        e.line("mn" + idx(c) + " = fmin(mn" + idx(c) + ", v);");
        e.line("mx" + idx(c) + " = fmax(mx" + idx(c) + ", v);");
        e.indent(-1);
        e.line("}");
    }
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_acc(" + acc(1) + ", (long)bad);");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    for (std::uint32_t k = 0; k < slots; ++k)
        e.line("turbolbm_group_sum(red_lo, red_hi, a" + idx(k) + "_lo, a" + idx(k) + "_hi, red_part, 2ul * (grp * " + idx(slots) + "ul + " + idx(k) + "ul));");
    for (std::uint32_t c = 0; c < nc; ++c) {
        e.line("{");
        e.indent(1);
        e.line("const float lo = turbolbm_group_fmin(dg_r, mn" + idx(c) + ");");
        e.line("const float hi = turbolbm_group_fmax(dg_r, mx" + idx(c) + ");");
        e.line("if (get_local_id(0) == 0) {");
        e.indent(1);
        e.line("dg_mm[grp * " + idx(2 * nc) + "ul + " + idx(2 * c) + "ul] = lo;");
        e.line("dg_mm[grp * " + idx(2 * nc) + "ul + " + idx(2 * c + 1) + "ul] = hi;");
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
    }
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("reduce_" + f.name);
    info.domain = b.owned;
    info.args.push_back(out_arg("red_part", ArgType::buffer, Elem::i64));
    info.args.push_back(out_arg("dg_mm", ArgType::buffer, Elem::f32));
    info.args.push_back(KernelArg{fb, ArgType::buffer_const, f.elem, {ArgSource::Kind::field, f.name, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
    for (const char* n : {"dg_x0", "dg_x1", "dg_y0", "dg_y1", "dg_z0", "dg_z1", "dg_mask"}) info.args.push_back(out_arg(n, ArgType::u32, Elem::u32));
    info.args.push_back(out_arg("red_s", ArgType::i32, Elem::i32));
    info.args.push_back(out_arg("red_ssq", ArgType::i32, Elem::i32));
    infos.push_back(std::move(info));
}

void emit_mm_combine(Emitter& e, std::vector<KernelInfo>& infos) {
    e.section("framework", "diag");
    e.line("KERNEL void reduce_mm_combine(const GLOBAL float* restrict dg_mm, GLOBAL ulong* restrict red_res, const ulong red_groups, const uint red_ncomp, const ulong dg_at)");
    e.line("{");
    e.indent(1);
    e.line("__local float dg_r[256];");
    e.line("const uint lid = (uint)get_local_id(0);");
    e.line("const uint lsz = (uint)get_local_size(0);");
    e.line("for (uint c = 0u; c < red_ncomp; c++) {");
    e.indent(1);
    e.line("float mn = INFINITY, mx = -INFINITY;");
    e.line("for (ulong g = (ulong)lid; g < red_groups; g += (ulong)lsz) {");
    e.indent(1);
    e.line("mn = fmin(mn, dg_mm[g * 2ul * (ulong)red_ncomp + 2ul * (ulong)c]);");
    e.line("mx = fmax(mx, dg_mm[g * 2ul * (ulong)red_ncomp + 2ul * (ulong)c + 1ul]);");
    e.indent(-1);
    e.line("}");
    e.line("const float lo = turbolbm_group_fmin(dg_r, mn);");
    e.line("const float hi = turbolbm_group_fmax(dg_r, mx);");
    e.line("if (lid == 0u) red_res[dg_at + (ulong)c] = (ulong)as_uint(lo) | ((ulong)as_uint(hi) << 32);");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("reduce_mm_combine");
    info.args.push_back(out_arg("dg_mm", ArgType::buffer_const, Elem::f32));
    info.args.push_back(out_arg("red_res", ArgType::buffer, Elem::i64));
    info.args.push_back(out_arg("red_groups", ArgType::u64, Elem::i64));
    info.args.push_back(out_arg("red_ncomp", ArgType::u32, Elem::u32));
    info.args.push_back(out_arg("dg_at", ArgType::u64, Elem::i64));
    infos.push_back(std::move(info));
}

void emit_probe_kernel(Emitter& e, const ProgramPlan& plan, const FieldSpec& f, std::vector<KernelInfo>& infos) {
    const std::string fb = "fld_" + f.name;
    e.section("framework", "diag");
    e.line("KERNEL void probe_" + f.name + "(GLOBAL float* restrict pr_ring, const GLOBAL " + fb + "_t* restrict " + fb + ", const GLOBAL ulong* restrict pr_cells, const uint pr_np, const uint pr_slot)");
    e.line("{");
    e.indent(1);
    e.line("const uint p = (uint)get_global_id(0);");
    e.line("if (p >= pr_np) return;");
    e.line("const ulong n = pr_cells[p];");
    e.line("const ulong at = ((ulong)pr_slot * (ulong)pr_np + (ulong)p) * " + std::to_string(f.components) + "ul;");
    for (std::uint32_t c = 0; c < f.components; ++c)
        e.line("pr_ring[at + " + std::to_string(c) + "ul] = " + fb + "_ld(" + fb + ", (ulong)" + std::to_string(c) + "u * N_PAD + n);");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("probe_" + f.name);
    info.domain = plan.config.block.owned;
    info.args.push_back(out_arg("pr_ring", ArgType::buffer, Elem::f32));
    info.args.push_back(KernelArg{fb, ArgType::buffer_const, f.elem, {ArgSource::Kind::field, f.name, 0}});
    info.args.push_back(out_arg("pr_cells", ArgType::buffer_const, Elem::i64));
    info.args.push_back(out_arg("pr_np", ArgType::u32, Elem::u32));
    info.args.push_back(out_arg("pr_slot", ArgType::u32, Elem::u32));
    infos.push_back(std::move(info));
}

}

bool has_reduce_module(const ProgramPlan& plan) { return module_active(plan, "observe.reduce"); }
bool has_probe_module(const ProgramPlan& plan) { return module_active(plan, "observe.probes"); }

bool diag_field(const FieldSpec& f) {
    return (f.kind == FieldKind::scalar || f.kind == FieldKind::vector) && f.elem == Elem::f32 && f.copies == 1;
}

void emit_diag_kernels(Emitter& e, const ProgramPlan& plan, const IndexEmitter& linear, std::vector<KernelInfo>& infos) {
    const bool reduce = has_reduce_module(plan), probes = has_probe_module(plan);
    if (reduce) {
        emit_helpers(e);
        for (const FieldSpec& f : plan.registry.fields.fields())
            if (diag_field(f)) emit_reduce_kernel(e, plan, linear, f, infos);
        emit_mm_combine(e, infos);
    }
    if (probes)
        for (const FieldSpec& f : plan.registry.fields.fields())
            if (diag_field(f)) emit_probe_kernel(e, plan, f, infos);
}

}
