#include "model/program/reduce.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "model/gen_streaming/calls.hpp"

namespace turbolbm::model {

KernelInfo reduce_view_info(std::string name) {
    KernelInfo info;
    info.name = std::move(name);
    info.role = KernelRole::view;
    info.instance = "view";
    info.shape = LaunchShape::linear;
    return info;
}

std::vector<std::string> reduce_cell_lines(const SetContext& c) {
    Emitter scratch;
    c.index.emit_every_cell(scratch);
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

bool has_reductions(const ProgramPlan& plan) {
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(),
                       [](const Module* m) { return m->name == "observe.sums" || m->name == "observe.force"; });
}

void emit_reduce_helpers(Emitter& e, const ProgramPlan& plan) {
    e.section("framework", "reduce");
    e.line("static inline long turbolbm_fx(const float v, const int s, uint* bad)");
    e.line("{");
    e.indent(1);
    e.line("const float x = ldexp(v, s);");
    e.line("if ((as_uint(x) & 0x7f800000u) == 0x7f800000u) { *bad = *bad + 1u; return 0l; }");
    e.line("if (fabs(x) > 0x1.0p62f) { *bad = *bad + 1u; return 0l; }");
    e.line("return convert_long_rte(x);");
    e.indent(-1);
    e.line("}");
    e.line("static inline void turbolbm_acc(ulong* lo, ulong* hi, const long v)");
    e.line("{");
    e.indent(1);
    e.line("const ulong u = (ulong)v;");
    e.line("const ulong l = *lo + u;");
    e.line("*hi = *hi + (v < 0l ? 0xFFFFFFFFFFFFFFFFul : 0ul) + (l < u ? 1ul : 0ul);");
    e.line("*lo = l;");
    e.indent(-1);
    e.line("}");
    e.line("static void turbolbm_group_sum(__local ulong* rlo, __local ulong* rhi, const ulong lo, const ulong hi, GLOBAL ulong* restrict out, const ulong at)");
    e.line("{");
    e.indent(1);
    e.line("const uint lid = (uint)get_local_id(0);");
    e.line("rlo[lid] = lo;");
    e.line("rhi[lid] = hi;");
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.line("for (uint h = (uint)get_local_size(0) >> 1; h > 0u; h >>= 1) {");
    e.indent(1);
    e.line("if (lid < h) {");
    e.indent(1);
    e.line("const ulong bl = rlo[lid + h];");
    e.line("const ulong l = rlo[lid] + bl;");
    e.line("rhi[lid] = rhi[lid] + rhi[lid + h] + (l < bl ? 1ul : 0ul);");
    e.line("rlo[lid] = l;");
    e.indent(-1);
    e.line("}");
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.indent(-1);
    e.line("}");
    e.line("if (lid == 0u) { out[at] = rlo[0]; out[at + 1ul] = rhi[0]; }");
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.indent(-1);
    e.line("}");
    if (std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [](const Module* m) { return m->name == "observe.body_ids"; })) {
        e.line("static inline bool turbolbm_in_body(const GLOBAL index_t* restrict key, const GLOBAL uint* restrict val, const uint bits, const GLOBAL fld_body_id_t* restrict ids, const index_t y, const uint body)");
        e.line("{");
        e.indent(1);
        e.line("const int e = turbolbm_sparse_find(key, val, bits, y);");
        e.line("return e >= 0 && fld_body_id_ld(ids, (ulong)e) == body;");
        e.indent(-1);
        e.line("}");
    }
}

KernelInfo emit_sum_incoming_kernel(Emitter& e, const SetContext& c, std::string_view generator) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string parity = "parity_" + s;
    const std::uint64_t owned = static_cast<std::uint64_t>(c.block.owned[0]) * c.block.owned[1] * c.block.owned[2];
    CallArgs ca;
    ca.parity = parity;
    const std::string call = primitive_call(generator, c, Primitive::load_in, ca);
    const auto nc = std::to_string(kSumComponents);
    const auto lo = [](std::uint32_t k) { return "&a" + std::to_string(k) + "_lo, &a" + std::to_string(k) + "_hi"; };

    e.section("framework", "reduce");
    e.line("KERNEL void sum_incoming_" + s + "(GLOBAL ulong* restrict red_part, const GLOBAL " + pop + "_t* restrict " + pop +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ", const int red_s)");
    e.line("{");
    e.indent(1);
    e.line("__local ulong red_lo[256];");
    e.line("__local ulong red_hi[256];");
    for (std::uint32_t k = 0; k < kSumComponents; ++k) e.line("ulong a" + std::to_string(k) + "_lo = 0ul, a" + std::to_string(k) + "_hi = 0ul;");
    e.line("uint bad = 0u;");
    e.line("const ulong gid = (ulong)get_global_id(0);");
    e.line("if (gid < " + std::to_string(owned) + "ul) {");
    e.indent(1);
    for (const std::string& l : reduce_cell_lines(c)) e.line(l);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("if (" + s + "_is_updated(c)) {");
    e.indent(1);
    e.line("float pop[" + q + "];");
    e.line(call);
    for (int k = 0; k < c.lat.q; ++k) {
        e.line("{");
        e.indent(1);
        e.line("const long v = turbolbm_fx(pop[" + std::to_string(k) + "], red_s, &bad);");
        e.line("turbolbm_acc(" + lo(0) + ", v);");
        for (std::uint32_t a = 0; a < 3; ++a) {
            const int cc = c.lat.c[static_cast<std::size_t>(k)][a];
            if (cc != 0) e.line("turbolbm_acc(" + lo(1 + a) + (cc > 0 ? ", v);" : ", -v);"));
        }
        e.indent(-1);
        e.line("}");
    }
    e.line("turbolbm_acc(" + lo(4) + ", 1l);");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_acc(" + lo(kSumComponents - 1) + ", (long)bad);");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    for (std::uint32_t k = 0; k < kSumComponents; ++k)
        e.line("turbolbm_group_sum(red_lo, red_hi, a" + std::to_string(k) + "_lo, a" + std::to_string(k) + "_hi, red_part, 2ul * (grp * " + nc + "ul + " + std::to_string(k) + "ul));");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("sum_incoming_" + s);
    info.domain = c.block.owned;
    info.args.push_back(KernelArg{"red_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "red_part", 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer_const, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    info.args.push_back(KernelArg{"red_s", ArgType::i32, Elem::i32, {ArgSource::Kind::output, "red_s", 0}});
    return info;
}

KernelInfo emit_exact_combine_kernel(Emitter& e) {
    e.section("framework", "reduce");
    e.line("KERNEL void exact_combine(const GLOBAL ulong* restrict red_part, GLOBAL ulong* restrict red_res, const ulong red_groups, const uint red_ncomp, const uint red_slot)");
    e.line("{");
    e.indent(1);
    e.line("__local ulong red_lo[256];");
    e.line("__local ulong red_hi[256];");
    e.line("const uint lid = (uint)get_local_id(0);");
    e.line("const uint lsz = (uint)get_local_size(0);");
    e.line("for (uint c = 0u; c < red_ncomp; c++) {");
    e.indent(1);
    e.line("ulong lo = 0ul, hi = 0ul;");
    e.line("for (ulong g = (ulong)lid; g < red_groups; g += (ulong)lsz) {");
    e.indent(1);
    e.line("const ulong at = 2ul * (g * (ulong)red_ncomp + (ulong)c);");
    e.line("const ulong bl = red_part[at];");
    e.line("const ulong l = lo + bl;");
    e.line("hi = hi + red_part[at + 1ul] + (l < bl ? 1ul : 0ul);");
    e.line("lo = l;");
    e.indent(-1);
    e.line("}");
    e.line("turbolbm_group_sum(red_lo, red_hi, lo, hi, red_res, 2ul * ((ulong)red_slot * (ulong)red_ncomp + (ulong)c));");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("exact_combine");
    info.args.push_back(KernelArg{"red_part", ArgType::buffer_const, Elem::i64, {ArgSource::Kind::output, "red_part", 0}});
    info.args.push_back(KernelArg{"red_res", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "red_res", 0}});
    info.args.push_back(KernelArg{"red_groups", ArgType::u64, Elem::i64, {ArgSource::Kind::output, "red_groups", 0}});
    info.args.push_back(KernelArg{"red_ncomp", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "red_ncomp", 0}});
    info.args.push_back(KernelArg{"red_slot", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "red_slot", 0}});
    return info;
}

}
