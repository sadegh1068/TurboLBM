#include "model/program/health.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "model/assembler/bricks.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

bool has_health(const ProgramPlan& plan) {
    return std::any_of(plan.active.modules.begin(), plan.active.modules.end(), [](const Module* m) { return m->name == "observe.health"; });
}

std::string health_set(const ProgramPlan& plan) {
    for (const Module* m : plan.active.modules)
        for (const std::string& p : m->provides)
            if (p.rfind("velocity:", 0) == 0) return p.substr(9);
    return {};
}

namespace {

void emit_group_helper(Emitter& e, const char* name, const char* tree_line) {
    e.line(std::string("static ulong ") + name + "(__local ulong* r, const ulong v)");
    e.line("{");
    e.indent(1);
    e.line("const uint lid = (uint)get_local_id(0);");
    e.line("r[lid] = v;");
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.line("for (uint h = (uint)get_local_size(0) >> 1; h > 0u; h >>= 1) {");
    e.indent(1);
    e.line(tree_line);
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.indent(-1);
    e.line("}");
    e.line("const ulong t = r[0];");
    e.line("barrier(CLK_LOCAL_MEM_FENCE);");
    e.line("return t;");
    e.indent(-1);
    e.line("}");
}

void emit_combine_head(Emitter& e, const std::string& name) {
    e.section("framework", "health");
    e.line("KERNEL void " + name + "(const GLOBAL ulong* restrict hc_part, GLOBAL ulong* restrict hc_res, const ulong hc_groups, const uint hc_slot)");
    e.line("{");
    e.indent(1);
    e.line("__local ulong hc_r[256];");
    e.line("const uint lid = (uint)get_local_id(0);");
    e.line("const uint lsz = (uint)get_local_size(0);");
    e.line("ulong a0 = 0ul;");
    e.line("ulong a1 = 0ul;");
    e.line("ulong m2 = 0xFFFFFFFFFFFFFFFFul;");
}

KernelInfo combine_info(const std::string& name) {
    KernelInfo info = reduce_view_info(name);
    info.args.push_back(KernelArg{"hc_part", ArgType::buffer_const, Elem::i64, {ArgSource::Kind::output, "hc_part", 0}});
    info.args.push_back(KernelArg{"hc_res", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "hc_res", 0}});
    info.args.push_back(KernelArg{"hc_groups", ArgType::u64, Elem::i64, {ArgSource::Kind::output, "hc_groups", 0}});
    info.args.push_back(KernelArg{"hc_slot", ArgType::u32, Elem::u32, {ArgSource::Kind::output, "hc_slot", 0}});
    return info;
}

std::string inside_tile(std::uint32_t edge, int dim) {
    std::string t;
    std::uint64_t stride = 1;
    for (int a = 0; edge != 0 && a < dim; ++a, stride *= edge) t += " && (gid / " + std::to_string(stride) + "ul) % " + std::to_string(edge) + "ul - 2ul < " + std::to_string(edge - 4) + "ul";
    return t;
}

void health_item(Emitter& e, const BlockGeometry& b) {
    if (b.rows == 0) {
        e.line("const ulong gid = (ulong)get_global_id(0);");
        return;
    }
    e.line("const uint item = (uint)get_global_id(0);");
    e.line("const uint cell = row_inside(item, cell_rows);");
    e.line("const ulong gid = cell != " + std::to_string(kNoCell) + "u ? (ulong)cell : 0xFFFFFFFFFFFFFFFFul;");
}

std::string health_cell(const BlockGeometry& b) { return b.rows != 0 && has_bricks(b.brick) ? "(ulong)brick_at(xyz.x, xyz.y, xyz.z)" : "gid"; }

std::vector<std::string> health_cell_lines(const SetContext& c) {
    std::vector<std::string> lines = reduce_cell_lines(c);
    const auto put = [&](const std::string& from, const std::string& to) {
        for (std::string& l : lines)
            if (const std::size_t at = l.find(from); at != std::string::npos) l.replace(at, from.size(), to);
    };
    if (c.block.rows != 0) put("get_global_id(0)", "gid");
    if (c.block.rows != 0 && has_bricks(c.block.brick)) {
        put("brick_xyz(id)", "row_xyz(id, cell_rows)");
        put("brick_at(xyz.x, xyz.y, xyz.z)", "id");
    }
    return lines;
}

}

void emit_health_helpers(Emitter& e) {
    e.section("framework", "health");
    emit_group_helper(e, "turbolbm_group_add", "if (lid < h) r[lid] = r[lid] + r[lid + h];");
    emit_group_helper(e, "turbolbm_group_min", "if (lid < h) r[lid] = min(r[lid], r[lid + h]);");
}

KernelInfo emit_health_kernel(Emitter& e, const SetContext& c, std::string_view generator, bool phase_field, std::uint32_t tile_edge) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string parity = "parity_" + s;
    const std::uint64_t owned = static_cast<std::uint64_t>(c.block.owned[0]) * c.block.owned[1] * c.block.owned[2];
    CallArgs ca;
    ca.parity = parity;
    const std::string call = primitive_call(generator, c, Primitive::load_in, ca);
    const char axis[3] = {'x', 'y', 'z'};

    e.section("framework", "health");
    e.line("KERNEL void health_" + s + "(GLOBAL ulong* restrict hc_part, const GLOBAL " + pop + "_t* restrict " + pop +
           ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ", const float hc_lim2" +
           (phase_field ? ", const GLOBAL fld_phi_t* restrict fld_phi, const float pf_rho_l, const float pf_rho_h" : "") + ")");
    e.line("{");
    e.indent(1);
    e.line("__local ulong hc_r[256];");
    e.line("ulong bad = 0ul;");
    e.line("ulong fast = 0ul;");
    e.line("ulong first_bad = 0xFFFFFFFFFFFFFFFFul;");
    e.line("ulong first_fast = 0xFFFFFFFFFFFFFFFFul;");
    e.line("float u2 = 0.0f;");
    health_item(e, c.block);
    e.line("if (gid < " + std::to_string(owned) + "ul" + inside_tile(tile_edge, c.lat.dim) + ") {");
    e.indent(1);
    for (const std::string& l : health_cell_lines(c)) e.line(l);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("if (" + s + "_is_updated(c)) {");
    e.indent(1);
    e.line("float pop[" + q + "];");
    e.line(call);
    e.line("uint inv = 0u;");
    for (int k = 0; k < c.lat.q; ++k) e.line("if (!(fabs(pop[" + std::to_string(k) + "]) < 0x1.ffep0f)) inv = 1u;");
    e.line("float s = pop[0];");
    for (int k = 1; k < c.lat.q; ++k) e.line("s = s + pop[" + std::to_string(k) + "];");
    if (phase_field) e.line("const float rho = pf_rho_l + fld_phi_ld(fld_phi, (ulong)n) * (pf_rho_h - pf_rho_l);");
    else e.line("const float rho = s + 1.0f;");
    e.line("if (!(rho > 0.0f)) inv = 1u;");
    for (int a = 0; a < c.lat.dim; ++a) e.line(std::string("float j") + axis[a] + " = 0.0f;");
    for (int k = 1; k < c.lat.q; ++k)
        for (int a = 0; a < c.lat.dim; ++a) {
            const int cc = c.lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
            if (cc == 0) continue;
            const std::string j = std::string("j") + axis[a];
            e.line(j + " = " + j + (cc > 0 ? " + " : " - ") + "pop[" + std::to_string(k) + "];");
        }
    e.line("if (inv != 0u) {");
    e.indent(1);
    e.line("bad = 1ul;");
    e.line("first_bad = " + health_cell(c.block) + ";");
    e.indent(-1);
    e.line("} else {");
    e.indent(1);
    e.line(std::string("const float jj = jx * jx + jy * jy") + (c.lat.dim == 3 ? " + jz * jz" : "") + ";");
    e.line(phase_field ? "const float rr = 1.0f;" : "const float rr = rho * rho;");
    e.line("if (jj > hc_lim2 * rr) {");
    e.indent(1);
    e.line("fast = 1ul;");
    e.line("first_fast = " + health_cell(c.block) + ";");
    e.indent(-1);
    e.line("}");
    e.line("u2 = jj / rr;");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    e.line("const ulong r0 = turbolbm_group_add(hc_r, bad);");
    e.line("const ulong r1 = turbolbm_group_add(hc_r, fast);");
    e.line("const ulong r2 = turbolbm_group_min(hc_r, first_bad);");
    e.line("const ulong r3 = turbolbm_group_min(hc_r, first_fast);");
    e.line("const ulong r4 = ~turbolbm_group_min(hc_r, ~(ulong)as_uint(u2));");
    e.line("if (get_local_id(0) == 0) {");
    e.indent(1);
    for (std::uint32_t k = 0; k < kHealthComponents; ++k) e.line("hc_part[grp * 5ul + " + std::to_string(k) + "ul] = r" + std::to_string(k) + ";");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("health_" + s);
    info.domain = c.block.owned;
    info.args.push_back(KernelArg{"hc_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "hc_part", 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer_const, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    info.args.push_back(KernelArg{"hc_lim2", ArgType::f32, Elem::f32, {ArgSource::Kind::output, "hc_lim2", 0}});
    if (phase_field) {
        info.args.push_back(KernelArg{"fld_phi", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "phi", 0}});
        info.args.push_back(KernelArg{"pf_rho_l", ArgType::f32, Elem::f32, {ArgSource::Kind::param, "rho_light", 0}});
        info.args.push_back(KernelArg{"pf_rho_h", ArgType::f32, Elem::f32, {ArgSource::Kind::param, "rho_heavy", 0}});
    }
    return info;
}

KernelInfo emit_health_combine_kernel(Emitter& e) {
    emit_combine_head(e, "health_combine");
    e.line("ulong m3 = 0xFFFFFFFFFFFFFFFFul;");
    e.line("ulong m4 = 0xFFFFFFFFFFFFFFFFul;");
    e.line("for (ulong g = (ulong)lid; g < hc_groups; g += (ulong)lsz) {");
    e.indent(1);
    e.line("a0 = a0 + hc_part[g * 5ul];");
    e.line("a1 = a1 + hc_part[g * 5ul + 1ul];");
    e.line("m2 = min(m2, hc_part[g * 5ul + 2ul]);");
    e.line("m3 = min(m3, hc_part[g * 5ul + 3ul]);");
    e.line("m4 = min(m4, ~hc_part[g * 5ul + 4ul]);");
    e.indent(-1);
    e.line("}");
    e.line("const ulong r0 = turbolbm_group_add(hc_r, a0);");
    e.line("const ulong r1 = turbolbm_group_add(hc_r, a1);");
    e.line("const ulong r2 = turbolbm_group_min(hc_r, m2);");
    e.line("const ulong r3 = turbolbm_group_min(hc_r, m3);");
    e.line("const ulong r4 = ~turbolbm_group_min(hc_r, m4);");
    e.line("if (lid == 0u) {");
    e.indent(1);
    for (std::uint32_t k = 0; k < kHealthComponents; ++k) e.line("hc_res[(ulong)hc_slot * 5ul + " + std::to_string(k) + "ul] = r" + std::to_string(k) + ";");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    return combine_info("health_combine");
}

KernelInfo emit_health_scalar_kernel(Emitter& e, const SetContext& c, std::string_view generator, const SetContext& flow, std::string_view flow_generator, std::uint32_t tile_edge) {
    const std::string& s = c.set.name;
    const std::string q = std::to_string(c.lat.q);
    const std::string pop = "pop_" + s;
    const std::string parity = "parity_" + s;
    const std::string& fs = flow.set.name;
    const std::string fq = std::to_string(flow.lat.q);
    const std::string fpop = "pop_" + fs;
    const std::string fparity = "parity_" + fs;
    const std::uint64_t owned = static_cast<std::uint64_t>(c.block.owned[0]) * c.block.owned[1] * c.block.owned[2];
    CallArgs ca;
    ca.parity = parity;
    const std::string call = primitive_call(generator, c, Primitive::load_in, ca);
    CallArgs fa;
    fa.parity = fparity;
    fa.pop = "popf";
    const std::string fcall = primitive_call(flow_generator, flow, Primitive::load_in, fa);

    e.section("framework", "health");
    e.line("KERNEL void health_" + s + "(GLOBAL ulong* restrict hc_part, const GLOBAL " + pop + "_t* restrict " + pop + ", const GLOBAL fld_celltype_t* restrict fld_celltype, const uint " + parity + ", const GLOBAL " + fpop + "_t* restrict " + fpop + ", const uint " + fparity + ")");
    e.line("{");
    e.indent(1);
    e.line("__local ulong hc_r[256];");
    e.line("ulong bad = 0ul;");
    e.line("ulong anyt = 0ul;");
    e.line("ulong first_bad = 0xFFFFFFFFFFFFFFFFul;");
    health_item(e, c.block);
    e.line("if (gid < " + std::to_string(owned) + "ul" + inside_tile(tile_edge, c.lat.dim) + ") {");
    e.indent(1);
    for (const std::string& l : health_cell_lines(c)) e.line(l);
    e.line("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("uint inv = 0u;");
    e.line("if (" + s + "_is_updated(c)) {");
    e.indent(1);
    e.line("float pop[" + q + "];");
    e.line(call);
    for (int k = 0; k < c.lat.q; ++k) e.line("if (!isfinite(pop[" + std::to_string(k) + "])) inv = 1u;");
    e.indent(-1);
    e.line("}");
    e.line("if (inv != 0u) {");
    e.indent(1);
    e.line("uint finv = 0u;");
    e.line("if (" + fs + "_is_updated(c)) {");
    e.indent(1);
    e.line("float popf[" + fq + "];");
    e.line(fcall);
    for (int k = 0; k < flow.lat.q; ++k) e.line("if (!(fabs(popf[" + std::to_string(k) + "]) < 0x1.ffep0f)) finv = 1u;");
    e.line("float fsum = popf[0];");
    for (int k = 1; k < flow.lat.q; ++k) e.line("fsum = fsum + popf[" + std::to_string(k) + "];");
    e.line("if (!(fsum + 1.0f > 0.0f)) finv = 1u;");
    e.indent(-1);
    e.line("}");
    e.line("anyt = 1ul;");
    e.line("first_bad = " + health_cell(c.block) + ";");
    e.line("if (finv == 0u) bad = 1ul;");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    e.line("const ulong grp = (ulong)get_group_id(0);");
    e.line("const ulong r0 = turbolbm_group_add(hc_r, bad);");
    e.line("const ulong r1 = turbolbm_group_add(hc_r, anyt);");
    e.line("const ulong r2 = turbolbm_group_min(hc_r, first_bad);");
    e.line("if (get_local_id(0) == 0) {");
    e.indent(1);
    e.line("hc_part[grp * 5ul] = r0;");
    e.line("hc_part[grp * 5ul + 1ul] = r1;");
    e.line("hc_part[grp * 5ul + 2ul] = r2;");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");

    KernelInfo info = reduce_view_info("health_" + s);
    info.domain = c.block.owned;
    info.args.push_back(KernelArg{"hc_part", ArgType::buffer, Elem::i64, {ArgSource::Kind::output, "hc_part", 0}});
    info.args.push_back(KernelArg{pop, ArgType::buffer_const, c.storage, {ArgSource::Kind::population, s, 0}});
    info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, c.ct.elem(), {ArgSource::Kind::field, "celltype", 0}});
    info.args.push_back(KernelArg{parity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, s, 0}});
    info.args.push_back(KernelArg{fpop, ArgType::buffer_const, flow.storage, {ArgSource::Kind::population, fs, 0}});
    info.args.push_back(KernelArg{fparity, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, fs, 0}});
    return info;
}

KernelInfo emit_health_scalar_combine_kernel(Emitter& e, const std::string& set) {
    emit_combine_head(e, "health_combine_" + set);
    e.line("for (ulong g = (ulong)lid; g < hc_groups; g += (ulong)lsz) {");
    e.indent(1);
    e.line("a0 = a0 + hc_part[g * 5ul];");
    e.line("a1 = a1 + hc_part[g * 5ul + 1ul];");
    e.line("m2 = min(m2, hc_part[g * 5ul + 2ul]);");
    e.indent(-1);
    e.line("}");
    e.line("const ulong r0 = turbolbm_group_add(hc_r, a0);");
    e.line("const ulong r1 = turbolbm_group_add(hc_r, a1);");
    e.line("const ulong r2 = turbolbm_group_min(hc_r, m2);");
    e.line("if (lid == 0u) {");
    e.indent(1);
    e.line("hc_res[(ulong)hc_slot * 5ul] = hc_res[(ulong)hc_slot * 5ul] + r0;");
    e.line("if (r1 != 0ul) hc_res[(ulong)hc_slot * 5ul + 2ul] = r2 | 0x8000000000000000ul;");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
    return combine_info("health_combine_" + set);
}

}
