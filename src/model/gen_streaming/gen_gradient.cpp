#include "model/gen_streaming/gen_gradient.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

const char kAxis[3] = {'x', 'y', 'z'};

std::string num(long v) { return std::to_string(v); }

}

void emit_wale_class_function(Emitter& e, const ProgramPlan& plan, const bool for_reg) {
    if (e.text().find("turbolbm_wale_class") != std::string::npos) return;
    const BitGroup* kind = plan.registry.celltypes.find("kind");
    if (kind == nullptr) throw Error(ErrorKind::Configuration, for_reg ? "REG-5: the module collision.hrr needs the cell-type group 'kind' (module boundary.wall)" : "WALE-2: the module subgrid.wale needs the cell-type group 'kind' (module boundary.wall)");
    const auto has = [&](const char* v) { return std::find(kind->values.begin(), kind->values.end(), v) != kind->values.end(); };
    e.section(for_reg ? "collision.hrr" : "subgrid.wale", for_reg ? "reg" : "wale");
    e.line("static inline uint turbolbm_wale_class(const uint k)");
    e.line("{");
    e.indent(1);
    if (has("fluid")) e.line("if (k == KIND_FLUID) return 0u;");
    if (has("equilibrium")) e.line("if (k == KIND_EQUILIBRIUM) return 0u;");
    if (has("wall")) e.line("if (k == KIND_WALL) return 1u;");
    if (has("moving_wall")) e.line("if (k == KIND_MOVING_WALL) return 3u;");
    e.line("return 2u;");
    e.indent(-1);
    e.line("}");
    e.line("");
}

void emit_velocity_gradient(Emitter& e, const GradientEmission& gr) {
    const IndexEmitter& index = gr.index;
    const int dim = gr.dim;
    const std::array<std::uint32_t, 3>& pad = gr.pad;
    const int bounded = gr.bounded;
    e.line("const celltype_t wc = fld_celltype_ld(fld_celltype, (ulong)n);");
    e.line("if (CELL_KIND(wc) != KIND_FLUID) return;");
    e.line("float g[9];");
    e.line("for (int i = 0; i < 9; i++) g[i] = 0.0f;");

    const std::uint64_t stride[3] = {1, pad[0], static_cast<std::uint64_t>(pad[0]) * pad[1]};
    const std::string& suffix = gr.sfx;

    const auto at = [&](int axis, int s) -> std::string {
        if (s == 1 || s == -1) return index.value_neighbour(axis == 0 ? s : 0, axis == 1 ? s : 0, axis == 2 ? s : 0);
        const std::uint64_t len = pad[static_cast<std::size_t>(axis)];
        if (len <= 2) return "n";
        if (gr.bricks) return "(index_t)brick_beside(xyz, " + num(axis == 0 ? s : 0) + ", " + num(axis == 1 ? s : 0) + ", " + num(axis == 2 ? s : 0) + ")";
        const std::string st = index.literal(stride[axis]), wrap = index.literal((len - 2) * stride[axis]);
        const std::string c = std::string("xyz.") + kAxis[axis];
        if (s == 2) return "(n + ((" + c + " >= " + num(static_cast<long>(len) - 2) + "u) ? " + index.literal(0) + " - " + wrap + " : 2" + suffix + " * " + st + "))";
        return "(n + ((" + c + " < 2u) ? " + wrap + " : " + index.literal(0) + " - 2" + suffix + " * " + st + "))";
    };

    if (gr.tagged) {
        std::string inside;
        for (int a = 0; a < dim; ++a) {
            if (((bounded >> a) & 1) == 0) continue;
            const std::string xa = std::string("xyz.") + kAxis[a];
            inside += " && " + xa + " != 0u && " + xa + " != " + num(static_cast<long>(pad[static_cast<std::size_t>(a)]) - 1) + "u";
        }
        e.line("if (!CELL_HAS(wc, wall_adjacent)" + inside + ") { /* both neighbours of every axis are nodes */");
        e.indent(1);
        for (int a = 0; a < dim; ++a) {
            const std::string im = "m" + num(a), ip = "p" + num(a);
            e.line("const index_t " + im + " = " + at(a, -1) + ", " + ip + " = " + at(a, 1) + ";");
            for (int c = 0; c < dim; ++c) {
                const std::string off = c == 0 ? "" : num(c) + "ul * (ulong)N_PAD + ";
                e.line("g[" + num(3 * c + a) + "] = 0.5f * (fld_u_ld(fld_u, " + off + "(ulong)" + ip + ") - fld_u_ld(fld_u, " + off + "(ulong)" + im + "));");
            }
        }
        e.indent(-1);
        e.line("} else {");
        e.indent(1);
    }

    for (int a = 0; a < dim; ++a) {
        const std::string ax = std::string(1, kAxis[a]);
        e.line("{");
        e.indent(1);
        e.line("const index_t im = " + at(a, -1) + ", ip = " + at(a, 1) + ";");
        const bool edge = ((bounded >> a) & 1) != 0 && pad[static_cast<std::size_t>(a)] >= 1;
        const std::string xa = std::string("xyz.") + ax, last = num(static_cast<long>(pad[static_cast<std::size_t>(a)]) - 1) + "u";
        e.line("const uint cm = " + (edge ? "(" + xa + " == 0u) ? 2u : " : std::string()) + "turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)im)));");
        e.line("const uint cp = " + (edge ? "(" + xa + " == " + last + ") ? 2u : " : std::string()) + "turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)ip)));");
        e.line("const int km = (cm == 3u) ? 1 : (int)cm, kp = (cp == 3u) ? 1 : (int)cp;");
        e.line("index_t im2 = n, ip2 = n;");
        e.line("int fm = 0, fp = 0;");
        e.line("if (km == 0 && kp == 2) { im2 = " + at(a, -2) + "; fm = " + std::string(edge ? "(" + xa + " >= 2u) && " : "") + "(turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)im2))) == 0u) ? 1 : 0; }");
        e.line("if (km == 2 && kp == 0) { ip2 = " + at(a, 2) + "; fp = " + std::string(edge ? "(" + xa + " + 2u < " + num(static_cast<long>(pad[static_cast<std::size_t>(a)])) + "u) && " : "") + "(turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, (ulong)ip2))) == 0u) ? 1 : 0; }");
        e.line("const bool vm_ok = (cm == 0u || cm == 3u), vp_ok = (cp == 0u || cp == 3u);");
        for (int c = 0; c < dim; ++c) {
            const std::string off = c == 0 ? "" : num(c) + "ul * (ulong)N_PAD + ";
            e.line("g[" + num(3 * c + a) + "] = " + gr.ddx + "(km, vm_ok ? fld_u_ld(fld_u, " + off + "(ulong)im) : 0.0f, fm, fm != 0 ? fld_u_ld(fld_u, " + off + "(ulong)im2) : 0.0f, fld_u_ld(fld_u, " + off +
                   "(ulong)n), kp, vp_ok ? fld_u_ld(fld_u, " + off + "(ulong)ip) : 0.0f, fp, fp != 0 ? fld_u_ld(fld_u, " + off + "(ulong)ip2) : 0.0f);");
        }
        e.indent(-1);
        e.line("}");
    }
    if (gr.tagged) {
        e.indent(-1);
        e.line("}");
    }
}

}
