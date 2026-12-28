#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/gen_gradient.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

const char kAxis[3] = {'x', 'y', 'z'};

/* Two rows of cells on each side of the interfaces of the child patches. The stress that the finite-difference strain adds grows with the square of the cell size, so the coarse and the fine side of an interface would carry different stress and the exchange would act as a false force. The mark in reg_s makes the collision take the strain from the populations alone. */
std::string edge_band_condition(const ProgramPlan& plan, int dim, const std::array<std::uint32_t, 3>& pad) {
    std::string any;
    for (const EdgeBand& b : plan.config.edge_bands) {
        std::string outer, inner;
        for (int a = 0; a < dim; ++a) {
            const auto A = static_cast<std::size_t>(a);
            const bool lo = ((b.sides >> a) & 1) != 0, hi = ((b.sides >> (3 + a)) & 1) != 0;
            const std::int64_t n = pad[A], l = b.lo[A], h = b.hi[A], s = l - (lo ? 2 : 0), e = h + (hi ? 2 : 0), si = l + (lo ? 2 : 0), ei = h - (hi ? 2 : 0);
            const std::string x = std::string("xyz.") + kAxis[a], u = "u";
            const auto within = [&](std::int64_t from, std::int64_t to) { return "(" + x + " >= " + std::to_string(from) + u + " && " + x + " < " + std::to_string(to) + u + ")"; };
            if (e - s < n) {
                std::string t;
                if (((b.wraps >> a) & 1) != 0 && s < 0) t = "(" + within(0, e) + " || " + x + " >= " + std::to_string(n + s) + u + ")";
                else if (((b.wraps >> a) & 1) != 0 && e > n) t = "(" + within(s, n) + " || " + x + " < " + std::to_string(e - n) + u + ")";
                else t = within(std::max<std::int64_t>(s, 0), std::min(e, n));
                outer += (outer.empty() ? "" : " && ") + t;
            }
            if (lo || hi) inner += (inner.empty() ? "" : " && ") + (ei > si ? within(si, ei) : std::string("false"));
        }
        any += std::string(any.empty() ? "" : " || ") + "((" + (outer.empty() ? "true" : outer) + ") && !(" + (inner.empty() ? "true" : inner) + "))";
    }
    return any;
}

class RegStrainPass final : public PassGenerator {
public:
    std::string_view name() const override { return "collision.hrr.strain"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "collision.hrr.strain: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const auto sp = plan.sets.find(set);
        if (sp == plan.sets.end() || !sp->second.hydro) throw Error(ErrorKind::Configuration, "REG-13: the module collision.hrr needs a hydrodynamic population set; '" + set + "' is not one");
        const int dim = sp->second.lat->dim;
        const BlockGeometry& blk = plan.config.block;
        for (std::size_t a = 0; a < 3; ++a)
            if (blk.split[a]) throw Error(ErrorKind::Configuration, "REG-13: the hybrid regularised collision (module collision.hrr) cannot be used with more than one block (axis " + std::string(1, kAxis[a]) + " is split)");
        const FieldSpec* u = plan.registry.fields.find("u");
        if (u == nullptr) throw Error(ErrorKind::Configuration, "REG-13: the module collision.hrr needs the velocity field u (capability velocity:f)");
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(blk, plan.config.shape);
        const std::string sfx = blk.index64() ? "ul" : "u";

        emit_wale_class_function(e, plan, true);

        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, u->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_reg_s", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "reg_s", 0}});

        KernelInfo info = emit_gen_pass_head(e, plan, "collision.hrr", pass, std::move(args));
        index->emit_cell(e);
        if (const std::string band = edge_band_condition(plan, dim, pad); !band.empty()) e.line("if (" + band + ") { fld_reg_s_st(fld_reg_s, (ulong)n, 1.0e30f); return; }");
        emit_velocity_gradient(e, GradientEmission{*index, dim, pad, sfx, gen_pass_open_bounded(plan), "turbolbm_reg_ddx"});
        e.line("fld_reg_s_st(fld_reg_s, (ulong)n, g[0]);");
        e.line("fld_reg_s_st(fld_reg_s, 1ul * (ulong)N_PAD + (ulong)n, g[4]);");
        e.line("fld_reg_s_st(fld_reg_s, 2ul * (ulong)N_PAD + (ulong)n, g[8]);");
        e.line("fld_reg_s_st(fld_reg_s, 3ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[1] + g[3]));");
        e.line("fld_reg_s_st(fld_reg_s, 4ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[2] + g[6]));");
        e.line("fld_reg_s_st(fld_reg_s, 5ul * (ulong)N_PAD + (ulong)n, 0.5f * (g[5] + g[7]));");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

/* Next to an interpolated wall the half-way formula of reg_strain takes the no-slip value at the wrong place. Here: second-order difference through the wall at its distance q along the axis, the cell and the next one; below q = 0.2, where the weight (1 - q) / q of the cell grows too large, the difference from the fluid side. */
class RegStrainIbbPass final : public PassGenerator {
public:
    std::string_view name() const override { return "collision.hrr.strain_ibb"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "collision.hrr.strain_ibb: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const Lattice& lat = *plan.sets.at(set).lat;
        const int dim = lat.dim;
        const BlockGeometry& blk = plan.config.block;
        const bool i64 = blk.index64();
        const std::string sfx = i64 ? "ul" : "u", d = std::to_string(dim);
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::string p0 = std::to_string(pad[0]), p1 = std::to_string(pad[1]), p2 = std::to_string(pad[2]);
        const std::string p01 = std::to_string(static_cast<std::uint64_t>(pad[0]) * pad[1]);
        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, plan.registry.fields.find("u")->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_reg_s", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "reg_s", 0}});
        args.push_back(KernelArg{"sp_ibb_q_key", ArgType::buffer_const, i64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_key, "ibb_q", 0}});
        args.push_back(KernelArg{"sp_ibb_q_val", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::sparse_value, "ibb_q", 0}});
        args.push_back(KernelArg{"sp_ibb_q_bits", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_bits, "ibb_q", 0}});
        args.push_back(KernelArg{"sp_ibb_q_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "ibb_q", 0}});
        args.push_back(KernelArg{"fld_ibb_q", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "ibb_q", 0}});
        std::string kp, km;
        for (int a = 0; a < 3; ++a)
            for (const int s : {1, -1}) {
                int found = 0;
                for (int k = 1; k < lat.q && a < dim; ++k) {
                    const auto& c = lat.c[static_cast<std::size_t>(k)];
                    if (c[static_cast<std::size_t>(a)] == s && c[0] * c[0] + c[1] * c[1] + c[2] * c[2] == 1) found = k;
                }
                (s == 1 ? kp : km) += (a ? ", " : "") + std::to_string(found);
            }
        emit_wale_class_function(e, plan, true);
        KernelInfo info = emit_gen_pass_head(e, plan, "boundary.interpolated", pass, std::move(args));
        info.shape = LaunchShape::linear;
        e.line("if (sp_ibb_q_bits == 0u) return;");
        e.line("if (get_global_id(0) >= ((size_t)1 << sp_ibb_q_bits)) return;");
        e.line("const index_t n = sp_ibb_q_key[get_global_id(0)];");
        e.line(std::string("if (n == ") + (i64 ? "0xFFFFFFFFFFFFFFFFul" : "0xFFFFFFFFu") + ") return;");
        e.line("const int ext[3] = { " + p0 + ", " + p1 + ", " + p2 + " };");
        e.line("const int at[3] = { (int)(n % " + p0 + sfx + "), (int)((n / " + p0 + sfx + ") % " + p1 + sfx + "), (int)(n / " + p01 + sfx + ") };");
        e.line("const ulong w = (ulong)sp_ibb_q_val[get_global_id(0)];");
        e.line("const int kp[3] = { " + kp + " }, km[3] = { " + km + " };");
        e.line("float g[9];");
        e.line("for (int k = 0; k < 9; k++) g[k] = 0.0f;");
        e.line("for (int a = 0; a < " + d + "; a++) {");
        e.indent(1);
        e.line("const long sa = a == 0 ? 1l : (a == 1 ? " + p0 + "l : " + p01 + "l);");
        e.line("const ulong ip = (ulong)((long)n + (at[a] + 1 < ext[a] ? sa : -(long)(ext[a] - 1) * sa));");
        e.line("const ulong im = (ulong)((long)n + (at[a] > 0 ? -sa : (long)(ext[a] - 1) * sa));");
        e.line("const uint cp = turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, ip))), cm = turbolbm_wale_class(CELL_KIND(fld_celltype_ld(fld_celltype, im)));");
        e.line("if (cp > 1u || cm > 1u) return;");
        e.line("const float qp = fld_ibb_q_ld(fld_ibb_q, (ulong)kp[a] * (ulong)sp_ibb_q_count + w), qm = fld_ibb_q_ld(fld_ibb_q, (ulong)km[a] * (ulong)sp_ibb_q_count + w);");
        e.line("for (int c = 0; c < " + d + "; c++) {");
        e.indent(1);
        e.line("const ulong off = (ulong)c * (ulong)N_PAD;");
        e.line("const float v0 = fld_u_ld(fld_u, off + (ulong)n), vp = cp == 0u ? fld_u_ld(fld_u, off + ip) : 0.0f, vm = cm == 0u ? fld_u_ld(fld_u, off + im) : 0.0f;");
        e.line("if (cp == 0u && cm == 0u) g[3 * c + a] = 0.5f * (vp - vm);");
        e.line("else if (cp == 0u) g[3 * c + a] = qm < 0.2f ? vp - v0 : vp * (qm / (1.0f + qm)) + v0 * ((1.0f - qm) / qm);");
        e.line("else if (cm == 0u) g[3 * c + a] = qp < 0.2f ? v0 - vm : -v0 * ((1.0f - qp) / qp) - vm * (qp / (1.0f + qp));");
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
        e.line("const float s[6] = { g[0], g[4], g[8], 0.5f * (g[1] + g[3]), 0.5f * (g[2] + g[6]), 0.5f * (g[5] + g[7]) };");
        e.line("for (int k = 0; k < 6; k++) fld_reg_s_st(fld_reg_s, (ulong)k * (ulong)N_PAD + (ulong)n, s[k]);");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& reg_strain_pass_generator() {
    static const RegStrainPass g;
    return g;
}

const PassGenerator& reg_strain_ibb_pass_generator() {
    static const RegStrainIbbPass g;
    return g;
}

}
