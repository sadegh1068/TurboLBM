#include <array>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

void emit_fluid_gradient(Emitter& e, int dim, const std::array<std::uint32_t, 3>& pad) {
    const std::string d = std::to_string(dim), p0 = std::to_string(pad[0]), p01 = std::to_string(static_cast<std::uint64_t>(pad[0]) * pad[1]);
    e.line("float gr[9];");
    e.line("for (int k = 0; k < 9; k++) gr[k] = 0.0f;");
    e.line("for (int a = 0; a < " + d + "; a++) {");
    e.indent(1);
    e.line("const long sa = a == 0 ? 1l : (a == 1 ? " + p0 + "l : " + p01 + "l);");
    e.line("const ulong ip = (ulong)((long)n + (at[a] + 1 < ext[a] ? sa : -(long)(ext[a] - 1) * sa));");
    e.line("const ulong im = (ulong)((long)n + (at[a] > 0 ? -sa : (long)(ext[a] - 1) * sa));");
    e.line("const bool fp = CELL_KIND(fld_celltype_ld(fld_celltype, ip)) == KIND_FLUID, fm = CELL_KIND(fld_celltype_ld(fld_celltype, im)) == KIND_FLUID;");
    e.line("for (int c = 0; c < " + d + "; c++) {");
    e.indent(1);
    e.line("const ulong off = (ulong)c * (ulong)N_PAD;");
    e.line("const float vp = fp ? fld_u_ld(fld_u, off + ip) : u1[c], vm = fm ? fld_u_ld(fld_u, off + im) : u1[c];");
    e.line("gr[3 * c + a] = fp && fm ? 0.5f * (vp - vm) : vp - vm;");
    e.indent(-1);
    e.line("}");
    e.indent(-1);
    e.line("}");
}

class WallStressPass final : public PassGenerator {
public:
    std::string_view name() const override { return "boundary.wall_function.stress"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "boundary.wall_function.stress: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const auto sp = plan.sets.find(set);
        if (sp == plan.sets.end() || !sp->second.hydro) throw Error(ErrorKind::Configuration, "BND-21: the module boundary.wall_function needs a hydrodynamic population set; '" + set + "' is not one");
        const int dim = sp->second.lat->dim;
        const BlockGeometry& blk = plan.config.block;
        for (std::size_t a = 0; a < 3; ++a)
            if (blk.split[a]) throw Error(ErrorKind::Configuration, "BND-21: the wall function (module boundary.wall_function) cannot be used with more than one block");
        const FieldSpec* u = plan.registry.fields.find("u");
        if (u == nullptr) throw Error(ErrorKind::Configuration, "BND-21: the module boundary.wall_function needs the velocity field u (capability velocity:f)");
        const bool i64 = blk.index64();
        const std::string sfx = i64 ? "ul" : "u";
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::string p0 = std::to_string(pad[0]), p1 = std::to_string(pad[1]), p2 = std::to_string(pad[2]);
        const std::string p01 = std::to_string(static_cast<std::uint64_t>(pad[0]) * pad[1]);

        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, u->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_wm_geo", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "wm_geo", 0}});
        args.push_back(KernelArg{"fld_wm_st", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "wm_st", 0}});
        args.push_back(KernelArg{"sp_wm_geo_list", ArgType::buffer_const, i64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_list, "wm_geo", 0}});
        args.push_back(KernelArg{"sp_wm_geo_key", ArgType::buffer_const, i64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_key, "wm_geo", 0}});
        args.push_back(KernelArg{"sp_wm_geo_val", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::sparse_value, "wm_geo", 0}});
        args.push_back(KernelArg{"sp_wm_geo_bits", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_bits, "wm_geo", 0}});
        args.push_back(KernelArg{"sp_wm_geo_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "wm_geo", 0}});
        const bool reg = plan.active.provides("reg_fd:" + set);
        if (reg) {
            args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
            args.push_back(KernelArg{"fld_reg_s", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "reg_s", 0}});
        }
        const std::string omega = gen_pass_scalar_param(plan, "omega", args);
        const std::string lo = gen_pass_scalar_param(plan, "wm_lo", args);
        const std::string hi = gen_pass_scalar_param(plan, "wm_hi", args);
        const std::string sep = gen_pass_scalar_param(plan, "wm_sep", args);
        const std::string apg = gen_pass_scalar_param(plan, "wm_apg", args);
        const std::string rate = gen_pass_scalar_param(plan, "wm_rate", args);
        const std::string gain = gen_pass_scalar_param(plan, "wm_gain", args);
        const std::string top = gen_pass_scalar_param(plan, "wm_max", args);

        KernelInfo info = emit_gen_pass_head(e, plan, "boundary.wall_function", pass, std::move(args));
        info.shape = LaunchShape::linear;
        e.line("if (get_global_id(0) >= (size_t)sp_wm_geo_count) return;");
        e.line("const ulong e = (ulong)get_global_id(0);");
        e.line("const index_t n = sp_wm_geo_list[e];");
        e.line("const ulong m = (ulong)sp_wm_geo_count;");
        e.line("float g[7];");
        e.line("for (int k = 0; k < 7; k++) g[k] = fld_wm_geo_ld(fld_wm_geo, (ulong)k * m + e);");
        e.line("const int ext[3] = { " + p0 + ", " + p1 + ", " + p2 + " };");
        e.line("const int at[3] = { (int)(n % " + p0 + sfx + "), (int)((n / " + p0 + sfx + ") % " + p1 + sfx + "), (int)(n / " + p01 + sfx + ") };");
        e.line("float us[3] = { 0.0f, 0.0f, 0.0f }, un[3] = { 0.0f, 0.0f, 0.0f }, u1[3] = { 0.0f, 0.0f, 0.0f };");
        e.line("for (int p = 0; p < 2; p++) {");
        e.indent(1);
        e.line("int b0[3], b1[3];");
        e.line("float fr[3];");
        e.line("for (int a = 0; a < 3; a++) {");
        e.indent(1);
        e.line("const float x = a < " + std::to_string(dim) + " ? g[5 + p] * g[a] : 0.0f;");
        e.line("const float fl = floor(x);");
        e.line("fr[a] = x - fl;");
        e.line("b0[a] = (at[a] + (int)fl + 8 * ext[a]) % ext[a];");
        e.line("b1[a] = fr[a] > 0.0f ? (b0[a] + 1) % ext[a] : b0[a];");
        e.indent(-1);
        e.line("}");
        e.line("for (int c = 0; c < 8; c++) {");
        e.indent(1);
        e.line("const float w = ((c & 1) != 0 ? fr[0] : 1.0f - fr[0]) * ((c & 2) != 0 ? fr[1] : 1.0f - fr[1]) * ((c & 4) != 0 ? fr[2] : 1.0f - fr[2]);");
        e.line("if (w < 1.0e-5f) continue;");
        e.line("const ulong q = (ulong)((c & 1) != 0 ? b1[0] : b0[0]) + " + p0 + "ul * (ulong)((c & 2) != 0 ? b1[1] : b0[1]) + " + p01 + "ul * (ulong)((c & 4) != 0 ? b1[2] : b0[2]);");
        e.line("for (int a = 0; a < " + std::to_string(dim) + "; a++) {");
        e.indent(1);
        e.line("const float v = w * fld_u_ld(fld_u, (ulong)a * (ulong)N_PAD + q);");
        e.line("if (p == 0) us[a] = us[a] + v; else un[a] = un[a] + v;");
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
        e.indent(-1);
        e.line("}");
        e.line("for (int a = 0; a < " + std::to_string(dim) + "; a++) u1[a] = fld_u_ld(fld_u, (ulong)a * (ulong)N_PAD + (ulong)n);");
        /* Values of the wall cells around with the weights 1-2-1 along each axis (they damp every pattern and never turn its sign), and slow averages.
           12 to 14: friction the wall takes, spread so that the sum over the wall stays exact; 15: stress of the law; 21: mass gained per area; 17: share a of the wall velocity, raised where the friction is above the law and lowered where it is below. The smoothing of friction and share keeps their sums over the wall. */
        e.line("const float r0 = fld_wm_st_ld(fld_wm_st, 1ul * m + e);");
        e.line("const float d0[3] = { fld_wm_st_ld(fld_wm_st, 18ul * m + e), fld_wm_st_ld(fld_wm_st, 19ul * m + e), fld_wm_st_ld(fld_wm_st, 20ul * m + e) };");
        e.line("const float id = 1.0f / (sqrt(d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]) + 1.0e-20f);");
        e.line("const float p0 = fld_wm_st_ld(fld_wm_st, 4ul * m + e);");
        e.line("float sw = 0.0f, sx = 0.0f, sd = 0.0f, sxx = 0.0f, sxr = 0.0f, sy = 0.0f, sxy = 0.0f, syy = 0.0f, syr = 0.0f, dfp = 0.0f;");
        e.line("float in[5] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, df[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, own[4];");
        e.line("for (int a = 0; a < 4; a++) own[a] = fld_wm_st_ld(fld_wm_st, (ulong)(22 + a) * m + e);");
        e.line("for (int c = 0; c < " + std::string(dim == 3 ? "27" : "9") + "; c++) {");
        e.indent(1);
        e.line("const int dx = c % 3 - 1, dy = (c / 3) % 3 - 1, dz = " + std::string(dim == 3 ? "c / 9 - 1" : "0") + ";");
        e.line("const int ix = (at[0] + dx + ext[0]) % ext[0], iy = (at[1] + dy + ext[1]) % ext[1], iz = (at[2] + dz + ext[2]) % ext[2];");
        e.line("const int j = turbolbm_sparse_find(sp_wm_geo_key, sp_wm_geo_val, sp_wm_geo_bits, (index_t)ix + (index_t)" + p0 + " * (index_t)iy + (index_t)" + p01 + " * (index_t)iz);");
        e.line("if (j < 0) continue;");
        e.line("const float w = (float)((2 - abs(dx)) * (2 - abs(dy)) * (2 - abs(dz)));");
        e.line("const float rs = w / fld_wm_geo_ld(fld_wm_geo, 8ul * m + (ulong)j), wa = w * fld_wm_geo_ld(fld_wm_geo, 7ul * m + (ulong)j) * " + std::string(dim == 3 ? "0.03125f" : "0.0625f") + ";");
        e.line("const float x = id * ((float)dx * d0[0] + (float)dy * d0[1] + (float)dz * d0[2]);");
        e.line("const float rd = fld_wm_st_ld(fld_wm_st, 1ul * m + (ulong)j) - r0;");
        e.line("const float yd = fld_wm_geo_ld(fld_wm_geo, 3ul * m + (ulong)j) - g[3];");
        e.line("sw = sw + wa;");
        e.line("sy = sy + wa * yd;");
        e.line("sxy = sxy + wa * x * yd;");
        e.line("syy = syy + wa * yd * yd;");
        e.line("syr = syr + wa * yd * rd;");
        e.line("sx = sx + wa * x;");
        e.line("sd = sd + wa * rd;");
        e.line("sxx = sxx + wa * x * x;");
        e.line("sxr = sxr + wa * x * rd;");
        e.line("dfp = dfp + wa * (fld_wm_st_ld(fld_wm_st, 4ul * m + (ulong)j) - p0);");
        e.line("for (int a = 0; a < 3; a++) in[a] = in[a] + rs * fld_wm_st_ld(fld_wm_st, (ulong)(9 + a) * m + (ulong)j);");
        e.line("in[3] = in[3] + rs * fld_wm_st_ld(fld_wm_st, 16ul * m + (ulong)j);");
        e.line("in[4] = in[4] + rs * fld_wm_st_ld(fld_wm_st, 5ul * m + (ulong)j);");
        e.line("for (int a = 0; a < 4; a++) df[a] = df[a] + wa * (fld_wm_st_ld(fld_wm_st, (ulong)(22 + a) * m + (ulong)j) - own[a]);");
        e.indent(-1);
        e.line("}");
        e.line("const float slow = 0.5f * " + rate + ";");
        /* pressure gradient along the flow from the densities of the wall cells around: slope of a plane in the position along the flow and the wall distance, because on a staircase the density also depends on the distance of the cell; the smoothing along the wall removes the rest of that */
        e.line("const float iw = 1.0f / (sw + 1.0e-6f);");
        e.line("const float cxx = sxx - sx * sx * iw, cxy = sxy - sx * sy * iw, cyy = syy - sy * sy * iw + 1.0e-3f;");
        e.line("const float raw = 0.33333334f * ((sxr - sx * sd * iw) * cyy - (syr - sy * sd * iw) * cxy) / (cxx * cyy - cxy * cxy + 1.0e-6f);");
        e.line("const float dp = p0 + 0.2f * slow * (raw - p0) + 0.1f * dfp;");
        e.line("fld_wm_st_st(fld_wm_st, 2ul * m + e, dp);");
        e.line("float law1[2], st[4];");
        e.line("turbolbm_wm_state(us, un, g, g[4], (1.0f / " + omega + " - 0.5f) * 0.33333334f, dp, fld_wm_st_ld(fld_wm_st, 15ul * m + e), " + lo + ", " + hi + ", " + sep + ", " + apg + ", law1);");
        /* The weight follows slowly: the momentum that a wall exchanges in one step is about a thousand times the mean friction and changes its sign from step to step. */
        e.line("const float s0 = fld_wm_st_ld(fld_wm_st, 3ul * m + e);");
        e.line("st[3] = s0 + " + rate + " * (law1[1] - s0);");
        e.line("if (st[3] < 1.0e-4f) st[3] = 0.0f;");
        e.line("if (st[3] > 0.9999f) st[3] = 1.0f;");
        e.line("fld_wm_st_st(fld_wm_st, 0ul * m + e, law1[0]);");
        e.line("fld_wm_st_st(fld_wm_st, 3ul * m + e, st[3]);");
        e.line("float q[3];");
        e.line("for (int a = 0; a < 3; a++) {");
        e.indent(1);
        e.line("q[a] = own[a] + slow * (in[a] - own[a]) + 0.5f * df[a];");
        e.line("fld_wm_st_st(fld_wm_st, (ulong)(12 + a) * m + e, q[a]);");
        e.indent(-1);
        e.line("}");
        e.line("const float law = fld_wm_st_ld(fld_wm_st, 15ul * m + e) * (1.0f - slow) + slow * in[3];");
        e.line("fld_wm_st_st(fld_wm_st, 15ul * m + e, law);");
        e.line("const float back = fld_wm_st_ld(fld_wm_st, 21ul * m + e);");
        e.line("fld_wm_st_st(fld_wm_st, 21ul * m + e, st[3] > 0.0f ? back + " + rate + " * (in[4] - back) : 0.0f);");
        e.line("const float dn = us[0] * g[0] + us[1] * g[1] + us[2] * g[2];");
        e.line("float U[3];");
        e.line("float uu = 0.0f, qu = 0.0f;");
        e.line("for (int a = 0; a < 3; a++) {");
        e.indent(1);
        e.line("const float old = fld_wm_st_ld(fld_wm_st, (ulong)(18 + a) * m + e);");
        e.line("U[a] = old + " + rate + " * (us[a] - dn * g[a] - old);");
        e.line("fld_wm_st_st(fld_wm_st, (ulong)(18 + a) * m + e, U[a]);");
        e.line("uu = uu + U[a] * U[a];");
        e.line("qu = qu + U[a] * q[a];");
        e.indent(-1);
        e.line("}");
        e.line("const float err = clamp(qu / (sqrt(uu) * law + 1.0e-20f) - 1.0f, -5.0f, 5.0f);");
        e.line("fld_wm_st_st(fld_wm_st, 17ul * m + e, st[3] > 0.0f ? clamp(own[3] + 0.1f * df[3] + st[3] * " + gain + " * err, 0.0f, " + top + ") : 0.0f);");
        if (reg) {
            emit_fluid_gradient(e, dim, pad);
            e.line("const float sr[6] = { gr[0], gr[4], gr[8], 0.5f * (gr[1] + gr[3]), 0.5f * (gr[2] + gr[6]), 0.5f * (gr[5] + gr[7]) };");
            e.line("if (st[3] > 0.0f) for (int k = 0; k < 6; k++) {");
            e.indent(1);
            e.line("const ulong q = (ulong)k * (ulong)N_PAD + (ulong)n;");
            e.line("if (fld_reg_s_ld(fld_reg_s, (ulong)n) < 1.0e29f) fld_reg_s_st(fld_reg_s, q, st[3] * sr[k] + (1.0f - st[3]) * fld_reg_s_ld(fld_reg_s, q));  /* always true: the marks next to a patch edge are set after this pass */");
            e.indent(-1);
            e.line("}");
        }
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

class WallLayerPass final : public PassGenerator {
public:
    std::string_view name() const override { return "boundary.wall_function.layer"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "boundary.wall_function.layer: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const int dim = plan.sets.at(set).lat->dim;
        const BlockGeometry& blk = plan.config.block;
        const bool i64 = blk.index64();
        const std::string sfx = i64 ? "ul" : "u", d = std::to_string(dim);
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::string p0 = std::to_string(pad[0]), p1 = std::to_string(pad[1]), p2 = std::to_string(pad[2]);
        const std::string p01 = std::to_string(static_cast<std::uint64_t>(pad[0]) * pad[1]);
        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, plan.registry.fields.find("u")->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_wale_nu_t", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "wale_nu_t", 0}});
        args.push_back(KernelArg{"fld_wm_lay", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "wm_lay", 0}});
        args.push_back(KernelArg{"fld_wm_st", ArgType::buffer_const, Elem::f32, {ArgSource::Kind::field, "wm_st", 0}});
        args.push_back(KernelArg{"sp_wm_lay_list", ArgType::buffer_const, i64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_list, "wm_lay", 0}});
        args.push_back(KernelArg{"sp_wm_lay_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "wm_lay", 0}});
        args.push_back(KernelArg{"sp_wm_st_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "wm_st", 0}});
        const std::string omega = gen_pass_scalar_param(plan, "omega", args);
        const std::string mix = gen_pass_scalar_param(plan, "wm_mix", args);
        const std::string y1 = gen_pass_scalar_param(plan, "wm_y1", args);
        const std::string y2 = gen_pass_scalar_param(plan, "wm_y2", args);

        KernelInfo info = emit_gen_pass_head(e, plan, "boundary.wall_function", pass, std::move(args));
        info.shape = LaunchShape::linear;
        e.line("if (get_global_id(0) >= (size_t)sp_wm_lay_count) return;");
        e.line("const ulong e = (ulong)get_global_id(0);");
        e.line("const index_t n = sp_wm_lay_list[e];");
        e.line("const float y = fld_wm_lay_ld(fld_wm_lay, e);");
        e.line("const ulong w = (ulong)fld_wm_lay_ld(fld_wm_lay, (ulong)sp_wm_lay_count + e);");
        e.line("const float s = fld_wm_st_ld(fld_wm_st, 3ul * (ulong)sp_wm_st_count + w);");
        e.line("const float narrow = fld_wm_lay_ld(fld_wm_lay, 3ul * (ulong)sp_wm_lay_count + e);");
        e.line("if (!(s > 0.0f) || y >= narrow * " + y2 + ") return;");
        e.line("const int ext[3] = { " + p0 + ", " + p1 + ", " + p2 + " };");
        e.line("const int at[3] = { (int)(n % " + p0 + sfx + "), (int)((n / " + p0 + sfx + ") % " + p1 + sfx + "), (int)(n / " + p01 + sfx + ") };");
        e.line("float u1[3] = { 0.0f, 0.0f, 0.0f };");
        e.line("for (int a = 0; a < " + d + "; a++) u1[a] = fld_u_ld(fld_u, (ulong)a * (ulong)N_PAD + (ulong)n);");
        emit_fluid_gradient(e, dim, pad);
        e.line("const float nt = turbolbm_wm_mixing(gr, y, fld_wm_lay_ld(fld_wm_lay, 2ul * (ulong)sp_wm_lay_count + e), s, sqrt(fld_wm_st_ld(fld_wm_st, w)), (1.0f / " + omega + " - 0.5f) * 0.33333334f, " + mix + ", narrow * " + y1 + ", narrow * " + y2 + ");");
        e.line("fld_wale_nu_t_st(fld_wale_nu_t, (ulong)n, fmax(fld_wale_nu_t_ld(fld_wale_nu_t, (ulong)n), nt));");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& wall_stress_pass_generator() {
    static const WallStressPass g;
    return g;
}

const PassGenerator& wall_layer_pass_generator() {
    static const WallLayerPass g;
    return g;
}

}
