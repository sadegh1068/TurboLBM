#include <array>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"
#include "model/assembler/plan.hpp"
#include "model/boundary_open/open_ref.hpp"
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

namespace ob = turbolbm::model::open_bc;

constexpr const char* kFloatCs2 = "0.33333334f";

struct ArgLine {
    KernelArg arg;
    std::string text;
};

struct Geo {
    const SetPlan* sp = nullptr;
    std::string set;
    int dim = 3, q = 19;
    std::array<std::uint32_t, 3> n{};
    std::array<std::uint32_t, 3> pad{};
    std::array<bool, 6> open{};
    std::array<bool, 3> bounded{};
    bool index64 = false;
    bool bricks = false;
    bool les = false;
    bool wale = false;
    std::string sfx;
};

int param_int(const ProgramPlan& plan, const char* name) {
    const auto it = plan.config.params.find(name);
    if (it == plan.config.params.end() || it->second.v.empty()) return 0;
    return static_cast<int>(it->second.v.front());
}

Geo geo_of(const ProgramPlan& plan, const std::string& set) {
    Geo g;
    const auto sp = plan.sets.find(set);
    if (sp == plan.sets.end() || !sp->second.hydro)
        throw Error(ErrorKind::Configuration, "OPEN-1: the module boundary.open needs a hydrodynamic population set; '" + set + "' is not one");
    g.sp = &sp->second;
    g.set = set;
    g.dim = sp->second.lat->dim;
    g.q = sp->second.lat->q;
    const BlockGeometry& b = plan.config.block;
    for (std::size_t a = 0; a < 3; ++a) {
        if (b.split[a]) throw Error(ErrorKind::Configuration, "OPEN-12: the open face (module boundary.open) cannot be used with more than one block (axis " + std::string(1, "xyz"[a]) + " is split)");
        g.n[a] = b.owned[a];
        g.pad[a] = b.padded()[a];
    }
    const int faces = param_int(plan, "open_faces"), bounded = param_int(plan, "open_bounded");
    for (int f = 0; f < 6; ++f) g.open[static_cast<std::size_t>(f)] = ((faces >> f) & 1) != 0;
    for (int a = 0; a < 3; ++a) g.bounded[static_cast<std::size_t>(a)] = ((bounded >> a) & 1) != 0;
    g.index64 = b.index64();
    g.bricks = has_bricks(b.brick);
    g.sfx = g.index64 ? "ul" : "u";
    g.les = plan.active.provides("subgrid_local:f");
    g.wale = plan.active.provides("subgrid_field:f");
    bool any = false;
    for (const bool o : g.open) any = any || o;
    if (!any) throw Error(ErrorKind::Configuration, "OPEN-1: the module boundary.open is enabled but no face is open (parameter open_faces is 0)");
    return g;
}

ob::Face face_of(int f) {
    static const ob::Face faces[6] = {ob::Face::xm, ob::Face::xp, ob::Face::ym, ob::Face::yp, ob::Face::zm, ob::Face::zp};
    return faces[f];
}

std::string num(long v) { return std::to_string(v); }
char axis_char(int a) { return "xyz"[a]; }

std::string at_index(const Geo& g, int d0, int d1, int d2) {
    const long stride[3] = {1, static_cast<long>(g.pad[0]), static_cast<long>(g.pad[0]) * static_cast<long>(g.pad[1])};
    if (g.bricks) return "(index_t)brick_beside(xyz, " + num(d0) + ", " + num(d1) + ", " + num(d2) + ")";
    const int d[3] = {d0, d1, d2};
    std::string s = "n";
    for (int a = 0; a < 3; ++a)
        if (d[a] != 0) s += " + (index_t)(" + num(d[a]) + ") * " + num(stride[a]) + g.sfx;
    return "(index_t)(" + s + ")";
}

std::string at_xyz(const Geo& g, int d0, int d1, int d2) {
    const int d[3] = {d0, d1, d2};
    std::string s = "(uint4)(";
    for (int a = 0; a < 3; ++a) s += (a ? ", " : "") + std::string("(uint)((int)xyz.") + axis_char(a) + " + (" + num(d[a]) + "))";
    return s + (g.bricks ? ", xyz.w)" : ", 0u)");
}

std::array<int, 3> inward(const ob::Frame& fr, int m) {
    std::array<int, 3> d{0, 0, 0};
    d[static_cast<std::size_t>(fr.axis)] = -fr.sign * m;
    return d;
}

std::string local_comp(const ob::Frame& fr, const std::string& v, int c) {
    if (c == 0) return std::string(fr.sign < 0 ? "-" : "") + v + "[" + num(1 + fr.axis) + "]";
    return v + "[" + num(1 + (c == 1 ? fr.t1 : fr.t2)) + "]";
}

class Writer {
public:
    explicit Writer(Emitter& e) : e_(e) {}
    void line(const std::string& s) { e_.line(s); }
    void in() { e_.indent(1); }
    void out() { e_.indent(-1); }

private:
    Emitter& e_;
};

KernelArg field_arg(const std::string& name, ArgType t, Elem elem) { return KernelArg{"fld_" + name, t, elem, {ArgSource::Kind::field, name, 0}}; }

KernelArg array_param_arg(const std::string& name) { return KernelArg{"p_" + name, ArgType::buffer_const, Elem::f32, {ArgSource::Kind::param_array, name, 0}}; }

std::string head_text(const std::string& name, const std::vector<ArgLine>& args) {
    std::string head = "KERNEL void " + name + "(";
    for (std::size_t i = 0; i < args.size(); ++i) head += (i ? ", " : "") + (args[i].text.empty() ? kernel_arg_text(args[i].arg) : args[i].text);
    return head + ")";
}

std::string scalar_param(const ProgramPlan& plan, const std::string& name, std::vector<ArgLine>& args) {
    const auto it = plan.config.params.find(name);
    if (it != plan.config.params.end() && it->second.fold && !it->second.v.empty()) return float_literal(static_cast<float>(it->second.v.front()));
    args.push_back({KernelArg{"p_" + name, ArgType::f32, Elem::f32, {ArgSource::Kind::param, name, 0}}, ""});
    return "p_" + name;
}

void emit_helpers(Emitter& e, const Geo& g) {
    if (e.text().find("turbolbm_open_mom") != std::string::npos) return;
    e.section("boundary.open", "open");
    const std::string q = num(g.q);
    e.line("static inline void turbolbm_open_mom(const float pop[" + q + "], float m[4])");
    e.line("{");
    e.indent(1);
    e.line("float s = pop[0];");
    e.line("float jx = 0.0f, jy = 0.0f, jz = 0.0f;");
    const Lattice& lat = *g.sp->lat;
    for (int k = 1; k < g.q; ++k) {
        const auto& c = lat.c[static_cast<std::size_t>(k)];
        const std::string p = "pop[" + num(k) + "]";
        e.line("s = s + " + p + ";");
        const char* jv[3] = {"jx", "jy", "jz"};
        for (int a = 0; a < 3; ++a) {
            if (c[static_cast<std::size_t>(a)] == 1) e.line(std::string(jv[a]) + " = " + jv[a] + " + " + p + ";");
            else if (c[static_cast<std::size_t>(a)] == -1) e.line(std::string(jv[a]) + " = " + jv[a] + " - " + p + ";");
        }
    }
    e.line("m[0] = s + 1.0f;");
    e.line("m[1] = jx / m[0];");
    e.line("m[2] = jy / m[0];");
    e.line("m[3] = jz / m[0];");
    e.indent(-1);
    e.line("}");
    e.line("static inline void turbolbm_open_get(const GLOBAL fld_rho_t* restrict pr, const GLOBAL fld_u_t* restrict pu, const index_t i, float v[4])");
    e.line("{");
    e.indent(1);
    e.line("v[0] = fld_rho_ld(pr, (ulong)i);");
    e.line("v[1] = fld_u_ld(pu, (ulong)i);");
    e.line("v[2] = fld_u_ld(pu, (ulong)N_PAD + (ulong)i);");
    e.line(g.dim == 3 ? "v[3] = fld_u_ld(pu, 2ul * (ulong)N_PAD + (ulong)i);" : "v[3] = 0.0f;");
    e.indent(-1);
    e.line("}");
    e.line("");
}

void emit_store_state(Writer& w, const Geo& g, const std::string& rho, const std::array<std::string, 3>& u) {
    w.line("fld_rho_st(fld_rho, (ulong)n, " + rho + ");");
    for (int a = 0; a < g.dim; ++a) w.line("fld_u_st(fld_u, " + (a == 0 ? std::string("(ulong)n") : num(a) + "ul * (ulong)N_PAD + (ulong)n") + ", " + u[static_cast<std::size_t>(a)] + ");");
}

KernelInfo begin_kernel(Emitter& e, const ProgramPlan& plan, const Geo& g, const PassDecl& pass, bool target, std::string& omega, std::string& cs_les) {
    const SetPlan& sp = *g.sp;
    const std::unique_ptr<IndexEmitter> index = make_index_emitter(plan.config.block, plan.config.shape);
    const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, *index, plan.registry.celltypes, plan.config.block};
    std::vector<ArgLine> args;
    for (KernelArg a : sp.streaming->buffer_args(ctx)) {
        if (target && a.type == ArgType::buffer) a.type = ArgType::buffer_const;
        args.push_back({std::move(a), ""});
    }
    args.push_back({field_arg("celltype", ArgType::buffer_const, plan.registry.celltypes.elem()), ""});
    args.push_back({field_arg("rho", target ? ArgType::buffer : ArgType::buffer_const, Elem::f32), ""});
    args.push_back({field_arg("u", target ? ArgType::buffer : ArgType::buffer_const, Elem::f32), ""});
    args.push_back({KernelArg{"parity_" + g.set, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, g.set, 0}}, ""});
    args.push_back({KernelArg{"sp_open_cells_list", ArgType::buffer_const, g.index64 ? Elem::i64 : Elem::u32, {ArgSource::Kind::sparse_list, "open_cells", 0}}, ""});
    args.push_back({KernelArg{"sp_open_cells_count", ArgType::u32, Elem::u32, {ArgSource::Kind::sparse_count, "open_cells", 0}}, ""});
    if (target) {
        for (const char* p : {"open_k1", "open_kt", "open_rho_inf"}) args.push_back({array_param_arg(p), ""});
    } else {
        omega = scalar_param(plan, "omega", args);
        cs_les = g.les ? scalar_param(plan, "les_cs", args) : std::string();
        if (g.wale) args.push_back({field_arg("wale_nu_t", ArgType::buffer_const, Elem::f32), ""});
    }
    const std::string name = "mp_boundary_open_" + pass.name;
    e.section("framework", "kernel_head");
    e.line(head_text(name, args));
    e.line("{");
    e.indent(1);
    e.section("framework", "kernel");
    const std::string p0 = num(g.pad[0]) + g.sfx, p01 = num(static_cast<long>(g.pad[0]) * static_cast<long>(g.pad[1])) + g.sfx, p1 = num(g.pad[1]) + g.sfx;
    e.line("if (get_global_id(0) >= (size_t)sp_open_cells_count) return;");
    e.line("const index_t n = sp_open_cells_list[get_global_id(0)];");
    e.line("const uint4 xyz = (uint4)((uint)(n % " + p0 + "), (uint)((n / " + p0 + ") % " + p1 + "), (uint)(n / " + p01 + "), 0u);");
    KernelInfo info;
    info.name = name;
    info.instance = pass.name;
    info.domain = plan.config.block.owned;
    info.shape = LaunchShape::linear;
    info.role = KernelRole::pass;
    for (ArgLine& l : args) info.args.push_back(std::move(l.arg));
    return info;
}

std::string flag(int f) { return "bf" + num(f); }

void emit_flags(Writer& w, const Geo& g) {
    std::string sum;
    for (int f = 0; f < 6; ++f) {
        if (!g.open[static_cast<std::size_t>(f)]) continue;
        const int a = f / 2;
        const std::string at = (f % 2 == 0) ? "0u" : num(static_cast<long>(g.n[static_cast<std::size_t>(a)]) - 1) + "u";
        w.line("const bool " + flag(f) + " = (xyz." + axis_char(a) + " == " + at + ");");
        sum += (sum.empty() ? "" : " + ") + std::string("(int)") + flag(f);
    }
    w.line("const int nbf = " + sum + ";");
}

template <class F>
void emit_face_chain(Writer& w, const Geo& g, F body) {
    bool first = true;
    for (int f = 0; f < 6; ++f) {
        if (!g.open[static_cast<std::size_t>(f)]) continue;
        w.line(std::string(first ? "if" : "else if") + " (" + flag(f) + ") {");
        w.in();
        body(f);
        w.out();
        w.line("}");
        first = false;
    }
}

}

namespace {

class OpenTargetPass final : public PassGenerator {
public:
    std::string_view name() const override { return "boundary.open.target"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "boundary.open.target: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const Geo g = geo_of(plan, set);
        emit_helpers(e, g);
        const SetPlan& sp = *g.sp;
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(plan.config.block, plan.config.shape);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, *index, plan.registry.celltypes, plan.config.block};
        std::string omega, cs_les;
        KernelInfo info = begin_kernel(e, plan, g, pass, true, omega, cs_les);
        Writer w(e);
        const std::string par = "parity_" + g.set;
        const auto call = [&](Primitive p, const std::string& n, const std::string& x, const std::string& pop) {
            CallArgs a;
            a.n = n;
            a.xyz = x;
            a.parity = par;
            a.pop = pop;
            return primitive_call(sp.generator, ctx, p, a);
        };
        const auto face_target = [&](int f, bool own) {
            const ob::Frame fr = ob::frame(face_of(f));
            for (int m = 1; m <= 2; ++m) {
                const std::array<int, 3> d = inward(fr, m);
                w.line("const index_t n" + num(m) + " = " + at_index(g, d[0], d[1], d[2]) + ";");
                w.line("const uint4 x" + num(m) + " = " + at_xyz(g, d[0], d[1], d[2]) + ";");
                w.line("float p" + num(m) + "[" + num(g.q) + "];");
                w.line(call(Primitive::load_out, "n" + num(m), "x" + num(m), "p" + num(m)));
                w.line("float m" + num(m) + "[4];");
                w.line("turbolbm_open_mom(p" + num(m) + ", m" + num(m) + ");");
            }
            if (own) {
                w.line("float g0[4];");
                w.line("turbolbm_open_get(fld_rho, fld_u, n, g0);");
            }
            w.line("float s0[4], s1[4], s2[4], o[4];");
            const std::string fs = num(f);
            for (int k = 0; k < 3; ++k) {
                const std::string src = k == 0 ? "g0" : (k == 1 ? "m1" : "m2");
                const std::string dst = k == 0 ? "s0" : (k == 1 ? "s1" : "s2");
                w.line(dst + "[0] = " + src + "[0];");
                for (int c = 0; c < 3; ++c) w.line(dst + "[" + num(1 + c) + "] = " + local_comp(fr, src, c) + ";");
            }
            w.line("turbolbm_open_target(p_open_k1[" + fs + "], p_open_kt[" + fs + "], p_open_rho_inf[" + fs + "], s0, s1, s2, o);");
        };
        emit_flags(w, g);
        w.line("if (nbf == 1) {");
        w.in();
        emit_face_chain(w, g, [&](int f) {
            face_target(f, true);
            const ob::Frame fr = ob::frame(face_of(f));
            std::array<std::string, 3> u{"0.0f", "0.0f", "0.0f"};
            u[static_cast<std::size_t>(fr.axis)] = std::string(fr.sign < 0 ? "-" : "") + "o[1]";
            u[static_cast<std::size_t>(fr.t1)] = "o[2]";
            u[static_cast<std::size_t>(fr.t2)] = "o[3]";
            emit_store_state(w, g, "o[0]", u);
        });
        w.out();
        w.line("} else {");
        w.in();
        w.line("float g0[4];");
        w.line("turbolbm_open_get(fld_rho, fld_u, n, g0);");
        w.line("float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };");
        for (int f = 0; f < 6; ++f) {
            if (!g.open[static_cast<std::size_t>(f)]) continue;
            const ob::Frame fr = ob::frame(face_of(f));
            w.line("if (" + flag(f) + ") {");
            w.in();
            face_target(f, false);
            w.line("acc[0] += o[0] - s0[0];");
            w.line("acc[" + num(1 + fr.axis) + "] " + (fr.sign < 0 ? "-=" : "+=") + " o[1] - s0[1];");
            w.line("acc[" + num(1 + fr.t1) + "] += o[2] - s0[2];");
            w.line("acc[" + num(1 + fr.t2) + "] += o[3] - s0[3];");
            w.out();
            w.line("}");
        }
        if ((g.open[0] || g.open[1]) && (g.open[2] || g.open[3]) && (g.open[4] || g.open[5])) w.line("if (nbf == 3) for (int k = 0; k < 4; k++) acc[k] = acc[k] * 0.6666667f;");
        emit_store_state(w, g, "g0[0] + acc[0]", {"g0[1] + acc[1]", "g0[2] + acc[2]", "g0[3] + acc[3]"});
        w.out();
        w.line("}");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

class OpenRebuildPass final : public PassGenerator {
public:
    std::string_view name() const override { return "boundary.open.rebuild"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "boundary.open.rebuild: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const Geo g = geo_of(plan, set);
        emit_helpers(e, g);
        const SetPlan& sp = *g.sp;
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(plan.config.block, plan.config.shape);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, *index, plan.registry.celltypes, plan.config.block};
        std::string omega, cs_les;
        KernelInfo info = begin_kernel(e, plan, g, pass, false, omega, cs_les);
        const std::string par = "parity_" + g.set;
        Writer w(e);
        const auto call = [&](Primitive p, const std::string& n, const std::string& x, const std::string& pop) {
            CallArgs a;
            a.n = n;
            a.xyz = x;
            a.parity = par;
            a.pop = pop;
            return primitive_call(sp.generator, ctx, p, a);
        };
        const auto write_all = [&]() {
            for (int k = 0; k < g.q; ++k) {
                CallArgs a;
                a.n = "n";
                a.xyz = "xyz";
                a.k = num(k) + "u";
                a.parity = par;
                a.value = "wv" + num(k);
                w.line(primitive_call(sp.generator, ctx, Primitive::write_in, a));
            }
        };
        const Lattice& lat = *sp.lat;
        const auto fetch = [&](const std::string& var, const std::string& idx) {
            w.line("float " + var + "[4];");
            w.line("turbolbm_open_get(fld_rho, fld_u, " + idx + ", " + var + ");");
        };
        const auto along = [&](int axis, const std::string& dst, const auto& own, const auto& comp) {
            const long ext = g.n[static_cast<std::size_t>(axis)];
            if (ext <= 1) return;
            const auto assign = [&](const std::string& fn, const std::string& a, const std::string& b) {
                for (int c = 0; c < 3; ++c) {
                    const std::string args = fn == "c" ? comp(a, c) + ", " + comp(b, c) : own(c) + ", " + comp(a, c) + ", " + comp(b, c);
                    w.line(dst + "[" + num(c) + "] = turbolbm_open_dt_" + fn + "(" + args + ");");
                }
            };
            int one[3] = {0, 0, 0}, two[3] = {0, 0, 0};
            one[axis] = 1;
            two[axis] = 2;
            const std::string ax = std::string("xyz.") + axis_char(axis);
            const auto idx = [&](const int* o, int sgn) { return at_index(g, sgn * o[0], sgn * o[1], sgn * o[2]); };
            if (!g.bounded[static_cast<std::size_t>(axis)]) {
                const int dd[3] = {axis == 0 ? 1 : 0, axis == 1 ? 1 : 0, axis == 2 ? 1 : 0};
                w.line("{");
                w.in();
                fetch("vm", index->neighbour(-dd[0], -dd[1], -dd[2]));
                fetch("vp", index->neighbour(dd[0], dd[1], dd[2]));
                assign("c", "vm", "vp");
                w.out();
                w.line("}");
            } else {
                w.line("if (" + ax + " == 1u) {");
                w.in();
                fetch("v1", idx(one, 1));
                fetch("v2", idx(two, 1));
                assign("lo", "v1", "v2");
                w.out();
                w.line("} else if (" + ax + " == " + num(ext - 2) + "u) {");
                w.in();
                fetch("v1", idx(one, -1));
                fetch("v2", idx(two, -1));
                assign("hi", "v1", "v2");
                w.out();
                w.line("} else {");
                w.in();
                fetch("vm", idx(one, -1));
                fetch("vp", idx(one, 1));
                assign("c", "vm", "vp");
                w.out();
                w.line("}");
            }
        };
        const auto rebuild = [&]() {
            const std::string tau0 = "(1.0f / " + omega + ")";
            const std::string cs2les = cs_les.empty() ? "0.0f" : "(" + cs_les + " * " + cs_les + ")";
            if (g.wale) w.line("const float tau = " + tau0 + " + 3.0f * fld_wale_nu_t_ld(fld_wale_nu_t, (ulong)n);");
            else w.line("const float tau = turbolbm_open_tau(" + tau0 + ", " + cs2les + ", sv);");
            w.line(std::string("const float pc = -2.0f * ") + kFloatCs2 + " * b[0] * tau;");
            w.line("float pv[6];");
            w.line("for (int i = 0; i < 6; i++) pv[i] = pc * sv[i];");
            w.line("float ub[3];");
            w.line("ub[0] = b[1];");
            w.line("ub[1] = b[2];");
            w.line("ub[2] = b[3];");
            w.line("float feq[" + num(g.q) + "];");
            w.line(g.set + "_feq_from_moments(b[0], ub, feq);");
            for (int k = 0; k < g.q; ++k) {
                const auto& c = lat.c[static_cast<std::size_t>(k)];
                w.line("const float wv" + num(k) + " = feq[" + num(k) + "] + turbolbm_open_neq(" + hex_float_literal(static_cast<float>(lat.w[static_cast<std::size_t>(k)])) + ", " + num(c[0]) + ".0f, " + num(c[1]) + ".0f, " +
                       num(c[2]) + ".0f, pv);");
            }
            write_all();
        };
        emit_flags(w, g);
        w.line("if (nbf == 1) {");
        w.in();
        emit_face_chain(w, g, [&](int f) {
            const ob::Frame fr = ob::frame(face_of(f));
            for (int m = 1; m <= 2; ++m) {
                const std::array<int, 3> d = inward(fr, m);
                w.line("const index_t n" + num(m) + " = " + at_index(g, d[0], d[1], d[2]) + ";");
                w.line("const uint4 x" + num(m) + " = " + at_xyz(g, d[0], d[1], d[2]) + ";");
                w.line("float p" + num(m) + "[" + num(g.q) + "];");
                w.line(call(Primitive::load_in, "n" + num(m), "x" + num(m), "p" + num(m)));
                w.line("float m" + num(m) + "[4];");
                w.line("turbolbm_open_mom(p" + num(m) + ", m" + num(m) + ");");
            }
            w.line("float b[4];");
            w.line("turbolbm_open_get(fld_rho, fld_u, n, b);");
            w.line("float bl[3], l1[3], l2[3];");
            for (int c = 0; c < 3; ++c) {
                w.line("bl[" + num(c) + "] = " + local_comp(fr, "b", c) + ";");
                w.line("l1[" + num(c) + "] = " + local_comp(fr, "m1", c) + ";");
                w.line("l2[" + num(c) + "] = " + local_comp(fr, "m2", c) + ";");
            }
            w.line("float d[2][3] = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } };");
            const int tax[2] = {fr.t1, fr.t2};
            for (int ta = 0; ta < 2; ++ta)
                along(tax[ta], "d[" + num(ta) + "]", [&](int c) { return "bl[" + num(c) + "]"; }, [&](const std::string& v, int c) { return local_comp(fr, v, c); });
            w.line("float sl[3][3];");
            w.line("sl[0][0] = turbolbm_open_dn(bl[0], l1[0], l2[0]);");
            w.line("sl[1][1] = d[0][1];");
            w.line("sl[2][2] = d[1][2];");
            w.line("sl[0][1] = 0.5f * (turbolbm_open_dn(bl[1], l1[1], l2[1]) + d[0][0]);");
            w.line("sl[1][0] = sl[0][1];");
            w.line("sl[0][2] = 0.5f * (turbolbm_open_dn(bl[2], l1[2], l2[2]) + d[1][0]);");
            w.line("sl[2][0] = sl[0][2];");
            w.line("sl[1][2] = 0.5f * (d[0][2] + d[1][1]);");
            w.line("sl[2][1] = sl[1][2];");
            const int axg[3] = {fr.axis, fr.t1, fr.t2};
            const int sgn[3] = {fr.sign, 1, 1};
            w.line("float sv[6];");
            for (int a = 0; a < 3; ++a)
                for (int bb = a; bb < 3; ++bb) {
                    int L = 0, M = 0;
                    for (int i = 0; i < 3; ++i) {
                        if (axg[i] == a) L = i;
                        if (axg[i] == bb) M = i;
                    }
                    const int idx = a == bb ? a : (a == 0 ? (bb == 1 ? 3 : 4) : 5);
                    w.line("sv[" + num(idx) + "] = " + (sgn[L] * sgn[M] < 0 ? "-" : "") + "sl[" + num(L) + "][" + num(M) + "];");
                }
            rebuild();
        });
        w.out();
        w.line("} else {");
        w.in();
        w.line("float b[4];");
        w.line("turbolbm_open_get(fld_rho, fld_u, n, b);");
        w.line("float gr[3][3] = { { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } };");
        for (int a = 0; a < 3; ++a) {
            if (g.n[static_cast<std::size_t>(a)] <= 1) continue;
            const std::string dst = "gr[" + num(a) + "]";
            bool normal = false;
            for (int f = 2 * a; f <= 2 * a + 1; ++f) {
                if (!g.open[static_cast<std::size_t>(f)]) continue;
                const ob::Frame fr = ob::frame(face_of(f));
                if (normal) w.out();
                w.line(std::string(normal ? "} else if" : "if") + " (" + flag(f) + ") {");
                w.in();
                for (int m = 1; m <= 2; ++m) {
                    const std::array<int, 3> d = inward(fr, m);
                    fetch("v" + num(m), at_index(g, d[0], d[1], d[2]));
                }
                for (int c = 0; c < 3; ++c) w.line(dst + "[" + num(c) + "] = " + (fr.sign < 0 ? "-" : "") + "turbolbm_open_dn(b[" + num(1 + c) + "], v1[" + num(1 + c) + "], v2[" + num(1 + c) + "]);");
                normal = true;
            }
            const auto own = [&](int c) { return "b[" + num(1 + c) + "]"; };
            const auto comp = [&](const std::string& v, int c) { return v + "[" + num(1 + c) + "]"; };
            if (normal) {
                w.out();
                w.line("} else {");
                w.in();
                along(a, dst, own, comp);
                w.out();
                w.line("}");
            } else {
                along(a, dst, own, comp);
            }
        }
        w.line("float sv[6];");
        w.line("sv[0] = gr[0][0];");
        w.line("sv[1] = gr[1][1];");
        w.line("sv[2] = gr[2][2];");
        w.line("sv[3] = 0.5f * (gr[0][1] + gr[1][0]);");
        w.line("sv[4] = 0.5f * (gr[0][2] + gr[2][0]);");
        w.line("sv[5] = 0.5f * (gr[1][2] + gr[2][1]);");
        rebuild();
        w.out();
        w.line("}");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& open_target_pass_generator() {
    static const OpenTargetPass g;
    return g;
}

const PassGenerator& open_rebuild_pass_generator() {
    static const OpenRebuildPass g;
    return g;
}

}
