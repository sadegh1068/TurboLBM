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
#include "model/gen_streaming/calls.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

class PfOutflowCopyPass final : public PassGenerator {
public:
    std::string_view name() const override { return "boundary.pf_outflow.copy"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "boundary.pf_outflow.copy: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string&, const PassDecl& pass) const override {
        const BlockGeometry& blk = plan.config.block;
        for (std::size_t a = 0; a < 3; ++a)
            if (blk.split[a]) throw Error(ErrorKind::Configuration, "PF-13: the Outflow face of the phase field (module boundary.pf_outflow) cannot be used with more than one block");
        const auto pit = plan.config.params.find("pf_outflow_face");
        const int face = (pit == plan.config.params.end() || pit->second.v.empty()) ? -1 : static_cast<int>(pit->second.v.front());
        if (face < 0 || face > 5) throw Error(ErrorKind::Configuration, "PF-17: the module boundary.pf_outflow needs the parameter pf_outflow_face in 0..5");
        if (has_bricks(blk.brick) || blk.tile != 0) throw Error(ErrorKind::Internal, "boundary.pf_outflow finds its cells in the plain order of the memory only");
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::string sfx = blk.index64() ? "ul" : "u";
        std::array<int, 3> d{0, 0, 0};
        d[static_cast<std::size_t>(face / 2)] = (face % 2 == 1) ? -1 : 1;
        const long stride[3] = {1, static_cast<long>(pad[0]), static_cast<long>(pad[0]) * static_cast<long>(pad[1])};
        std::string m = "n";
        std::string xm = "(uint4)(";
        for (std::size_t a = 0; a < 3; ++a) {
            if (d[a] != 0) m += " + (index_t)(" + std::to_string(d[a]) + ") * " + std::to_string(stride[a]) + sfx;
            xm += (a ? ", " : "") + std::string("(uint)((int)xyz.") + "xyz"[a] + " + (" + std::to_string(d[a]) + "))";
        }
        xm += ", 0u)";

        const std::unique_ptr<IndexEmitter> index = make_index_emitter(blk, plan.config.shape);
        std::vector<KernelArg> args;
        std::vector<std::pair<const SetPlan*, SetContext>> sets;
        for (const char* s : {"h", "f"}) {
            const auto it = plan.sets.find(s);
            if (it == plan.sets.end()) throw Error(ErrorKind::Configuration, std::string("PF-17: the module boundary.pf_outflow needs the population set '") + s + "' of the phase field");
            const SetPlan& sp = it->second;
            sets.push_back({&sp, SetContext{*sp.decl, *sp.lat, sp.storage, plan.config.wall, *index, plan.registry.celltypes, plan.config.block}});
        }
        for (const auto& [sp, ctx] : sets) {
            for (KernelArg a : sp->streaming->buffer_args(ctx)) {
                bool seen = false;
                for (const KernelArg& b : args) seen = seen || b.name == a.name;
                if (!seen) args.push_back(std::move(a));
            }
            args.push_back(KernelArg{"parity_" + sp->decl->name, ArgType::u32, Elem::u32, {ArgSource::Kind::parity, sp->decl->name, 0}});
        }
        bool has_ct = false;
        for (const KernelArg& b : args) has_ct = has_ct || b.name == "fld_celltype";
        if (!has_ct) args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});

        KernelInfo info = emit_gen_pass_head(e, plan, "boundary.pf_outflow", pass, std::move(args));
        index->emit_cell(e);
        e.line("if (((uint)fld_celltype_ld(fld_celltype, (ulong)n) & CT_MASK_pf_outflow) != CT_MASK_pf_outflow) return;");
        e.line("const index_t m = (index_t)(" + m + ");");
        e.line("const uint4 xm = " + xm + ";");
        for (const auto& [sp, ctx] : sets) {
            const std::string s = sp->decl->name, par = "parity_" + s;
            CallArgs a;
            a.n = "m";
            a.xyz = "xm";
            a.parity = par;
            a.pop = "pm_" + s;
            e.line("float pm_" + s + "[" + std::to_string(sp->lat->q) + "];");
            e.line(primitive_call(sp->generator, ctx, Primitive::load_in, a));
            for (int k = 0; k < sp->lat->q; ++k) {
                CallArgs w;
                w.n = "n";
                w.xyz = "xyz";
                w.k = std::to_string(k) + "u";
                w.parity = par;
                w.value = "pm_" + s + "[" + std::to_string(k) + "]";
                e.line(primitive_call(sp->generator, ctx, Primitive::write_in, w));
            }
        }
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& pf_outflow_copy_pass_generator() {
    static const PfOutflowCopyPass g;
    return g;
}

}
