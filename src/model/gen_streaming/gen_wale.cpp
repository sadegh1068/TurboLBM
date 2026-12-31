#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/gen_gradient.hpp"
#include "model/gen_streaming/pass_generators.hpp"

namespace turbolbm::model {

namespace {

const char kAxis[3] = {'x', 'y', 'z'};

class WaleNuPass final : public PassGenerator {
public:
    std::string_view name() const override { return "subgrid.wale.nu"; }
    KernelInfo emit(Emitter&, const ProgramPlan&, const std::string&) const override { throw Error(ErrorKind::Internal, "subgrid.wale.nu: the assembler calls emit_pass"); }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        const auto sp = plan.sets.find(set);
        if (sp == plan.sets.end() || !sp->second.hydro) throw Error(ErrorKind::Configuration, "WALE-12: the module subgrid.wale needs a hydrodynamic population set; '" + set + "' is not one");
        const int dim = sp->second.lat->dim;
        const BlockGeometry& blk = plan.config.block;
        for (std::size_t a = 0; a < 3; ++a)
            if (blk.split[a]) throw Error(ErrorKind::Configuration, "WALE-12: the WALE model (module subgrid.wale) cannot be used with more than one block (axis " + std::string(1, kAxis[a]) + " is split)");
        const FieldSpec* u = plan.registry.fields.find("u");
        if (u == nullptr) throw Error(ErrorKind::Configuration, "WALE-1: the module subgrid.wale needs the velocity field u (capability velocity:f)");
        const std::array<std::uint32_t, 3> pad = blk.padded();
        const std::unique_ptr<IndexEmitter> index = make_index_emitter(blk, plan.config.shape);
        const std::string sfx = blk.index64() ? "ul" : "u";

        emit_wale_class_function(e, plan);

        std::vector<KernelArg> args;
        args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        args.push_back(KernelArg{"fld_u", ArgType::buffer_const, u->elem, {ArgSource::Kind::field, "u", 0}});
        args.push_back(KernelArg{"fld_wale_nu_t", ArgType::buffer, Elem::f32, {ArgSource::Kind::field, "wale_nu_t", 0}});
        const std::string cw = gen_pass_scalar_param(plan, "wale_cw", args);

        KernelInfo info = emit_gen_pass_head(e, plan, "subgrid.wale", pass, std::move(args));
        index->emit_cell(e);
        const bool tagged = (blk.tile != 0 || blk.rows != 0) && plan.registry.celltypes.find("wall_adjacent") != nullptr;
        emit_velocity_gradient(e, GradientEmission{*index, dim, pad, sfx, gen_pass_open_bounded(plan), "turbolbm_wale_ddx", has_bricks(blk.brick), tagged});
        e.line("fld_wale_nu_t_st(fld_wale_nu_t, (ulong)n, (" + cw + " * " + cw + ") * turbolbm_wale_op(g));");
        e.indent(-1);
        e.line("}");
        e.line("");
        return info;
    }
};

}

const PassGenerator& wale_nu_pass_generator() {
    static const WaleNuPass g;
    return g;
}

}
