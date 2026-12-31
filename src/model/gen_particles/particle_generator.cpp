#include "model/gen_particles/particle_generator.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include "model/assembler/front_end.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_particles/particle_step.hpp"
#include "model/gen_particles/spread_gather.hpp"
#include "model/gen_particles/services.hpp"

namespace turbolbm::model {

namespace {

void lines(Emitter& e, const std::string& text) {
    std::size_t b = 0;
    while (b < text.size()) {
        const auto n = text.find('\n', b);
        e.line(text.substr(b, n == std::string::npos ? std::string::npos : n - b));
        if (n == std::string::npos) break;
        b = n + 1;
    }
}

KernelArg out(const std::string& name, ArgType t, Elem elem) { return KernelArg{name, t, elem, {ArgSource::Kind::output, name, 0}}; }

class ParticlePassGenerator final : public PassGenerator {
public:
    std::string_view name() const override { return "particles"; }

    KernelInfo emit(Emitter& e, const ProgramPlan& plan, const std::string&) const override {
        const FieldSpec* u = plan.registry.fields.find("u");
        if (u == nullptr) throw Error(ErrorKind::Configuration, "EXT-8: module particles needs the field u");
        {
            const auto it = plan.config.params.find("capacity");
            if (it != plan.config.params.end() && !it->second.v.empty()) particle_check_capacity(particle_step_options(plan.config).kernel, static_cast<std::uint64_t>(it->second.v.front()));
        }
        e.section("particles", "particles");
        lines(e, particle_step_production_source(particle_step_options(plan.config), plan.config.block, static_cast<int>(u->components)));
        KernelInfo info;
        info.name = "particle_step";
        info.domain = plan.config.block.owned;
        info.args.push_back(out("pb", ArgType::buffer, Elem::u8));
        info.args.push_back(out("cap", ArgType::u32, Elem::u32));
        info.args.push_back(out("nown", ArgType::u32, Elem::u32));
        info.args.push_back(KernelArg{"step_number", ArgType::u64, Elem::u64, {ArgSource::Kind::step, "", 0}});
        for (const char* n : {"L0", "L1", "L2"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        info.args.push_back(out("pmask", ArgType::u32, Elem::u32));
        for (const char* n : {"health", "fail", "acc"}) info.args.push_back(out(n, ArgType::buffer, Elem::u32));
        info.args.push_back(KernelArg{"fld_u", ArgType::buffer_const, u->elem, {ArgSource::Kind::field, "u", 0}});
        info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        for (const char* n : {"ps_ox", "ps_oy", "ps_oz"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        return info;
    }

    KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const override {
        if (pass.name == "spread_scatter") return emit_scatter(e, plan);
        if (pass.name == "particle_lost") return emit_lost(e, plan);
        if (pass.name != "spread_gather") return emit(e, plan, set);
        if (e.text().find("ps_axis") == std::string::npos)
            throw Error(ErrorKind::Internal, "EXT-24: the pass spread_gather needs the weight functions of the pass particle_step in the program text before it");
        e.section("particles", "particles");
        lines(e, spread_gather_production_source(particle_step_options(plan.config).kernel, plan.config.block));
        KernelInfo info;
        info.name = "spread_gather";
        info.domain = plan.config.block.owned;
        info.args.push_back(out("pb", ArgType::buffer, Elem::u8));
        info.args.push_back(out("cap", ArgType::u32, Elem::u32));
        info.args.push_back(out("bstart", ArgType::buffer_const, Elem::u32));
        info.args.push_back(out("bslots", ArgType::buffer_const, Elem::u32));
        info.args.push_back(out("nown", ArgType::u32, Elem::u32));
        for (const char* n : {"L0", "L1", "L2"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        info.args.push_back(out("pmask", ArgType::u32, Elem::u32));
        info.args.push_back(out("olo", ArgType::i32, Elem::i32));
        info.args.push_back(out("ohi", ArgType::i32, Elem::i32));
        info.args.push_back(out("rev", ArgType::u32, Elem::u32));
        info.args.push_back(out("ncell", ArgType::u32, Elem::u32));
        info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        const FieldSpec* fs = plan.registry.fields.find("force_spread");
        if (fs == nullptr) throw Error(ErrorKind::Configuration, "EXT-10: the pass spread_gather needs the field force_spread of module particles.two_way");
        info.args.push_back(KernelArg{"fld_force_spread", ArgType::buffer, fs->elem, {ArgSource::Kind::field, "force_spread", 0}});
        for (const char* n : {"gs_gx", "gs_gy", "gs_gz", "gs_ox", "gs_oy", "gs_oz"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        return info;
    }

    void emit_more_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass, std::vector<KernelInfo>& infos) const override {
        if (pass.name != "particle_lost") return;
        emit_more(e, plan, set, infos);
    }

    void emit_more(Emitter& e, const ProgramPlan&, const std::string&, std::vector<KernelInfo>& infos) const override {
        e.section("particles", "particles");
        lines(e, particle_finish_source());
        KernelInfo info;
        info.name = "particle_finish";
        info.domain = {1, 1, 1};
        info.args.push_back(out("acc", ArgType::buffer, Elem::u32));
        info.args.push_back(out("st", ArgType::buffer, Elem::u64));
        infos.push_back(std::move(info));
    }

    KernelInfo emit_lost(Emitter& e, const ProgramPlan& plan) const {
        e.section("particles", "particles");
        lines(e, particle_lost_production_source());
        KernelInfo info;
        info.name = "particle_lost";
        info.domain = plan.config.block.owned;
        info.args.push_back(out("pb", ArgType::buffer, Elem::u8));
        info.args.push_back(out("cap", ArgType::u32, Elem::u32));
        info.args.push_back(out("nown", ArgType::u32, Elem::u32));
        for (const char* n : {"L0", "L1", "L2"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        info.args.push_back(out("pmask", ArgType::u32, Elem::u32));
        for (const char* n : {"health", "acc"}) info.args.push_back(out(n, ArgType::buffer, Elem::u32));
        info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        for (const char* n : {"ps_ox", "ps_oy", "ps_oz"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        return info;
    }

    KernelInfo emit_scatter(Emitter& e, const ProgramPlan& plan) const {
        if (e.text().find("ps_cell_of") == std::string::npos)
            throw Error(ErrorKind::Internal, "EXT-33: the pass spread_scatter needs the weight functions and the binding of the pass particle_step in the program text before it");
        e.section("particles", "particles");
        const bool plain = std::find(plan.config.test_faults.begin(), plan.config.test_faults.end(), "spread_plain_add") != plan.config.test_faults.end();
        lines(e, spread_scatter_production_source(plain));
        KernelInfo info;
        info.name = "spread_scatter";
        info.domain = plan.config.block.owned;
        info.args.push_back(out("pb", ArgType::buffer, Elem::u8));
        info.args.push_back(out("cap", ArgType::u32, Elem::u32));
        info.args.push_back(out("nown", ArgType::u32, Elem::u32));
        for (const char* n : {"L0", "L1", "L2"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        info.args.push_back(out("pmask", ArgType::u32, Elem::u32));
        info.args.push_back(KernelArg{"fld_celltype", ArgType::buffer_const, plan.registry.celltypes.elem(), {ArgSource::Kind::field, "celltype", 0}});
        const FieldSpec* fs = plan.registry.fields.find("force_spread");
        if (fs == nullptr) throw Error(ErrorKind::Configuration, "EXT-10: the pass spread_scatter needs the field force_spread of module particles.two_way");
        info.args.push_back(KernelArg{"fld_force_spread", ArgType::buffer, fs->elem, {ArgSource::Kind::field, "force_spread", 0}});
        for (const char* n : {"ps_ox", "ps_oy", "ps_oz"}) info.args.push_back(out(n, ArgType::i32, Elem::i32));
        return info;
    }

    bool narrow_use(UseDecl& use, const PassDecl& pass, const ModelConfig& cfg) const override {
        if (use.where != "box") return false;
        const bool phi2 = particle_step_options(cfg).kernel == 0;
        const bool gather = pass.name == "spread_gather";
        const std::array<std::int32_t, 2> reach = gather ? (phi2 ? std::array<std::int32_t, 2>{-1, 0} : std::array<std::int32_t, 2>{-2, 1}) : (phi2 ? std::array<std::int32_t, 2>{0, 1} : std::array<std::int32_t, 2>{-1, 2});
        if (use.box == reach) return false;
        use.box = reach;
        return true;
    }
};

}

const PassGenerator& particle_pass_generator() {
    static const ParticlePassGenerator g;
    return g;
}

}
