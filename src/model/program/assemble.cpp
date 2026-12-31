#include "model/program/program.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/lexer.hpp"
#include "model/assembler/plan.hpp"
#include "model/assembler/tile_links.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/gen_particles/particle_generator.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/gen_streaming/pass_generators.hpp"
#include "model/gen_streaming/two_array.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/program/open_checks.hpp"
#include "model/program/pf_checks.hpp"
#include "model/program/reg_checks.hpp"
#include "model/program/wale_checks.hpp"

namespace turbolbm::model {

void emit_program_tail(Emitter&, const ProgramPlan&, const KernelFrontEnd&, std::vector<KernelInfo>&, InitFault);

AssemblerHooks production_hooks(const KernelFrontEnd& front, InitFault fault) {
    AssemblerHooks h;
    h.streaming = [](std::string_view n) -> const StreamingGenerator* {
        if (n == "streaming.inplace") return &inplace_streaming();
        if (n == "streaming.two_array") return &two_array_streaming();
        return nullptr;
    };
    h.fragments = [](std::string_view n) -> const FragmentGenerator* {
        return n == "field_write" ? &field_write_generator() : nullptr;
    };
    h.passes = [](std::string_view n) -> const PassGenerator* {
        if (n == "body.velocity") return &body_velocity_pass_generator();
        if (n == "scalar.init") return &scalar_init_pass_generator();
        if (n == "boundary.open.target") return &open_target_pass_generator();
        if (n == "boundary.open.rebuild") return &open_rebuild_pass_generator();
        if (n == "subgrid.wale.nu") return &wale_nu_pass_generator();
        if (n == "boundary.wall_function.stress") return &wall_stress_pass_generator();
        if (n == "boundary.wall_function.layer") return &wall_layer_pass_generator();
        if (n == "collision.hrr.strain") return &reg_strain_pass_generator();
        if (n == "collision.hrr.strain_ibb") return &reg_strain_ibb_pass_generator();
        if (n == "boundary.pf_outflow.copy") return &pf_outflow_copy_pass_generator();
        if (n == "free_surface.kappa") return &fs_kappa_pass_generator();
        return n == "particles" ? &particle_pass_generator() : nullptr;
    };
    h.front = &front;
    h.tail = [fault](Emitter& e, const ProgramPlan& plan, const KernelFrontEnd& fe, std::vector<KernelInfo>& infos) {
        emit_program_tail(e, plan, fe, infos, fault);
    };
    h.closing = [](Emitter& e, const ProgramPlan& plan, std::vector<KernelInfo>& infos) { emit_merged_exchange_kernels(e, plan, infos); };
    return h;
}

namespace {

bool has_word(const std::string& text, std::string_view word) {
    const auto part = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    for (std::size_t at = 0; (at = text.find(word, at)) != std::string::npos; at += word.size())
        if ((at == 0 || !part(text[at - 1])) && (at + word.size() == text.size() || !part(text[at + word.size()]))) return true;
    return false;
}

// The modules whose kernels and host code follow the storage form of the block: those for linked tiles, and with them those for bricks. Every other one is refused, because it could take the cells of the plain order without a sign.
constexpr std::string_view kBoth[] = {"lattice.", "collision.", "streaming.", "subgrid.", "force.uniform", "force.static", "boundary.wall", "boundary.moving_wall", "boundary.equilibrium", "observe.health", "output.fields", "thermal.d2q5", "thermal.d3q7"};
constexpr std::string_view kBricks[] = {"boundary.interpolated", "boundary.open", "boundary.pressure", "observe.", "thermal."};

bool follows_storage(const std::string& module, bool tiles) {
    const auto in = [&](const auto& list) { return std::any_of(std::begin(list), std::end(list), [&](std::string_view k) { return k.back() == '.' ? module.starts_with(k) : module == k; }); };
    return in(kBoth) || (!tiles && in(kBricks));
}

void check_storage_form(const ModuleRegistry& reg, const ModelConfig& cfg) {
    const bool bricks = has_bricks(cfg.block.brick), tiles = cfg.block.tile != 0;
    if (!bricks && !tiles) return;
    if (const auto no = refused_by_storage(reg, cfg, tiles)) throw Error(ErrorKind::Internal, "the module '" + no->module + "' on a block of " + (tiles ? "tiles" : "bricks") + ": " + no->why);
}

}

std::optional<StorageRefusal> refused_by_storage(const ModuleRegistry& reg, const ModelConfig& cfg, bool tiles) {
    for (const Module* m : resolve(reg, cfg).modules) {
        if (!follows_storage(m->name, tiles)) return StorageRefusal{m->name, "it knows the plain order of the cells only"};
        if (!tiles) continue;
        for (const auto& [file, text] : m->fragment_text)
            for (const char* word : {"nb_at", "xyz"})
                if (has_word(strip_comments_and_strings(text), word)) return StorageRefusal{m->name, std::string("'") + word + "' in " + file + " means a place in the stack of tiles"};
    }
    return std::nullopt;
}

ProgramSource assemble(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_open_model(reg, cfg);
    check_wale_model(reg, cfg);
    check_reg_model(reg, cfg);
    check_pf_model(cfg);
    check_storage_form(reg, cfg);
    if (has_bricks(cfg.block.brick) && cfg.block.rows == 0) throw Error(ErrorKind::Internal, "a block stored in bricks needs a list of rows");
    const auto fe = make_front_end(cfg);
    ProgramSource out = assemble_with(reg, cfg, production_hooks(*fe));
    if (cfg.block.tile != 0) link_tiles(out);
    if (cfg.block.rows != 0) add_cell_rows(out, cfg.block);
    return out;
}

ProgramAccess program_access(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_open_model(reg, cfg);
    check_wale_model(reg, cfg);
    check_reg_model(reg, cfg);
    check_pf_model(cfg);
    const auto fe = make_front_end(cfg);
    return program_access(reg, cfg, production_hooks(*fe));
}

}
