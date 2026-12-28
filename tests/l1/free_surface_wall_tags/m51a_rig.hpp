#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../../common/m17a_support.hpp"
#include "../modules_core/m08_output.hpp"
#include "../modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm_m51a_l1 {

namespace be = turbolbm::backend;
using namespace turbolbm::model;

constexpr std::uint32_t kNx = 8, kNy = 6, kNz = 4, kN = kNx * kNy * kNz;

inline const char* phase_module_toml() {
    return "[module]\nname = \"test.phase_tag\"\nrequires = [\"boundary.wall\"]\n\n"
           "[[celltype]]\nname = \"phase\"\nwidth = 2\nvalues = [\"none\", \"fluid\", \"interface\", \"gas\"]\nnot_updated = [\"gas\"]\n";
}

class TagRig {
public:
    TagRig(bool with_phase, WallMode wall) : tree_("m51a") {
        reg_.load_tree(turbolbm_m08::modules_root());
        cfg_.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
        if (with_phase) {
            phase_module_ = turbolbm_m17a::write_and_parse(tree_, "phase_tag", phase_module_toml());
            reg_.add(*phase_module_);
            cfg_.modules.push_back("test.phase_tag");
        }
        cfg_.modules.push_back("output.fields");
        cfg_.storage["f"] = Elem::f32;
        cfg_.wall = wall;
        cfg_.f16s = F16sVariant::software;
        cfg_.flavours = {Flavour::lean, Flavour::writing};
        cfg_.block = BlockGeometry{{kNx, kNy, kNz}, {false, false, false}, 0};
        cfg_.derived_outputs = {"rho", "u"};
        cfg_.params["omega"] = ParamValue{{1.7}, false};

        fe_ = make_front_end(cfg_);
        AssemblerHooks hooks;
        hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
        hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
        hooks.front = fe_.get();
        ps_ = assemble_with(reg_, cfg_, hooks);
        mreg_ = std::make_unique<ModelRegistry>(build_registry(resolve(reg_, cfg_.modules), cfg_));

        const Module* lat = reg_.find("lattice.d3q19");
        REQUIRE(lat != nullptr);
        REQUIRE(lat->sets.size() == 1);
        const SetContext ctx{lat->sets[0], turbolbm::lattice("d3q19"), Elem::f32, wall, fe_->index(), mreg_->celltypes, cfg_.block};
        const SetContext* ptrs[1] = {&ctx};
        Emitter e;
        emit_init(e, ctx);
        tag_ = emit_tag_kernel(e, std::span<const SetContext* const>(ptrs, 1));

        std::vector<be::KernelSignature> sigs;
        std::vector<KernelInfo> all = ps_.kernels;
        all.push_back(tag_);
        for (const KernelInfo& k : all) {
            be::KernelSignature s;
            s.name = k.name;
            for (const KernelArg& a : k.args) s.args.emplace_back(a.name, a.type);
            sigs.push_back(std::move(s));
        }
        be::BuildOptions bo;
        bo.f16s_variant = "software";
        prog_ = be::test_device().build(ps_.text + "\n" + e.text(), sigs, bo);
    }

    const CelltypeLayout& layout() const { return mreg_->celltypes; }
    static std::uint32_t cell(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + kNx * (y + kNy * z); }

    static std::uint32_t neighbour(std::uint32_t n, const std::array<int, 3>& c) {
        const std::uint32_t x = n % kNx, y = (n / kNx) % kNy, z = n / (kNx * kNy);
        const auto wrap = [](std::uint32_t a, int d, std::uint32_t m) { return static_cast<std::uint32_t>((static_cast<int>(a) + d + static_cast<int>(m)) % static_cast<int>(m)); };
        return cell(wrap(x, c[0], kNx), wrap(y, c[1], kNy), wrap(z, c[2], kNz));
    }

    std::vector<std::uint32_t> run_tag(const std::vector<std::uint32_t>& words) {
        REQUIRE(words.size() == kN);
        be::Device& dev = be::test_device();
        std::unique_ptr<be::Queue> q = dev.queue();
        const std::size_t eb = elem_bytes(layout().elem());
        std::vector<std::uint8_t> bytes(words.size() * eb);
        for (std::size_t n = 0; n < words.size(); ++n)
            for (std::size_t b = 0; b < eb; ++b) bytes[n * eb + b] = static_cast<std::uint8_t>((words[n] >> (8 * b)) & 0xFFu);
        std::unique_ptr<be::Buffer> buf = dev.allocate(be::BufferDesc{bytes.size(), false, false});
        q->write(*buf, 0, bytes.size(), bytes.data()).wait();
        be::Kernel& k = prog_->kernel("tag_wall_adjacent");
        k.set("fld_celltype", *buf);
        q->launch(k, launch_for(tag_, 8)).wait();
        q->read(*buf, 0, bytes.size(), bytes.data()).wait();
        std::vector<std::uint32_t> out(words.size(), 0u);
        for (std::size_t n = 0; n < words.size(); ++n)
            for (std::size_t b = 0; b < eb; ++b) out[n] |= static_cast<std::uint32_t>(bytes[n * eb + b]) << (8 * b);
        return out;
    }

private:
    turbolbm_m17a::TempTree tree_;
    std::optional<Module> phase_module_;
    ModuleRegistry reg_;
    ModelConfig cfg_;
    std::unique_ptr<KernelFrontEnd> fe_;
    ProgramSource ps_;
    std::unique_ptr<ModelRegistry> mreg_;
    KernelInfo tag_;
    std::unique_ptr<be::Program> prog_;
};

}
