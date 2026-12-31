#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "base/kernel_types.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::model {

class StreamingGenerator;
class FragmentGenerator;
class PassGenerator;
class KernelFrontEnd;
class Emitter;
struct ProgramPlan;

struct ArgSource {
    enum class Kind { population, field, param, param_array, parity, step,
                      output,
                      sparse_key, sparse_value, sparse_bits, sparse_count,
                      sparse_list,
                      tile_links,
                      cell_rows
    } kind = Kind::population;
    std::string name;
    std::uint32_t component = 0;
};

struct KernelArg {
    std::string name;
    ArgType type = ArgType::f32;
    Elem elem = Elem::f32;
    ArgSource src;
};

enum class KernelRole : std::uint8_t { fused, pass, view };

struct KernelInfo {
    std::string name, instance;
    Flavour flavour = Flavour::lean;
    LaunchShape shape = LaunchShape::linear;
    std::array<std::uint32_t, 3> domain{};
    std::vector<KernelArg> args;
    KernelRole role = KernelRole::fused;
};

struct ProgramSource {
    std::string text;
    std::vector<KernelInfo> kernels;
    LineMap lines;
};

struct AssemblerHooks {
    std::function<const StreamingGenerator*(std::string_view)> streaming;
    std::function<const FragmentGenerator*(std::string_view)> fragments;
    std::function<const PassGenerator*(std::string_view)> passes;
    const KernelFrontEnd* front = nullptr;
    std::function<void(Emitter&, const ProgramPlan&, const KernelFrontEnd&, std::vector<KernelInfo>&)> tail;
    std::function<void(Emitter&, const ProgramPlan&, std::vector<KernelInfo>&)> closing;
};

ProgramSource assemble_with(const ModuleRegistry&, const ModelConfig&, const AssemblerHooks&);

ProgramSource assemble(const ModuleRegistry&, const ModelConfig&);

}
