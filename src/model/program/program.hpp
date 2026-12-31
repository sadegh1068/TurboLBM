#pragma once

#include <optional>
#include <string>

#include "model/assembler/access.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/gen_streaming/init.hpp"

namespace turbolbm::model {

AssemblerHooks production_hooks(const KernelFrontEnd&, InitFault fault = InitFault::none);

// The first module of a model that cannot run on a block of linked tiles (`tiles`), which asks for more, or of bricks.
struct StorageRefusal {
    std::string module, why;
};
std::optional<StorageRefusal> refused_by_storage(const ModuleRegistry&, const ModelConfig&, bool tiles);

ProgramSource assemble(const ModuleRegistry&, const ModelConfig&);

ProgramAccess program_access(const ModuleRegistry&, const ModelConfig&);

}
