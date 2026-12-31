#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "sim/io/output/snapshot.hpp"
#include "sim/io/output/vtkhdf.hpp"

namespace turbolbm::sim::out {

class FieldOutput {
public:
    FieldOutput(std::filesystem::path dir, std::string name, bool vtkhdf, bool legacy);
    ~FieldOutput();
    FieldOutput(FieldOutput&&) noexcept;
    FieldOutput& operator=(FieldOutput&&) noexcept;
    void drop_after(std::uint64_t step);
    void write(const Snapshot&);
    void write_async(Snapshot);
    void write_amr(AmrOutput&);
    void drain();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}
