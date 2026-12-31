#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "sim/io/output/snapshot.hpp"

namespace turbolbm::sim::out {

void write_vtkhdf(const std::filesystem::path&, const Snapshot&);

/* One box of a level: its first cell among the cells of that level, and the cells per axis (1 on z in 2D). */
struct AmrBox {
    std::array<std::uint32_t, 3> lo{};
    std::array<std::uint32_t, 3> n{1, 1, 1};
};

struct AmrFieldInfo {
    std::string name;
    std::uint32_t components = 1;
    std::array<int, 3> si_dim{};
};

/* The levels of a refined run at one step. The writer asks for the values of one field on one level at a time. */
struct AmrOutput {
    std::uint64_t step = 0;
    std::optional<std::uint64_t> valid_time;   // written last: `values` may set it
    int dim = 3;
    std::optional<std::array<double, 3>> m_kg_s;
    std::vector<std::vector<AmrBox>> levels;   // [level][box]; level 0 is the unrefined grid. The boxes of a level do not overlap
    std::vector<AmrFieldInfo> fields;
    std::function<std::vector<float>(std::size_t level, std::size_t field)> values;   // in the units of that level: box after box, each [k][j][i][c]
};

/* VTKHDF of type OverlappingAMR with cell data. SI units, or the lattice units of the unrefined grid. In 2D the boxes of level l have 2^l equal layers along z, since readers take boxes of three dimensions only. */
void write_vtkhdf_amr(const std::filesystem::path&, AmrOutput&);

}
