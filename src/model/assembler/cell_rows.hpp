#pragma once

#include <cstdint>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kRowsHeader = 8;
inline constexpr std::uint32_t kRowsAll = 5;
inline constexpr std::uint32_t kRowsPlain = 6;
inline constexpr std::uint32_t kRowsFluid = 7;
inline constexpr std::uint32_t kNoCell = 0xffffffffu;

inline constexpr std::uint32_t kGhostRow = 1u;

struct CellRows {
    std::vector<std::uint32_t> rows;
    std::uint32_t skipped = 0;
    std::uint32_t first = 0;
    bool all = false;
};

struct CellRowsTable {
    std::vector<std::uint32_t> words;
    std::uint64_t first_items = 0, all_items = 0, inside_items = 0;
    std::uint64_t skip_items = 0;
};
CellRowsTable cell_rows_table(const BlockGeometry&, const CellRows&, std::uint32_t work_group);

bool takes_cell_rows(const BlockGeometry&);
void check_cell_rows(const BlockGeometry&);
void emit_cell_rows(Emitter&, const BlockGeometry&);
void add_cell_rows(ProgramSource&, const BlockGeometry&);

}
