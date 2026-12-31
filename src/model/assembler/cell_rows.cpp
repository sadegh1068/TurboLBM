#include "model/assembler/cell_rows.hpp"

#include <limits>
#include <string>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/bricks.hpp"

namespace turbolbm::model {

namespace {

const char* const kTable = "const GLOBAL uint* restrict cell_rows";

std::uint64_t cells_of(const BlockGeometry& b) { return static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2]; }

}

bool takes_cell_rows(const BlockGeometry& b) {
    bool fits = b.rows >= 2 && (b.rows & (b.rows - 1)) == 0;   // the lowest bit of a start marks a ghost row
    if (fits && has_bricks(b.brick)) {
        for (std::size_t a = 0; a < 3; ++a) fits = fits && b.brick[a] != 0 && b.owned[a] % b.brick[a] == 0;
        fits = fits && static_cast<std::uint64_t>(b.brick[0]) * b.brick[1] * b.brick[2] % b.rows == 0;
    } else if (fits) {
        fits = b.owned[0] % b.rows == 0;
    }
    return fits && b.tile == 0 && b.halo == 0 && !b.split[0] && !b.split[1] && !b.split[2] && cells_of(b) < kNoCell;
}

void check_cell_rows(const BlockGeometry& b) {
    if (!takes_cell_rows(b))
        throw Error(ErrorKind::Internal, "a block of " + std::to_string(b.owned[0]) + " x " + std::to_string(b.owned[1]) + " x " + std::to_string(b.owned[2]) + " cells cannot run over a list of rows of " + std::to_string(b.rows));
}

CellRowsTable cell_rows_table(const BlockGeometry& b, const CellRows& r, std::uint32_t work_group) {
    check_cell_rows(b);
    CellRowsTable t;
    t.words.assign(kRowsHeader, 0u);
    const std::uint64_t cells = cells_of(b), R = b.rows;
    if (r.all) {
        t.first_items = t.all_items = round_up(cells, work_group);
        t.inside_items = cells;
        t.words[4] = static_cast<std::uint32_t>(cells);
        t.words[kRowsAll] = 1u;
        return t;
    }
    const std::uint64_t items = r.rows.size() * R;
    if (round_up(items, work_group) >= std::numeric_limits<std::uint32_t>::max() || r.first > r.rows.size() || r.skipped > r.first) throw Error(ErrorKind::Internal, "a list of rows with too many cells");
    t.words[0] = static_cast<std::uint32_t>(items);
    t.words[4] = static_cast<std::uint32_t>(r.first * R);
    t.words.insert(t.words.end(), r.rows.begin(), r.rows.end());
    t.first_items = round_up(r.first * R, work_group);
    t.all_items = round_up(items, work_group);
    t.inside_items = r.first * R;
    t.skip_items = r.skipped * R / work_group * work_group;
    return t;
}

void emit_cell_rows(Emitter& e, const BlockGeometry& b) {
    check_cell_rows(b);
    if (has_bricks(b.brick)) emit_bricks(e, b);
    const std::string R = std::to_string(b.rows) + "u", first = std::to_string(~(b.rows - 1u)) + "u", H = std::to_string(kRowsHeader) + "u", none = std::to_string(kNoCell) + "u";
    e.line("/* the cells of a launch */");
    e.line("static inline uint row_cell(const uint item, " + std::string(kTable) + ")");
    e.line("{");
    e.line("    if (cell_rows[" + std::to_string(kRowsAll) + "u] != 0u) return item < " + std::to_string(cells_of(b)) + "u ? item : " + none + ";");
    e.line("    return item < cell_rows[0] ? (cell_rows[" + H + " + item / " + R + "] & " + first + ") + item % " + R + " : " + none + ";");
    e.line("}");
    e.line("static inline uint row_inside(const uint item, " + std::string(kTable) + ")");
    e.line("{");
    const std::string ghost = "(cell_rows[" + H + " + item / " + R + "] & " + std::to_string(kGhostRow) + "u) != 0u";
    e.line("    if (item >= cell_rows[4] || (cell_rows[" + std::to_string(kRowsAll) + "u] == 0u && " + ghost + ")) return " + none + ";");
    e.line("    return row_cell(item, cell_rows);");
    e.line("}");
    if (has_bricks(b.brick)) {
        const std::string x = std::to_string(b.owned[0]) + "u", y = std::to_string(b.owned[1]) + "u", xy = std::to_string(static_cast<std::uint64_t>(b.owned[0]) * b.owned[1]) + "u";
        e.line("static inline uint4 row_xyz(const uint i, " + std::string(kTable) + ") { return cell_rows[" + std::to_string(kRowsPlain) + "u] != 0u ? (uint4)(i % " + x + ", (i / " + x + ") % " + y + ", i / " + xy + ", 1u) : brick_xyz(i); }");
    }
    e.line("");
}

void add_cell_rows(ProgramSource& p, const BlockGeometry& b) {
    if (has_bricks(b.brick)) {
        const std::string x = std::to_string(b.owned[0]) + "u", y = std::to_string(b.owned[1]) + "u", xy = std::to_string(static_cast<std::uint64_t>(b.owned[0]) * b.owned[1]) + "u";
        const std::string plain = "(uint4)((uint)(n % " + x + "), (uint)((n / " + x + ") % " + y + "), (uint)(n / " + xy + "), 0u)", stored = "row_xyz(n, cell_rows)";
        for (std::size_t at = 0; (at = p.text.find(plain, at)) != std::string::npos; at += stored.size()) p.text.replace(at, plain.size(), stored);
        for (const std::string& left : {"(n % " + x + ")", "(n / " + x + ")", "(n / " + xy + ")", "xyz.x + " + x + " * "})
            if (p.text.find(left) != std::string::npos) throw Error(ErrorKind::Internal, "a kernel forms the place of a cell in the plain order of the memory: '" + left + "'");
    }
    for (KernelInfo& k : p.kernels) {
        const std::string head = "KERNEL void " + k.name + "(";
        const std::size_t at = p.text.find(head);
        if (at == std::string::npos) throw Error(ErrorKind::Internal, "no text of the kernel '" + k.name + "'");
        if (p.text.substr(at, p.text.find("\n}\n", at) - at).find("cell_rows") == std::string::npos) continue;
        p.text.insert(at + head.size(), std::string(kTable) + ", ");
        k.args.insert(k.args.begin(), KernelArg{"cell_rows", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::cell_rows, "cell_rows", 0}});
    }
}

}
