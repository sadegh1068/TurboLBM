#include "model/assembler/tile_links.hpp"

#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

const char* const kTable = "const GLOBAL uint* restrict tile_nb";

bool flat(const BlockGeometry& b) { return b.owned[2] == 1; }

void check(const BlockGeometry& b) {
    const std::uint32_t T = b.tile;
    if (T < 2 * kTileGhost + 2 || b.owned[flat(b) ? 1 : 2] / T > kMaxTiles || b.index64() || b.halo != 0 || b.owned[0] != T || b.owned[flat(b) ? 1 : 2] % T != 0 || (!flat(b) && b.owned[1] != T))
        throw Error(ErrorKind::InvalidArgument, "a block of " + std::to_string(b.owned[0]) + " x " + std::to_string(b.owned[1]) + " x " + std::to_string(b.owned[2]) + " cells is no stack of tiles of " + std::to_string(T) + " with 32-bit indices");
}

}

TileTable tile_table(const BlockGeometry& b) {
    check(b);
    const std::uint32_t T = b.tile, I = T - 2 * kTileGhost, slots = b.owned[flat(b) ? 1 : 2] / T;
    TileTable t;
    t.inner = 27u * slots;
    t.rim = t.inner + 2u;
    t.entries = t.rim + slots * (flat(b) ? T - I : T * T - I * I);
    return t;
}

void emit_tile_links(Emitter& e, const BlockGeometry& b) {
    check(b);
    const bool d2 = flat(b);
    const std::uint32_t T = b.tile, I = T - 2 * kTileGhost;
    const std::string sfx = b.index64() ? "ul" : "u", t = std::to_string(T) + "u", last = std::to_string(T - 1) + "u", ghost = std::to_string(kTileGhost) + "u", high = std::to_string(T - kTileGhost) + "u",
                      far = std::to_string(T - kTileGhost - 1) + "u";
    const std::string y = d2 ? "y % " + t : "y", z = d2 ? "2u" : "z % " + t;
    const std::uint64_t row = b.owned[0], layer = row * b.owned[1];
    const std::string sy1 = std::to_string(row), sz1 = std::to_string(layer), cells = std::to_string(static_cast<std::uint64_t>(T) * T * (d2 ? 1 : T)) + sfx;
    e.line("/* the tiles of the block */");
    e.line(std::string("typedef ") + (b.index64() ? "ulong8" : "uint8") + " tile_t;");
    e.line("static inline uint tile_side(const uint v) { return v < " + ghost + " ? 0u : (v < " + high + " ? 1u : 2u); }");
    e.line("static inline uint4 tile_cell(const uint x, const uint y, const uint z)");
    e.line("{");
    e.line("    const uint a = " + y + ", b = " + z + ", slot = " + (d2 ? "y" : "z") + " / " + t + ", side = tile_side(x) + 3u * tile_side(a) + 9u * tile_side(b);");
    const auto ends = [&](const std::string& lo, const std::string& hi) {
        const auto one = [&](const char* v, int bit) { return "(" + std::string(v) + " == " + lo + " ? " + std::to_string(1 << bit) + "u : 0u) | (" + v + " == " + hi + " ? " + std::to_string(2 << bit) + "u : 0u)"; };
        return one("x", 0) + " | " + one("a", 2) + (d2 ? "" : " | " + one("b", 4));
    };
    e.line("    const uint inner = " + ends(ghost, far) + ";");
    e.line("    const uint outer = " + ends("0u", last) + ";");
    e.line("    return (uint4)(x, y, z, (side == 13u ? inner : (outer | 64u | (outer != 0u ? 128u : 0u))) | side << 8 | slot << 13);");
    e.line("}");
    e.line("static inline index_t tile_shift(const uint4 c, " + std::string(kTable) + ", const int sx, const int sy, const int sz)");
    e.line("{");
    e.line("    const uint slot = c.w >> 13, s = tile_nb[slot * 27u + (uint)(13 + sx + 3 * sy + 9 * sz)];");
    e.line("    return s == 0xffffffffu ? (index_t)0 : ((index_t)s - (index_t)slot) * " + cells + " - (index_t)(long)(" + std::to_string(I) + " * (sx + " + sy1 + " * sy" + (d2 ? "" : " + " + sz1 + " * sz") + "));");
    e.line("}");
    const TileTable table = tile_table(b);
    const std::string i = std::to_string(I) + "u", rows = std::to_string(b.owned[1]) + "u";
    const auto cell = [&](const std::string& r) { return "tile_cell(x, " + (d2 ? r + ", 0u" : r + " % " + rows + ", " + r + " / " + rows) + ")"; };
    e.line("static inline uint4 tile_every_cell(const uint id) { const uint i = id < " + std::to_string(layer * b.owned[2]) + "u ? id : 0u, x = i % " + t + ", row = i / " + t + "; return " + cell("row") + "; }");
    e.line("static inline uint4 tile_launch_cell(const uint id, " + std::string(kTable) + ")");
    e.line("{");
    e.line("    const uint x = id % " + t + ", row = id / " + t + ", inner = tile_nb[" + std::to_string(table.inner) + "u];");
    e.line("    if (inner == 0u) return row < " + std::to_string(static_cast<std::uint64_t>(b.owned[1]) * b.owned[2]) + "u ? " + cell("row") + " : (uint4)0xffffffffu;");
    e.line("    uint4 c;");
    e.line("    if (row < inner) {");
    e.line("        c = tile_cell(x, " + (d2 ? "row / " + i + " * " + t + " + row % " + i + " + " + ghost + ", 0u);"
                                               : "row % " + i + " + " + ghost + ", row / " + std::to_string(I * I) + "u * " + t + " + (row / " + i + ") % " + i + " + " + ghost + ");"));
    e.line("    } else {");
    e.line("        if (row - inner >= tile_nb[" + std::to_string(table.inner + 1) + "u]) return (uint4)0xffffffffu;");
    e.line("        const uint r = tile_nb[" + std::to_string(table.rim) + "u + row - inner];");
    e.line("        c = " + cell("r") + ";");
    e.line("    }");
    e.line("    return (c.w & 64u) != 0u && tile_nb[(c.w >> 13) * 27u + ((c.w >> 8) & 31u)] != 0xffffffffu ? (uint4)0xffffffffu : c;");
    e.line("}");
    e.line("static inline tile_t tile_links_of(const uint4 c, " + std::string(kTable) + ")");
    e.line("{");
    e.line("    if ((c.w & 63u) == 0u) return (tile_t)(0u);");
    e.line("    const int sx = (int)((c.w >> 1) & 1u) - (int)(c.w & 1u), sy = (int)((c.w >> 3) & 1u) - (int)((c.w >> 2) & 1u), sz = (int)((c.w >> 5) & 1u) - (int)((c.w >> 4) & 1u);");
    e.line("    if ((c.w & 128u) != 0u) {");
    const std::string ny = std::to_string(b.owned[1]), nz = std::to_string(b.owned[2]);
    e.line("        const index_t x = (index_t)(long)(-sx * " + sy1 + "), y = (c.y == 0u || c.y == " + ny + "u - 1u) ? (index_t)(-(long)sy * " + std::to_string(layer) + "l) : (index_t)0, z = " +
           (d2 ? "(index_t)0" : "(c.z == 0u || c.z == " + nz + "u - 1u) ? (index_t)(-(long)sz * " + std::to_string(layer * b.owned[2]) + "l) : (index_t)0") + ";");
    e.line("        return (tile_t)(0u, x, y, x + y, z, x + z, y + z, x + y + z);");
    e.line("    }");
    e.line(std::string("    return (tile_t)(0u, tile_shift(c, tile_nb, sx, 0, 0), tile_shift(c, tile_nb, 0, sy, 0), tile_shift(c, tile_nb, sx, sy, 0), ") +
           (d2 ? "0u, 0u, 0u, 0u);" : "tile_shift(c, tile_nb, 0, 0, sz), tile_shift(c, tile_nb, sx, 0, sz), tile_shift(c, tile_nb, 0, sy, sz), tile_shift(c, tile_nb, sx, sy, sz));"));
    e.line("}");
    e.line("static inline index_t tile_value_at(const index_t n, const index_t at, " + std::string(kTable) + ", const uint4 c, const int dx, const int dy, const int dz)");
    e.line("{");
    e.line("    if ((c.w & 192u) != 64u) return at;");
    e.line("    const int sx = (int)tile_side((uint)((int)c.x + dx)) - 1, sy = (int)tile_side((uint)((int)(" + std::string(d2 ? "c.y % " + t : "c.y") + ") + dy)) - 1, sz = " +
           (d2 ? "0" : "(int)tile_side((uint)((int)(c.z % " + t + ") + dz)) - 1") + ";");
    e.line("    return at + tile_shift(c, tile_nb, sx, sy, sz);");
    e.line("}");
    e.line("");
}

std::string tile_neighbour(const BlockGeometry& b, int dx, int dy, int dz) {
    const int d[3] = {dx, dy, dz};
    const std::uint64_t stride[3] = {1, b.owned[0], static_cast<std::uint64_t>(b.owned[0]) * b.owned[1]};
    const std::string sfx = b.index64() ? "ul" : "u";
    std::string at = "n";
    std::vector<std::pair<int, std::string>> crossed;
    for (int a = 0; a < 3; ++a) {
        if (d[a] == 0) continue;
        at += std::string(d[a] > 0 ? " + " : " - ") + std::to_string(stride[a]) + sfx;
        crossed.push_back({1 << a, "(xyz.w & " + std::to_string((d[a] > 0 ? 2 : 1) << (2 * a)) + "u) != 0u"});
    }
    if (crossed.empty()) return "n";
    const auto pick = [&](const auto& self, std::size_t i, int m) -> std::string {
        if (i == crossed.size()) return m == 0 ? "(index_t)0" : "tl.s" + std::to_string(m);
        return "(" + crossed[i].second + " ? " + self(self, i + 1, m | crossed[i].first) + " : " + self(self, i + 1, m) + ")";
    };
    return "(" + at + " + " + pick(pick, 0, 0) + ")";
}

void link_tiles(ProgramSource& p) {
    std::string out;
    out.reserve(p.text.size() + p.text.size() / 32);
    const std::pair<std::string, std::string> rules[] = {{"const uint4 xyz,", "const uint4 xyz, const tile_t tl,"}, {"(n, xyz,", "(n, xyz, tl,"}, {"(m, xyz,", "(m, xyz, tl,"}};
    for (std::size_t i = 0; i < p.text.size();) {
        bool found = false;
        for (const auto& [from, to] : rules)
            if (p.text.compare(i, from.size(), from) == 0) {
                out += to;
                i += from.size();
                found = true;
                break;
            }
        if (!found) out += p.text[i++];
    }
    for (std::size_t at = 0; (at = out.find("uint4 xyz = (uint4)(0u, 0u, 0u, 0u);", at)) != std::string::npos; ++at) out.replace(at, 36, "uint4 xyz = (uint4)0u; tile_t tl = (tile_t)(0u);");
    for (std::size_t at = 0; (at = out.find("xyz = (uint4)(", at)) != std::string::npos; ++at) {
        const std::size_t end = out.find('\n', at);
        const std::string tail = ", 0u);", head = "const uint4 ";
        if (end == std::string::npos || end < at + tail.size() || out.compare(end - tail.size(), tail.size(), tail) != 0) throw Error(ErrorKind::Internal, "a cell whose coordinates have an unknown form");
        const bool declares = at >= head.size() && out.compare(at - head.size(), head.size(), head) == 0;
        out.replace(end - tail.size(), tail.size(), std::string("); ") + (declares ? "const tile_t " : "") + "tl = tile_links_of(xyz, tile_nb);");
        out.replace(at + 6, 7, "tile_cell");
    }
    for (KernelInfo& k : p.kernels) {
        const std::string head = "KERNEL void " + k.name + "(";
        const std::size_t at = out.find(head);
        if (at == std::string::npos) throw Error(ErrorKind::Internal, "no text of the kernel '" + k.name + "'");
        const std::size_t end = out.find("\n}\n", at);
        if (out.substr(at, end - at).find("tile_nb") == std::string::npos) continue;
        out.insert(at + head.size(), std::string(kTable) + ", ");
        k.args.insert(k.args.begin(), KernelArg{"tile_nb", ArgType::buffer_const, Elem::u32, {ArgSource::Kind::tile_links, "tile_nb", 0}});
    }
    p.text = std::move(out);
}

}
