#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "sim/refine/coupler_text.hpp"

namespace turbolbm::sim::refine {

namespace {

/* With the table of the level (model::TileTable), a population that a cell loads lies in the tile that holds the cell of the slot, if there is one; else the slot is a ghost cell of the tile that holds the other
   end of the link, if that one is a cell of a tile; else in the own tile. Without an entry this is slot_addr. The outermost layer is never loaded. */
std::string address_functions(char level, bool flat, bool scalar) {
    const std::string L(1, level), n = "NX_" + L, last = flat ? "y" : "z", tile = "(" + last + " / " + n + ")";
    const auto side = [&](const char* a) { return "link_side_" + L + "(" + a + ")"; };
    std::string s = "static inline int link_side_" + L + "(const int v) { return v < 2 ? -1 : (v < (int)" + n + " - 2 ? 0 : 1); }\n";
    s += "static inline uint link_tile_" + L + "(const GLOBAL uint* restrict links, const uint tile, const int sx, const int sy, const int sz) { return links[tile * 27u + (uint)(13 + sx + 3 * sy + 9 * sz)]; }\n";
    s += "static inline ulong link_cell_" + L + "(const uint to, const int x, const int y, const int z, const int sx, const int sy, const int sz) {\n    const int t = (int)" + n + ", i = t - 4;\n";
    s += flat ? "    return (ulong)(uint)(x - i * sx) + (ulong)" + n + " * ((ulong)(uint)(y - i * sy) + (ulong)" + n + " * (ulong)to);\n}\n"
              : "    return (ulong)(uint)(x - i * sx) + (ulong)" + n + " * ((ulong)(uint)(y - i * sy) + (ulong)" + n + " * ((ulong)(uint)(z - i * sz) + (ulong)" + n + " * (ulong)to));\n}\n";
    const std::string split = "    const uint tile = " + tile + ";\n    const int ax = (int)x, ay = (int)(y" + (flat ? " % " + n : "") + "), az = " + (flat ? "0" : "(int)(z % " + n + ")") + ";\n";
    const std::string sz = flat ? "0" : side("mz");
    const auto address = [&](const std::string& name, const std::string& g) {
        s += "static inline ulong " + name + "(const GLOBAL uint* restrict links, const uint x, const uint y, const uint z, const int k, const uint parity) {\n";
        s += "    const int slot = (parity == 0u) ? " + g + "SLOT_P0[k] : " + g + "SLOT_P1[k];\n    const int dir = (parity == 0u) ? " + g + "DIR_P0[k] : " + g + "DIR_P1[k];\n" + split;
        s += "    const int mx = ax + " + g + "CX[dir], my = ay + " + g + "CY[dir], mz = az + " + g + "CZ[dir];\n";
        s += "    int sx = " + side("mx") + ", sy = " + side("my") + ", sz = " + sz + ";\n    uint to = tile;\n    if ((sx | sy | sz) != 0) {\n        to = link_tile_" + L + "(links, tile, sx, sy, sz);\n";
        s += "        if (to == 0xffffffffu) {\n            const int ox = dir == 0 ? ax - " + g + "CX[k] : ax, oy = dir == 0 ? ay - " + g + "CY[k] : ay, oz = dir == 0 ? az - " + g + "CZ[k] : az;\n";
        s += "            sx = " + side("ox") + ";\n            sy = " + side("oy") + ";\n            sz = " + (flat ? "0" : side("oz")) + ";\n            to = link_tile_" + L + "(links, tile, sx, sy, sz);\n";
        s += "            if (to == 0xffffffffu) {\n                to = tile;\n                sx = 0;\n                sy = 0;\n                sz = 0;\n            }\n        }\n    }\n";
        s += "    return (ulong)slot * N_" + L + " + link_cell_" + L + "(to, mx, my, mz, sx, sy, sz);\n}\n";
    };
    address("link_addr_" + L, "");
    if (scalar) address("link_addr_g_" + L, "G_");
    s += "static inline ulong link_index_" + L + "(const GLOBAL uint* restrict links, const uint x, const uint y, const uint z) {\n" + split;
    s += "    const int sx = " + side("ax") + ", sy = " + side("ay") + ", sz = " + (flat ? "0" : side("az")) + ";\n    const uint to = link_tile_" + L + "(links, tile, sx, sy, sz);\n";
    s += "    return to == 0xffffffffu ? link_cell_" + L + "(tile, ax, ay, az, 0, 0, 0) : link_cell_" + L + "(to, ax, ay, az, sx, sy, sz);\n}\n";
    return s;
}

/* Replaces calls `name(<x>, <y>, <z>, NX_L, NY_L, NZ_L, N_L, ` by `to(links, <x>, <y>, <z>, ` in the kernel `kernel`. */
std::size_t redirect(std::string& s, const std::string& kernel, const std::string& name, char level, const std::string& to) {
    const std::string L(1, level), grid = "NX_" + L + ", NY_" + L + ", NZ_" + L + ", N_" + L + ", ", call = name + "(", links = L == "C" ? "links_c, " : "links_f, ";
    std::size_t at = s.find("KERNEL void " + kernel + "("), count = 0;
    if (at == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no kernel " + kernel);
    while ((at = s.find(call, at)) != std::string::npos && at < s.find("\n}\n", s.find("KERNEL void " + kernel + "("))) {
        const std::size_t end = s.find('\n', at), g = s.find(grid, at);
        if (g == std::string::npos || g > end) {   /* the grid of the other level */
            at += call.size();
            continue;
        }
        s.erase(g, grid.size());
        s.replace(at, call.size(), to + "(" + links);
        at += to.size();
        ++count;
    }
    return count;
}

void add_argument(std::string& s, const std::string& kernel, const std::string& name) {
    const std::size_t at = s.find("KERNEL void " + kernel + "(");
    s.insert(s.find(")\n{", at), ",\n    const GLOBAL uint* restrict " + name);
}

}

void link_coupler_text(std::string& s, const CouplerSpec& sp) {
    if (sp.tiles == 0 || (sp.whole && !sp.parent_tiles)) return;
    const bool scalar = sp.lat_g != nullptr, flat = sp.lat->dim == 2;
    std::string functions = (sp.whole ? "" : address_functions('F', flat, scalar)) + (sp.parent_tiles ? address_functions('C', flat, scalar) : "") + "\n";
    const std::string first = "KERNEL void refine_snap_coarse(";
    if (s.find(first) == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no first kernel");
    s.insert(s.find(first), functions);
    const auto need = [](std::size_t n) {
        if (n == 0) throw Error(ErrorKind::Internal, "refinement coupler: a kernel without the address of a population");
    };
    const auto both = [&](const char* kernel, char level) {
        need(redirect(s, kernel, "slot_addr", level, std::string("link_addr_") + level));
        if (scalar) need(redirect(s, kernel, "slot_addr_g", level, std::string("link_addr_g_") + level));
        add_argument(s, kernel, level == 'C' ? "links_c" : "links_f");
    };
    if (sp.parent_tiles) both("refine_snap_coarse", 'C');
    if (!sp.whole) both("refine_f2c", 'F');
    if (sp.parent_tiles) both("refine_f2c", 'C');
    if (sp.les_mode == LesMode::wale && !sp.whole) {
        const std::string from = flat ? "(ulong)x + (ulong)NX_F * ((ulong)(y + tile * TILE_T))" : "(ulong)x + (ulong)NX_F * ((ulong)y + (ulong)NY_F * (ulong)(z + tile * TILE_T))";
        const std::size_t at = s.find(from, s.find("KERNEL void refine_f2c("));
        need(at == std::string::npos ? 0 : 1);
        s.replace(at, from.size(), flat ? "link_index_F(links_f, x, y + tile * TILE_T, 0u)" : "link_index_F(links_f, x, y, z + tile * TILE_T)");
    }
}

namespace {

/* A copy of the function `name` as `to`, with `from` replaced by `with` in it. */
std::string variant(const std::string& s, const std::string& name, const std::string& to, const std::string& from, const std::string& with) {
    const std::size_t b = s.find("static inline ulong " + name + "("), e = b == std::string::npos ? b : s.find("\n}\n", b);
    if (e == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no function " + name);
    std::string f = s.substr(b, e + 3 - b);
    f.replace(f.find(name), name.size(), to);
    const std::size_t at = f.find(from);
    if (at == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: the function " + name + " has an unknown form");
    return f.replace(at, from.size(), with);
}

}

void brick_coupler_text(std::string& s, const CouplerSpec& sp) {
    std::string functions;
    for (const char level : {'C', 'F'}) {
        const std::array<std::uint32_t, 3>& brick = level == 'C' ? sp.brick_c : sp.brick_f;
        if (!model::has_bricks(brick)) continue;
        const std::string L(1, level), cell = "brick_cell_" + L, grid = "NX_" + L + ", NY_" + L + ", NZ_" + L + ", N_" + L;
        const std::array<std::uint32_t, 3>& shape = level == 'C' ? sp.shape_c : sp.shape_f;
        functions += model::brick_index_text(cell, shape, brick);
        for (const char* name : {"slot_addr", "slot_addr_g"}) {
            const bool g = std::string(name) == "slot_addr_g";
            if (g && sp.lat_g == nullptr) continue;
            const std::string to = std::string("brick_addr_") + (g ? "g_" : "") + L, call = std::string(name) + "(";
            functions += variant(s, name, to, "(ulong)mx + (ulong)nx * ((ulong)my + (ulong)ny * (ulong)mz)", "(ulong)" + cell + "(mx, my, mz)");
            for (std::size_t at = 0; (at = s.find(call, at)) != std::string::npos;) {
                const std::size_t n = s.find(", N", at);
                if (n < s.find('\n', at) && s.compare(n + 2, grid.size(), grid) == 0) s.replace(at, call.size(), to + "(");
                at += to.size();
            }
        }
        /* A field with one value per cell: (ulong)X + (ulong)NX_L * ((ulong)Y + (ulong)NY_L * (ulong)Z), where X, Y and Z have balanced brackets. */
        const std::string mid = " + (ulong)NX_" + L + " * ((ulong)", last = " + (ulong)NY_" + L + " * (ulong)", head = "(ulong)";
        for (std::size_t at = 0; (at = s.find(mid, at)) != std::string::npos;) {
            const auto unknown = [&] { throw Error(ErrorKind::Internal, "refinement coupler: an index of level " + L + " of an unknown form"); };
            std::size_t b = at, depth = 0;
            for (;; --b) {   /* back to the start of the sum */
                if (b == 0) unknown();
                const char c = s[b - 1];
                if (c == ')' || c == ']') ++depth;
                if (c == '(' || c == '[') {
                    if (depth == 0) break;
                    --depth;
                }
                if (depth == 0 && (c == '=' || c == ';')) break;
            }
            while (s[b] == ' ') ++b;
            const std::size_t y = at + mid.size(), z = s.find(last, y);
            if (s.compare(b, head.size(), head) != 0 || z == std::string::npos || z > s.find('\n', at)) unknown();
            std::size_t e = z + last.size();
            for (depth = 0; s[e] != ')' || depth != 0; ++e) {
                if (s[e] == '\n') unknown();
                if (s[e] == '(') ++depth;
                if (s[e] == ')') --depth;
            }
            const std::string call = "(ulong)" + cell + "(" + s.substr(b + head.size(), at - b - head.size()) + ", " + s.substr(y, z - y) + ", " + s.substr(z + last.size(), e - z - last.size()) + ")";
            s.replace(b, e + 1 - b, call);
            at = b;
        }
        if (s.find("NX_" + L + " *") != std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: a kernel takes level " + L + " for a plain grid");
    }
    if (functions.empty()) return;
    const std::string first = "KERNEL void refine_snap_coarse(";
    if (s.find(first) == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no first kernel");
    s.insert(s.find(first), functions + "\n");
}

}
