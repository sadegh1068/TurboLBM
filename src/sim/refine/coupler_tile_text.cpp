#include <algorithm>
#include <cstdint>
#include <string>

#include "base/error.hpp"
#include "sim/refine/coupler_text.hpp"
#include "sim/refine/tile_lists.hpp"

namespace turbolbm::sim::refine {

namespace {

/* Replaces `from`, which occurs once in the text. */
void replace_once(std::string& s, const std::string& from, const std::string& to) {
    const std::size_t at = s.find(from);
    if (at == std::string::npos || s.find(from, at + from.size()) != std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: the tile text does not find its place at '" + from + "'");
    s.replace(at, from.size(), to);
}

/* Appends `args` to the arguments of kernel `name`. */
void append_args(std::string& s, const std::string& name, const std::string& args) {
    const std::size_t at = s.find("KERNEL void " + name + "(");
    if (at == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no kernel " + name);
    s.insert(s.find(")\n{", at), args);
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    if (s.find(from) == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: the tile text does not find '" + from + "'");
    splice_inline(s, from, to);
}

/* Makes three kernels of refine_c2f. The ghost cells (refine_c2f; refine_c2f_nut with the WALE model, which also stores the eddy viscosity): every fluid one is written, so that none keeps a state that its step
   made with neighbours from beyond the end of the memory. The interior of a new tile (refine_fill, at the time of the parent): a wall cell becomes 0, so that a checkpoint does not depend on what the memory held.
   A cell without a parent value gets the mean of the fluid cells of its stencil, else rest. The eddy viscosity is one half of that of the parent: the same velocity gradient on cells half as wide. */
void derive_kernels(std::string& s, const CouplerSpec& sp) {
    const bool scalar = sp.lat_g != nullptr, wale = sp.les_mode == LesMode::wale;
    const std::string head = "KERNEL void refine_c2f(", end = "\n}\n";
    const std::size_t b = s.find(head), e = s.find(end, b) + end.size();
    const std::string first = s.substr(b, e - b);
    const auto named = [&](const std::string& name, bool nut) {
        std::string k = first;
        k.replace(0, head.size(), "KERNEL void " + name + "(");
        if (nut) {
            k.insert(k.size() - 2, "    nut_f[nf] = 0.5f * fmax(0.0f, nut_interp);\n");
            k.insert(k.find(")\n{"), ",\n    GLOBAL float* restrict nut_f");
        }
        return k;
    };
    /* `value`: the value of a cell of the snapshots a and b at place i. */
    const auto mean = [&](std::string& k, const auto& value) {
        replace_once(k, "            return;\n        }\n",
                     std::string("            for (int k = 0; k < REF_Q; ++k) f_interp[k] = 0.0f;\n") + (scalar ? "            for (int k = 0; k < G_Q; ++k) g_interp[k] = 0.0f;\n" : "") +
                         "            nut_interp = 0.0f;\n"
                         "            wsum = 0.0f;\n"
                         "            for (int s = 0; s < STENCIL_N; ++s) {\n"
                         "                const int sid = parent_stencil[pbase + (ulong)s];\n"
                         "                if (sid < 0 || valid0[sid] == 0u) continue;\n"
                         "                wsum += 1.0f;\n"
                         "                for (int k = 0; k < REF_Q; ++k) f_interp[k] += " + value("snap0", "snap1", "(ulong)k * N_SNAP + (ulong)sid") + ";\n" +
                         (scalar ? "                for (int k = 0; k < G_Q; ++k) g_interp[k] += " + value("gsnap0", "gsnap1", "(ulong)k * N_SNAP + (ulong)sid") + ";\n" : "") +
                         (wale ? "                nut_interp += " + value("nut0", "nut1", "sid") + ";\n" : "") +
                         "            }\n"
                         "            if (wsum == 0.0f) wsum = 1.0f;\n"
                         "        }\n");
    };
    const auto now = [](const char* a, const char*, const std::string& i) { return std::string(a) + "[" + i + "]"; };
    const auto blend = [](const char* a, const char* b2, const std::string& i) { return std::string("(w1_t == 0.0f) ? ") + a + "[" + i + "] : (w0_t * " + a + "[" + i + "] + w1_t * " + b2 + "[" + i + "])"; };
    std::string fill = named("refine_fill", wale);
    replace_once(fill, "    if ((fword & KIND_MASK_F) != KIND_FLUID_F) return;\n",
                 std::string("    if ((fword & KIND_MASK_F) != KIND_FLUID_F) {\n"
                             "        for (int k = 0; k < REF_Q; ++k) pop_f_st(pop_f, slot_addr(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_f), 0.0f);\n") +
                     (scalar ? "        for (int k = 0; k < G_Q; ++k) g_f_st(g_f, slot_addr_g(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_g_f), 0.0f);\n" : "") + (wale ? "        nut_f[nf] = 0.0f;\n" : "") +
                     "        return;\n    }\n");
    mean(fill, now);
    std::string ghosts = named("refine_c2f", false);
    mean(ghosts, blend);
    std::string kernels = ghosts + "\n" + fill;
    if (wale) {
        std::string nut = named("refine_c2f_nut", true);
        mean(nut, blend);
        kernels += "\n" + nut;
    }
    s.replace(b, e - b, kernels);
}

/* refine_fill. A work item is one child, and a work group holds FILL_PARENTS parent cells: its items load every stencil once into local memory, and each child then sums from there with the weights and
   in the order of the kernel of a fixed patch. ghost_cells has per tile the slot, and the stencils follow from the box of (B + 2)^dim parent cells per tile that the snapshot holds. */
void group_children(std::string& s, int dim, bool wale, bool whole) {
    const std::string name = "refine_fill";
    const std::size_t b = s.find("KERNEL void " + name + "("), e = s.find("\n}\n", b);
    if (b == std::string::npos || e == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no kernel " + name);
    std::string k = s.substr(b, e - b);
    const bool d3 = dim == 3;
    std::string head = R"(    __local float lf[FILL_PARENTS * STENCIL_N * REF_Q];
    __local int ids[FILL_PARENTS * STENCIL_N];
    __local uchar later[FILL_PARENTS * STENCIL_N];
)";
    if (wale) head += "    __local float ln[FILL_PARENTS * STENCIL_N];\n";
    head += R"(    const uint parent = (uint)get_global_id(0) / CHILDREN, child = (uint)get_global_id(0) % CHILDREN;
    const uint lbase = ((uint)get_local_id(0) / CHILDREN) * STENCIL_N, vbase = lbase * REF_Q;
    const bool on = parent < ghost_count;
    const float b0 = 1.0f - alpha_t, b1 = alpha_t;
)";
    head += "    (void)group_cells;\n    const uint tile = parent / TILE_PARENTS, cell = parent % TILE_PARENTS;\n    const uint px = cell % TILE_B, py = (cell / TILE_B) % TILE_B, pz = cell / (TILE_B * TILE_B);\n";
    head += "    if (on) {\n        for (uint i = child; i < STENCIL_N; i += CHILDREN) {\n";
    head += std::string("            const int id = (int)(tile * TILE_BOX + px + i % 3u + TILE_F * (py + (i / 3u) % 3u") + (d3 ? " + TILE_F * (pz + i / 9u)" : "") + "));\n";
    head += R"(            const bool valid = id >= 0 && valid0[id] != 0u;
            ids[lbase + i] = valid ? id : -1;
            later[lbase + i] = (valid && valid1[id] != 0u) ? (uchar)1u : (uchar)0u;
)";
    if (wale) head += "            ln[lbase + i] = !valid ? 0.0f : (b1 == 0.0f) ? nut0[id] : (b0 * nut0[id] + b1 * nut1[id]);\n";
    head += R"(        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (on) {
        for (uint i = child; i < STENCIL_N * REF_Q; i += CHILDREN) {
            const int id = ids[lbase + i % STENCIL_N];
            const ulong off = (ulong)(i / STENCIL_N) * N_SNAP + (ulong)(uint)id;
            lf[vbase + i] = id < 0 ? 0.0f : (b1 == 0.0f) ? snap0[off] : (b0 * snap0[off] + b1 * snap1[off]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!on) return;
)";
    if (whole) head += "    const uint4 first = ghost_cells[tile];\n    const uint xf = first.x + 2u * px + (child & 1u), yf = first.y + 2u * py + ((child >> 1) & 1u), zf = first.z + 2u * pz + (child >> 2);\n";
    else head += "    const uint shift = ghost_cells[tile].x * TILE_T;\n    const uint xf = PAD_LO_X + 2u * px + (child & 1u), yf = PAD_LO_Y + 2u * py + ((child >> 1) & 1u)";
    if (!whole) head += d3 ? ", zf = PAD_LO_Z + 2u * pz + (child >> 2) + shift;\n" : " + shift, zf = 0u;\n";
    replace_once(k, "const GLOBAL int* restrict parent_stencil", "const GLOBAL int* restrict group_cells");
    replace_once(k, R"(    const uint gid = (uint)get_global_id(0);
    if (gid >= ghost_count) return;
    const uint4 g = ghost_cells[gid];
    const uint xf = g.x, yf = g.y, zf = g.z;
    const ulong pbase = (ulong)g.w * (ulong)STENCIL_N;
)", head);
    replace_all(k, "parent_stencil[pbase + (ulong)", "ids[lbase + (uint)");
    for (const char* id : {"id_c ", "id_xm", "id_xp", "id_ym", "id_yp", "id_zm", "id_zp"}) {
        const std::string n = id, bare = n.substr(0, n.find(' '));
        if (!d3 && n[3] == 'z') continue;
        replace_once(k, "(" + n + " >= 0 && valid0[" + bare + "]" + (n == bare ? "" : " ") + " != 0u)", "(" + bare + " >= 0)");
    }
    replace_all(k, "if (sid < 0 || valid0[sid] == 0u) continue;", "if (sid < 0) continue;");
    replace_once(k, "valid1[sid] == 0u", "later[lbase + (uint)sidx] == 0u");
    replace_once(k, "w * snap0[(ulong)k * N_SNAP + (ulong)sid]", "w * lf[vbase + (uint)(k * STENCIL_N + sidx)]");
    replace_once(k, "f_interp[k] += w * (w0_t * snap0[off] + w1_t * snap1[off]);", "f_interp[k] += w * lf[vbase + (uint)(k * STENCIL_N + sidx)];");
    if (wale) {
        replace_once(k, "nut_interp += w * nut0[sid];", "nut_interp += w * ln[lbase + (uint)sidx];");
        replace_once(k, "nut_interp += w * (w0_t * nut0[sid] + w1_t * nut1[sid]);", "nut_interp += w * ln[lbase + (uint)sidx];");
    }
    s.replace(b, e - b, k);
}

/* The sums of all children of a parent cell over its stencil, for one quantity whose first stencil cell is at `from`. Only where every cell of the stencil is fluid at both ends of the step: the weights of
   lagrange3_weights at a quarter of a cell are then constants, their products are exact in float, and their sum is 1. Each sum has the operations of the loop over the stencil in its order. */
std::string child_sums_text(bool d3) {
    constexpr double w[2][3] = {{0.15625, 0.9375, -0.09375}, {-0.09375, 0.9375, 0.15625}};   /* of the lower and of the upper child */
    const int children = d3 ? 8 : 4;
    std::string t = "static inline void child_sums(const __local float* from, const uint row, const uint layer, __local float* to, const uint next) {\n    float ";
    for (int c = 0; c < children; ++c) t += "s" + std::to_string(c) + " = 0.0f" + (c + 1 < children ? ", " : ";\n");
    for (int i = 0; i < (d3 ? 27 : 9); ++i) {
        const int dx = i % 3, dy = i / 3 % 3, dz = i / 9;
        t += "    {\n        const float v = from[" + std::to_string(dx) + "u + " + std::to_string(dy) + "u * row + " + std::to_string(dz) + "u * layer];\n";
        for (int c = 0; c < children; ++c)
            t += "        s" + std::to_string(c) + " = FMA(" + fmt_f(w[c & 1][dx] * w[c >> 1 & 1][dy] * (d3 ? w[c >> 2][dz] : 1.0)) + ", v, s" + std::to_string(c) + ");\n";
        t += "    }\n";
    }
    for (int c = 0; c < children; ++c) t += "    to[" + std::to_string(c) + "u * next] = s" + std::to_string(c) + ";\n";
    return t + "}\n\n";
}

/* The quantities that the items of a parent cell sum for all its children: f, g and the eddy viscosity; 0 where their sums do not fit into the 32 KiB of local memory that every device has. */
int shared_sums(int dim, bool wale, int q, int qg) {
    const std::uint32_t n = static_cast<std::uint32_t>(q + qg + (wale ? 1 : 0)), children = dim == 3 ? 8 : 4;
    const StencilGroup g = StencilGroup::of(dim);
    return 4 * n * (g.cells + g.parents * children) + g.cells + 4 * g.parents <= 32768 ? static_cast<int>(n) : 0;
}

/* refine_c2f and refine_c2f_nut. The parent cells of a work group lie side by side (TileTables::group_ghosts), so most of their stencils are the same cells. The group loads the boxes of snapshot cells
   that hold all its stencils once, blended in time, into local memory, and each child then sums from there with the weights and in the order of the kernel of a fixed patch.
   `sums` not 0: the items of a parent cell with only fluid cells in its stencil divide the quantities among them, and each sums its quantities for all children (child_sums). */
void share_stencils(std::string& s, const std::string& name, int dim, bool wale, bool scalar, bool whole, int sums) {
    const std::size_t b = s.find("KERNEL void " + name + "("), e = s.find("\n}\n", b);
    if (b == std::string::npos || e == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no kernel " + name);
    std::string k = s.substr(b, e - b);
    const bool d3 = dim == 3;
    append_args(k, name, ",\n    const uint inner_only");
    std::string head = R"(    __local float lf[GROUP_CELLS * REF_Q];
    __local uchar state[GROUP_CELLS];
)";
    if (wale) head += "    __local float ln[GROUP_CELLS];\n";
    if (scalar) head += "    __local float lg[GROUP_CELLS * G_Q];\n";
    const std::string rows = std::to_string(sums) + "u";
    if (sums != 0) head += "    __local float sums[GROUP_PARENTS * CHILDREN * " + rows + "];\n    __local uint other[GROUP_PARENTS];\n";
    head += R"(    const uint item = (uint)get_local_id(0), entry = (uint)get_global_id(0) / CHILDREN, child = (uint)get_global_id(0) % CHILDREN;
    const ulong gbase = (ulong)get_group_id(0) * (ulong)GROUP_CELLS;
    const float b0 = 1.0f - alpha_t, b1 = alpha_t;
    if (entry < ghost_count) {
)";
    if (sums != 0) head += "        if (child == 0u) other[item / CHILDREN] = 0u;\n";
    head += R"(        for (uint c = item; c < GROUP_CELLS; c += GROUP_PARENTS * CHILDREN) {
            const int id = group_cells[gbase + (ulong)c];
            state[c] = id < 0 ? (uchar)0u : (uchar)((valid0[id] != 0u ? 1u : 0u) | (valid1[id] != 0u ? 2u : 0u));
)";
    if (wale) head += "            ln[c] = id < 0 ? 0.0f : (b1 == 0.0f) ? nut0[id] : (b0 * nut0[id] + b1 * nut1[id]);\n";
    const auto load = [&](const char* to, const char* q, const std::string& from) {
        head += std::string("        for (uint i = item; i < GROUP_CELLS * ") + q + "; i += GROUP_PARENTS * CHILDREN) {\n            const int id = group_cells[gbase + (ulong)(i % GROUP_CELLS)];\n"
                "            const ulong off = (ulong)(i / GROUP_CELLS) * N_SNAP + (ulong)(uint)id;\n            " + to + "[i] = id < 0 ? 0.0f : (b1 == 0.0f) ? " + from + "0[off] : (b0 * " + from + "0[off] + b1 * " + from + "1[off]);\n        }\n";
    };
    head += "        }\n";
    load("lf", "REF_Q", "snap");
    if (scalar) load("lg", "G_Q", "gsnap");
    head += R"(    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (entry >= ghost_count) return;
    const uint4 g = ghost_cells[entry];
    const uint corner = g.w & 0xffu, row = (g.w >> 8) & 0xffu, layer = (g.w >> 16) & 0xffu;
)";
    if (sums != 0) {
        const std::string q = std::string("q < REF_Q ? lf + q * GROUP_CELLS : ") + (scalar && wale ? "q < REF_Q + G_Q ? lg + (q - REF_Q) * GROUP_CELLS : ln" : scalar ? "lg + (q - REF_Q) * GROUP_CELLS" : "ln");
        head += R"(    if (g.w != 0u) {
        uint bad = 0u;
        for (uint i = child; i < STENCIL_N; i += CHILDREN) bad |= state[GROUP_CELL(i)] != (uchar)3u ? 1u : 0u;
        if (bad != 0u) atomic_or(&other[item / CHILDREN], 1u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool plain = other[item / CHILDREN] == 0u;
    if (plain && g.w != 0u) {
        for (uint q = child; q < )" + rows + "; q += CHILDREN) child_sums((" + (scalar || wale ? q : std::string("lf + q * GROUP_CELLS")) + ") + corner, row, layer, sums + (item - child) * " + rows + " + q, " + rows + R"();
    }
    barrier(CLK_LOCAL_MEM_FENCE);
)";
    }
    head += R"(    if (g.w == 0u) return;
    const uint xf = g.x + (child & 1u), yf = g.y + ((child >> 1) & 1u), zf = g.z + (child >> 2);
)";
    const std::string last = d3 ? "zf" : "yf";
    if (whole)
        head += "    const uint sides = g.w >> 24;\n    if (inner_only != 0u && ((sides & 3u) == 1u + (child & 1u) || ((sides >> 2) & 3u) == 1u + ((child >> 1) & 1u) || ((sides >> 4) & 3u) == 1u + (child >> 2))) return;\n";
    else head += "    if (inner_only != 0u && (xf == 0u || xf == TILE_T - 1u || " + last + " % TILE_T == 0u || " + last + " % TILE_T == TILE_T - 1u" + (d3 ? " || yf == 0u || yf == TILE_T - 1u" : "") + ")) return;\n";
    /* At a side of the tile in x the cells are a small part of every row. A store to a part of a memory sector that is not in the cache is slow on a GPU, a load is not (1.7 and 0.15 ms for the same cells), so
       these cells read their old values first, and store what differs in a bit. */
    head += std::string("    const bool strip = ") + (whole ? "(sides & 3u) != 0u" : "xf < 2u || xf >= TILE_T - 2u") + ";\n    float old[REF_Q];\n    if (strip) {\n        for (int k = 0; k < REF_Q; ++k) old[k] = pop_f_ld(pop_f, slot_addr(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_f));\n    }\n";
    if (scalar) head += "    float old_g[G_Q];\n    if (strip) {\n        for (int k = 0; k < G_Q; ++k) old_g[k] = g_f_ld(g_f, slot_addr_g(xf, yf, zf, NX_F, NY_F, NZ_F, N_F, k, parity_g_f));\n    }\n";
    replace_once(k, "        pop_f_st(pop_f, a, f_out);", "        if (!strip || as_uint(old[k]) != as_uint(f_out)) pop_f_st(pop_f, a, f_out);");
    if (scalar) replace_once(k, "            g_f_st(g_f, ", "            if (!strip || as_uint(old_g[k]) != as_uint(g_out)) g_f_st(g_f, ");
    replace_once(k, "const GLOBAL int* restrict parent_stencil", "const GLOBAL int* restrict group_cells");
    replace_once(k, R"(    const uint gid = (uint)get_global_id(0);
    if (gid >= ghost_count) return;
    const uint4 g = ghost_cells[gid];
    const uint xf = g.x, yf = g.y, zf = g.z;
    const ulong pbase = (ulong)g.w * (ulong)STENCIL_N;
)", head);
    replace_once(k, R"(                const int sid = parent_stencil[pbase + (ulong)sidx];
                if (sid < 0 || valid0[sid] == 0u) continue;
                if (w1_t > 0.0f && valid1[sid] == 0u) continue;
)", R"(                const uint cell = GROUP_CELL(sidx);
                if ((state[cell] & 1u) == 0u) continue;
                if (w1_t > 0.0f && (state[cell] & 2u) == 0u) continue;
)");
    for (const char* id : {"id_c ", "id_xm", "id_xp", "id_ym", "id_yp", "id_zm", "id_zp"}) {
        const std::string n = id, bare = n.substr(0, n.find(' '));
        if (!d3 && n[3] == 'z') continue;
        replace_once(k, "(" + n + " >= 0 && valid0[" + bare + "]" + (n == bare ? "" : " ") + " != 0u)", "((state[" + bare + "] & 1u) != 0u)");
        const std::string at = "s" + bare.substr(2);
        replace_once(k, "const int " + n + " = parent_stencil[pbase + (ulong)" + at + "];", "const uint " + n + " = GROUP_CELL(" + at + ");");
    }
    /* A cell without a value of its own is rare, so it reads the snapshot itself. */
    replace_all(k, "(ulong)k * N_SNAP + (ulong)id_c;", "(ulong)k * N_SNAP + (ulong)(uint)group_cells[gbase + (ulong)id_c];");
    if (wale) replace_once(k, "nut_interp = (w1_t == 0.0f) ? nut0[id_c] : (w0_t * nut0[id_c] + w1_t * nut1[id_c]);", "nut_interp = ln[id_c];");
    replace_once(k, "const int sid = parent_stencil[pbase + (ulong)s];", "const uint cell = GROUP_CELL(s);\n                const int sid = group_cells[gbase + (ulong)cell];");
    replace_once(k, "if (sid < 0 || valid0[sid] == 0u) continue;", "if ((state[cell] & 1u) == 0u) continue;");
    replace_all(k, "                        const ulong off = (ulong)k * N_SNAP + (ulong)sid;\n", "");
    replace_once(k, "w * snap0[(ulong)k * N_SNAP + (ulong)sid]", "w * lf[(uint)k * GROUP_CELLS + cell]");
    replace_once(k, "f_interp[k] += w * (w0_t * snap0[off] + w1_t * snap1[off]);", "f_interp[k] += w * lf[(uint)k * GROUP_CELLS + cell];");
    if (wale) {
        replace_once(k, "nut_interp += w * nut0[sid];", "nut_interp += w * ln[cell];");
        replace_once(k, "nut_interp += w * (w0_t * nut0[sid] + w1_t * nut1[sid]);", "nut_interp += w * ln[cell];");
    }
    if (scalar) {
        replace_once(k, "w * gsnap0[(ulong)k * N_SNAP + (ulong)sid]", "w * lg[(uint)k * GROUP_CELLS + cell]");
        replace_once(k, "g_interp[k] += w * (w0_t * gsnap0[off] + w1_t * gsnap1[off]);", "g_interp[k] += w * lg[(uint)k * GROUP_CELLS + cell];");
    }
    if (sums != 0) {
        const std::string mine = "sums[item * " + rows + " + ", loop = "    for (int dz = kz_lo; dz < kz_hi; ++dz) {\n", end = "\n    float sum_f = 0.0f, jx = 0.0f";
        replace_once(k, loop, "    if (plain) {\n        wsum = 1.0f;\n        for (int k = 0; k < REF_Q; ++k) f_interp[k] = " + mine + "(uint)k];\n" + (scalar ? "        for (int k = 0; k < G_Q; ++k) g_interp[k] = " + mine + "(uint)(REF_Q + k)];\n" : "") +
                                  (wale ? "        nut_interp = " + mine + std::to_string(sums - 1) + "u];\n" : "") + "    } else {\n" + loop);
        replace_once(k, end, "    }\n" + end);
    }
    s.replace(b, e - b, k);
}

/* refine_f2c. A work group restricts one block of covered cells (RestrictionBlock) and reads every fine cell under it and around it once: first the cell types, then the populations in parts of a few
   directions, into local memory. Each work item sums for its covered cell from there with the weights and in the order of the kernel of a fixed patch. */
void share_fine_cells(std::string& s, int dim, bool wale, int q, int qg, bool whole) {
    const bool scalar = qg != 0;
    const std::size_t b = s.find("KERNEL void refine_f2c("), from = s.find("{\n", b), to = s.find("    const float inv_w = 1.0f / wsum;\n", from);
    if (b == std::string::npos || from == std::string::npos || to == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: no kernel refine_f2c");
    const bool d3 = dim == 3;
    std::string t = "{\n    __local float lf[BOX_CELLS * BLOCK_WORKERS];\n    __local float sums[BLOCK_CELLS * " + std::to_string(q + qg) + "];\n"
                    R"(    __local uint pos[BOX_CELLS];
    __local uchar fluid[BOX_CELLS];
)";
    if (wale) t += "    __local float ln[BOX_CELLS];\n";
    t += R"(    const uint group = (uint)get_group_id(0), item = (uint)get_local_id(0), me = item % BLOCK_CELLS, worker = item / BLOCK_CELLS;
    if (group >= item_count) return;
    uint tile, bx, by, bz, thin = REF_DIM - 1, mask = 0xffffffffu;
    if (listed != 0u) {
        const uint2 block = items[group];
        const uint total = TILE_B * TILE_B * TILE_BZ, cell = (block.x & 0x3fffffffu) % total;
        tile = (block.x & 0x3fffffffu) / total;
        thin = block.x >> 30;
        mask = block.y;
        bx = cell % TILE_B;
        by = (cell / TILE_B) % TILE_B;
        bz = cell / (TILE_B * TILE_B);
    } else {
        const uint in_row = (TILE_B + BLOCK_LONG - 1u) / BLOCK_LONG, n = group % TILE_BLOCKS;
        tile = group / TILE_BLOCKS;
        bx = n % in_row * BLOCK_LONG;
)";
    t += d3 ? "        by = n / in_row % in_row * BLOCK_LONG;\n        bz = n / (in_row * in_row) * 2u;\n" : "        by = n / in_row * 2u;\n        bz = 0u;\n";
    t += "    }\n";
    if (whole) t += "    const uint fid = tile_origin[tile].w, tx = NX_F / (2u * TILE_B), ty = NY_F / (2u * TILE_B);\n    const uint4 first = 2u * TILE_B * (uint4)(fid % tx, (fid / tx) % ty, fid / (tx * ty), 0u);\n";
    t += "    const uint nx = thin == 0u ? 2u : BLOCK_LONG, ny = thin == 1u ? 2u : BLOCK_LONG;\n    const uint ex = 2u * nx + 2u, ey = 2u * ny + 2u;\n";
    t += R"(    for (uint c = item; c < BOX_CELLS; c += BLOCK_CELLS * BLOCK_WORKERS) {
        const uint row = thin == 0u ? c / 6u : c / (2u * BLOCK_LONG + 2u);
        const uint x = PAD_LO_X + 2u * bx - 1u + (c - row * ex);
)";
    t += d3 ? "        const uint sheet = thin == 1u ? row / 6u : row / (2u * BLOCK_LONG + 2u);\n        const uint y = PAD_LO_Y + 2u * by - 1u + (row - sheet * ey), z = PAD_LO_Z + 2u * bz - 1u + sheet;\n"
            : "        const uint y = PAD_LO_Y + 2u * by - 1u + row, z = 0u;\n";
    t += std::string("        const bool inside = x < TILE_T - 1u && y < TILE_T - 1u") + (d3 ? " && z < TILE_T - 1u" : "") + ";\n        pos[c] = inside ? " + (d3 ? "(x | y << 10 | z << 20)" : "(x | y << 16)") + " : 0u;\n        fluid[c] = (uchar)0u;\n        if (!inside) continue;\n";
    const std::string cell = whole ? (d3 ? "const uint x = fine_at(first.x, p & 1023u, NX_F), y = fine_at(first.y, (p >> 10) & 1023u, NY_F), z = fine_at(first.z, p >> 20, NZ_F);"
                                         : "const uint x = fine_at(first.x, p & 65535u, NX_F), y = fine_at(first.y, p >> 16, NY_F), z = 0u;")
                             : d3 ? "const uint x = p & 1023u, y = (p >> 10) & 1023u, z = (p >> 20) + tile * TILE_T;" : "const uint x = p & 65535u, y = (p >> 16) + tile * TILE_T, z = 0u;";
    if (whole) {
        t += std::string("        const uint gx = fine_at(first.x, x, NX_F), gy = fine_at(first.y, y, NY_F), gz = ") + (d3 ? "fine_at(first.z, z, NZ_F)" : "0u") + ";\n        fluid[c] = (uchar)fine_cell_fluid(ct_f, (int)gx, (int)gy, (int)gz);\n";
        if (wale) t += "        ln[c] = fmax(0.0f, nut_f[(ulong)gx + (ulong)NX_F * ((ulong)gy + (ulong)NY_F * (ulong)gz)]);\n";
    } else {
        t += "        fluid[c] = (uchar)fine_cell_fluid(ct_f, (int)x, (int)" + std::string(d3 ? "y, (int)(z + tile * TILE_T));\n" : "(y + tile * TILE_T), 0);\n");
        if (wale) t += "        const ulong nf_cell = (ulong)x + (ulong)NX_F * ((ulong)" + std::string(d3 ? "y + (ulong)NY_F * (ulong)(z + tile * TILE_T));\n" : "(y + tile * TILE_T));\n") + "        ln[c] = fmax(0.0f, nut_f[nf_cell]);\n";
    }
    t += "    }\n    barrier(CLK_LOCAL_MEM_FENCE);\n";
    t += R"(
    const uint li = me % nx, lj = me / nx % ny, lk = me / (nx * ny);
    const uint cx = (uint)LO_X + bx + li, cy = (uint)LO_Y + by + lj, cz = (uint)LO_Z + bz + lk;
    bool on = ((mask >> me) & 1u) != 0u && bx + li < TILE_B && by + lj < TILE_B && bz + lk < TILE_BZ;
    if (on) {
        const ulong nc = (ulong)cx + (ulong)NX_C * ((ulong)cy + (ulong)NY_C * (ulong)cz);
        on = ((uint)ct_c_ld(ct_c, nc) & KIND_MASK_C) == KIND_FLUID_C;
    }
)";
    t += d3 ? "    const uint at = 2u * (li + ex * (lj + ey * lk)), layer = ex * ey;\n#define BOX_AT(dx, dy, dz) (at + (uint)(dx) + ex * (uint)(dy) + layer * (uint)(dz))\n"
            : "    const uint at = 2u * (li + ex * lj);\n#define BOX_AT(dx, dy, dz) (at + (uint)(dx) + ex * (uint)(dy))\n";
    t += R"(#define BOX_BOTH(ax, ay, az, bx_, by_, bz_) ((int)fluid[BOX_AT(ax, ay, az)] & (int)fluid[BOX_AT(bx_, by_, bz_)])
    float wx[4], wy[4], wz[4];
)";
    const std::string lo = d3 ? "0" : "1", hi = d3 ? "4" : "2", mean_hi = d3 ? "3" : "2";
    const auto weighted = [&](const std::string& ind, const std::string& body) {
        return ind + "for (int dz = " + lo + "; dz < " + hi + "; ++dz) {\n" + ind + "    const float w_z = wz[dz];\n" + ind + "    if (w_z == 0.0f) continue;\n" + ind + "    for (int dy = 0; dy < 4; ++dy) {\n" + ind +
               "        const float w_yz = w_z * wy[dy];\n" + ind + "        if (w_yz == 0.0f) continue;\n" + ind + "        for (int dx = 0; dx < 4; ++dx) {\n" + ind + "            const float w = w_yz * wx[dx];\n" + ind +
               "            const uint c = BOX_AT(dx, dy, dz);\n" + ind + "            if (w == 0.0f || fluid[c] == 0u) continue;\n" + body + ind + "        }\n" + ind + "    }\n" + ind + "}\n";
    };
    const auto mean = [&](const std::string& ind, const std::string& body) {
        return ind + "for (int dz = 1; dz < " + mean_hi + "; ++dz)\n" + ind + "    for (int dy = 1; dy < 3; ++dy)\n" + ind + "        for (int dx = 1; dx < 3; ++dx) {\n" + ind + "            const uint c = BOX_AT(dx, dy, dz);\n" + ind +
               "            if (fluid[c] == 0u) continue;\n" + body + ind + "        }\n";
    };
    t += R"(    float nut_avg = 0.0f, wsum = 0.0f;
    ulong use = 0ul;
    bool plain = false;
    if (on) {
        restrict4_weights(BOX_BOTH(0, 1, 1, 0, 2, 1), BOX_BOTH(1, 1, 1, 1, 2, 1), BOX_BOTH(2, 1, 1, 2, 2, 1), BOX_BOTH(3, 1, 1, 3, 2, 1), wx);
        restrict4_weights(BOX_BOTH(1, 0, 1, 2, 0, 1), BOX_BOTH(1, 1, 1, 2, 1, 1), BOX_BOTH(1, 2, 1, 2, 2, 1), BOX_BOTH(1, 3, 1, 2, 3, 1), wy);
)";
    t += d3 ? "        restrict4_weights(BOX_BOTH(1, 1, 0, 2, 2, 0), BOX_BOTH(1, 1, 1, 2, 2, 1), BOX_BOTH(1, 1, 2, 2, 2, 2), BOX_BOTH(1, 1, 3, 2, 2, 3), wz);\n" : "        wz[0] = 0.0f; wz[1] = 1.0f; wz[2] = 0.0f; wz[3] = 0.0f;\n";
    t += weighted("        ", std::string("                    wsum += w;\n                    use |= 1ul << (16 * dz + 4 * dy + dx);\n") + (wale ? "                    nut_avg += w * ln[c];\n" : ""));
    t += "        plain = fabs(wsum) < 1.0e-4f;\n        if (plain) {\n            uint n_fluid = 0u;\n            nut_avg = 0.0f;\n            use = 0ul;\n" +
         mean("            ", std::string("                        ++n_fluid;\n                        use |= 1ul << (16 * dz + 4 * dy + dx);\n") + (wale ? "                        nut_avg += ln[c];\n" : "")) + "            on = n_fluid != 0u;\n            wsum = (float)n_fluid;\n        }\n    }\n    const bool open = !plain && use == " + std::string(d3 ? "0xfffffffffffffffful" : "0xffff0000ul") + ";\n";
    const auto parts = [&](int n, int place, const char* pop, const char* addr, const char* parity) {
        const int workers = static_cast<int>(RestrictionBlock::kWorkers);
        for (int first = 0; first < n; first += workers) {
            const int count = std::min(workers, n - first);
            t += "    for (uint c = item; c < BOX_CELLS; c += BLOCK_CELLS * BLOCK_WORKERS) {\n        const uint p = pos[c];\n        if (p == 0u) continue;\n        " + cell + "\n";
            for (int j = 0; j < count; ++j)
                t += "        {\n            const int k = " + std::to_string(first + j) + ";\n            const ulong a = " + addr + "(x, y, z, NX_F, NY_F, NZ_F, N_F, k, " + parity + ");\n            lf[" + std::to_string(j) + "u * BOX_CELLS + c] = " + pop + "_ld(" + pop + ", a);\n        }\n";
            t += "    }\n    barrier(CLK_LOCAL_MEM_FENCE);\n    if (on && worker < " + std::to_string(count) + "u) sums[(worker + " + std::to_string(place + first) + "u) * BLOCK_CELLS + me] = " +
                 "open ? box_sum_open(lf + worker * BOX_CELLS + at, ex, " + (d3 ? "layer" : "0u") + ") : box_sum(lf + worker * BOX_CELLS + at, ex, " + (d3 ? "layer" : "0u") + ", use, plain, wx, wy, wz);\n    barrier(CLK_LOCAL_MEM_FENCE);   \n";
        }
    };
    parts(q, 0, "pop_f", "slot_addr", "parity_f");
    if (scalar) parts(qg, q, "g_f", "slot_addr_g", "parity_g_f");
    t += "    if (!on || worker != 0u) return;\n    float f_avg[REF_Q];\n    for (int k = 0; k < REF_Q; ++k) f_avg[k] = sums[(uint)k * BLOCK_CELLS + me];\n";
    if (scalar) t += "    float g_avg[G_Q];\n    for (int k = 0; k < G_Q; ++k) g_avg[k] = sums[(uint)(k + REF_Q) * BLOCK_CELLS + me];\n";
    t += "\n";
    s.replace(from, to - from, t);
    std::string sum = "static inline float box_sum(const __local float* from, const uint ex, const uint layer, const ulong use, const bool plain, const float* wx, const float* wy, const float* wz) {\n"
                      "    const float w0 = wx[0], w1 = wx[1], w2 = wx[2], w3 = wx[3];\n    float sum = 0.0f;\n"
                      "    for (int dz = " + lo + "; dz < " + hi + "; ++dz) {\n        const float w_z = wz[dz];\n        for (int dy = 0; dy < 4; ++dy) {\n            const float w_yz = w_z * wy[dy];\n"
                      "            const uint used = (uint)(use >> (16 * dz + 4 * dy)) & 15u, c = ex * (uint)dy + layer * (uint)dz;\n";
    for (const char* d : {"0", "1", "2", "3"}) sum += std::string("            if ((used & (1u << ") + d + ")) != 0u) sum += plain ? from[c + " + d + "u] : w_yz * w" + d + " * from[c + " + d + "u];\n";
    sum += "        }\n    }\n    return sum;\n}\n\n";
    sum += "static inline float box_sum_open(const __local float* from, const uint ex, const uint layer) {\n    float w[4];\n    restrict4_weights(1, 1, 1, 1, w);\n    float sum = 0.0f;\n    for (int dz = " + lo + "; dz < " + hi +
           "; ++dz) {\n        for (int dy = 0; dy < 4; ++dy) {\n            const float w_yz = " + (d3 ? "w[dz]" : "1.0f") + " * w[dy];\n            const uint c = ex * (uint)dy + layer * (uint)dz;\n"
           "            for (int dx = 0; dx < 4; ++dx) sum += w_yz * w[dx] * from[c + (uint)dx];\n        }\n    }\n    return sum;\n}\n\n";
    if (whole)
        sum += "static inline uint fine_at(const uint first, const uint v, const uint n) {\n    const uint at = first + v;\n    return at < 2u ? at + n - 2u : (at - 2u >= n ? at - 2u - n : at - 2u);\n}\n\n";
    s.insert(s.find("KERNEL void refine_f2c("), sum);
}

/* The strain of the hybrid collision (HRR). refine_mark_ghosts: no pass of the level can take a velocity gradient in the ghost cells, so they use the strain of the populations alone (mark in reg_s, as beside the
   edge of a fixed patch); the other components become 0, because the collision multiplies them by 0 and a new cell may hold anything. refine_fill_strain: the cells of a new tile get one half of the strain of the
   parent, interpolated as the populations are, or the mark if a fluid cell of the stencil has it: a marked cell holds no strain to interpolate. A work item is one child of a parent cell. */
std::string strain_text(const CouplerSpec& sp) {
    const bool d3 = sp.lat->dim == 3;
    std::string s = R"(
KERNEL void refine_mark_ghosts(
    const GLOBAL uint4* restrict ghost_cells,
    const uint ghost_count,
    const GLOBAL ct_f_t* restrict ct_f,
    GLOBAL float* restrict reg_f)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= ghost_count) return;
    const uint4 g = ghost_cells[gid / CHILDREN];
    if (g.w == 0u) return;
    const uint child = gid % CHILDREN;
    const uint xf = g.x + (child & 1u), yf = g.y + ((child >> 1) & 1u), zf = g.z + (child >> 2);
    const ulong nf = (ulong)xf + (ulong)NX_F * ((ulong)yf + (ulong)NY_F * (ulong)zf);
    if (((uint)ct_f_ld(ct_f, nf) & KIND_MASK_F) != KIND_FLUID_F) return;
    reg_f[nf] = 1.0e30f;
    for (int c = 1; c < 6; ++c) reg_f[(ulong)c * N_F + nf] = 0.0f;
}

KERNEL void refine_fill_strain(
    const GLOBAL uint4* restrict fill_cells,
    const GLOBAL int* restrict parent_stencil,
    const uint fill_count,
    const GLOBAL uchar* restrict valid0,
    const GLOBAL ct_f_t* restrict ct_f,
    const GLOBAL uint4* restrict snap_cells,
    const GLOBAL float* restrict reg_c,
    GLOBAL float* restrict reg_f)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= fill_count) return;
    const uint4 g = fill_cells[gid / CHILDREN];
    const uint child = gid % CHILDREN;
    const uint xf = g.x + (child & 1u), yf = g.y + ((child >> 1) & 1u), zf = g.z + (child >> 2);
    const ulong pbase = (ulong)g.w * (ulong)STENCIL_N;
    const ulong nf = (ulong)xf + (ulong)NX_F * ((ulong)yf + (ulong)NY_F * (ulong)zf);
    float strain[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool marked = false;
    if (((uint)ct_f_ld(ct_f, nf) & KIND_MASK_F) == KIND_FLUID_F) {
        float value[STENCIL_N][6];
        int fluid[STENCIL_N];
        for (int n = 0; n < STENCIL_N; ++n) {
            const int sid = parent_stencil[pbase + (ulong)n];
            fluid[n] = (sid >= 0 && valid0[sid] != 0u) ? 1 : 0;
            if (fluid[n] == 0) continue;
            const uint4 sc = snap_cells[sid];
            const ulong nc = (ulong)sc.x + (ulong)NX_C * ((ulong)sc.y + (ulong)NY_C * (ulong)sc.z);
            for (int c = 0; c < 6; ++c) value[n][c] = reg_c[(ulong)c * N_C + nc];
            marked = marked || value[n][0] > 1.0e29f;
        }
        float wx[3], wy[3], wz[3];
)";
    s += d3 ? R"(        lagrange3_weights((child & 1u) == 0u ? -0.25f : 0.25f, fluid[12], fluid[13], fluid[14], wx);
        lagrange3_weights((child & 2u) == 0u ? -0.25f : 0.25f, fluid[10], fluid[13], fluid[16], wy);
        lagrange3_weights((child & 4u) == 0u ? -0.25f : 0.25f, fluid[4], fluid[13], fluid[22], wz);
)" : R"(        lagrange3_weights((child & 1u) == 0u ? -0.25f : 0.25f, fluid[3], fluid[4], fluid[5], wx);
        lagrange3_weights((child & 2u) == 0u ? -0.25f : 0.25f, fluid[1], fluid[4], fluid[7], wy);
        wz[0] = 1.0f;
)";
    s += R"(        float wsum = 0.0f;
        for (int n = 0; n < STENCIL_N; ++n) {
            const float w = wz[n / 9] * wy[n / 3 % 3] * wx[n % 3];
            if (w == 0.0f || fluid[n] == 0) continue;
            wsum += w;
            for (int c = 0; c < 6; ++c) strain[c] = fma(w, value[n][c], strain[c]);
        }
        if (fabs(wsum) < 1.0e-4f) {
            const int only = fluid[STENCIL_N / 2] != 0 ? STENCIL_N / 2 : -1;
            wsum = 0.0f;
            for (int c = 0; c < 6; ++c) strain[c] = 0.0f;
            for (int n = 0; n < STENCIL_N; ++n) {
                if (fluid[n] == 0 || (only >= 0 && n != only)) continue;
                wsum += 1.0f;
                for (int c = 0; c < 6; ++c) strain[c] += value[n][c];
            }
            if (wsum == 0.0f) wsum = 1.0f;
        }
        if (fabs(wsum - 1.0f) > 1.0e-6f) {
            const float inv = 1.0f / wsum;
            for (int c = 0; c < 6; ++c) strain[c] *= inv;
        }
    }
    for (int c = 0; c < 6; ++c) reg_f[(ulong)c * N_F + nf] = 0.5f * strain[c];
    if (marked) reg_f[nf] = 1.0e30f;
}
)";
    return s;
}

}

void tile_coupler_text(std::string& s, const CouplerSpec& sp) {
    const int dim = sp.lat->dim, q = sp.lat->q, qg = sp.lat_g != nullptr ? sp.lat_g->q : 0;
    const bool scalar = qg != 0, wale = sp.les_mode == LesMode::wale, whole = sp.whole;
    derive_kernels(s, sp);
    for (const char* k : {"refine_snap_coarse", "refine_c2f", "refine_fill"}) append_args(s, k, ",\n    const ulong n_snap");
    if (wale) append_args(s, "refine_c2f_nut", ",\n    const ulong n_snap");
    append_args(s, "refine_f2c", ",\n    const GLOBAL uint4* restrict tile_origin,\n    const uint item_count,\n    const GLOBAL uint2* restrict items,\n    const uint listed");
    /* The fourth component of a snapshot cell is its place in the snapshot, so that a part of the cells can be read again. A place of refine_fill may lie outside the domain. */
    replace_once(s, R"(    const uint gid = (uint)get_global_id(0);
    if (gid >= snap_count) return;
    const uint4 sc = snap_cells[gid];
)", R"(    if ((uint)get_global_id(0) >= snap_count) return;
    const uint4 sc = snap_cells[get_global_id(0)];
    const uint gid = sc.w;
    if (sc.x == 0xffffffffu) {
        snap_valid[gid] = (uchar)0u;
        return;
    }
)");
    group_children(s, dim, wale, whole);
    const int sums = shared_sums(dim, wale, q, qg);
    share_stencils(s, "refine_c2f", dim, wale, scalar, whole, sums);
    if (wale) share_stencils(s, "refine_c2f_nut", dim, true, scalar, whole, sums);
    if (sums != 0) s.insert(s.find("KERNEL void refine_c2f("), child_sums_text(dim == 3));
    share_fine_cells(s, dim, wale, q, qg, whole);
    /* The restriction writes its cells into the second snapshot too, which is the first one of the next step: the value that refine_snap_coarse would read from the parent. */
    append_args(s, "refine_f2c", ",\n    GLOBAL float* restrict snap_pop,\n    const GLOBAL uint* restrict shell_places,\n    const ulong n_snap" + std::string(scalar ? ",\n    GLOBAL float* restrict snap_g" : "") + (sp.moving_wall ? ",\n    const GLOBAL u_c_t* restrict u_c" : ""));
    const std::string to = "[(ulong)k * N_SNAP + (ulong)place] = ";
    replace_once(s, "    float f_avg[REF_Q];\n    for (int k = 0; k < REF_Q; ++k) f_avg[k] = sums[", "    const uint place = listed != 0u ? shell_places[group * BLOCK_CELLS + me] : 0xffffffffu;\n    float f_avg[REF_Q];\n    for (int k = 0; k < REF_Q; ++k) f_avg[k] = sums[");
    replace_once(s, "        pop_c_st(pop_c, a, f_out);\n", "        pop_c_st(pop_c, a, f_out);\n        if (place != 0xffffffffu) snap_pop" + to + (sp.storage_c != model::Elem::f32 ? "pop_c_ld(pop_c, a)" : "f_out") + ";\n");
    if (scalar) replace_once(s, "k, parity_g_c), g_out);\n", "k, parity_g_c), g_out);\n            if (place != 0xffffffffu) snap_g" + to + (sp.storage_g_c != model::Elem::f32 ? "g_c_ld(g_c, slot_addr_g(cx, cy, cz, NX_C, NY_C, NZ_C, N_C, k, parity_g_c))" : "g_out") + ";\n");
    if (sp.moving_wall) {   /* beside a moving wall the term of the snapshot too, by the same lines */
        const std::string open = "        if ((cword & MW_ADJ_MASK_C) == MW_ADJ_SET_C) {", close = "\n        }\n", from = "(ulong)gid";
        const std::size_t b = s.find(open), e = s.find(close, b);
        if (b == std::string::npos || e == std::string::npos) throw Error(ErrorKind::Internal, "refinement coupler: the snapshot has no term of moving walls");
        std::string term = s.substr(b, e + close.size() - b);
        for (std::size_t at = 0; (at = term.find(from, at)) != std::string::npos;) term.replace(at, from.size(), "(ulong)place");
        replace_once(s, "    bool on = ((mask >> me)", "    uint cword = 0u;\n    bool on = ((mask >> me)");
        replace_once(s, "        on = ((uint)ct_c_ld(ct_c, nc) & KIND_MASK_C) == KIND_FLUID_C;\n", "        cword = (uint)ct_c_ld(ct_c, nc);\n        on = (cword & KIND_MASK_C) == KIND_FLUID_C;\n");
        s.insert(s.find("\n}\n", s.find("KERNEL void refine_f2c(")) + 1, "    if (place != 0xffffffffu) {\n" + term + "    }\n");
    }
    if (sp.strain) s += strain_text(sp);
    link_coupler_text(s, sp);
    brick_coupler_text(s, sp);
    fuse_coupler_text(s, sp);
}

}
