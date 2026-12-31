#include "sim/refine/cell_copy.hpp"

#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/gen_streaming/slot_tables.hpp"

namespace turbolbm::sim::refine {

namespace {

constexpr std::uint32_t kWorkGroup = 64;

/* The place that the next step loads population k of a cell from, for the set `p`. */
void emit_set(std::ostringstream& o, const std::string& p, const Lattice& lat) {
    const model::SlotTables st = model::slot_tables(lat);
    const auto table = [&](const std::string& name, const auto& value) {
        o << "static __constant int " << p << name << "[" << 2 * lat.q << "] = {";
        for (std::size_t par = 0; par < 2; ++par)
            for (int k = 0; k < lat.q; ++k) o << (par + static_cast<std::size_t>(k) != 0 ? ", " : "") << value(st.load[par][static_cast<std::size_t>(k)]);
        o << "};\n";
    };
    table("_SLOT", [](const model::SlotRef& r) { return static_cast<int>(r.slot); });
    for (std::size_t a = 0; a < 3; ++a) table(std::string("_C") + "XYZ"[a], [&](const model::SlotRef& r) { return static_cast<int>(lat.c[static_cast<std::size_t>(r.dir)][a]); });
    o << "static __attribute__((always_inline)) ulong " << p << "_addr(const uint4 c, const uint parity, const int k) {\n"
      << "    const int i = k + (parity != 0u ? " << lat.q << " : 0);\n"
      << "    const uint x = wrap_n((int)c.x + " << p << "_CX[i], NX), y = wrap_n((int)c.y + " << p << "_CY[i], NY), z = wrap_n((int)c.z + " << p << "_CZ[i], NZ);\n"
      << "    return (ulong)" << p << "_SLOT[i] * N_CELLS + (ulong)x + (ulong)NX * ((ulong)y + (ulong)NY * (ulong)z);\n"
      << "}\n";
}

const char* raw_type(std::size_t elem) {
    if (elem == 2) return "ushort";
    if (elem == 4) return "uint";
    throw Error(ErrorKind::Internal, "a stored population of " + std::to_string(elem) + " bytes");
}

backend::Event launch_list(backend::Queue& q, backend::Kernel& k, std::size_t count, backend::Deps deps) {
    backend::Launch l;
    l.local = {kWorkGroup, 1, 1};
    l.global = {round_up(count, kWorkGroup), 1, 1};
    return q.launch(k, l, deps);
}

std::string copy_source(const CellCopySpec& s) {
    std::ostringstream o;
    o << "#define NX " << s.shape[0] << "u\n#define NY " << s.shape[1] << "u\n#define NZ " << s.shape[2] << "u\n"
      << "#define N_CELLS " << static_cast<std::uint64_t>(s.shape[0]) * s.shape[1] * s.shape[2] << "ul\n"
      << "static __attribute__((always_inline)) uint wrap_n(const int v, const uint n) { return v < 0 ? (uint)(v + (int)n) : ((uint)v >= n ? (uint)v - n : (uint)v); }\n"
      << "static __attribute__((always_inline)) uint4 cell_of(const uint n) { return (uint4)(n % NX, (n / NX) % NY, n / (NX * NY), 0u); }\n";
    emit_set(o, "F", *s.lat);
    if (s.lat_g != nullptr) emit_set(o, "G", *s.lat_g);

    std::string args = std::string("    __global ") + raw_type(s.elem_f) + "* restrict f, const uint parity_f";
    std::string body = "    for (int k = 0; k < " + std::to_string(s.lat->q) + "; ++k) f[F_addr(to, parity_f, k)] = f[F_addr(from, parity_f, k)];\n";
    if (s.lat_g != nullptr) {
        args += std::string(",\n    __global ") + raw_type(s.elem_g) + "* restrict g, const uint parity_g";
        body += "    for (int k = 0; k < " + std::to_string(s.lat_g->q) + "; ++k) g[G_addr(to, parity_g, k)] = g[G_addr(from, parity_g, k)];\n";
    }
    std::string tail;
    if (s.nut) {
        args += ",\n    __global uint* restrict nut";
        tail = "    nut[pairs[2u * i + 1u]] = nut[pairs[2u * i]];\n";
    }
    if (s.strain) {
        args += ",\n    __global uint* restrict strain";
        tail += "    for (int c = 0; c < 6; ++c) strain[(ulong)c * N_CELLS + pairs[2u * i + 1u]] = strain[(ulong)c * N_CELLS + pairs[2u * i]];\n";
    }
    o << "__kernel void copy_pairs(__global const uint* restrict pairs, const uint count,\n" << args << ")\n{\n"
      << "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n"
      << "    const uint4 from = cell_of(pairs[2u * i]), to = cell_of(pairs[2u * i + 1u]);\n" << body << tail << "}\n";
    if (s.tile_cells != 0) {
        o << "__kernel void copy_siblings(__global const uint2* restrict cells, const uint per_tile, __global const uint* restrict neighbours, const uint count,\n" << args << ")\n{\n"
          << "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n"
          << "    const uint tile = i / per_tile;\n    const uint2 c = cells[i % per_tile];\n    const uint slot = neighbours[tile * 27u + (c.y >> 27)];\n    if (slot == 0xffffffffu) return;\n"
          << "    const uint n_from = slot * " << s.tile_cells << "u + (c.y & 0x7ffffffu), n_to = tile * " << s.tile_cells << "u + c.x;\n"
          << "    const uint4 from = cell_of(n_from), to = cell_of(n_to);\n" << body << (s.nut ? "    nut[n_to] = nut[n_from];\n" : "") << (s.strain ? "    for (int c = 0; c < 6; ++c) strain[(ulong)c * N_CELLS + n_to] = strain[(ulong)c * N_CELLS + n_from];\n" : "") << "}\n";
        const auto slots = [&](const char* name, const char* set, std::size_t elem) {
            o << "__kernel void " << name << "(__global const uint4* restrict slots, const uint per_tile, __global const uint* restrict neighbours, const uint count, __global " << raw_type(elem) << "* restrict p, const uint parity, const uint back)\n{\n"
              << "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n"
              << "    const uint tile = i / per_tile;\n    const uint4 e = slots[i % per_tile];\n"
              << "    uint source = e.z, slot = neighbours[tile * 27u + (e.z >> 27)];\n"
              << "    if (slot == 0xffffffffu && e.w != 0xffffffffu) {\n        source = e.w;\n        slot = neighbours[tile * 27u + (e.w >> 27)];\n    }\n"
              << "    if (slot == 0xffffffffu) return;\n"
              << "    const ulong here = " << set << "_addr(cell_of(tile * " << s.tile_cells << "u + e.x), parity, (int)e.y), there = " << set << "_addr(cell_of(slot * " << s.tile_cells << "u + (source & 0x7ffffffu)), parity, (int)e.y);\n"
              << "    if (back != 0u) p[there] = p[here];\n    else p[here] = p[there];\n}\n";
        };
        slots("copy_slots_f", "F", s.elem_f);
        if (s.lat_g != nullptr) slots("copy_slots_g", "G", s.elem_g);
    }
    return o.str();
}

}

CellCopier::CellCopier(backend::Device& dev, const CellCopySpec& spec) : spec_(spec) {
    if (spec_.lat == nullptr) throw Error(ErrorKind::Internal, "a cell copier without a lattice");
    const std::uint64_t n = static_cast<std::uint64_t>(spec_.shape[0]) * spec_.shape[1] * spec_.shape[2];
    if (n == 0 || n > 0xffffffffull) throw Error(ErrorKind::Internal, "a cell copier on a grid of " + std::to_string(n) + " cells");
    if (spec_.tile_cells > 1u << 27) throw Error(ErrorKind::Internal, "a cell copier for tiles of " + std::to_string(spec_.tile_cells) + " cells: the lists have 27 bits for a cell");
    using A = ArgType;
    backend::KernelSignature pairs{"copy_pairs", {{"pairs", A::buffer_const}, {"count", A::u32}, {"f", A::buffer}, {"parity_f", A::u32}}};
    if (spec_.lat_g != nullptr) pairs.args.insert(pairs.args.end(), {{"g", A::buffer}, {"parity_g", A::u32}});
    if (spec_.nut) pairs.args.push_back({"nut", A::buffer});
    if (spec_.strain) pairs.args.push_back({"strain", A::buffer});
    backend::KernelSignature siblings{"copy_siblings", {{"cells", A::buffer_const}, {"per_tile", A::u32}, {"neighbours", A::buffer_const}, {"count", A::u32}}};
    siblings.args.insert(siblings.args.end(), pairs.args.begin() + 2, pairs.args.end());
    std::vector<backend::KernelSignature> sigs = {std::move(pairs)};
    if (spec_.tile_cells != 0) {
        sigs.push_back(std::move(siblings));
        for (const char* name : {"copy_slots_f", "copy_slots_g"})
            if (std::string(name) == "copy_slots_f" || spec_.lat_g != nullptr)
                sigs.push_back({name, {{"slots", A::buffer_const}, {"per_tile", A::u32}, {"neighbours", A::buffer_const}, {"count", A::u32}, {"p", A::buffer}, {"parity", A::u32}, {"back", A::u32}}});
    }
    prog_ = dev.build(copy_source(spec_), sigs, backend::BuildOptions{});
}

CellCopier::~CellCopier() = default;

void CellCopier::check_fields(const CellFields& f) const {
    if (f.f == nullptr || (spec_.lat_g != nullptr) != (f.g != nullptr) || spec_.nut != (f.nut != nullptr) || spec_.strain != (f.strain != nullptr)) throw Error(ErrorKind::Internal, "a cell copy without a field of its level, or with one it does not have");
    const std::uint64_t n = static_cast<std::uint64_t>(spec_.shape[0]) * spec_.shape[1] * spec_.shape[2];
    if (f.f->size() < n * static_cast<std::uint64_t>(spec_.lat->q) * spec_.elem_f || (f.g != nullptr && f.g->size() < n * static_cast<std::uint64_t>(spec_.lat_g->q) * spec_.elem_g) ||
        (f.nut != nullptr && f.nut->size() < n * sizeof(float)) || (f.strain != nullptr && f.strain->size() < n * 6u * sizeof(float)))
        throw Error(ErrorKind::Internal, "a cell copy with a field that is smaller than its grid");
}

/* The lists of a copy between tiles, `entry` bytes for each of the per_tile entries. */
void CellCopier::check_tiles(const backend::Buffer& list, std::size_t entry, std::size_t per_tile, const backend::Buffer& neighbours, std::size_t tiles) const {
    const std::uint64_t n = static_cast<std::uint64_t>(spec_.shape[0]) * spec_.shape[1] * spec_.shape[2];
    if (spec_.tile_cells == 0 || tiles > n / spec_.tile_cells || per_tile * tiles > 0xffffffffull - kWorkGroup || list.size() < per_tile * entry || neighbours.size() < tiles * 27u * 4u)
        throw Error(ErrorKind::Internal, "a copy between tiles that the grid does not have, or with lists that are too short or too long");
}

void CellCopier::bind_fields(backend::Kernel& k, const CellFields& f) const {
    check_fields(f);
    k.set("f", *f.f);
    k.set("parity_f", f.parity_f);
    if (f.g != nullptr) {
        k.set("g", *f.g);
        k.set("parity_g", f.parity_g);
    }
    if (f.nut != nullptr) k.set("nut", *f.nut);
    if (f.strain != nullptr) k.set("strain", *f.strain);
}

backend::Event CellCopier::copy_pairs(backend::Queue& q, backend::Buffer& pairs, std::size_t count, const CellFields& f, backend::Deps deps) {
    if (count == 0) return {};
    if (count > 0xffffffffull - kWorkGroup || pairs.size() < count * 2u * sizeof(std::uint32_t)) throw Error(ErrorKind::Internal, "a cell copy of " + std::to_string(count) + " cells got a list of " + std::to_string(pairs.size()) + " bytes");
    backend::Kernel& k = prog_->kernel("copy_pairs");
    k.set("pairs", pairs);
    k.set("count", static_cast<std::uint32_t>(count));
    bind_fields(k, f);
    return launch_list(q, k, count, deps);
}

backend::Event CellCopier::copy_siblings(backend::Queue& q, backend::Buffer& cells, std::size_t per_tile, backend::Buffer& neighbours, std::size_t tiles, const CellFields& f, backend::Deps deps) {
    const std::size_t count = per_tile * tiles;
    if (count == 0) return {};
    check_tiles(cells, 8, per_tile, neighbours, tiles);
    backend::Kernel& k = prog_->kernel("copy_siblings");
    k.set("cells", cells);
    k.set("per_tile", static_cast<std::uint32_t>(per_tile));
    k.set("neighbours", neighbours);
    k.set("count", static_cast<std::uint32_t>(count));
    bind_fields(k, f);
    return launch_list(q, k, count, deps);
}

backend::Event CellCopier::copy_slots(backend::Queue& q, bool scalar, backend::Buffer& slots, std::size_t per_tile, backend::Buffer& neighbours, std::size_t tiles, const CellFields& f, backend::Deps deps, bool back) {
    const std::size_t count = per_tile * tiles;
    if (count == 0) return {};
    check_fields(f);
    check_tiles(slots, 16, per_tile, neighbours, tiles);
    if (scalar && f.g == nullptr) throw Error(ErrorKind::Internal, "a copy of a second set of populations that the level does not have");
    backend::Kernel& k = prog_->kernel(scalar ? "copy_slots_g" : "copy_slots_f");
    k.set("slots", slots);
    k.set("per_tile", static_cast<std::uint32_t>(per_tile));
    k.set("neighbours", neighbours);
    k.set("count", static_cast<std::uint32_t>(count));
    k.set("p", scalar ? *f.g : *f.f);
    k.set("parity", scalar ? f.parity_g : f.parity_f);
    k.set("back", back ? 1u : 0u);
    return launch_list(q, k, count, deps);
}

}
