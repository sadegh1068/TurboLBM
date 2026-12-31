#include "sim/refine/sensor.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/bricks.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::sim::refine {

namespace {

constexpr std::uint32_t kWorkGroup = 64;
constexpr std::uint32_t kWords = 3;             /* per block: the bits of the largest square, reach_hi, reach_lo */
constexpr std::uint32_t kNever = 0xffffffffu;   /* a threshold that no cell reaches */

const char* celltype_type(model::Elem e) {
    switch (e) {
        case model::Elem::u8: return "uchar";
        case model::Elem::u16: return "ushort";
        case model::Elem::u32: return "uint";
        default: throw Error(ErrorKind::Internal, std::string("the refinement sensor on cell types stored as ") + model::elem_name(e));
    }
}

/* Refuses a grid, a field or a reference value that the sensor cannot read. */
void check_signal(const SensorSpec& s) {
    const auto bad = [](const std::string& why) { throw Error(ErrorKind::Internal, "the refinement sensor " + why); };
    if (s.dim != 2 && s.dim != 3) bad("of dimension " + std::to_string(s.dim));
    if (s.tiles == 0) bad("without boxes");
    const float ref = static_cast<float>(s.ref);
    if (!(ref > 0.0f) || !std::isfinite(ref)) throw Error(ErrorKind::InvalidArgument, "the reference value of the sensor must be a positive number");
    if (s.field_elem != model::Elem::f32) bad(std::string("on a field stored as ") + model::elem_name(s.field_elem) + "; u and T are f32 in every model");
    if (model::has_bricks(s.brick) && !s.placed) bad("on boxes in bricks that are no parts of one grid");
    if (s.placed && (s.pad_lo[0] | s.pad_lo[1] | s.pad_lo[2]) != 0) bad("on parts of one grid with ghost layers");
    for (std::size_t a = 0; a < 3; ++a) {
        if (s.interior[a] == 0 || static_cast<std::uint64_t>(s.pad_lo[a]) + s.interior[a] > s.stored[a]) bad("whose interior is empty or leaves the stored cells on axis " + std::to_string(a));
        if (a >= static_cast<std::size_t>(s.dim) && s.stored[a] != 1) bad("of dimension 2 with more than one layer of cells");
    }
}

/* The macros of the grid and signal2(): the square of s ref for a fluid cell. The kernel compares and reduces squares because it then needs additions and multiplications only, which every device rounds
   correctly; the host takes the root. A square below the normal range, which some devices flush to 0, counts as 0 everywhere. */
std::string signal_text(const SensorSpec& s) {
    check_signal(s);
    const std::uint32_t D = static_cast<std::uint32_t>(s.dim);
    std::ostringstream o;
    o << backend::portability_prologue();
    for (std::size_t a = 0; a < 3; ++a) o << "#define S_" << "XYZ"[a] << " " << s.stored[a] << "u\n#define PAD_" << "XYZ"[a] << " " << s.pad_lo[a] << "u\n";
    const std::uint64_t tile = static_cast<std::uint64_t>(s.stored[0]) * s.stored[1] * s.stored[2];
    o << "#define TILE_CELLS " << tile << "ul\n#define N_CELLS " << (s.placed ? tile : tile * s.tiles) << "ul\n#define CT_T " << celltype_type(s.celltype_elem) << "\n"
      << "#define FLUID(n) ((((uint)ct[n]) & " << s.kind_mask << "u) == " << s.kind_fluid << "u)\n";
    o << "static __attribute__((always_inline)) float sq(const float v) { const float q = v * v; return q < 1.17549435e-38f ? 0.0f : q; }\n"
      << "static __attribute__((always_inline)) float diff(__global const float* f, const uint k, const ulong n, const ulong m, const ulong p, const bool hm, const bool hp) {\n"
      << "    const ulong o = (ulong)k * N_CELLS;\n"
      << "    if (hm && hp) return 0.5f * (f[o + p] - f[o + m]);\n"
      << "    if (hp) return f[o + p] - f[o + n];\n"
      << "    if (hm) return f[o + n] - f[o + m];\n"
      << "    return 0.0f;\n"
      << "}\n";

    if (model::has_bricks(s.brick)) o << model::brick_index_text("brick_cell", s.stored, s.brick);
    o << "static __attribute__((always_inline)) float signal2(__global const float* f, __global const CT_T* ct, const ulong n, const uint x, const uint y, const uint z) {\n";
    const std::string at[3] = {"x", "y", "z"}, ext[3] = {"S_X", "S_Y", "S_Z"};
    const std::string stride[3] = {"1ul", "(ulong)S_X", "((ulong)S_X * (ulong)S_Y)"};
    const auto neighbours = [&](std::size_t a) {
        const std::string A(1, "xyz"[a]);
        if (model::has_bricks(s.brick)) {
            const auto cell = [&](const std::string& c) { return "(ulong)brick_cell(" + (a == 0 ? c : at[0]) + ", " + (a == 1 ? c : at[1]) + ", " + (a == 2 ? c : at[2]) + ")"; };
            const std::string first = at[a] + " != 0u", last = at[a] + " + 1u != " + ext[a];
            o << "    const ulong m" << A << " = " << first << " ? " << cell(at[a] + " - 1u") << " : " << (s.periodic[a] ? cell(ext[a] + " - 1u") : "n") << ";\n"
              << "    const ulong p" << A << " = " << last << " ? " << cell(at[a] + " + 1u") << " : " << (s.periodic[a] ? cell("0u") : "n") << ";\n"
              << "    const bool em" << A << " = " << (s.periodic[a] ? "" : first + " && ") << "FLUID(m" << A << "), ep" << A << " = " << (s.periodic[a] ? "" : last + " && ") << "FLUID(p" << A << ");\n";
            return;
        }
        if (s.periodic[a]) {
            o << "    const ulong m" << A << " = " << at[a] << " != 0u ? n - " << stride[a] << " : n + (ulong)(" << ext[a] << " - 1u) * " << stride[a] << ";\n"
              << "    const ulong p" << A << " = " << at[a] << " + 1u != " << ext[a] << " ? n + " << stride[a] << " : n - (ulong)(" << ext[a] << " - 1u) * " << stride[a] << ";\n"
              << "    const bool em" << A << " = FLUID(m" << A << "), ep" << A << " = FLUID(p" << A << ");\n";
        } else {
            o << "    const bool im" << A << " = " << at[a] << " != 0u, ip" << A << " = " << at[a] << " + 1u != " << ext[a] << ";\n"
              << "    const ulong m" << A << " = im" << A << " ? n - " << stride[a] << " : n, p" << A << " = ip" << A << " ? n + " << stride[a] << " : n;\n"
              << "    const bool em" << A << " = im" << A << " && FLUID(m" << A << "), ep" << A << " = ip" << A << " && FLUID(p" << A << ");\n";
        }
    };
    const auto d = [&](std::uint32_t comp, std::size_t a) {
        const std::string A(1, "xyz"[a]);
        return "diff(f, " + std::to_string(comp) + "u, n, m" + A + ", p" + A + ", em" + A + ", ep" + A + ")";
    };
    for (std::size_t a = 0; a < D; ++a) neighbours(a);
    o << "    float s2 = 0.0f;\n";
    if (s.kind == SensorKind::vorticity) {
        if (D == 3) {
            o << "    s2 = s2 + sq(" << d(2, 1) << " - " << d(1, 2) << ");\n"
              << "    s2 = s2 + sq(" << d(0, 2) << " - " << d(2, 0) << ");\n";
        }
        o << "    s2 = s2 + sq(" << d(1, 0) << " - " << d(0, 1) << ");\n";
    } else {
        for (std::uint32_t c = 0; c < (s.kind == SensorKind::scalar ? 1u : D); ++c)
            for (std::size_t a = 0; a < D; ++a) o << "    s2 = s2 + sq(" << d(c, a) << ");\n";
    }
    o << "    return s2 >= 0.0f ? s2 : 0.0f;\n}\n";
    return o.str();
}

/* s from the bits of (s ref)^2. */
float signal_of(std::uint32_t bits, float ref) { return std::sqrt(std::bit_cast<float>(bits)) / ref; }

/* The smallest bits of an (s ref)^2 whose s reaches t. The root, the division and their roundings are monotone, so comparing bits with this value is the same as s >= t. */
std::uint32_t signal_threshold(float t, float ref) {
    constexpr std::uint32_t kInf = 0x7f800000u;
    if (std::isnan(t)) throw Error(ErrorKind::InvalidArgument, "a threshold of the sensor is not a number");
    if (!(signal_of(kInf, ref) >= t)) return kNever;
    std::uint32_t lo = 0, hi = kInf;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        if (signal_of(mid, ref) >= t) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

/* One work item per row of a block along x. It reduces its cells alone and adds one maximum and at most two ORs to the record of the block, so the order of the items does not matter. The bits of
   floats that are not negative have the order of the floats. */
std::string sensor_source(const SensorSpec& s) {
    const std::uint32_t D = static_cast<std::uint32_t>(s.dim);
    std::ostringstream o;
    const std::array<std::uint32_t, 3> n = {s.interior[0] / s.block, s.interior[1] / s.block, D == 3 ? s.interior[2] / s.block : 1u};
    const bool bricks = model::has_bricks(s.brick);
    o << signal_text(s);
    for (std::size_t a = 0; a < 3; ++a) o << "#define NB_" << "XYZ"[a] << " " << n[a] << "u\n";
    o << "#define BLOCK " << s.block << "u\n#define BUFFER " << s.buffer << "u\n#define ROWS " << (D == 3 ? s.block * s.block : s.block) << "u\n";
    o << "static __attribute__((always_inline)) uint side_bits(const uint b) { return (b < BUFFER ? 1u : 0u) | 2u | (b + BUFFER >= BLOCK ? 4u : 0u); }\n";
    o << "__kernel void sensor_clear(__global uint* restrict rec, const uint count)\n{\n"
      << "    const uint i = (uint)get_global_id(0);\n    if (i < count) rec[i] = 0u;\n}\n";

    o << "__kernel void sensor_blocks(__global const float* restrict f, __global const CT_T* restrict ct, __global uint* restrict rec,\n"
      << "                            const uint blocks, const uint hi, const uint lo" << (s.placed ? ", __global const uint4* restrict at" : "") << ")\n{\n"
      << "    const uint i = (uint)get_global_id(0);\n"
      << "    const uint b = i / ROWS, r = i % ROWS;\n"
      << "    if (b >= blocks) return;\n"
      << "    const uint bt = b % (NB_X * NB_Y * NB_Z);\n"
      << (s.placed ? std::string(bricks ? "" : "    const ulong base = 0ul;\n") + "    const uint4 first = at[b / (NB_X * NB_Y * NB_Z)];\n" : std::string("    const ulong base = (ulong)(b / (NB_X * NB_Y * NB_Z)) * TILE_CELLS;\n"))
      << "    const uint ry = r % BLOCK, rz = r / BLOCK;\n"
      << "    const uint x0 = PAD_X + BLOCK * (bt % NB_X)" << (s.placed ? " + first.x" : "") << ", y = PAD_Y + BLOCK * ((bt / NB_X) % NB_Y) + ry" << (s.placed ? " + first.y" : "")
      << ", z = PAD_Z + BLOCK * (bt / (NB_X * NB_Y)) + rz" << (s.placed ? " + first.z" : "") << ";\n"
      << (bricks ? "" : "    const ulong row = base + (ulong)S_X * ((ulong)y + (ulong)S_Y * (ulong)z);\n");
    o << "    uint best = 0u, sides_hi = 0u, sides_lo = 0u;\n"
      << "    for (uint bx = 0u; bx < BLOCK; ++bx) {\n"
      << "        const uint x = x0 + bx;\n        const ulong n = " << (bricks ? "(ulong)brick_cell(x, y, z)" : "row + (ulong)x") << ";\n"
      << "        if (!FLUID(n)) continue;\n"
      << "        const uint v = as_uint(signal2(f, ct, n, x, y, z));\n"
      << "        const uint sides = side_bits(bx);\n"
      << "        best = max(best, v);\n"
      << "        if (v >= hi) sides_hi |= sides;\n"
      << "        if (v >= lo) sides_lo |= sides;\n"
      << "    }\n"
      << "    const uint sy = side_bits(ry), sz = " << (D == 3 ? "side_bits(rz)" : "2u") << ";\n"
      << "    uint reach_hi = 0u, reach_lo = 0u;\n"
      << "    for (uint c = 0u; c < 3u; ++c)\n"
      << "        for (uint j = 0u; j < 3u; ++j)\n"
      << "            if (((sz >> c) & (sy >> j) & 1u) != 0u) {\n"
      << "                reach_hi |= sides_hi << (3u * j + 9u * c);\n"
      << "                reach_lo |= sides_lo << (3u * j + 9u * c);\n"
      << "            }\n"
      << "    if (best != 0u) atomic_max(&rec[" << kWords << "u * b], best);\n"
      << "    if (reach_hi != 0u) atomic_or(&rec[" << kWords << "u * b + 1u], reach_hi);\n"
      << "    if (reach_lo != 0u) atomic_or(&rec[" << kWords << "u * b + 2u], reach_lo);\n"
      << "}\n";
    return o.str();
}

void check(const SensorSpec& s) {
    const auto bad = [](const std::string& why) { throw Error(ErrorKind::Internal, "the refinement sensor " + why); };
    check_signal(s);
    if (s.block == 0) bad("without blocks");
    if (s.buffer > s.block) bad("with a buffer of " + std::to_string(s.buffer) + " cells, more than the " + std::to_string(s.block) + " of a block: the masks reach the next block only");
    for (std::size_t a = 0; a < static_cast<std::size_t>(s.dim); ++a)
        if (s.interior[a] % s.block != 0) bad("whose blocks do not divide the interior on axis " + std::to_string(a));
    std::uint64_t rows = s.tiles;
    for (int a = 0; a < s.dim; ++a) rows *= a == 0 ? s.interior[0] / s.block : s.interior[static_cast<std::size_t>(a)];
    if (rows > std::numeric_limits<std::uint32_t>::max() - kWorkGroup) bad("on too many cells");
}

}

struct BlockSensor::Impl {
    SensorSpec spec;
    std::uint32_t per_tile = 0, rows = 0;
    std::unique_ptr<backend::Program> prog;
    std::unique_ptr<backend::Buffer> records, places;
};

BlockSensor::BlockSensor(backend::Device& dev, const SensorSpec& spec) : impl_(std::make_unique<Impl>()) {
    check(spec);
    Impl& m = *impl_;
    m.spec = spec;
    m.per_tile = 1;
    m.rows = 1;
    for (std::size_t a = 0; a < static_cast<std::size_t>(spec.dim); ++a) {
        m.per_tile *= spec.interior[a] / spec.block;
        if (a > 0) m.rows *= spec.block;
    }
    using A = ArgType;
    std::vector<backend::KernelSignature> sigs = {
        {"sensor_clear", {{"rec", A::buffer}, {"count", A::u32}}},
        {"sensor_blocks", {{"f", A::buffer_const}, {"ct", A::buffer_const}, {"rec", A::buffer}, {"blocks", A::u32}, {"hi", A::u32}, {"lo", A::u32}}},
    };
    if (spec.placed) sigs[1].args.push_back({"at", A::buffer_const});
    m.prog = dev.build(sensor_source(spec), sigs, backend::BuildOptions{});
    if (spec.placed) m.places = dev.allocate(backend::BufferDesc{std::uint64_t{spec.tiles} * 4 * sizeof(std::uint32_t), false, true});
    m.records = dev.allocate(backend::BufferDesc{static_cast<std::uint64_t>(spec.tiles) * m.per_tile * kWords * sizeof(std::uint32_t)});
}

BlockSensor::~BlockSensor() = default;

std::uint32_t BlockSensor::blocks_per_tile() const { return impl_->per_tile; }

std::vector<BlockSignal> BlockSensor::evaluate(backend::Queue& q, backend::Buffer& field, backend::Buffer& celltype, std::uint32_t tiles, float hi, float lo, backend::Deps deps,
                                               std::span<const std::array<std::uint32_t, 4>> at) {
    Impl& m = *impl_;
    if (at.size() != (m.spec.placed ? tiles : 0u)) throw Error(ErrorKind::Internal, "the refinement sensor was given " + std::to_string(at.size()) + " places for " + std::to_string(tiles) + " boxes");
    if (tiles > m.spec.tiles) throw Error(ErrorKind::Internal, "the refinement sensor was asked for " + std::to_string(tiles) + " boxes of " + std::to_string(m.spec.tiles));
    const std::uint64_t cells = static_cast<std::uint64_t>(m.spec.stored[0]) * m.spec.stored[1] * m.spec.stored[2] * (m.spec.placed ? 1u : m.spec.tiles);
    if (field.size() < cells * (m.spec.kind == SensorKind::scalar ? 1u : static_cast<std::uint32_t>(m.spec.dim)) * sizeof(float)) throw Error(ErrorKind::Internal, "the field of the sensor is smaller than its grid");
    if (celltype.size() < cells * model::elem_bytes(m.spec.celltype_elem)) throw Error(ErrorKind::Internal, "the cell types of the sensor are smaller than its grid");
    for (const std::array<std::uint32_t, 4>& p : at)
        for (std::size_t a = 0; a < 3; ++a)
            if (p[a] > m.spec.stored[a] || m.spec.interior[a] > m.spec.stored[a] - p[a]) throw Error(ErrorKind::Internal, "a box of the sensor leaves its grid");
    const float ref = static_cast<float>(m.spec.ref);
    const std::uint32_t bits_hi = signal_threshold(hi, ref), bits_lo = signal_threshold(lo, ref);
    if (tiles == 0) return {};
    const std::uint32_t blocks = tiles * m.per_tile;
    const auto launch = [](std::uint64_t items) {
        backend::Launch l;
        l.local = {kWorkGroup, 1, 1};
        l.global = {round_up(items, kWorkGroup), 1, 1};
        return l;
    };
    backend::Kernel& clear = m.prog->kernel("sensor_clear");
    clear.set("rec", *m.records);
    clear.set("count", blocks * kWords);
    const backend::Event cleared = q.launch(clear, launch(static_cast<std::uint64_t>(blocks) * kWords), deps);
    backend::Kernel& k = m.prog->kernel("sensor_blocks");
    k.set("f", field);
    k.set("ct", celltype);
    k.set("rec", *m.records);
    k.set("blocks", blocks);
    k.set("hi", bits_hi);
    k.set("lo", bits_lo);
    if (m.spec.placed) {
        (void)q.write(*m.places, 0, at.size() * sizeof at[0], at.data());
        k.set("at", *m.places);
    }
    const backend::Event reduced = q.launch(k, launch(static_cast<std::uint64_t>(blocks) * m.rows), backend::Deps(&cleared, 1));
    std::vector<std::uint32_t> rec(static_cast<std::size_t>(blocks) * kWords);
    q.read(*m.records, 0, rec.size() * sizeof(std::uint32_t), rec.data(), backend::Deps(&reduced, 1)).wait();
    std::vector<BlockSignal> out(blocks);
    for (std::size_t b = 0; b < out.size(); ++b) out[b] = {signal_of(rec[kWords * b], ref), rec[kWords * b + 1], rec[kWords * b + 2]};
    return out;
}

}
