#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "l1_device.hpp"
#include "model/assembler/bricks.hpp"
#include "sim/refine/sensor.hpp"

namespace {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using I3 = std::array<std::int64_t, 3>;

constexpr std::uint32_t kMask = 0x7u, kFluid = 0x2u;   // the kind sits in the low bits; the other bits are noise that the sensor must ignore

struct Grid {
    rf::SensorSpec spec;
    std::vector<float> field;
    std::vector<std::uint32_t> ct;

    std::uint64_t box_cells() const { return static_cast<std::uint64_t>(spec.stored[0]) * spec.stored[1] * spec.stored[2]; }
    std::uint64_t cells() const { return box_cells() * spec.tiles; }
    std::uint32_t components() const { return spec.kind == rf::SensorKind::scalar ? 1u : static_cast<std::uint32_t>(spec.dim); }
    std::uint64_t index(std::uint32_t tile, const I3& c) const {
        return tile * box_cells() + static_cast<std::uint64_t>(c[0]) + spec.stored[0] * (static_cast<std::uint64_t>(c[1]) + spec.stored[1] * static_cast<std::uint64_t>(c[2]));
    }
    bool fluid(std::uint64_t n) const { return (ct[n] & kMask) == kFluid; }
};

// The value of the neighbour of c at distance `step` on axis a, or nothing.
std::optional<std::uint64_t> neighbour(const Grid& g, std::uint32_t tile, I3 c, std::size_t a, int step) {
    c[a] += step;
    const std::int64_t n = g.spec.stored[a];
    if (c[a] < 0 || c[a] >= n) {
        if (!g.spec.periodic[a]) return std::nullopt;
        c[a] = (c[a] + n) % n;
    }
    const std::uint64_t i = g.index(tile, c);
    if (!g.fluid(i)) return std::nullopt;
    return i;
}

float derivative(const Grid& g, std::uint32_t tile, const I3& c, std::uint32_t comp, std::size_t a) {
    const float* v = g.field.data() + comp * g.cells();
    const auto lo = neighbour(g, tile, c, a, -1), hi = neighbour(g, tile, c, a, 1);
    const std::uint64_t n = g.index(tile, c);
    if (lo && hi) {
        const float d = v[*hi] - v[*lo];
        return 0.5f * d;
    }
    if (hi) return v[*hi] - v[n];
    if (lo) return v[n] - v[*lo];
    return 0.0f;
}

float s_of(const Grid& g, std::uint32_t tile, const I3& c) {
    const std::size_t D = static_cast<std::size_t>(g.spec.dim);
    std::vector<float> parts;
    if (g.spec.kind == rf::SensorKind::vorticity) {
        if (D == 3) {
            parts.push_back(derivative(g, tile, c, 2, 1) - derivative(g, tile, c, 1, 2));
            parts.push_back(derivative(g, tile, c, 0, 2) - derivative(g, tile, c, 2, 0));
        }
        parts.push_back(derivative(g, tile, c, 1, 0) - derivative(g, tile, c, 0, 1));
    } else {
        for (std::uint32_t k = 0; k < g.components(); ++k)
            for (std::size_t a = 0; a < D; ++a) parts.push_back(derivative(g, tile, c, k, a));
    }
    float sum = 0.0f;
    for (const float p : parts) {
        const float q = p * p;
        sum = sum + q;
    }
    if (std::isnan(sum)) return 0.0f;
    const float root = std::sqrt(sum);
    return root / static_cast<float>(g.spec.ref);
}

std::vector<rf::BlockSignal> reference(const Grid& g, std::uint32_t tiles, float hi, float lo) {
    const rf::SensorSpec& s = g.spec;
    const std::int64_t B = s.block, buf = s.buffer;
    const std::array<std::int64_t, 3> nb = {s.interior[0] / B, s.interior[1] / B, s.dim == 3 ? s.interior[2] / B : 1};
    std::vector<rf::BlockSignal> out(static_cast<std::size_t>(tiles * nb[0] * nb[1] * nb[2]));
    for (std::uint32_t t = 0; t < tiles; ++t)
        for (std::int64_t z = 0; z < s.interior[2]; ++z)
            for (std::int64_t y = 0; y < s.interior[1]; ++y)
                for (std::int64_t x = 0; x < s.interior[0]; ++x) {
                    const I3 c = {x + s.pad_lo[0], y + s.pad_lo[1], z + s.pad_lo[2]};
                    if (!g.fluid(g.index(t, c))) continue;
                    const std::int64_t bz = s.dim == 3 ? z / B : 0;
                    rf::BlockSignal& r = out[static_cast<std::size_t>(t * nb[0] * nb[1] * nb[2] + x / B + nb[0] * (y / B + nb[1] * bz))];
                    const float v = s_of(g, t, c);
                    r.max = std::max(r.max, v);
                    std::uint32_t reach = 0;
                    const I3 in = {x % B, y % B, z % B};
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) {
                                const std::array<int, 3> d = {dx, dy, dz};
                                bool near = s.dim == 3 || dz == 0;
                                for (std::size_t a = 0; a < 3; ++a) {
                                    if (d[a] < 0 && in[a] >= buf) near = false;          // cells 0 .. buf - 1 lie within buf cells of the low side
                                    if (d[a] > 0 && B - 1 - in[a] >= buf) near = false;
                                }
                                if (near) reach |= 1u << ((dx + 1) + 3 * (dy + 1) + 9 * (dz + 1));
                            }
                    if (v >= hi) r.reach_hi |= reach;
                    if (v >= lo) r.reach_lo |= reach;
                }
    return out;
}

Grid make_grid(rf::SensorKind kind, int dim, bool tiled, std::array<bool, 3> periodic, md::Elem ct_elem, unsigned seed, double walls) {
    Grid g;
    rf::SensorSpec& s = g.spec;
    s.kind = kind;
    s.dim = dim;
    s.block = tiled ? 4 : 8;
    s.buffer = tiled ? 1 : 3;
    s.interior = tiled ? std::array<std::uint32_t, 3>{8, 8, dim == 3 ? 8u : 1u} : std::array<std::uint32_t, 3>{24, 16, dim == 3 ? 16u : 1u};
    s.pad_lo = tiled ? std::array<std::uint32_t, 3>{2, 2, dim == 3 ? 2u : 0u} : std::array<std::uint32_t, 3>{0, 0, 0};
    for (std::size_t a = 0; a < 3; ++a) s.stored[a] = s.interior[a] + 2 * s.pad_lo[a];
    s.tiles = tiled ? 5 : 1;
    s.periodic = periodic;
    s.ref = 0.05;
    s.celltype_elem = ct_elem;
    s.kind_mask = kMask;
    s.kind_fluid = kFluid;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> val(-0.1f, 0.1f);
    std::uniform_real_distribution<double> chance(0.0, 1.0);
    std::uniform_int_distribution<std::uint32_t> noise(0, 31);
    g.field.resize(g.components() * g.cells());
    // Most cells are quiet, so that blocks differ in their masks; a few are loud.
    for (float& v : g.field) v = val(rng) * (chance(rng) < 0.03 ? 1.0f : 0.02f);
    g.ct.resize(g.cells());
    for (std::uint32_t& w : g.ct) w = (noise(rng) << 3) | (chance(rng) < walls ? 1u : kFluid);
    return g;
}

struct Rig {
    be::Device& dev = be::test_device();
    std::unique_ptr<be::Queue> q = dev.queue();
    rf::BlockSensor sensor;
    std::unique_ptr<be::Buffer> field, ct;

    explicit Rig(const Grid& g) : sensor(dev, g.spec) { load(g); }
    void load(const Grid& g) {
        field = dev.allocate(be::BufferDesc{g.field.size() * sizeof(float)});
        q->write(*field, 0, g.field.size() * sizeof(float), g.field.data());
        const std::size_t b = g.spec.celltype_elem == md::Elem::u8 ? 1u : g.spec.celltype_elem == md::Elem::u16 ? 2u : 4u;
        std::vector<std::byte> words(g.ct.size() * b);
        for (std::size_t i = 0; i < g.ct.size(); ++i) std::memcpy(words.data() + i * b, &g.ct[i], b);   // little endian
        ct = dev.allocate(be::BufferDesc{words.size()});
        q->write(*ct, 0, words.size(), words.data());
    }
    std::vector<rf::BlockSignal> run(std::uint32_t tiles, float hi, float lo) { return sensor.evaluate(*q, *field, *ct, tiles, hi, lo); }
};

std::uint32_t differences(const std::vector<rf::BlockSignal>& a, const std::vector<rf::BlockSignal>& b) {
    REQUIRE(a.size() == b.size());
    std::uint32_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i].max, &b[i].max, sizeof(float)) != 0 || a[i].reach_hi != b[i].reach_hi || a[i].reach_lo != b[i].reach_lo;
    return n;
}

}  // namespace

TEST_CASE("refinement sensor: every kind, 2D and 3D, root grid and tiles, walls, against a host reference") {
    unsigned seed = 1;
    std::size_t with_hit = 0, without_hit = 0, partial = 0;
    for (const rf::SensorKind kind : {rf::SensorKind::vorticity, rf::SensorKind::gradient, rf::SensorKind::scalar})
        for (const int dim : {2, 3})
            for (const double walls : {0.0, 0.25})
                for (int layout = 0; layout < 4; ++layout) {   // 0: tiles with ghost layers; 1 to 3: a root grid with all, some and no periodic axes
                    const std::array<bool, 3> per = layout == 1 ? std::array<bool, 3>{true, true, true} : layout == 2 ? std::array<bool, 3>{true, false, true} : std::array<bool, 3>{false, false, false};
                    const Grid g = make_grid(kind, dim, layout == 0, per, seed % 3 == 0 ? md::Elem::u8 : seed % 3 == 1 ? md::Elem::u16 : md::Elem::u32, seed, walls);
                    ++seed;
                    CAPTURE(static_cast<int>(kind));
                    CAPTURE(dim);
                    CAPTURE(walls);
                    CAPTURE(layout);
                    Rig rig(g);
                    const float hi = 0.8f, lo = 0.3f;
                    const std::vector<rf::BlockSignal> want = reference(g, g.spec.tiles, hi, lo);
                    REQUIRE(want.size() == static_cast<std::size_t>(rig.sensor.blocks_per_tile()) * g.spec.tiles);
                    CHECK(differences(rig.run(g.spec.tiles, hi, lo), want) == 0);
                    for (const rf::BlockSignal& b : want) {
                        with_hit += b.reach_hi != 0;
                        without_hit += b.reach_hi == 0;
                        partial += b.reach_lo != b.reach_hi;
                    }
                }
    CHECK(with_hit > 20);   // the cases contain what they are meant to test
    CHECK(without_hit > 20);
    CHECK(partial > 20);
}

TEST_CASE("refinement sensor: boxes that are parts of one grid, in the plain order and in bricks") {
    std::size_t with_hit = 0;
    for (const rf::SensorKind kind : {rf::SensorKind::vorticity, rf::SensorKind::gradient, rf::SensorKind::scalar})
        for (const int dim : {2, 3})
            for (const std::array<bool, 3> per : {std::array<bool, 3>{true, true, true}, std::array<bool, 3>{false, true, false}}) {
                CAPTURE(static_cast<int>(kind));
                CAPTURE(dim);
                CAPTURE(per[0]);
                Grid whole = make_grid(kind, dim, false, per, md::Elem::u8, 40u + static_cast<unsigned>(dim), 0.1);
                whole.spec.interior = {8, 8, dim == 3 ? 8u : 1u};   // tiles of 8 cells in a grid of 24 x 16 x 16, blocks of 4
                whole.spec.block = 4;
                whole.spec.buffer = 1;
                const float hi = 0.8f, lo = 0.3f;
                Grid all = whole;   // the reference: the blocks of the whole grid
                all.spec.interior = all.spec.stored;
                const std::vector<rf::BlockSignal> blocks = reference(all, 1, hi, lo);
                const std::uint32_t nz = dim == 3 ? 2 : 1;
                std::vector<std::array<std::uint32_t, 4>> at = {{16, 8, 0, 0}, {0, 0, 0, 0}, {8, 8, dim == 3 ? 8u : 0u, 0}};
                std::vector<rf::BlockSignal> want;
                for (const auto& p : at)
                    for (std::uint32_t k = 0; k < nz; ++k)
                        for (std::uint32_t j = 0; j < 2; ++j)
                            for (std::uint32_t i = 0; i < 2; ++i) want.push_back(blocks[p[0] / 4 + i + 6 * (p[1] / 4 + j + 4 * (p[2] / 4 + k))]);
                for (const rf::BlockSignal& b : want) with_hit += b.reach_hi != 0;
                for (const bool bricks : {false, true}) {
                    CAPTURE(bricks);
                    Grid g = whole;
                    g.spec.placed = true;
                    if (bricks) {
                        g.spec.brick = md::tile_brick(dim, 8);
                        const std::array<std::uint32_t, 3> n = g.spec.stored;
                        for (std::uint32_t z = 0; z < n[2]; ++z)
                            for (std::uint32_t y = 0; y < n[1]; ++y)
                                for (std::uint32_t x = 0; x < n[0]; ++x) {
                                    const std::uint64_t to = md::brick_axis_index(n, g.spec.brick, 0, x) + md::brick_axis_index(n, g.spec.brick, 1, y) + md::brick_axis_index(n, g.spec.brick, 2, z);
                                    const std::uint64_t from = whole.index(0, {x, y, z});
                                    g.ct[to] = whole.ct[from];
                                    for (std::uint32_t c = 0; c < g.components(); ++c) g.field[c * g.cells() + to] = whole.field[c * g.cells() + from];
                                }
                    }
                    g.spec.tiles = 4;   // room for more boxes than are asked for
                    Rig rig(g);
                    CHECK(differences(rig.sensor.evaluate(*rig.q, *rig.field, *rig.ct, 3, hi, lo, {}, at), want) == 0);
                    CHECK_THROWS_AS((void)rig.sensor.evaluate(*rig.q, *rig.field, *rig.ct, 2, hi, lo, {}, at), turbolbm::Error);
                    CHECK_THROWS_AS((void)rig.sensor.evaluate(*rig.q, *rig.field, *rig.ct, 3, hi, lo, {}, std::vector<std::array<std::uint32_t, 4>>{{0, 0, 0, 0}, {0, 0, 0, 0}, {24, 0, 0, 0}}), turbolbm::Error);
                }
            }
    CHECK(with_hit > 20);
}

TEST_CASE("refinement sensor: a threshold that a cell reaches exactly counts, the next float above it does not") {
    for (const int dim : {2, 3}) {
        const Grid g = make_grid(rf::SensorKind::gradient, dim, true, {false, false, false}, md::Elem::u8, 77u + static_cast<unsigned>(dim), 0.1);
        Rig rig(g);
        const std::vector<rf::BlockSignal> first = rig.run(g.spec.tiles, 1.0f, 1.0f);
        for (std::size_t b = 0; b < first.size(); ++b) {
            const float top = first[b].max, above = std::nextafter(top, std::numeric_limits<float>::infinity());
            REQUIRE(top > 0.0f);
            const std::vector<rf::BlockSignal> at = rig.run(g.spec.tiles, above, top);
            CHECK((at[b].reach_lo >> 13 & 1u) == 1u);
            CHECK(at[b].reach_hi == 0u);
            CHECK(differences(at, reference(g, g.spec.tiles, above, top)) == 0);
        }
    }
}

TEST_CASE("refinement sensor: one cell sets the bits of the sides that it is near to") {
    // A box of walls with two fluid cells in it. Interior 8, block 8, buffer 2.
    Grid g = make_grid(rf::SensorKind::scalar, 3, false, {false, false, false}, md::Elem::u8, 5, 0.0);
    g.spec.interior = g.spec.stored = {8, 8, 8};
    g.spec.buffer = 2;
    g.field.assign(512, 0.0f);
    g.ct.assign(512, 1u);                                    // walls
    const auto at = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + 8 * (y + 8 * z); };
    g.ct[at(1, 4, 7)] = g.ct[at(2, 4, 7)] = kFluid;          // two fluid cells: one-sided differences of the same size in both
    g.field[at(2, 4, 7)] = 0.05f;
    Rig rig(g);
    const std::vector<rf::BlockSignal> r = rig.run(1, 1.0f, 1.0f);
    REQUIRE(r.size() == 1);
    CHECK(r[0].max == 1.0f);
    // the cell x = 1 is near to the low side of x and the high side of z: (0,0,0), (-1,0,0), (0,0,1), (-1,0,1); the cell x = 2 adds nothing
    CHECK(r[0].reach_hi == ((1u << 13) | (1u << 12) | (1u << 22) | (1u << 21)));
}

TEST_CASE("refinement sensor: NaN counts as 0, records are fresh at every call, only the asked boxes are evaluated") {
    Grid g = make_grid(rf::SensorKind::vorticity, 3, true, {false, false, false}, md::Elem::u8, 9, 0.1);
    Rig rig(g);
    CHECK(differences(rig.run(5, 0.5f, 0.2f), reference(g, 5, 0.5f, 0.2f)) == 0);
    for (std::size_t i = 0; i < g.field.size(); i += 97) g.field[i] = std::numeric_limits<float>::quiet_NaN();
    for (std::size_t i = 0; i < g.field.size(); ++i) g.field[i] *= 0.25f;   // smaller than before: a record that was not cleared would show
    rig.load(g);
    const std::vector<rf::BlockSignal> two = rig.run(2, 0.5f, 0.2f);
    CHECK(two.size() == 2u * rig.sensor.blocks_per_tile());
    CHECK(differences(two, reference(g, 2, 0.5f, 0.2f)) == 0);
    CHECK(differences(rig.run(5, 0.5f, 0.2f), reference(g, 5, 0.5f, 0.2f)) == 0);
    CHECK(rig.run(0, 0.5f, 0.2f).empty());
    CHECK_THROWS_AS((void)rig.run(6, 0.5f, 0.2f), turbolbm::Error);
    CHECK_THROWS_AS((void)rig.run(1, std::numeric_limits<float>::quiet_NaN(), 0.2f), turbolbm::Error);
}

TEST_CASE("refinement sensor: a spec that does not fit is refused") {
    const Grid g = make_grid(rf::SensorKind::vorticity, 2, true, {false, false, false}, md::Elem::u8, 3, 0.0);
    const auto refused = [&](auto&& change) {
        rf::SensorSpec s = g.spec;
        change(s);
        CHECK_THROWS_AS(rf::BlockSensor(be::test_device(), s), turbolbm::Error);
    };
    refused([](rf::SensorSpec& s) { s.block = 3; });
    refused([](rf::SensorSpec& s) { s.buffer = s.block + 1; });
    refused([](rf::SensorSpec& s) { s.brick = {4, 2, 1}; });   // boxes with ghost layers have no bricks
    refused([](rf::SensorSpec& s) { s.placed = true; });
    refused([](rf::SensorSpec& s) { s.ref = 0.0; });
    refused([](rf::SensorSpec& s) { s.interior[0] = 12; });
    refused([](rf::SensorSpec& s) { s.field_elem = md::Elem::f16s; });   // u and T are f32 in every model
}
