#include <ostream>  // doctest stringifies operands

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "l1_device.hpp"
#include "model/assembler/bricks.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/refine/cell_copy.hpp"
#include "sim/refine/cell_order.hpp"
#include "sim/refine/tiles.hpp"

namespace {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using U3 = std::array<std::uint32_t, 3>;
using Words = std::vector<std::uint32_t>;   // one stored element each, whatever its size on the device

std::uint64_t volume(const U3& n) { return static_cast<std::uint64_t>(n[0]) * n[1] * n[2]; }

// The place in the buffer that the step of parity `par` loads population k of cell n from.
std::uint64_t load_place(const turbolbm::Lattice& lat, const U3& shape, std::uint32_t n, std::uint32_t par, int k) {
    const md::SlotRef r = md::slot_tables(lat).load[par][static_cast<std::size_t>(k)];
    const U3 c = {n % shape[0], n / shape[0] % shape[1], n / (shape[0] * shape[1])};
    U3 m{};
    for (std::size_t a = 0; a < 3; ++a) m[a] = static_cast<std::uint32_t>((static_cast<int>(c[a]) + lat.c[static_cast<std::size_t>(r.dir)][a] + static_cast<int>(shape[a])) % static_cast<int>(shape[a]));
    return static_cast<std::uint64_t>(r.slot) * volume(shape) + m[0] + static_cast<std::uint64_t>(shape[0]) * (m[1] + static_cast<std::uint64_t>(shape[1]) * m[2]);
}

std::vector<std::byte> pack(const Words& v, std::size_t elem) {
    std::vector<std::byte> b(v.size() * elem);
    for (std::size_t i = 0; i < v.size(); ++i) std::memcpy(b.data() + i * elem, &v[i], elem);   // little endian
    return b;
}

struct Device {
    be::Device& dev = be::test_device();
    std::unique_ptr<be::Queue> q = dev.queue();
    std::unique_ptr<be::Buffer> make(const Words& v, std::size_t elem = 4) {
        const std::vector<std::byte> b = pack(v, elem);
        auto out = dev.allocate(be::BufferDesc{b.size()});
        q->write(*out, 0, b.size(), b.data());
        return out;
    }
    std::size_t differences(be::Buffer& b, const Words& want, std::size_t elem = 4) {
        std::vector<std::byte> got(want.size() * elem);
        q->read(b, 0, got.size(), got.data()).wait();
        const std::vector<std::byte> w = pack(want, elem);
        std::size_t n = 0;
        for (std::size_t i = 0; i < want.size(); ++i) n += std::memcmp(got.data() + i * elem, w.data() + i * elem, elem) != 0;
        return n;
    }
};

// Everything that the cells of a level hold, with bits that differ from element to element (NaNs among them).
struct Level {
    rf::CellCopySpec spec;
    std::uint32_t parity_f = 0, parity_g = 0;
    Words f, g, nut, strain;
    std::unique_ptr<be::Buffer> bf, bg, bn, bs;

    Level(Device& d, const rf::CellCopySpec& s, std::uint32_t parity) : spec(s), parity_f(parity), parity_g(1 - parity) {
        std::mt19937 rng(11);
        const auto fill = [&](std::uint64_t n, std::size_t elem) {
            Words v(n);
            for (std::uint32_t& w : v) w = static_cast<std::uint32_t>(rng()) >> (elem == 2 ? 16 : 0);
            return v;
        };
        const std::uint64_t n = volume(s.shape);
        bf = d.make(f = fill(n * static_cast<std::uint64_t>(s.lat->q), s.elem_f), s.elem_f);
        if (s.lat_g != nullptr) bg = d.make(g = fill(n * static_cast<std::uint64_t>(s.lat_g->q), s.elem_g), s.elem_g);
        if (s.nut) bn = d.make(nut = fill(n, 4));
        if (s.strain) bs = d.make(strain = fill(n * 6, 4));
    }
    rf::CellFields fields() {
        rf::CellFields c;
        c.f = bf.get();
        c.parity_f = parity_f;
        c.g = bg.get();
        c.parity_g = bg ? parity_g : 0;
        c.nut = bn.get();
        c.strain = bs.get();
        return c;
    }
    void population(bool scalar, std::uint32_t from, std::uint32_t to, int k) {
        const turbolbm::Lattice& lat = scalar ? *spec.lat_g : *spec.lat;
        const std::uint32_t par = scalar ? parity_g : parity_f;
        Words& p = scalar ? g : f;
        p[load_place(lat, spec.shape, to, par, k)] = p[load_place(lat, spec.shape, from, par, k)];
    }
    void cell(std::uint32_t from, std::uint32_t to) {
        const std::uint64_t n = volume(spec.shape);
        for (int k = 0; k < spec.lat->q; ++k) population(false, from, to, k);
        for (int k = 0; spec.lat_g != nullptr && k < spec.lat_g->q; ++k) population(true, from, to, k);
        if (spec.nut) nut[to] = nut[from];
        for (std::uint64_t c = 0; spec.strain && c < 6; ++c) strain[c * n + to] = strain[c * n + from];
    }
    std::size_t differences(Device& d) {
        return d.differences(*bf, f, spec.elem_f) + (bg ? d.differences(*bg, g, spec.elem_g) : 0) + (bn ? d.differences(*bn, nut) : 0) + (bs ? d.differences(*bs, strain) : 0);
    }
};

struct Setup {
    const char *lat, *lat_g;
    std::size_t elem_f, elem_g;
    bool nut, strain;
};
const Setup kSetups[] = {{"d2q9", nullptr, 4, 4, false, false}, {"d2q9", "d2q5", 2, 4, true, false}, {"d3q19", nullptr, 2, 4, true, true}, {"d3q27", "d3q7", 4, 2, false, true}};

rf::CellCopySpec copy_spec(const Setup& s, const U3& shape, std::uint32_t tile_cells) {
    rf::CellCopySpec c;
    c.lat = &turbolbm::lattice(s.lat);
    c.lat_g = s.lat_g != nullptr ? &turbolbm::lattice(s.lat_g) : nullptr;
    c.shape = shape;
    c.elem_f = s.elem_f;
    c.elem_g = s.elem_g;
    c.nut = s.nut;
    c.strain = s.strain;
    c.tile_cells = tile_cells;
    return c;
}

// Tiles of 8 cells and 2 ghost layers per side, some of them beside each other, also through a periodic end.
rf::TileGrid tiles(int dim) {
    rf::TileSpec s;
    s.dim = dim;
    s.block = 4;
    s.root = {16, 12, dim == 3 ? 12u : 1u};
    s.periodic = {true, true, true};
    s.capacity = 6;
    rf::TileGrid g(s);
    g.assign(std::vector<std::uint32_t>{0, 1, 4, 11, 7});
    return g;
}

struct Ghost {
    std::uint32_t cell, source;             // the source is the cell in the tile on that side, with the side in the upper 5 bits
    std::array<int, 3> side;
};
std::uint32_t bit(const std::array<int, 3>& d) { return static_cast<std::uint32_t>(d[0] + 1 + 3 * (d[1] + 1) + 9 * (d[2] + 1)); }
std::vector<Ghost> ghosts(const rf::TileGrid& g) {
    const U3 T = g.tile_shape();
    std::vector<Ghost> out;
    for (std::uint32_t n = 0; n < g.tile_cells(); ++n) {
        const U3 c = {n % T[0], n / T[0] % T[1], n / (T[0] * T[1])};
        std::array<int, 3> d{};
        U3 s = c;
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.spec().dim); ++a) {
            d[a] = c[a] < 2 ? -1 : c[a] < T[a] - 2 ? 0 : 1;
            s[a] = static_cast<std::uint32_t>(static_cast<int>(c[a]) - d[a] * 8);
        }
        if (d != std::array<int, 3>{}) out.push_back({n, (s[0] + T[0] * (s[1] + T[1] * s[2])) | bit(d) << 27, d});
    }
    return out;
}
Words neighbours(const rf::TileGrid& g) {
    Words out;
    for (const std::uint32_t id : g.slots())
        for (int z = -1; z <= 1; ++z)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    const std::uint32_t nb = g.spec().dim == 2 && z != 0 ? rf::kNoTile : g.neighbour(id, {x, y, z});
                    out.push_back(nb == rf::kNoTile ? rf::kNoTile : g.slot_of(nb));
                }
    return out;
}

template <class F>
void each_setup(F&& f) {
    for (const Setup& s : kSetups)
        for (const std::uint32_t parity : {0u, 1u}) {
            CAPTURE(std::string(s.lat));
            CAPTURE(parity);
            f(s, parity);
        }
}

}  // namespace

TEST_CASE("cell copies: pairs of cells carry everything that a cell holds, bit for bit") {
    Device d;
    each_setup([&](const Setup& s, std::uint32_t parity) {
        const U3 shape = {10, 7, turbolbm::lattice(s.lat).dim == 3 ? 6u : 1u};   // cells at the ends load through them
        Level v(d, copy_spec(s, shape, 0), parity);
        Words cells(volume(shape));
        for (std::uint32_t i = 0; i < cells.size(); ++i) cells[i] = i;
        std::shuffle(cells.begin(), cells.end(), std::mt19937(5));
        cells.resize(cells.size() / 4 * 2 - 2);   // a set of sources and one of destinations
        for (std::size_t i = 0; i < cells.size(); i += 2) v.cell(cells[i], cells[i + 1]);
        const auto list = d.make(cells);
        CHECK(v.differences(d) > 0u);   // the device has not copied yet
        rf::CellCopier copier(d.dev, v.spec);
        (void)copier.copy_pairs(*d.q, *list, 0, v.fields());
        (void)copier.copy_pairs(*d.q, *list, cells.size() / 2, v.fields());
        CHECK(v.differences(d) == 0u);
    });
}

TEST_CASE("cell copies: the ghost cells of a tile get the cells of the tile beside it, and no other cell changes") {
    Device d;
    each_setup([&](const Setup& s, std::uint32_t parity) {
        const rf::TileGrid g = tiles(turbolbm::lattice(s.lat).dim);
        const Words nb = neighbours(g);
        Level v(d, copy_spec(s, g.stored_shape(), g.tile_cells()), parity);
        const std::vector<Ghost> list = ghosts(g);
        Words cells;
        for (const Ghost& c : list) cells.insert(cells.end(), {c.cell, c.source});
        std::size_t copied = 0, none = 0;
        for (std::uint32_t t = 0; t < g.active(); ++t)
            for (const Ghost& c : list) {
                const std::uint32_t slot = nb[27 * t + bit(c.side)];
                ++(slot == rf::kNoTile ? none : copied);
                if (slot != rf::kNoTile) v.cell(slot * g.tile_cells() + (c.source & 0x7ffffffu), t * g.tile_cells() + c.cell);
            }
        CHECK(copied > 0u);
        CHECK(none > 0u);
        const auto bc = d.make(cells), bn = d.make(nb);
        CHECK(v.differences(d) > 0u);   // the device has not copied yet
        rf::CellCopier copier(d.dev, v.spec);
        (void)copier.copy_siblings(*d.q, *bc, list.size(), *bn, g.active(), v.fields());
        CHECK(v.differences(d) == 0u);
    });
}

TEST_CASE("cell copies: single populations between tiles, with a second source, and back") {
    Device d;
    each_setup([&](const Setup& s, std::uint32_t parity) {
        const rf::TileGrid g = tiles(turbolbm::lattice(s.lat).dim);
        const Words nb = neighbours(g);
        for (const bool scalar : {false, true}) {
            if (scalar && s.lat_g == nullptr) continue;
            for (const bool back : {false, true}) {
                CAPTURE(scalar);
                CAPTURE(back);
                Level v(d, copy_spec(s, g.stored_shape(), g.tile_cells()), parity);
                const int q = scalar ? v.spec.lat_g->q : v.spec.lat->q;
                Words slots;
                std::size_t second = 0;
                const std::vector<Ghost> all = ghosts(g);
                for (const Ghost& c : all) {
                    if (back && c.side != std::array<int, 3>{1, 0, 0}) continue;   // on one side every source belongs to one ghost cell
                    const std::uint32_t other = back ? 0xffffffffu : (c.source & 0x7ffffffu) | bit({-1, 0, 0}) << 27;   // any other side will do
                    slots.insert(slots.end(), {c.cell, static_cast<std::uint32_t>(c.cell % static_cast<std::uint32_t>(q)), c.source, c.cell % 3 == 0 ? other : 0xffffffffu});
                }
                const std::size_t per_tile = slots.size() / 4;
                for (std::uint32_t t = 0; t < g.active(); ++t)
                    for (std::size_t i = 0; i < slots.size(); i += 4) {
                        std::uint32_t source = slots[i + 2], slot = nb[27 * t + (source >> 27)];
                        if (slot == rf::kNoTile && slots[i + 3] != 0xffffffffu) {
                            source = slots[i + 3];
                            slot = nb[27 * t + (source >> 27)];
                            second += slot != rf::kNoTile;
                        }
                        if (slot == rf::kNoTile) continue;
                        const std::uint32_t here = t * g.tile_cells() + slots[i], there = slot * g.tile_cells() + (source & 0x7ffffffu);
                        v.population(scalar, back ? here : there, back ? there : here, static_cast<int>(slots[i + 1]));
                    }
                CHECK((second > 0u) == !back);
                const auto bs = d.make(slots), bn = d.make(nb);
                CHECK(v.differences(d) > 0u);
                rf::CellCopier copier(d.dev, v.spec);
                (void)copier.copy_slots(*d.q, scalar, *bs, per_tile, *bn, g.active(), v.fields(), {}, back);
                CHECK(v.differences(d) == 0u);
            }
        }
    });
}

TEST_CASE("cell copies: fields and lists that do not fit are refused") {
    Device d;
    Level v(d, copy_spec(kSetups[1], {8, 8, 1}, 0), 0);
    rf::CellCopier copier(d.dev, v.spec);
    const auto two = d.make({0, 1});
    CHECK_THROWS_AS((void)copier.copy_pairs(*d.q, *two, 2, v.fields()), turbolbm::Error);
    CHECK_THROWS_AS((void)copier.copy_siblings(*d.q, *two, 1, *two, 1, v.fields()), turbolbm::Error);   // a copier without tiles
    CHECK_THROWS_AS((void)copier.copy_slots(*d.q, false, *two, 1, *two, 1, v.fields()), turbolbm::Error);
    rf::CellFields less = v.fields();
    less.nut = nullptr;
    CHECK_THROWS_AS((void)copier.copy_pairs(*d.q, *two, 1, less), turbolbm::Error);
    less = v.fields();
    less.nut = two.get();   // smaller than the grid
    CHECK_THROWS_AS((void)copier.copy_pairs(*d.q, *two, 1, less), turbolbm::Error);
    {
        rf::CellCopySpec tiles = v.spec;
        tiles.tile_cells = 32;   // two tiles in the grid
        rf::CellCopier between(d.dev, tiles);
        const auto list = d.make(Words(4, 0)), none = d.make(Words(3 * 27, 0xffffffffu));
        between.copy_slots(*d.q, false, *list, 1, *none, 2, v.fields()).wait();
        CHECK_THROWS_AS((void)between.copy_slots(*d.q, false, *list, 1, *none, 3, v.fields()), turbolbm::Error);
        CHECK_THROWS_AS((void)between.copy_siblings(*d.q, *list, 1, *none, 3, v.fields()), turbolbm::Error);
    }
    rf::CellCopySpec s = v.spec;
    s.elem_f = 3;
    CHECK_THROWS_AS(rf::CellCopier(d.dev, s), turbolbm::Error);
    s = v.spec;
    s.shape = {0, 8, 1};
    CHECK_THROWS_AS(rf::CellCopier(d.dev, s), turbolbm::Error);
    CHECK(v.differences(d) == 0u);
}

TEST_CASE("cell order: a field in bricks in the plain order and back, for cell values of 1, 2 and 4 bytes") {
    Device d;
    for (const int dim : {2, 3}) {
        md::BlockGeometry b;
        b.owned = {24, 16, dim == 3 ? 8u : 1u};
        b.brick = md::tile_brick(dim, 8);
        const std::uint64_t n = volume(b.owned), stride = n + 5, components = 3;   // a gap after every component, which must stay as it is
        Words place(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const U3 c = {i % b.owned[0], i / b.owned[0] % b.owned[1], i / (b.owned[0] * b.owned[1])};
            std::uint64_t at = 0;
            for (int a = 0; a < 3; ++a) at += md::brick_axis_index(b.owned, b.brick, a, c[static_cast<std::size_t>(a)]);
            place[i] = static_cast<std::uint32_t>(at);
        }
        rf::CellOrder order(d.dev, b, 4);
        for (const std::uint32_t elem : {1u, 2u, 4u}) {
            CAPTURE(dim);
            CAPTURE(elem);
            std::mt19937 rng(elem);
            Words bricks(stride * components);
            for (std::uint32_t& w : bricks) w = static_cast<std::uint32_t>(rng()) >> (32 - 8 * elem);
            Words plain = bricks;
            for (std::uint64_t c = 0; c < components; ++c)
                for (std::uint64_t i = 0; i < n; ++i) plain[c * stride + i] = bricks[c * stride + place[i]];
            CHECK(plain != bricks);
            const auto field = d.make(bricks, elem);
            if (elem == 4) order.try_out(*d.q, *field, elem);
            CHECK(d.differences(*field, bricks, elem) == 0u);
            order.change(*d.q, *field, elem, components, stride, true);
            CHECK(d.differences(*field, plain, elem) == 0u);
            order.change(*d.q, *field, elem, components, stride, false);
            CHECK(d.differences(*field, bricks, elem) == 0u);
        }
        const auto field = d.make(Words(n, 0));
        CHECK_THROWS_AS(order.change(*d.q, *field, 8, 1, n, true), turbolbm::Error);
        CHECK_THROWS_AS(order.change(*d.q, *field, 4, 2, n, true), turbolbm::Error);   // one component only
        rf::CellOrder bytes(d.dev, b, 1);
        CHECK_THROWS_AS(bytes.change(*d.q, *field, 4, 1, n, true), turbolbm::Error);   // room for one byte per cell
        b.brick = {};
        CHECK_THROWS_AS(rf::CellOrder(d.dev, b, 4), turbolbm::Error);
    }
}
