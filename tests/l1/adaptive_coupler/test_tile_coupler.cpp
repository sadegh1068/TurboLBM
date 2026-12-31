// The coupler of tiles that fill a box against the coupler of a fixed patch over the same box, on raw buffers without a driver.
#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "base/f16.hpp"
#include "l1_device.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"
#include "sim/refine/tile_lists.hpp"

namespace {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using turbolbm::Lattice;
using I3 = std::array<int, 3>;
using U3 = std::array<std::uint32_t, 3>;
using Floats = std::vector<float>;

constexpr std::uint32_t B = 4, kWall = 1, kMovingWall = 2, kAdjacent = 4;
constexpr float kMark = 1.0e30f;

struct Case {
    const char *name, *lat, *lat_g;
    md::Elem storage;
    rf::LesMode les;
    char collision;   // s, t: two rates, m: matrix, c: cumulant
    bool moving, strain;
    bool buoyancy = false;
};
const Case kCases[] = {
    {"two rates with a scalar", "d2q9", "d2q5", md::Elem::f32, rf::LesMode::none, 't', false, false},
    {"16 bits, WALE", "d2q9", nullptr, md::Elem::f16s, rf::LesMode::wale, 's', false, false},
    {"Smagorinsky, moving walls", "d3q19", nullptr, md::Elem::f32, rf::LesMode::smagorinsky, 's', true, false},
    {"WALE with a scalar", "d3q19", "d3q7", md::Elem::f32, rf::LesMode::wale, 's', false, false},
    {"cumulant", "d3q27", nullptr, md::Elem::f32, rf::LesMode::none, 'c', false, false},
    {"matrix, moving walls, scalar", "d3q19", "d3q7", md::Elem::f16s, rf::LesMode::none, 'm', true, false},
    {"buoyancy, two rates", "d2q9", "d2q5", md::Elem::f32, rf::LesMode::none, 't', false, false, true},
    {"buoyancy, Smagorinsky, 16 bits", "d2q9", "d2q5", md::Elem::f16s, rf::LesMode::smagorinsky, 's', false, false, true},
    {"buoyancy, matrix", "d3q19", "d3q7", md::Elem::f32, rf::LesMode::none, 'm', false, false, true},
    {"buoyancy, cumulant", "d3q27", "d3q7", md::Elem::f32, rf::LesMode::none, 'c', false, false, true},
    {"strain in 2D", "d2q9", nullptr, md::Elem::f32, rf::LesMode::none, 's', false, true},
    {"strain, Smagorinsky", "d3q19", nullptr, md::Elem::f32, rf::LesMode::smagorinsky, 's', false, true},
};

std::uint64_t volume(const U3& n) { return static_cast<std::uint64_t>(n[0]) * n[1] * n[2]; }
std::uint32_t linear(const U3& n, const U3& c) { return c[0] + n[0] * (c[1] + n[1] * c[2]); }
std::uint32_t hash(std::uint32_t a, std::uint32_t b) {
    std::uint32_t h = a * 0x9e3779b1u ^ (b + 0x7f4a7c15u) * 0x85ebca6bu;
    h ^= h >> 15;
    h *= 0xc2b2ae35u;
    return h ^ h >> 13;
}
float draw(std::uint32_t a, std::uint32_t b, double size) { return static_cast<float>(size * (hash(a, b) / 4294967296.0 - 0.5)); }

// The scene: 5 x 4 x 4 tiles of 4 cells of the parent, periodic.
struct Scene {
    int dim;
    U3 parent, level;
    explicit Scene(int d) : dim(d), parent{5 * B, 4 * B, d == 3 ? 4 * B : 1}, level{10 * B, 8 * B, d == 3 ? 8 * B : 1} {}
    std::uint32_t wrap(const I3& c, const U3& n) const {
        U3 w{};
        for (std::size_t a = 0; a < 3; ++a) w[a] = static_cast<std::uint32_t>((c[a] % static_cast<int>(n[a]) + static_cast<int>(n[a])) % static_cast<int>(n[a]));
        return linear(n, w);
    }
    std::uint32_t parent_type(std::uint32_t n, bool moving) const {
        const std::uint32_t h = hash(n, 77) % 16;
        return h == 0 ? kWall : moving && h == 1 ? kMovingWall : moving && h < 8 ? kAdjacent : 0;
    }
    std::uint32_t type(std::uint32_t n) const { return hash(n, 78) % 14 == 0 ? kWall : 0; }
};

struct Rig {
    be::Device& dev = be::test_device();
    std::unique_ptr<be::Queue> q = dev.queue();
    template <class T>
    std::unique_ptr<be::Buffer> make(const std::vector<T>& v) {
        auto b = dev.allocate(be::BufferDesc{v.size() * sizeof(T)});
        q->write(*b, 0, v.size() * sizeof(T), v.data()).wait();
        return b;
    }
    std::unique_ptr<be::Buffer> make(const Floats& v, md::Elem e) {
        if (e == md::Elem::f32) return make(v);
        std::vector<std::uint16_t> h(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) h[i] = turbolbm::f16s_encode(v[i]);
        return make(h);
    }
    Floats get(be::Buffer& b, std::size_t n, md::Elem e = md::Elem::f32) {
        Floats out(n);
        if (e == md::Elem::f32) {
            q->read(b, 0, n * 4, out.data()).wait();
            return out;
        }
        std::vector<std::uint16_t> h(n);
        q->read(b, 0, n * 2, h.data()).wait();
        for (std::size_t i = 0; i < n; ++i) out[i] = turbolbm::f16s_decode(h[i]);
        return out;
    }
};

// Where a level keeps its cells: a fixed patch, or tiles in one of their two forms.
struct Place {
    const Scene& scene;
    U3 shape{};
    I3 lo{};                                 // patch: the cell of the level at its first stored cell
    std::unique_ptr<rf::TileGrid> grid;      // tiles
    std::vector<std::uint32_t> links;

    std::uint64_t cells() const { return grid ? grid->stored_cells() : volume(shape); }
    // f(cell of the level, stored cell, layer): the stored cells, layer 0 inside, 1 and 2 the ghost layers. Tiles: `all` false leaves out the ghost cells that a tile holds.
    template <class F>
    void each(F&& f, bool all = false) const {
        const int d3 = scene.dim == 3 ? 1 : 0;
        if (!grid) {
            for (std::uint32_t n = 0; n < volume(shape); ++n) {
                const I3 c = {static_cast<int>(n % shape[0]), static_cast<int>(n / shape[0] % shape[1]), static_cast<int>(n / (shape[0] * shape[1]))};
                int layer = 0;
                for (int a = 0; a < scene.dim; ++a) layer = std::max({layer, 2 - c[static_cast<std::size_t>(a)], c[static_cast<std::size_t>(a)] + 3 - static_cast<int>(shape[static_cast<std::size_t>(a)])});
                f(scene.wrap({c[0] + lo[0], c[1] + lo[1], c[2] + lo[2]}, scene.level), n, layer);
            }
            return;
        }
        const int T = 2 * static_cast<int>(B) + 4;
        for (std::uint32_t s = 0; s < grid->active(); ++s)
            for (int z = 0; z < (d3 ? T : 1); ++z)
                for (int y = 0; y < T; ++y)
                    for (int x = 0; x < T; ++x) {
                        const I3 c = {x, y, z};
                        const U3 at = grid->index(grid->slots()[s]);
                        I3 global{};
                        int layer = 0;
                        for (std::size_t a = 0; a < static_cast<std::size_t>(scene.dim); ++a) {
                            layer = std::max({layer, 2 - c[a], c[a] + 3 - T});
                            global[a] = static_cast<int>(at[a] * 2 * B) + c[a] - 2;
                        }
                        const std::uint32_t n = scene.wrap(global, scene.level);
                        if (!all && layer != 0 && grid->locate({n % scene.level[0], n / scene.level[0] % scene.level[1], n / (scene.level[0] * scene.level[1])}) != rf::kNoTile) continue;
                        f(n, grid->stored(s, {static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z)}), layer);
                    }
    }
    // The element that a load of population k of the cell takes: `linked` as a step of linked tiles does, else within the stack of cells.
    std::uint64_t load(const Lattice& lat, std::uint32_t cell, std::uint32_t stored, int k, bool linked) const {
        const md::SlotRef r = md::slot_tables(lat).load[0][static_cast<std::size_t>(k)];
        const auto& d = lat.c[static_cast<std::size_t>(r.dir)];
        const std::uint64_t base = static_cast<std::uint64_t>(r.slot) * cells();
        if (grid && grid->spec().whole) {
            const U3& n = scene.level;
            const std::uint32_t m = scene.wrap({static_cast<int>(cell % n[0]) + d[0], static_cast<int>(cell / n[0] % n[1]) + d[1], static_cast<int>(cell / (n[0] * n[1])) + d[2]}, n);
            return base + grid->at({m % n[0], m / n[0] % n[1], m / (n[0] * n[1])});
        }
        const U3 n = grid ? grid->stored_shape() : shape;
        const I3 c = {static_cast<int>(stored % n[0]), static_cast<int>(stored / n[0] % n[1]), static_cast<int>(stored / (n[0] * n[1]))};
        if (!linked || !grid) return base + scene.wrap({c[0] + d[0], c[1] + d[1], c[2] + d[2]}, n);
        const std::size_t last = scene.dim == 3 ? 2 : 1;
        const int T = static_cast<int>(n[0]), in = T - 4;
        std::uint32_t tile = static_cast<std::uint32_t>(c[last] / T);
        I3 own = c;
        own[last] %= T;
        I3 m = {own[0] + d[0], own[1] + d[1], own[2] + d[2]};
        const auto beside = [&](const I3& p, I3& s) {
            for (std::size_t a = 0; a < 3; ++a) s[a] = a >= static_cast<std::size_t>(scene.dim) ? 0 : p[a] < 2 ? -1 : p[a] < T - 2 ? 0 : 1;
            return links[27 * tile + static_cast<std::uint32_t>(13 + s[0] + 3 * s[1] + 9 * s[2])];
        };
        I3 s{};
        beside(m, s);
        std::uint32_t to = tile;
        if (s != I3{0, 0, 0} && (to = beside(m, s)) == rf::kNoTile) {
            I3 o = own;
            if (r.dir == 0)
                for (std::size_t a = 0; a < 3; ++a) o[a] -= lat.c[static_cast<std::size_t>(k)][a];
            to = beside(o, s);
            if (s == I3{0, 0, 0}) to = tile;
            if (to == rf::kNoTile) {
                to = tile;
                s = {0, 0, 0};
            }
        }
        for (std::size_t a = 0; a < 3; ++a) m[a] -= in * s[a];
        m[last] += static_cast<int>(to) * T;
        return base + linear(n, {static_cast<std::uint32_t>(m[0]), static_cast<std::uint32_t>(m[1]), static_cast<std::uint32_t>(m[2])});
    }
    Floats populations(const Lattice& lat, std::uint32_t seed) const {
        Floats out(cells() * static_cast<std::uint64_t>(lat.q), 0.0f);
        std::map<std::uint64_t, float> seen;
        each([&](std::uint32_t cell, std::uint32_t stored, int layer) {
            if (layer == 2) return;
            for (int k = 0; k < lat.q; ++k) {
                const float v = draw(cell, seed + static_cast<std::uint32_t>(k), 0.1 * lat.w[static_cast<std::size_t>(k)]);
                const std::uint64_t at = load(lat, cell, stored, k, true);
                if (const auto [it, first] = seen.emplace(at, v); !first && it->second != v) FAIL_CHECK("two populations at one place");
                out[at] = v;
            }
        });
        return out;
    }
};

// A level with its coupler and its buffers.
struct Level {
    Rig& r;
    const Case& c;
    Place place;
    rf::CouplerSpec sp;
    std::unique_ptr<rf::RefinementCoupler> coupler;
    std::unique_ptr<rf::TileLists> lists;
    std::unique_ptr<be::Buffer> f, g, ct, nut, reg, links;

    Level(Rig& rig, const Case& cas, const Scene& scene, int form, U3 lo, U3 hi) : r(rig), c(cas), place{scene, {}, {}, nullptr, {}} {   // form 0: patch, 1: linked tiles, 2: stored whole
        const bool d3 = scene.dim == 3;
        sp.lat = &turbolbm::lattice(c.lat);
        sp.storage_c = sp.storage_f = sp.storage_g_c = sp.storage_g_f = c.storage;
        sp.kind_mask_c = sp.kind_mask_f = 3;
        sp.les_mode = c.les;
        sp.les_cs = 0.17;
        sp.shape_c = scene.parent;
        sp.tau_c = 0.62;
        sp.tau_f = 0.74;
        sp.force_c = {1e-4, -2e-4, d3 ? 5e-5 : 0.0};
        sp.force_f = {5e-5, -1e-4, d3 ? 2.5e-5 : 0.0};
        sp.trt = c.collision == 't';
        sp.trt_lambda = 0.1875;
        sp.cumulant = c.collision == 'c';
        sp.tau2_c = 0.8;
        sp.tau2_f = 1.1;
        const std::size_t q = static_cast<std::size_t>(sp.lat->q);
        if (c.collision == 'm') {
            for (std::size_t i = 0; i < q * q; ++i) sp.mrt_neq_c2f.push_back(draw(static_cast<std::uint32_t>(i), 5, 0.2) + (i % (q + 1) == 0 ? 0.6 : 0.0));
            sp.mrt_neq_f2c = sp.mrt_neq_c2f;
        }
        if (c.lat_g != nullptr) {
            sp.lat_g = &turbolbm::lattice(c.lat_g);
            sp.tauT_c = 0.8;
            sp.tauT_f = 1.1;
            sp.T_ref = 1.0;
            sp.buoyancy = c.buoyancy;
            sp.beta = 0.7;
            sp.T0 = 0.9;
            sp.gravity_c = {3e-3, -4e-3, d3 ? 2e-3 : 0.0};
            sp.gravity_f = {1.5e-3, -2e-3, d3 ? 1e-3 : 0.0};
        }
        sp.moving_wall = c.moving;
        sp.kind_moving_wall_c = kMovingWall;
        sp.moving_adj_mask_c = sp.moving_adj_set_c = kAdjacent;
        sp.strain = c.strain;
        if (form == 0) {
            for (std::size_t a = 0; a < 3; ++a) {
                const bool on = a < static_cast<std::size_t>(scene.dim);
                sp.lo[a] = on ? lo[a] : 0;
                sp.hi[a] = on ? hi[a] : 1;
                sp.pad_lo[a] = sp.pad_hi[a] = on ? 2 : 0;
                sp.shape_f[a] = on ? 2 * (hi[a] - lo[a]) + 4 : 1;
                place.lo[a] = on ? 2 * static_cast<int>(lo[a]) - 2 : 0;
            }
            place.shape = sp.shape_f;
            coupler = std::make_unique<rf::RefinementCoupler>(r.dev, sp);
        } else {
            rf::TileSpec t;
            t.dim = scene.dim;
            t.block = B;
            t.root = scene.parent;
            t.periodic = {true, true, true};
            t.capacity = 8;
            t.whole = form == 2;
            place.grid = std::make_unique<rf::TileGrid>(t);
            std::vector<std::uint32_t> ids;
            for (std::uint32_t id = 0; id < place.grid->candidate_count(); ++id) {
                const U3 at = place.grid->index(id);
                bool in = true;
                for (std::size_t a = 0; a < static_cast<std::size_t>(scene.dim); ++a) in = in && at[a] * B >= lo[a] && at[a] * B < hi[a];
                if (in) ids.push_back(id);
            }
            if (form == 1) std::reverse(ids.begin(), ids.end());
            place.grid->assign(ids);
            sp.tiles = B;
            sp.whole = form == 2;
            sp.pad_lo = sp.pad_hi = {2, 2, d3 ? 2u : 0u};
            sp.shape_f = place.grid->stored_shape();
            sp.brick_f = place.grid->brick();
            lists = std::make_unique<rf::TileLists>(t);
            coupler = std::make_unique<rf::RefinementCoupler>(r.dev, sp);
            rf::TileTables tables = lists->tables(*place.grid, nullptr, false);
            if (c.strain) tables.edge = lists->edge_cells(*place.grid, nullptr);
            coupler->set_tiles(*r.q, tables);
            if (form == 1) {
                place.links = lists->neighbours(*place.grid);
                links = r.make(place.links);
            }
            coupler->set_links(nullptr, links.get());
        }
        f = r.make(place.populations(*sp.lat, 100), c.storage);
        if (sp.lat_g != nullptr) g = r.make(place.populations(*sp.lat_g, 200), c.storage);
        std::vector<std::uint8_t> types(place.cells(), 0);
        place.each([&](std::uint32_t cell, std::uint32_t stored, int) { types[stored] = static_cast<std::uint8_t>(scene.type(cell)); }, true);
        ct = r.make(types);
        if (c.les == rf::LesMode::wale) {
            Floats v(place.cells(), 0.0f);
            place.each([&](std::uint32_t cell, std::uint32_t stored, int) { v[stored] = 0.01f + draw(cell, 300, 0.01); });
            nut = r.make(v);
        }
        if (c.strain) reg = r.make(Floats(6 * place.cells(), 7.0f));
    }
    // Population k of every cell of the layers [from, to], by its cell of the level.
    std::map<std::uint32_t, Floats> read(bool scalar, int from, int to) {
        const Lattice& lat = scalar ? *sp.lat_g : *sp.lat;
        const Floats all = r.get(scalar ? *g : *f, place.cells() * static_cast<std::uint64_t>(lat.q), c.storage);
        std::map<std::uint32_t, Floats> out;
        place.each([&](std::uint32_t cell, std::uint32_t stored, int layer) {
            if (layer < from || layer > to) return;
            Floats v;
            for (int k = 0; k < lat.q; ++k) v.push_back(all[place.load(lat, cell, stored, k, layer == 0)]);
            out[cell] = v;
        });
        return out;
    }
};

struct Parent {
    Floats f, g, nut, u, reg;
    std::vector<std::uint8_t> types;
    std::unique_ptr<be::Buffer> bf, bg, bct, bnut, bu, breg;
    Parent(Rig& r, const Case& c, const Scene& s, std::uint32_t seed) {
        const std::uint32_t n = static_cast<std::uint32_t>(volume(s.parent));
        const Lattice& lat = turbolbm::lattice(c.lat);
        const auto fill = [&](const Lattice& l, std::uint32_t with) {
            Floats v;
            for (int k = 0; k < l.q; ++k)
                for (std::uint32_t i = 0; i < n; ++i) v.push_back(draw(i, with + static_cast<std::uint32_t>(k), 0.05 * l.w[static_cast<std::size_t>(k)]));
            return v;
        };
        bf = r.make(f = fill(lat, seed), c.storage);
        if (c.lat_g != nullptr) bg = r.make(g = fill(turbolbm::lattice(c.lat_g), seed + 50), c.storage);
        for (std::uint32_t i = 0; i < n; ++i) types.push_back(static_cast<std::uint8_t>(c.strain ? 0 : s.parent_type(i, c.moving)));
        bct = r.make(types);
        for (std::uint32_t i = 0; i < n; ++i) nut.push_back(0.01f + draw(i, seed + 90, 0.01));
        if (c.les == rf::LesMode::wale) bnut = r.make(nut);
        for (std::uint32_t i = 0; i < 3 * n; ++i) u.push_back(draw(i, 91, 0.1));
        if (c.moving) bu = r.make(u);
        for (std::uint32_t k = 0; k < 6; ++k)   // linear in space, for which the interpolation is exact
            for (std::uint32_t i = 0; i < n; ++i) reg.push_back(static_cast<float>(k) + 0.125f * static_cast<float>(i % s.parent[0]) + 0.25f * static_cast<float>(i / s.parent[0] % s.parent[1]) - 0.5f * static_cast<float>(i / (s.parent[0] * s.parent[1])));
        if (c.strain) breg = r.make(reg);
    }
};

// Bit by bit on the devices whose compiler contracts as the text of the tiles is written; elsewhere up to the rounding of a fused operation.
struct Compare {
    bool exact;
    double most;
    std::size_t cells = 0, bad = 0;
    double worst = 0.0;
    Compare(Rig& r, const Case& c) : exact(r.dev.info().platform.find("NVIDIA") != std::string::npos), most(c.storage == md::Elem::f32 ? 2e-7 : 1e-4) {}
    void operator()(float got, float want) {
        ++cells;
        const double d = std::fabs(static_cast<double>(got) - want);
        worst = std::max(worst, d);
        bad += exact ? (std::memcmp(&got, &want, 4) != 0 ? 1u : 0u) : (d <= most ? 0u : 1u);
    }
    void check(const char* what) {
        INFO(std::string(what), ": ", bad, " of ", cells, " differ, at most by ", worst);
        CHECK(cells > 0u);
        CHECK(bad == 0u);
    }
};

}

TEST_CASE("Tiles that fill a box exchange the same values with their parent as a fixed patch over the box") {
    Rig r;
    for (const Case& c : kCases)
        for (const int form : {1, 2}) {
            CAPTURE(std::string(c.name));
            CAPTURE(form);
            const Scene scene(turbolbm::lattice(c.lat).dim);
            const bool wale = c.les == rf::LesMode::wale, scalar = c.lat_g != nullptr;
            Parent now(r, c, scene, 1000), next(r, c, scene, 2000), next2(r, c, scene, 2000);   // the parent at both ends of its step; the last one for the patch
            Level patch(r, c, scene, 0, {B, B, B}, {3 * B, 3 * B, 3 * B}), tiles(r, c, scene, form, {B, B, B}, {3 * B, 3 * B, 3 * B});
            Level source(r, c, scene, 0, {B, B, B}, {3 * B, 3 * B, 3 * B}), source2(r, c, scene, form, {B, B, B}, {3 * B, 3 * B, 3 * B});   // the levels at the end of the step, for the restriction
            const auto snapshot = [&](Level& l, int slot, Parent& p) { l.coupler->snap_coarse(*r.q, slot, *p.bf, *p.bct, 0, {}, p.bnut.get(), p.bg.get(), 0, p.bu.get()).wait(); };
            const auto ghosts = [&](Level& l, float alpha) { l.coupler->coarse_to_fine(*r.q, alpha, *l.f, *l.ct, 0, {}, l.g.get(), 0, l.nut.get(), l.reg.get()).wait(); };
            const std::map<std::uint32_t, Floats> old[2] = {patch.read(false, 1, 2), scalar ? patch.read(true, 1, 2) : std::map<std::uint32_t, Floats>{}};
            const auto compare = [&](const char* what) {
                for (const bool s : {false, true}) {
                    if (s && !scalar) continue;
                    Compare same(r, c);
                    const auto got = tiles.read(s, 1, 2), want = patch.read(s, 1, 2);
                    REQUIRE(got.size() == want.size());
                    std::size_t left = 0;
                    for (const auto& [cell, v] : want) {
                        if (scene.type(cell) != 0) {
                            if (form == 2) CHECK(got.at(cell) == old[s].at(cell));
                            continue;
                        }
                        if (v == old[s].at(cell)) {   // no value from the parent: a patch leaves such a cell alone, a tile takes the mean of the fluid cells around it
                            ++left;
                            CHECK(got.at(cell) != v);
                            continue;
                        }
                        for (std::size_t k = 0; k < v.size(); ++k) same(got.at(cell)[k], v[k]);
                    }
                    CHECK(left < want.size() / 20);
                    same.check(what);
                }
            };
            for (Level* l : {&patch, &tiles}) {
                snapshot(*l, 0, now);
                snapshot(*l, 1, next);
                ghosts(*l, 0.5f);
            }
            compare("ghost cells in the middle of the step");
            if (wale) {
                Compare same(r, c);
                const Floats got = r.get(*tiles.nut, tiles.place.cells()), want = r.get(*patch.nut, patch.place.cells());
                std::map<std::uint32_t, float> outer;
                patch.place.each([&](std::uint32_t cell, std::uint32_t stored, int layer) {
                    if (layer == 2) outer[cell] = want[stored];
                });
                tiles.place.each([&](std::uint32_t cell, std::uint32_t stored, int) {
                    if (outer.count(cell) != 0 && scene.type(cell) == 0) same(got[stored], outer[cell]);
                });
                same.check("eddy viscosity of the outermost ghost cells");
            }
            if (c.strain) {
                const Floats got = r.get(*tiles.reg, 6 * tiles.place.cells());
                std::size_t bad = 0;
                tiles.place.each([&](std::uint32_t cell, std::uint32_t stored, int layer) {
                    const bool marked = layer != 0 && scene.type(cell) == 0;
                    for (std::uint64_t k = 0; k < 6; ++k) bad += got[k * tiles.place.cells() + stored] == (!marked ? 7.0f : k == 0 ? kMark : 0.0f) ? 0u : 1u;
                });
                CHECK(bad == 0u);
            }

            // The restriction: all covered cells, then only those that the next step of the parent can carry to the edge, with the next snapshot made on the way.
            const auto restrict_to = [&](Level& l, rf::RefinementCoupler& by, Parent& p, bool part) {
                by.fine_to_coarse(*r.q, *p.bf, *p.bct, 0, *l.f, *l.ct, 0, {}, l.nut.get(), p.bg.get(), 0, l.g.get(), 0, part, l.sp.tiles != 0 ? p.bu.get() : nullptr).wait();
            };
            restrict_to(source, *patch.coupler, next2, false);
            const std::size_t n = next.f.size(), ng = next.g.size();
            const Floats want = r.get(*next2.bf, n, c.storage), want_g = scalar ? r.get(*next2.bg, ng, c.storage) : Floats{};
            restrict_to(source2, *tiles.coupler, next, true);
            const Floats before = r.get(*Parent(r, c, scene, 2000).bf, n, c.storage), part = r.get(*next.bf, n, c.storage);
            std::size_t kept = 0, inside = 0;
            Compare some(r, c);
            for (std::size_t i = 0; i < n; ++i) {
                if (part[i] == before[i] && part[i] != want[i]) ++kept;
                else some(part[i], want[i]);
            }
            some.check("restriction near the edge");
            for (std::uint32_t i = 0; i < volume(scene.parent); ++i) {   // the covered cells further than two cells from the edge
                bool in = next.types[i] == 0 || next.types[i] == kAdjacent;
                const U3 at = {i % scene.parent[0], i / scene.parent[0] % scene.parent[1], i / (scene.parent[0] * scene.parent[1])};
                for (std::size_t a = 0; a < static_cast<std::size_t>(scene.dim); ++a) in = in && at[a] >= B + 2 && at[a] < 3 * B - 2;
                inside += in ? 1u : 0u;
            }
            CHECK(kept == inside * static_cast<std::size_t>(patch.sp.lat->q));
            tiles.coupler->swap_snapshots();
            ghosts(tiles, 0.0f);
            snapshot(patch, 0, next2);
            ghosts(patch, 0.0f);
            compare("ghost cells at the start of the next step");
            Parent again(r, c, scene, 2000);
            restrict_to(source2, *tiles.coupler, again, false);
            Compare all(r, c);
            const Floats full = r.get(*again.bf, n, c.storage), full_g = scalar ? r.get(*again.bg, ng, c.storage) : Floats{};
            for (std::size_t i = 0; i < n; ++i) all(full[i], want[i]);
            for (std::size_t i = 0; i < full_g.size(); ++i) all(full_g[i], want_g[i]);
            all.check("restriction");
            CHECK(want != before);
        }
}

TEST_CASE("A new tile gets the values that the ghost cells of a fixed patch get at the same places") {
    Rig r;
    for (const Case& c : kCases)
        for (const int form : {1, 2}) {
            CAPTURE(std::string(c.name));
            CAPTURE(form);
            const Scene scene(turbolbm::lattice(c.lat).dim);
            Parent now(r, c, scene, 1000);
            Level patch(r, c, scene, 0, {B + 2, B + 2, B + 2}, {2 * B + 2, 2 * B + 2, 2 * B + 2}), tiles(r, c, scene, form, {B, B, B}, {3 * B, 3 * B, 3 * B});   // all ghost cells of the patch lie in the tiles
            const std::map<std::uint32_t, Floats> old[2] = {patch.read(false, 1, 2), c.lat_g != nullptr ? patch.read(true, 1, 2) : std::map<std::uint32_t, Floats>{}};
            patch.coupler->snap_coarse(*r.q, 0, *now.bf, *now.bct, 0, {}, now.bnut.get(), now.bg.get(), 0, now.bu.get()).wait();
            patch.coupler->snap_coarse(*r.q, 1, *now.bf, *now.bct, 0, {}, now.bnut.get(), now.bg.get(), 0, now.bu.get()).wait();
            patch.coupler->coarse_to_fine(*r.q, 0.0f, *patch.f, *patch.ct, 0, {}, patch.g.get(), 0, patch.nut.get(), patch.reg.get()).wait();
            if (c.strain) {
                const std::vector<std::uint32_t> edge = tiles.lists->edge_cells(*tiles.place.grid, nullptr);
                Parent other(r, c, scene, 1000);
                Level same(r, c, scene, 0, {B, B, B}, {3 * B, 3 * B, 3 * B});
                tiles.coupler->mark_edge(*r.q, *now.bct, *now.breg).wait();
                same.coupler->mark_edge(*r.q, *other.bct, *other.breg).wait();
                CHECK(r.get(*now.breg, now.reg.size()) == r.get(*other.breg, now.reg.size()));
                CHECK(tiles.coupler->edge_cell_count() == edge.size() / 4);
            }
            rf::RefinementCoupler::FillFields f;
            f.pop_c = now.bf.get();
            f.ct_c = now.bct.get();
            f.nut_c = now.bnut.get();
            f.g_c = now.bg.get();
            f.u_c = now.bu.get();
            f.reg_c = now.breg.get();
            f.pop_f = tiles.f.get();
            f.ct_f = tiles.ct.get();
            f.nut_f = tiles.nut.get();
            f.g_f = tiles.g.get();
            f.reg_f = tiles.reg.get();
            if (form == 1) {   // a fill writes within the stack of cells; the links are followed by a copy that is not tested here
                tiles.place.links.assign(tiles.place.links.size(), rf::kNoTile);
            }
            tiles.coupler->fill_tiles(*r.q, *tiles.place.grid, nullptr, tiles.place.grid->slots(), f);
            for (const bool s : {false, true}) {
                if (s && c.lat_g == nullptr) continue;
                Compare same(r, c);
                const auto got = tiles.read(s, 0, 0), want = patch.read(s, 1, 2);
                for (const auto& [cell, v] : want)
                    if (scene.type(cell) == 0 && v != old[s].at(cell))   // as above
                        for (std::size_t k = 0; k < v.size(); ++k) same(got.at(cell)[k], v[k]);
                for (const auto& [cell, v] : got)
                    if (scene.type(cell) != 0) CHECK(std::all_of(v.begin(), v.end(), [](float x) { return x == 0.0f; }));
                same.check("filled cells");
            }
            if (c.strain) {
                const Floats got = r.get(*tiles.reg, 6 * tiles.place.cells()), up = r.get(*now.breg, now.reg.size());
                const U3 n = scene.parent;
                std::size_t marked = 0, bad = 0;
                tiles.place.each([&](std::uint32_t cell, std::uint32_t stored, int layer) {
                    if (layer != 0) return;
                    const U3 at = {cell % scene.level[0], cell / scene.level[0] % scene.level[1], cell / (scene.level[0] * scene.level[1])};
                    const I3 p = {static_cast<int>(at[0] / 2), static_cast<int>(at[1] / 2), scene.dim == 3 ? static_cast<int>(at[2] / 2) : 0};
                    bool mark = false;
                    for (int dz = scene.dim == 3 ? -1 : 0; dz <= (scene.dim == 3 ? 1 : 0); ++dz)
                        for (int dy = -1; dy <= 1; ++dy)
                            for (int dx = -1; dx <= 1; ++dx) mark = mark || up[scene.wrap({p[0] + dx, p[1] + dy, p[2] + dz}, n)] == kMark;
                    const bool fluid = scene.type(cell) == 0;
                    marked += fluid && mark ? 1u : 0u;
                    if (fluid && mark) {
                        bad += got[stored] == kMark ? 0u : 1u;
                        return;
                    }
                    for (std::uint32_t k = 0; k < 6; ++k) {
                        const auto half = [](std::uint32_t i) { return 0.5 * i - 0.25; };   // the centre of a cell of the level in cells of the parent
                        const double want = fluid ? 0.5 * (k + 0.125 * half(at[0]) + 0.25 * half(at[1]) - (scene.dim == 3 ? 0.5 * half(at[2]) : 0.0)) : 0.0;
                        bad += std::fabs(got[k * tiles.place.cells() + stored] - want) < 1e-5 ? 0u : 1u;
                    }
                });
                CHECK(bad == 0u);
                CHECK(marked > 0u);
            }
        }
}
