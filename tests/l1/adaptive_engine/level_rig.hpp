#pragma once

/* A short way to a Flow, sets of tiles and walls that lie awkwardly, and what the tests of tile levels compare. The storage of the levels is that of TURBOLBM_TEST_TILES. */

#include <algorithm>

#include "rig.hpp"

namespace adaptive_rig {

inline Flow flow(const char* lattice, const char* collision, const char* subgrid = "", md::Elem storage = md::Elem::f32, bool scalar = false, bool force = false) {
    Flow f;
    f.lattice = lattice;
    f.collision = collision;
    f.subgrid = subgrid;
    f.storage = storage;
    f.scalar = scalar;
    f.force = force;
    f.root = f.dim() == 2 ? U3{16, 8, 1} : U3{8, 12, 8};
    return f;
}

inline Diff roots(rf::MultiLevelEngine& t, rf::MultiLevelEngine& s, const Flow& f, U3 shift) {
    Diff d;
    const std::size_t N = static_cast<std::size_t>(f.root[0]) * f.root[1] * f.root[2];
    const auto lin = [&](const U3& c) { return c[0] + f.root[0] * (c[1] + static_cast<std::size_t>(f.root[1]) * c[2]); };
    for (const std::string& set : sets_of(f)) {
        const std::vector<float> a = t.driver(0).incoming(set), b = s.driver(0).incoming(set);
        for (const U3& c : box_cells(f.root)) {
            const U3 m = {(c[0] + shift[0]) % f.root[0], (c[1] + shift[1]) % f.root[1], (c[2] + shift[2]) % f.root[2]};
            compare(d, a, N, lin(m), b, N, lin(c));
        }
    }
    return d;
}

/* The populations of the interior cells, by tile. */
inline std::vector<std::vector<float>> of_tiles(rf::MultiLevelEngine& ml, std::uint32_t l, const Flow& f, const std::vector<std::uint32_t>& ids) {
    std::vector<std::vector<float>> out;
    const rf::TileGrid& g = ml.tile_grid(l);
    const std::size_t N = static_cast<std::size_t>(g.stored_cells());
    const U3 T = g.tile_shape();
    for (const std::string& s : sets_of(f)) {
        const std::vector<float> v = ml.driver(l).incoming(s);
        for (const std::uint32_t id : ids) {
            std::vector<float> t;
            for (const U3& c : box_cells(T)) {
                bool inside = true;
                for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) inside = inside && c[a] >= 2 && c[a] < T[a] - 2;
                if (inside)
                    for (std::size_t k = 0; k < v.size() / N; ++k) t.push_back(v[k * N + g.stored(g.slot_of(id), c)]);
            }
            out.push_back(std::move(t));
        }
    }
    return out;
}

inline bool same(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].size() != b[i].size() || a[i].empty() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * 4) != 0) return false;
    return true;
}

/* Walls whose fine cells differ from the root cells: a slab, a ball, and two thin plates that only the cells of level 1 see, on both sides of the centre of a root cell. */
inline Solid shapes(const Flow& f) {
    const bool flat = f.dim() == 2;
    return [flat](std::uint32_t level, U3 c) {
        double x[3] = {0, 0, 0};
        for (std::size_t a = 0; a < 3; ++a) x[a] = (c[a] + 0.5) / (1u << level);
        const double lo = flat ? 7.4 : 3.4, r = flat ? 2.6 : 2.1;
        const double b[3] = {x[0] - (flat ? 20.3 : 10.3), x[1] - (flat ? 20.7 : 10.7), flat ? 0.0 : x[2] - 9.6};
        const bool plate = (std::abs(x[1] - 13.25) < 0.1 || std::abs(x[1] - 13.75) < 0.1) && x[0] > 5.0 && x[0] < 10.0;
        return (x[1] > lo && x[1] < lo + 2.2) || b[0] * b[0] + b[1] * b[1] + b[2] * b[2] < r * r || plate;
    };
}

/* An L on level 1, so that ghost cells of the parent lie beside outer cells of a neighbour tile, with a smaller L on level 2. */
inline Sets two_ells(const Flow& f) {
    const bool flat = f.dim() == 2;
    const auto ell = [&](std::uint32_t level, std::uint32_t lo, std::uint32_t mid, std::uint32_t hi) {
        const rf::TileGrid g(tile_spec(f, level, 1));
        std::vector<std::uint32_t> v = box_tiles(g, {lo, lo, flat ? 0 : lo}, {hi, mid, flat ? 1 : hi});
        for (const std::uint32_t id : box_tiles(g, {lo, mid, flat ? 0 : lo}, {mid, hi, flat ? 1 : mid})) v.push_back(id);
        return v;
    };
    return flat ? Sets{ell(1, 1, 5, 7), ell(2, 3, 6, 9)} : Sets{ell(1, 0, 3, 4), ell(2, 1, 3, 5)};
}

inline Sets backwards(Sets s) {
    for (auto& v : s) std::reverse(v.begin(), v.end());
    return s;
}

inline std::vector<std::uint32_t> room(const Sets& s) {
    std::vector<std::uint32_t> v;
    for (const auto& l : s) v.push_back(static_cast<std::uint32_t>(l.size() + 1));
    return v;
}

/* While `on`, every ghost cell that another tile holds becomes NaN before each step of the level above: nothing may read them when the tiles are linked, which is so in a run of more than one step. (After
   that step the parent writes its ghost cells, whose populations partly lie in the memory of the others.) */
inline void spoil_linked(rf::MultiLevelEngine& ml, const bool& on) {
    ml.set_before_step([&ml, &on](std::size_t above) {
        const std::size_t level = above + 1;
        if (!on || level > ml.tile_levels() || ml.tile_grid(level).spec().whole || ml.tile_grid(level).active() == 0) return;
        const rf::TileGrid& g = ml.tile_grid(level);
        const std::vector<U3> cells = tile_cells(g);
        const std::size_t N = static_cast<std::size_t>(g.stored_cells());
        sm::Driver& d = ml.driver(level);
        for (const char* name : {"f", "g", "u", "wale_nu_t", "reg_s"}) {
            const md::FieldSpec* f = ml.built_model(level).registry.fields.find(name);
            if (f == nullptr) continue;
            const std::size_t e = md::elem_bytes(f->elem);
            std::vector<std::byte> v(N * f->components * e);
            d.queue().read(d.buffer(name), 0, v.size(), v.data()).wait();
            for (std::size_t i = 0; i < cells.size(); ++i) {
                const std::uint32_t owner = g.locate(cells[i]);
                if (owner == rf::kNoTile || owner == i) continue;
                for (std::size_t k = 0; k < f->components; ++k) std::memset(v.data() + (k * N + i) * e, 0xff, e);
            }
            (void)d.queue().write(d.buffer(name), 0, v.size(), v.data());
        }
    });
}

}
