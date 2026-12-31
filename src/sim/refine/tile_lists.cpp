#include "sim/refine/tile_lists.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "base/parallel.hpp"
#include "model/gen_streaming/slot_tables.hpp"

namespace turbolbm::sim::refine {

namespace {

constexpr std::int32_t kUnset = std::numeric_limits<std::int32_t>::min(), kOutside = -1;

/* The side of a tile towards the neighbour d as a number below 27; 13 is the tile itself. */
std::uint32_t bit(const std::array<int, 3>& d) { return static_cast<std::uint32_t>(d[0] + 1 + 3 * (d[1] + 1 + 3 * (d[2] + 1))); }

/* The candidates around `id` by side, in use or not; kNoTile outside a domain that is not periodic. */
std::array<std::uint32_t, 27> around(const TileGrid& grid, std::uint32_t id) {
    const std::array<std::uint32_t, 3> v = grid.index(id), n = grid.candidates();
    std::array<std::array<std::uint32_t, 3>, 3> at{};
    std::uint32_t stride = 1;
    for (std::size_t a = 0; a < 3; ++a) {
        const bool on = a < static_cast<std::size_t>(grid.spec().dim), wrap = on && grid.spec().periodic[a];
        at[a][1] = v[a] * stride;
        at[a][0] = on && v[a] > 0 ? (v[a] - 1) * stride : wrap ? (n[a] - 1) * stride : kNoTile;
        at[a][2] = on && v[a] + 1 < n[a] ? (v[a] + 1) * stride : wrap ? 0 : kNoTile;
        stride *= n[a];
    }
    std::array<std::uint32_t, 27> out{};
    for (std::size_t s = 0; s < 27; ++s) {
        const std::uint32_t x = at[0][s % 3], y = at[1][s / 3 % 3], z = at[2][s / 9];
        out[s] = x == kNoTile || y == kNoTile || z == kNoTile ? kNoTile : x + y + z;
    }
    return out;
}

/* Whether the ghost cells of a tile on side d come from the lists of another tile: in a level stored whole, tiles share the memory of a ghost cell. Those beside an edge or a corner also lie beside the
   tile that is reached over a part of the step, if that one is in use. */
bool shared_side(const std::array<int, 3>& d, std::uint32_t active) {
    for (int m = 1; m < 7; ++m) {
        std::array<int, 3> e{};
        bool part = true;
        for (std::size_t a = 0; a < 3; ++a)
            if ((m >> a & 1) != 0) {
                part = part && d[a] != 0;
                e[a] = d[a];
            }
        if (part && e != d && (active >> bit(e) & 1u) != 0u) return true;
    }
    return false;
}

}

ParentBox::ParentBox(const TileGrid& child, const TileGrid* parent, std::uint32_t id, int before) : parent_(parent), periodic_(child.spec().periodic) {
    const std::array<std::uint32_t, 3> at = child.index(id);
    for (std::size_t a = 0; a < 3; ++a) {
        const bool on = a < static_cast<std::size_t>(child.spec().dim);
        n_[a] = child.cells()[a] / (on ? 2 : 1);
        from_[a] = on ? static_cast<std::int64_t>(at[a]) * child.spec().block - before : 0;
    }
    if (parent_ != nullptr) stored_ = parent_->stored_shape();
}

bool ParentBox::put(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t* out) const {
    std::array<std::uint32_t, 3> c{};
    const std::array<std::uint32_t, 3> v = {x, y, z};
    for (std::size_t a = 0; a < 3; ++a) {
        std::int64_t i = from_[a] + v[a];
        if (i < 0 || i >= n_[a]) {
            if (!periodic_[a]) return false;
            i = (i % n_[a] + n_[a]) % n_[a];
        }
        c[a] = static_cast<std::uint32_t>(i);
    }
    if (parent_ != nullptr) {
        const std::uint32_t n = parent_->locate(c);
        if (n == kNoTile)
            throw Error(ErrorKind::Internal, "amr: cell (" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ") of level " + std::to_string(parent_->spec().level) +
                                                 " lies in no tile in use and a tile of the next level needs it");
        if (!parent_->spec().whole) c = {n % stored_[0], (n / stored_[0]) % stored_[1], n / (stored_[0] * stored_[1])};
    }
    for (std::size_t a = 0; a < 3; ++a) out[a] = c[a];
    return true;
}

TileLists::TileLists(const TileSpec& spec, std::uint32_t shell) : spec_(spec), shell_(shell) {
    const TileGrid grid(spec_);
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const bool flat = spec_.dim == 2;
    const std::uint32_t B = spec_.block, g = TileGrid::kGhost, E = B + 4;
    const int zr = flat ? 0 : 1;
    const auto linear = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + T[0] * (y + T[1] * z); };
    for (int dz = -zr; dz <= zr; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) stencil_.push_back(dx + static_cast<int>(E) * (dy + static_cast<int>(E) * dz));

    for (int dz = -zr; dz <= zr; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                Side s;
                s.d = {dx, dy, dz};
                std::array<std::uint32_t, 3> lo{}, hi{1, 1, 1};
                for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) {
                    lo[a] = s.d[a] < 0 ? 0 : s.d[a] == 0 ? g : g + 2 * B;
                    hi[a] = s.d[a] < 0 ? g : s.d[a] == 0 ? g + 2 * B : T[a];
                }
                /* The ghost layers start at an even cell, so the parent of the stored cell i is the cell i / 2 + 1 of the box. */
                const std::array<std::uint32_t, 3> pn = {(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, flat ? 1u : (hi[2] - lo[2]) / 2};
                for (std::uint32_t k = 0; k < pn[2]; ++k)
                    for (std::uint32_t j = 0; j < pn[1]; ++j)
                        for (std::uint32_t i = 0; i < pn[0]; ++i) {
                            s.parents.push_back(lo[0] / 2 + i + 1 + E * (lo[1] / 2 + j + 1 + E * (flat ? 0 : lo[2] / 2 + k + 1)));
                            s.first.push_back({lo[0] + 2 * i, lo[1] + 2 * j, flat ? 0u : lo[2] + 2 * k});
                        }
                for (std::uint32_t z = lo[2]; z < hi[2]; ++z)
                    for (std::uint32_t y = lo[1]; y < hi[1]; ++y)
                        for (std::uint32_t x = lo[0]; x < hi[0]; ++x) {
                            s.ghosts.push_back({x, y, z});
                            const auto from = [&](std::uint32_t v, int d) { return static_cast<std::uint32_t>(static_cast<int>(v) - d * static_cast<int>(2 * B)); };
                            s.source.push_back(linear(from(x, dx), from(y, dy), from(z, dz)));
                        }
                for (std::uint32_t z = 0; z < (flat ? 1u : B); ++z)
                    for (std::uint32_t y = 0; y < B; ++y)
                        for (std::uint32_t x = 0; x < B; ++x) {
                            const std::array<std::uint32_t, 3> c = {x, y, z};
                            bool near = true;
                            for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) near = near && (s.d[a] == 0 || (s.d[a] < 0 ? c[a] < shell : c[a] + shell >= B));
                            if (near) s.shell.push_back(x + B * (y + B * z));
                        }
                sides_.push_back(std::move(s));
            }
}

KeptCells kept_cells(const TileGrid& grid, std::span<const std::uint32_t> walls, const std::function<bool(std::uint32_t, std::array<std::uint32_t, 3>)>& child_fluid,
                     const std::function<bool(std::array<std::uint32_t, 3>)>& parent_fluid, const TileGrid* above, const KeptCells& kept_above, std::uint32_t reach) {
    using I3 = std::array<std::int64_t, 3>;
    const bool flat = grid.spec().dim == 2;
    const std::int64_t B = grid.spec().block, r = reach;
    KeptCells kept;
    const auto keep = [&](const I3& lo, const I3& hi) {
        for (std::int64_t z = lo[2] - (flat ? 0 : r); z <= hi[2] + (flat ? 0 : r); ++z)
            for (std::int64_t y = lo[1] - r; y <= hi[1] + r; ++y)
                for (std::int64_t x = lo[0] - r; x <= hi[0] + r; ++x) {
                    std::array<std::uint32_t, 3> tile{}, in{};
                    bool inside = true;
                    for (std::size_t a = 0; a < (flat ? 2u : 3u); ++a) {
                        const std::int64_t n = grid.candidates()[a] * B, c = a == 0 ? x : a == 1 ? y : z, v = grid.spec().periodic[a] ? (c + n) % n : c;
                        inside = inside && v >= 0 && v < n;
                        tile[a] = static_cast<std::uint32_t>(v / B);
                        in[a] = static_cast<std::uint32_t>(v % B);
                    }
                    if (!inside) continue;
                    std::vector<std::uint8_t>& cells = kept[grid.id(tile)];
                    if (cells.empty()) cells.resize(static_cast<std::size_t>(B * B * (flat ? 1 : B)));
                    cells[in[0] + static_cast<std::size_t>(B) * (in[1] + static_cast<std::size_t>(B) * in[2])] = 1;
                }
    };
    const std::uint32_t b = grid.spec().block, bz = flat ? 1 : b;
    for (const std::uint32_t id : walls) {
        const std::array<std::uint32_t, 3> v = grid.index(id);
        for (std::uint32_t c = 0; c < b * b * bz; ++c) {
            const std::array<std::uint32_t, 3> at = {c % b, c / b % b, c / (b * b)}, p = {b * v[0] + at[0], b * v[1] + at[1], flat ? 0 : b * v[2] + at[2]};
            bool alone = true;
            for (std::uint32_t i = 0; i < (flat ? 4u : 8u) && alone; ++i) alone = !child_fluid(id, {2 * at[0] + (i & 1), 2 * at[1] + (i >> 1 & 1), flat ? 0 : 2 * at[2] + (i >> 2)});
            if (alone && parent_fluid(p)) keep({p[0], p[1], p[2]}, {p[0], p[1], p[2]});
        }
    }
    if (above == nullptr) return kept;
    for (const auto& [id, cells] : kept_above) {
        const std::array<std::uint32_t, 3> v = above->index(id);
        for (std::uint32_t c = 0; c < cells.size(); ++c) {
            if (cells[c] == 0) continue;
            const I3 p = {2 * (B * v[0] + c % b), 2 * (B * v[1] + c / b % b), flat ? 0 : 2 * (B * v[2] + c / (b * b))};
            keep(p, {p[0] + 1, p[1] + 1, flat ? 0 : p[2] + 1});
        }
    }
    return kept;
}

std::vector<std::uint32_t> TileLists::blocks(std::vector<std::uint8_t> listed, std::uint32_t absent) const {
    std::vector<std::uint32_t> out;
    const bool flat = spec_.dim == 2;
    const std::uint32_t B = spec_.block;
    /* Along every side first, thin across it, then what is left beside an edge or a corner. */
    const RestrictionBlock block = RestrictionBlock::of(spec_.dim);
    const auto cover = [&](std::uint32_t thin, std::uint32_t begin, std::uint32_t end) {
        std::array<std::uint32_t, 3> n{block.side, block.side, flat ? 1 : block.side}, lo{}, hi{B, B, flat ? 1 : B}, c{};
        n[thin] = 2;
        lo[thin] = begin;
        hi[thin] = end;
        for (c[2] = lo[2]; c[2] < hi[2]; c[2] += n[2])
            for (c[1] = lo[1]; c[1] < hi[1]; c[1] += n[1])
                for (c[0] = lo[0]; c[0] < hi[0]; c[0] += n[0]) {
                    std::uint32_t mask = 0;
                    for (std::uint32_t i = 0; i < block.cells; ++i) {
                        const std::uint32_t x = c[0] + i % n[0], y = c[1] + i / n[0] % n[1], z = c[2] + i / (n[0] * n[1]);
                        if (x >= B || y >= B || z >= (flat ? 1 : B) || listed[x + B * (y + B * z)] == 0) continue;
                        listed[x + B * (y + B * z)] = 0;
                        mask |= 1u << i;
                    }
                    if (mask != 0) out.insert(out.end(), {(c[0] + B * (c[1] + B * c[2])) | thin << 30, mask});
                }
    };
    const std::uint32_t deep = std::min((shell_ + 1) / 2 * 2, B);
    for (std::uint32_t a = 0; a < static_cast<std::uint32_t>(spec_.dim); ++a)
        for (const int d : {-1, 1}) {
            std::array<int, 3> side{};
            side[a] = d;
            if ((absent >> bit(side) & 1u) != 0u) cover(a, d < 0 ? 0 : B - deep, d < 0 ? deep : B);
        }
    cover(static_cast<std::uint32_t>(spec_.dim) - 1, 0, B);
    return out;
}

std::vector<std::uint32_t> TileLists::places(const Pattern& p, const std::vector<std::uint32_t>& blocks) const {
    const RestrictionBlock block = RestrictionBlock::of(spec_.dim);
    const std::uint32_t B = spec_.block, E = B + 4;
    std::vector<std::uint32_t> out(blocks.size() / 2 * block.cells, kNoTile);
    for (std::size_t b = 0; b < blocks.size(); b += 2) {
        const std::uint32_t thin = blocks[b] >> 30, first = blocks[b] & ((1u << 30) - 1);
        std::array<std::uint32_t, 3> n{block.side, block.side, spec_.dim == 2 ? 1 : block.side};
        n[thin] = 2;
        for (std::uint32_t i = 0; i < block.cells; ++i) {
            if ((blocks[b + 1] >> i & 1u) == 0u) continue;
            const std::uint32_t x = first % B + i % n[0] + 2, y = first / B % B + i / n[0] % n[1] + 2, z = spec_.dim == 2 ? 0 : first / (B * B) + i / (n[0] * n[1]) + 2;
            const auto it = std::lower_bound(p.cells.begin(), p.cells.end(), x + E * (y + E * z));
            if (it != p.cells.end() && *it == x + E * (y + E * z)) out[b / 2 * block.cells + i] = static_cast<std::uint32_t>(it - p.cells.begin());
        }
    }
    return out;
}

const TileLists::Pattern& TileLists::pattern(std::uint32_t active, std::uint32_t absent) const {
    if (const auto it = patterns_.find({active, absent}); it != patterns_.end()) return it->second;
    Pattern p;
    const bool flat = spec_.dim == 2;
    const std::uint32_t B = spec_.block, E = B + 4;
    const auto part = [&](std::uint32_t v) { return v < 2 ? 0u : v < 2 + B ? 1u : 2u; };
    std::vector<std::int32_t> at(static_cast<std::size_t>(E) * E * (flat ? 1 : E), kUnset);
    p.listed.resize(static_cast<std::size_t>(B) * B * (flat ? 1 : B));
    for (std::size_t i = 0; i < sides_.size(); ++i) {
        const Side& s = sides_[i];
        if ((absent >> bit(s.d) & 1u) == 0u) continue;
        for (const std::uint32_t c : s.shell) p.listed[c] = 1;
        const bool shared = spec_.whole && shared_side(s.d, active);
        for (const std::uint32_t c0 : s.parents)
            for (const std::int32_t o : stencil_) {
                const std::uint32_t c = static_cast<std::uint32_t>(static_cast<std::int32_t>(c0) + o);
                const std::uint32_t where = part(c % E) + 3 * (part((c / E) % E) + 3 * (flat ? 1u : part(c / (E * E))));
                std::int32_t& a = at[c];
                if (shared && where != 13) continue;
                if (a == kUnset) {
                    const bool on = (active >> where & 1u) != 0u;
                    if (!on && (absent >> where & 1u) == 0u) {
                        a = kOutside;
                    } else if (on && where != 13) {   /* the tile over the cell lists it: the parent cell of the stencil lies beside that tile too */
                        a = -2 - static_cast<std::int32_t>(p.foreign.size());
                        p.foreign.push_back(c);
                    } else {
                        a = static_cast<std::int32_t>(p.cells.size());
                        p.cells.push_back(c);
                    }
                }
                if (!shared) p.stencil.push_back(a);
            }
        if (shared) continue;
        p.first.insert(p.first.end(), s.first.begin(), s.first.end());
    }
    p.shell = blocks(p.listed, absent);
    /* In the order of the memory, so that neighbouring work items of the snapshot read neighbouring cells. */
    std::vector<std::uint32_t> sorted = p.cells;
    std::sort(sorted.begin(), sorted.end());
    for (std::uint32_t i = 0; i < sorted.size(); ++i) at[sorted[i]] = static_cast<std::int32_t>(i);
    for (std::int32_t& c : p.stencil)
        if (c >= 0) c = at[p.cells[static_cast<std::size_t>(c)]];
    p.cells = std::move(sorted);
    p.shell_places = places(p, p.shell);

    /* The work groups of refine_c2f. A side is cut into blocks that fit a group: 4 x 4 parent cells of a face, a piece of an edge, a corner. The next block goes into the group while both of its limits hold. */
    const StencilGroup limit = StencilGroup::of(spec_.dim);
    const std::uint32_t across = flat ? 3 : 9;
    const std::uint32_t line = std::min(limit.parents, limit.cells / across - 2);
    std::uint32_t parents = limit.parents, cells = limit.cells;
    for (const Side& s : sides_) {
        if ((absent >> bit(s.d) & 1u) == 0u || (spec_.whole && shared_side(s.d, active))) continue;
        const bool face = !flat && std::abs(s.d[0]) + std::abs(s.d[1]) + std::abs(s.d[2]) == 1;
        std::array<std::uint32_t, 3> from{}, n{1, 1, 1};
        for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) {
            from[a] = s.d[a] < 0 ? 1 : s.d[a] == 0 ? 2 : B + 2;
            n[a] = s.d[a] == 0 ? B : 1;
        }
        const std::uint32_t most = face ? 4 : line;
        std::array<std::uint32_t, 3> o{};
        for (o[2] = 0; o[2] < n[2]; o[2] += most)
            for (o[1] = 0; o[1] < n[1]; o[1] += most)
                for (o[0] = 0; o[0] < n[0]; o[0] += most) {
                    std::array<std::uint32_t, 3> m{};
                    for (std::size_t a = 0; a < 3; ++a) m[a] = std::min(most, n[a] - o[a]);
                    const std::uint32_t row = m[0] + 2, layer = flat ? 0 : row * (m[1] + 2), box = flat ? row * (m[1] + 2) : layer * (m[2] + 2), count = m[0] * m[1] * m[2];
                    if (parents + count > limit.parents || cells + box > limit.cells) {
                        parents = cells = 0;
                        p.group_ghosts.resize(p.group_ghosts.size() + 4 * static_cast<std::size_t>(limit.parents), 0u);
                        p.group_cells.resize(p.group_cells.size() + limit.cells, -1);
                    }
                    std::uint32_t* g = p.group_ghosts.data() + p.group_ghosts.size() - 4 * static_cast<std::size_t>(limit.parents - parents);
                    std::int32_t* c = p.group_cells.data() + p.group_cells.size() - (limit.cells - cells);
                    for (std::uint32_t i = 0; i < box; ++i) {
                        const std::uint32_t x = from[0] + o[0] - 1 + i % row, y = from[1] + o[1] - 1 + (i / row) % (m[1] + 2), z = flat ? 0 : from[2] + o[2] - 1 + i / layer;
                        const std::int32_t a = at[x + E * (y + E * z)];
                        c[i] = a == kUnset ? -1 : a;
                    }
                    for (std::uint32_t i = 0; i < count; ++i, g += 4) {
                        const std::uint32_t x = i % m[0], y = (i / m[0]) % m[1], z = i / (m[0] * m[1]);
                        g[0] = 2 * (from[0] + o[0] + x - 1);
                        g[1] = 2 * (from[1] + o[1] + y - 1);
                        g[2] = flat ? 0 : 2 * (from[2] + o[2] + z - 1);
                        g[3] = StencilGroup::pack(cells + x + row * y + layer * z, row, layer);
                    }
                    parents += count;
                    cells += box;
                }
    }
    return patterns_.emplace(Sides{active, absent}, std::move(p)).first->second;
}

TileLists::Sides TileLists::sides(const TileGrid& grid, std::uint32_t id) const {
    const std::array<std::uint32_t, 27> near = around(grid, id);
    std::uint32_t active = 1u << 13, absent = 0;
    for (const Side& s : sides_)
        if (const std::uint32_t nb = near[bit(s.d)]; nb != kNoTile) (grid.slot_of(nb) != kNoTile ? active : absent) |= 1u << bit(s.d);
    return {active, absent};
}

TileTables TileLists::tables(const TileGrid& child, const TileGrid* parent, bool ungrouped, const KeptCells& kept) const {
    if (patterns_.size() > kPatterns) patterns_.clear();
    TileTables t;
    const bool flat = spec_.dim == 2;
    const std::uint32_t B = spec_.block, E = B + 4, covered = B * B * (flat ? 1 : B);
    const std::array<std::uint32_t, 3> T = child.tile_shape();
    struct Part {
        std::uint32_t slot;
        const Pattern* p;
        const std::vector<std::uint32_t>* blocks;
        std::size_t snap, parents, stencil, shell, ghosts, cells;
    };
    std::vector<Part> parts;
    std::vector<std::size_t> part_of(child.active(), 0);
    Part at{};
    std::map<std::uint32_t, std::vector<std::uint32_t>> own;
    t.origins.resize(4 * static_cast<std::size_t>(child.active()));
    for (std::uint32_t slot = 0; slot < child.active(); ++slot) {
        const std::uint32_t id = child.slots()[slot];
        t.origins[4 * static_cast<std::size_t>(slot) + 3] = spec_.whole ? id : slot;
        if (!ParentBox(child, parent, id, 0).put(0, 0, 0, t.origins.data() + 4 * static_cast<std::size_t>(slot))) throw Error(ErrorKind::Internal, "amr: a tile outside the domain");
        const auto [active, absent] = sides(child, id);
        const auto keeps = kept.find(id);
        if (absent == 0 && keeps == kept.end()) continue;
        at.slot = slot;
        at.p = &pattern(active, absent);
        at.blocks = &at.p->shell;
        if (keeps != kept.end()) {
            std::vector<std::uint8_t> listed = at.p->listed;
            for (std::size_t c = 0; c < listed.size(); ++c) listed[c] |= keeps->second[c];
            at.blocks = &(own[slot] = blocks(std::move(listed), absent));
        }
        part_of[slot] = parts.size();
        parts.push_back(at);
        at.snap += at.p->cells.size();
        at.parents += at.p->first.size();
        at.stencil += at.p->stencil.size();
        at.shell += at.blocks->size();
        at.ghosts += at.p->group_ghosts.size();
        at.cells += at.p->group_cells.size();
    }
    t.parent_count = at.parents;
    t.snap_cells.resize(4 * at.snap);
    t.shell.resize(at.shell);
    t.shell_places.resize(at.shell / 2 * RestrictionBlock::of(spec_.dim).cells);
    t.group_ghosts.resize(at.ghosts);
    t.group_cells.resize(at.cells);
    if (ungrouped) {
        t.parent_stencil.resize(at.stencil);
        t.ghosts.resize(4 * at.parents);
    }
    constexpr std::size_t kSome = 32, kFew = 20000;   /* the tiles of one turn of a thread; fewer cells than this are not worth a thread */
    parallel_for((parts.size() + kSome - 1) / kSome, [&](std::size_t turn) {
        for (std::size_t n = turn * kSome; n < std::min(parts.size(), (turn + 1) * kSome); ++n) {
            const Part& w = parts[n];
            const Pattern& p = *w.p;
            const ParentBox box(child, parent, child.slots()[w.slot], 2);
            const std::int32_t snap = static_cast<std::int32_t>(w.snap);
            std::vector<std::int32_t> foreign;
            if (!p.foreign.empty()) {
                const std::array<std::uint32_t, 27> near = around(child, child.slots()[w.slot]);
                for (const std::uint32_t c : p.foreign) {
                    std::uint32_t side = 0, there = 0;
                    for (std::uint32_t a = 0, v = c, three = 1, stride = 1; a < 3; ++a, v /= E, three *= 3, stride *= E) {
                        const std::uint32_t x = v % E, d = a == 2 && flat ? 1u : x < 2 ? 0u : x < 2 + B ? 1u : 2u;
                        side += d * three;
                        there += (x + B - d * B) * stride;
                    }
                    const Part& o = parts[part_of[child.slot_of(near[side])]];
                    const auto it = std::lower_bound(o.p->cells.begin(), o.p->cells.end(), there);
                    if (o.slot != child.slot_of(near[side]) || it == o.p->cells.end() || *it != there) throw Error(ErrorKind::Internal, "amr: a tile does not list a covered cell that a tile beside it needs");
                    foreign.push_back(static_cast<std::int32_t>(o.snap + static_cast<std::size_t>(it - o.p->cells.begin())));
                }
            }
            const auto shifted = [&](std::int32_t c) { return c >= 0 ? c + snap : c == kOutside ? -1 : foreign[static_cast<std::size_t>(-2 - c)]; };
            std::uint32_t* cell = t.snap_cells.data() + 4 * w.snap;
            for (std::size_t i = 0; i < p.cells.size(); ++i) {
                const std::uint32_t c = p.cells[i];
                if (!box.put(c % E, (c / E) % E, c / (E * E), cell + 4 * i)) throw Error(ErrorKind::Internal, "amr: a parent cell of a stencil outside the domain");
                cell[4 * i + 3] = static_cast<std::uint32_t>(w.snap + i);
            }
            const std::vector<std::uint32_t>& shell = *w.blocks;
            for (std::size_t i = 0; i < shell.size(); ++i) t.shell[w.shell + i] = shell[i] + (i % 2 == 0 ? w.slot * covered : 0u);
            const std::vector<std::uint32_t> kept_places = w.blocks != &p.shell ? places(p, shell) : std::vector<std::uint32_t>{}, &from = w.blocks != &p.shell ? kept_places : p.shell_places;
            std::transform(from.begin(), from.end(), t.shell_places.begin() + static_cast<std::ptrdiff_t>(w.shell / 2 * RestrictionBlock::of(spec_.dim).cells),
                           [&](std::uint32_t c) { return c == kNoTile ? kNoTile : c + static_cast<std::uint32_t>(w.snap); });
            std::uint32_t* g = t.group_ghosts.data() + w.ghosts;
            std::copy(p.group_ghosts.begin(), p.group_ghosts.end(), g);
            const std::array<std::uint32_t, 3> tile = child.index(child.slots()[w.slot]);
            for (std::size_t i = 0; i < p.group_ghosts.size(); i += 4) {
                if (g[i + 3] == 0u) continue;
                if (!spec_.whole) {
                    g[i + (flat ? 1 : 2)] += w.slot * T[flat ? 1 : 2];
                    continue;
                }
                for (std::size_t a = 0; a < (flat ? 2u : 3u); ++a) {   /* the cell in the grid of the level, and per axis whether it lies below (1) or above (2) the tile */
                    const std::uint32_t extent = child.cells()[a], v = g[i + a];
                    g[i + 3] |= (v == 0 ? 1u : v == T[a] - TileGrid::kGhost ? 2u : 0u) << (24 + 2 * a);
                    g[i + a] = (tile[a] * 2 * B + v + extent - TileGrid::kGhost) % extent;
                }
            }
            std::transform(p.group_cells.begin(), p.group_cells.end(), t.group_cells.data() + w.cells, shifted);
            if (!ungrouped) continue;
            std::transform(p.stencil.begin(), p.stencil.end(), t.parent_stencil.data() + w.stencil, shifted);
            for (std::size_t i = 0; i < p.first.size(); ++i) {
                std::uint32_t* f = t.ghosts.data() + 4 * (w.parents + i);
                f[0] = p.first[i][0];
                f[1] = p.first[i][1] + (flat ? w.slot * T[1] : 0u);
                f[2] = p.first[i][2] + (flat ? 0u : w.slot * T[2]);
                f[3] = static_cast<std::uint32_t>(w.parents + i);
            }
        }
    }, at.snap < kFew ? 1 : 8);
    return t;
}

std::vector<std::uint32_t> TileLists::sibling_cells() const {
    std::vector<std::uint32_t> out;
    const TileGrid grid(spec_);
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    if (grid.tile_cells() > (1u << 27)) throw Error(ErrorKind::Configuration, "amr: a tile of " + std::to_string(grid.tile_cells()) + " cells is too large");
    for (const Side& s : sides_)
        for (std::size_t i = 0; i < s.ghosts.size(); ++i) {
            const auto& c = s.ghosts[i];
            out.push_back(c[0] + T[0] * (c[1] + T[1] * c[2]));
            out.push_back(s.source[i] | bit(s.d) << 27);
        }
    return out;
}

std::vector<std::uint32_t> TileLists::sibling_slots(const Lattice& lat, bool all) const {
    std::vector<std::uint32_t> out;
    const TileGrid grid(spec_);
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const std::size_t dim = static_cast<std::size_t>(spec_.dim);
    const int n = static_cast<int>(2 * spec_.block), g = static_cast<int>(TileGrid::kGhost);
    const auto side = [&](int v) { return v < g ? -1 : v < g + n ? 0 : 1; };
    const auto image = [&](const std::array<int, 3>& c, const std::array<int, 3>& d) {
        std::uint32_t at = 0;
        for (std::size_t a = dim; a-- > 0;) at = at * T[a] + static_cast<std::uint32_t>(c[a] - d[a] * n);
        return at | bit(d) << 27;
    };
    for (int k = 0; k < lat.q; ++k)
        for (std::uint32_t m = 0; m < grid.tile_cells(); ++m) {
            const std::array<int, 3> c = {static_cast<int>(m % T[0]), static_cast<int>((m / T[0]) % T[1]), static_cast<int>(m / (T[0] * T[1]))};
            std::array<int, 3> own{0, 0, 0}, from{0, 0, 0};
            bool outer = false, crosses = false;
            for (std::size_t a = 0; a < dim; ++a) {
                const int last = static_cast<int>(T[a]) - 1, o = c[a] - lat.c[static_cast<std::size_t>(k)][a];
                outer = outer || c[a] == 0 || c[a] == last;
                crosses = crosses || o == 0 || o == last;
                own[a] = side(c[a]);
                from[a] = side(o);
            }
            if (outer || own == std::array<int, 3>{0, 0, 0} || !(crosses || all)) continue;
            out.insert(out.end(), {m, static_cast<std::uint32_t>(k), image(c, own), crosses && from != own ? image(c, from) : 0xffffffffu});
        }
    return out;
}

std::vector<std::uint32_t> TileLists::link_slots(const Lattice& lat) const {
    std::vector<std::uint32_t> out;
    const TileGrid grid(spec_);
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const model::SlotTables st = model::slot_tables(lat);
    const int n = static_cast<int>(2 * spec_.block), g = static_cast<int>(TileGrid::kGhost);
    const std::size_t dim = static_cast<std::size_t>(spec_.dim);
    for (int k = 0; k < lat.q; ++k) {
        const int e = st.load[0][static_cast<std::size_t>(k)].dir;
        if (e != st.load[1][static_cast<std::size_t>(k)].dir) throw Error(ErrorKind::Internal, "amr: a population that lies in another cell at the other parity");
        if (e == 0) continue;
        for (std::uint32_t m = 0; m < grid.tile_cells(); ++m) {
            const std::array<int, 3> c = {static_cast<int>(m % T[0]), static_cast<int>((m / T[0]) % T[1]), static_cast<int>(m / (T[0] * T[1]))};
            std::array<int, 3> d{0, 0, 0};
            bool interior = true;
            std::uint32_t image = 0;
            for (std::size_t a = dim; a-- > 0;) {
                const int at = c[a] + lat.c[static_cast<std::size_t>(e)][a];
                interior = interior && c[a] >= g && c[a] < g + n;
                d[a] = at < g ? -1 : at < g + n ? 0 : 1;
                image = image * T[a] + static_cast<std::uint32_t>(c[a] - d[a] * n);
            }
            if (interior && d != std::array<int, 3>{0, 0, 0}) out.insert(out.end(), {m, static_cast<std::uint32_t>(k), image | bit(d) << 27, 0xffffffffu});
        }
    }
    return out;
}

std::vector<std::uint32_t> TileLists::edge_slots(const Lattice& lat) const {
    std::vector<std::uint32_t> out;
    const TileGrid grid(spec_);
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const std::size_t dim = static_cast<std::size_t>(spec_.dim);
    const int n = static_cast<int>(2 * spec_.block), g = static_cast<int>(TileGrid::kGhost);
    const auto side = [&](int v) { return v < g ? -1 : v < g + n ? 0 : 1; };
    const auto image = [&](const std::array<int, 3>& c, const std::array<int, 3>& d) {
        std::uint32_t at = 0;
        for (std::size_t a = dim; a-- > 0;) at = at * T[a] + static_cast<std::uint32_t>(c[a] - d[a] * n);
        return at | bit(d) << 27;
    };
    for (int k = 0; k < lat.q; ++k)
        for (std::uint32_t m = 0; m < grid.tile_cells(); ++m) {
            const std::array<int, 3> c = {static_cast<int>(m % T[0]), static_cast<int>((m / T[0]) % T[1]), static_cast<int>(m / (T[0] * T[1]))};
            std::array<int, 3> own{0, 0, 0}, from{0, 0, 0};
            bool outer = false;
            for (std::size_t a = 0; a < dim; ++a) {
                outer = outer || c[a] == 0 || c[a] == static_cast<int>(T[a]) - 1;
                own[a] = side(c[a]);
                from[a] = side(c[a] - lat.c[static_cast<std::size_t>(k)][a]);
            }
            if (outer || own == std::array<int, 3>{0, 0, 0} || from == std::array<int, 3>{0, 0, 0} || from == own) continue;
            out.insert(out.end(), {m, static_cast<std::uint32_t>(k), image(c, own), image(c, from)});
        }
    return out;
}

TileRim TileLists::rim(const TileGrid& grid, const std::vector<std::uint32_t>& neighbours) const {
    TileRim out;
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const bool flat = spec_.dim == 2;
    const std::uint32_t g = TileGrid::kGhost, n = 2 * spec_.block, layers = flat ? 1 : T[2];
    const auto side = [&](std::uint32_t v) { return v < g ? 0u : v < g + n ? 1u : 2u; };
    std::vector<std::uint32_t> open(grid.active());
    for (std::uint32_t slot = 0; slot < grid.active(); ++slot)
        for (const Side& s : sides_)
            if (neighbours[27 * static_cast<std::size_t>(slot) + bit(s.d)] == kNoTile) open[slot] |= 1u << bit(s.d);
    for (const bool outer : {false, true}) {
        std::map<std::uint32_t, std::vector<std::uint32_t>> rows;
        for (std::uint32_t slot = 0; slot < grid.active(); ++slot) {
            const auto [it, made] = rows.try_emplace(open[slot]);
            for (std::uint32_t z = 0; made && z < layers; ++z)
                for (std::uint32_t y = 0; y < T[1]; ++y) {
                    const std::uint32_t first = 3 * side(y) + 9 * (flat ? 1u : side(z));
                    const bool far = y == 0 || y == T[1] - 1 || (!flat && (z == 0 || z == T[2] - 1));
                    if (first != 12 && far == outer && (open[slot] >> first & 7u) != 0u) it->second.push_back(y + T[1] * z);
                }
            const std::size_t at = out.rows.size();
            out.rows.resize(at + it->second.size());
            for (std::size_t i = 0; i < it->second.size(); ++i) out.rows[at + i] = slot * T[1] * layers + it->second[i];
        }
        if (!outer) out.inner = static_cast<std::uint32_t>(out.rows.size());
    }
    out.interior = grid.active() * n * (flat ? 1 : n);
    return out;
}

TileLists::Resting TileLists::resting(const TileGrid& grid, const KeptCells& kept) const {
    Resting out;
    if (grid.active() == 0) return out;
    out.block_ = spec_.block;
    out.n_ = grid.candidates();
    out.tiles_.resize(grid.candidate_count());
    for (const std::uint32_t id : grid.slots()) {
        Resting::Tile& t = out.tiles_[id];
        t.in_use = true;
        if (const auto [active, absent] = sides(grid, id); absent != 0) t.listed = pattern(active, absent).listed.data();
        if (const auto it = kept.find(id); it != kept.end()) t.kept = it->second.data();
    }
    return out;
}

TileLists::Resting::Part TileLists::Resting::tile(std::uint32_t id) const {
    const Tile& t = tiles_[id];
    return !t.in_use ? Part::none : t.listed != nullptr || t.kept != nullptr ? Part::some : Part::all;
}

/* Not 0: one of the 4 or 8 cells from `cells` on is marked. */
static inline std::uint32_t any_of_row(const std::uint8_t* cells, std::uint32_t row) {
    std::uint32_t a = 0, b = 0;
    std::memcpy(&a, cells, 4);
    if (row == 8) std::memcpy(&b, cells + 4, 4);
    return a | b;
}

bool TileLists::Resting::operator()(std::array<std::uint32_t, 3> c, std::uint32_t nx, std::uint32_t ny) const {
    const std::uint32_t B = block_, x = c[0] % B, y = c[1] % B, z = c[2] % B;
    const auto tile_at = [&](std::uint32_t cx, std::uint32_t cy) -> const Tile& { return tiles_[cx / B + n_[0] * (cy / B + n_[1] * (c[2] / B))]; };
    if (x + nx > B || y + ny > B) {
        for (std::uint32_t i = 0; i < nx * ny; ++i) {
            const std::uint32_t cx = c[0] + i % nx, cy = c[1] + i / nx, at = cx % B + B * (cy % B + B * z);
            const Tile& t = tile_at(cx, cy);
            if (!t.in_use || (t.listed != nullptr && t.listed[at] != 0) || (t.kept != nullptr && t.kept[at] != 0)) return false;
        }
        return true;
    }
    const Tile& t = tile_at(c[0], c[1]);
    if (!t.in_use) return false;
    std::uint32_t steps = 0;
    for (const std::uint8_t* cells : {t.listed, t.kept})
        for (std::uint32_t j = 0; j < ny && cells != nullptr; ++j) steps |= any_of_row(cells + x + B * (y + j + B * z), nx);
    return steps == 0;
}

bool TileLists::Resting::under(std::array<std::uint32_t, 3> t) const {
    for (std::uint32_t i = 0; i < 8; ++i) {
        const std::array<std::uint32_t, 3> c = {2 * t[0] + (i & 1u), 2 * t[1] + (i >> 1 & 1u), 2 * t[2] + (i >> 2)};
        if (c[2] < n_[2] && tiles_[c[0] + n_[0] * (c[1] + n_[1] * c[2])].in_use) return true;
    }
    return false;
}

model::CellRows TileLists::parent_rows(const TileGrid& grid, const Resting& rest, std::uint32_t row) const {
    model::CellRows out;
    const std::array<std::uint32_t, 3> n = grid.candidates();
    const std::uint32_t B = spec_.block, layers = spec_.dim == 2 ? 1 : B, line = B / row, block_rows = line * B * layers;
    if ((row != 4 && row != 8) || B % row != 0) throw Error(ErrorKind::Internal, "tile lists: rows of " + std::to_string(row) + " cells do not fill blocks of " + std::to_string(B));
    if (!rest.any()) {
        out.all = true;
        return out;
    }
    /* Blocks beside each other along x that rest as a whole, or do not, form a run. The cells are looked at only under tiles at the edge of the level or with kept cells. */
    struct Run {
        std::uint32_t rows;
        Resting::Part part;
        std::size_t marks;
    };
    std::vector<Run> runs;
    std::vector<std::size_t> begin;
    std::vector<std::uint8_t> marks;
    std::size_t skipped = 0;
    for (std::uint32_t id = 0; id < grid.candidate_count(); ++id) {
        const Resting::Part part = rest.tile(id);
        if (id % n[0] == 0) begin.push_back(runs.size());
        if (part == Resting::Part::all) skipped += block_rows;
        if (id % n[0] != 0 && part != Resting::Part::some && runs.back().part == part) {
            runs.back().rows += line;
            continue;
        }
        runs.push_back({line, part, marks.size()});
        if (part != Resting::Part::some) continue;
        marks.resize(marks.size() + block_rows);
        std::uint8_t* const mark = marks.data() + runs.back().marks;
        const Resting::Tile& t = rest.tiles_[id];
        for (std::uint32_t r = 0; r < block_rows; ++r) {
            const std::uint32_t steps = (t.listed != nullptr ? any_of_row(t.listed + r * row, row) : 0u) | (t.kept != nullptr ? any_of_row(t.kept + r * row, row) : 0u);
            mark[r] = steps == 0 ? 1 : 0;
            skipped += mark[r];
        }
    }
    begin.push_back(runs.size());
    if (skipped == 0) {
        out.all = true;
        return out;
    }
    out.skipped = static_cast<std::uint32_t>(skipped);
    out.rows.resize(static_cast<std::size_t>(grid.candidate_count()) * block_rows);
    std::uint32_t* to[2] = {out.rows.data() + skipped, out.rows.data()};
    std::uint32_t first = 0;
    for (std::uint32_t z = 0; z < n[2] * layers; ++z)
        for (std::uint32_t y = 0; y < n[1] * B; ++y)
            for (std::size_t i = begin[y / B + n[1] * (z / layers)]; i < begin[y / B + n[1] * (z / layers) + 1]; ++i) {
                const Run& run = runs[i];
                if (run.part == Resting::Part::some) {
                    const std::uint8_t* const mark = marks.data() + run.marks + line * (y % B + B * (z % layers));
                    for (std::uint32_t r = 0; r < line; ++r) *to[mark[r]]++ = first + r * row;
                } else {
                    std::uint32_t*& next = to[run.part == Resting::Part::all ? 1 : 0];
                    std::uint32_t* const at = next;
                    for (std::uint32_t r = 0; r < run.rows; ++r) at[r] = first + r * row;
                    next = at + run.rows;
                }
                first += run.rows * row;
            }
    out.first = static_cast<std::uint32_t>(out.rows.size());
    return out;
}

model::CellRows TileLists::rows(const TileGrid& grid, const Resting& rest) const {
    model::CellRows out;
    const std::array<std::uint32_t, 3> n = grid.candidates(), e = grid.brick();
    const bool flat = spec_.dim == 2;
    const std::uint32_t R = 2 * spec_.block, layers = flat ? 1 : R, cells = e[0] * e[1] * e[2], row = 8;
    const std::size_t line = static_cast<std::size_t>(R / e[0]) * (cells / row), whole = static_cast<std::size_t>(R) * R * layers / row;
    const bool every = grid.active() == grid.candidate_count();
    if (every && !rest.any()) {
        out.all = true;
        return out;
    }

    /* The ghost cells of the tiles lie in blocks without one. Which rows of such a block hold some follows from the sides on which it has a tile. A row is stepped whole. */
    if (layers_.empty()) {   /* per side: the lowest layer of a cell of every row of a block, counted from there (0 or 1; 2: further away) */
        layers_.resize(27 * whole);
        for (const Side& s : sides_) {
            std::uint8_t* layer = layers_.data() + bit(s.d) * whole;
            const auto far = [&](int d, std::uint32_t v, std::uint32_t edge) { return d == 0 ? 0u : d < 0 ? v : R - edge - v; };
            for (std::uint32_t z = 0; z < layers; z += e[2])
                for (std::uint32_t y = 0; y < R; y += e[1])
                    for (std::uint32_t x = 0; x < R; x += e[0])
                        for (std::uint32_t r = 0; r < cells / row; ++r)
                            *layer++ = static_cast<std::uint8_t>(std::min(2u, std::max({far(s.d[0], x, e[0]), far(s.d[1], y, e[1]), flat ? 0u : far(s.d[2], z + r, 1)})));
        }
    }
    std::vector<std::uint32_t> beside(grid.candidate_count()), blocks = grid.slots();
    for (std::size_t i = 0; i < grid.active(); ++i) {
        const std::array<std::uint32_t, 27> near = around(grid, blocks[i]);
        for (const Side& s : sides_) {
            const std::uint32_t nb = near[bit(s.d)];
            if (nb == kNoTile || grid.slot_of(nb) != kNoTile) continue;
            if (beside[nb] == 0) blocks.push_back(nb);
            beside[nb] |= 1u << (26 - bit(s.d));   /* the side seen from there */
        }
    }
    std::sort(blocks.begin(), blocks.end());
    if (ghost_rows_.size() > 4096) ghost_rows_.clear();
    std::vector<const std::uint8_t*> layer(blocks.size());   /* of the rows of a block with ghost cells; null: a tile in use */
    std::size_t ghosts = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const std::uint32_t sides = beside[blocks[i]];
        if (sides == 0) continue;
        auto it = ghost_rows_.find(sides);
        if (it == ghost_rows_.end()) {
            GhostRows g;
            g.layer.assign(whole, std::uint8_t{2});
            for (const Side& s : sides_)
                for (std::size_t c = 0; c < whole && (sides >> bit(s.d) & 1u) != 0u; ++c) g.layer[c] = std::min(g.layer[c], layers_[bit(s.d) * whole + c]);
            g.inner = static_cast<std::size_t>(std::count(g.layer.begin(), g.layer.end(), std::uint8_t{0}));
            it = ghost_rows_.emplace(sides, std::move(g)).first;
        }
        layer[i] = it->second.layer.data();
        ghosts += it->second.inner;
    }

    std::vector<char> looks(blocks.size());
    for (std::size_t i = 0; i < blocks.size() && rest.any(); ++i) looks[i] = rest.under({blocks[i] % n[0], blocks[i] / n[0] % n[1], blocks[i] / (n[0] * n[1])}) ? 1 : 0;
    /* The rows that rest, then those of the tiles and of the inner ghost layer in the order of the memory, then those that hold cells of the outer layer only. */
    std::vector<std::uint32_t> step(rest.any() ? grid.active() * whole + ghosts : 0), outer;
    out.rows.resize(grid.active() * whole + ghosts);
    std::uint32_t *to_rest = out.rows.data(), *to_step = rest.any() ? step.data() : to_rest;
    for (std::size_t from = 0; from < blocks.size();) {
        const std::uint32_t k = blocks[from] / (n[0] * n[1]);
        std::size_t to = from;
        while (to < blocks.size() && blocks[to] / (n[0] * n[1]) == k) ++to;
        for (std::uint32_t z = 0; z < layers; z += e[2])
            for (std::size_t a = from; a < to;) {
                const std::uint32_t j = blocks[a] / n[0];
                std::size_t b = a;
                while (b < to && blocks[b] / n[0] == j) ++b;
                for (std::uint32_t y = 0; y < R; y += e[1])
                    for (std::size_t i = a; i < b; ++i) {
                        const std::array<std::uint32_t, 3> at = {blocks[i] % n[0] * R, j % n[1] * R + y, k * layers + z};
                        const std::uint32_t first = grid.at(at);
                        const std::uint8_t* const l = layer[i] == nullptr ? nullptr : layer[i] + (static_cast<std::size_t>(z / e[2]) * (R / e[1]) + y / e[1]) * line;
                        for (std::uint32_t c = 0; c < line; ++c) {
                            if (l != nullptr) {
                                if (l[c] == 0) *to_step++ = first + c * row + model::kGhostRow;
                                if (l[c] == 1) outer.push_back(first + c * row + model::kGhostRow);
                                continue;
                            }
                            const bool rests = looks[i] && rest({at[0] + c / (cells / row) * e[0], at[1], at[2] + c % (cells / row)}, e[0], e[1]);
                            *(rests ? to_rest : to_step)++ = first + c * row;
                        }
                    }
                a = b;
            }
        from = to;
    }
    if (rest.any()) {
        out.skipped = static_cast<std::uint32_t>(to_rest - out.rows.data());
        std::copy(step.data(), to_step, to_rest);
        if (every && out.skipped == 0) {
            out.rows.clear();
            out.all = true;
            return out;
        }
    }
    out.first = static_cast<std::uint32_t>(out.rows.size());
    out.rows.insert(out.rows.end(), outer.begin(), outer.end());
    return out;
}

std::vector<std::uint32_t> TileLists::edge_cells(const TileGrid& child, const TileGrid* parent) const {
    const bool flat = spec_.dim == 2;
    const std::uint32_t B = spec_.block, E = B + 4;
    /* Per cell v of an axis of the box: the first and the last side (0, 1, 2) with a cell within two cells of it. A block has at least four cells, so there are two at most. */
    const auto first = [&](std::uint32_t v) { return v < 4 ? 0u : 1u; };
    const auto last = [&](std::uint32_t v) { return v < B ? 1u : 2u; };
    const auto part = [&](std::uint32_t v) { return v < 2 ? 0u : v < 2 + B ? 1u : 2u; };
    if (edges_.size() > kPatterns) edges_.clear();
    std::vector<std::uint32_t> out;
    for (const std::uint32_t id : child.slots()) {
        const auto [active, absent] = sides(child, id);
        if (absent == 0) continue;
        auto it = edges_.find({active, absent});
        if (it == edges_.end()) {
            std::vector<std::uint32_t> cells;
            for (std::uint32_t z = 0; z < (flat ? 1u : E); ++z)
                for (std::uint32_t y = 0; y < E; ++y)
                    for (std::uint32_t x = 0; x < E; ++x) {
                        const std::uint32_t own = part(x) + 3 * (part(y) + 3 * (flat ? 1u : part(z)));
                        std::uint32_t near = 0;
                        for (std::uint32_t k = flat ? 1u : first(z); k <= (flat ? 1u : last(z)); ++k)
                            for (std::uint32_t j = first(y); j <= last(y); ++j)
                                for (std::uint32_t i = first(x); i <= last(x); ++i) near |= 1u << (i + 3 * (j + 3 * k));
                        if (own == 13 ? (near & absent) != 0u
                                      : (absent >> own & 1u) != 0u && static_cast<std::uint32_t>(std::countr_zero(near & active)) == 13u)   /* of the tiles beside a free cell the first one lists it */
                            cells.push_back(x + E * (y + E * z));
                    }
            it = edges_.emplace(Sides{active, absent}, std::move(cells)).first;
        }
        const ParentBox box(child, parent, id, 2);
        for (const std::uint32_t c : it->second) {
            std::array<std::uint32_t, 4> at{};
            if (!box.put(c % E, (c / E) % E, c / (E * E), at.data())) throw Error(ErrorKind::Internal, "amr: a cell beside the edge outside the domain");
            out.insert(out.end(), at.begin(), at.end());
        }
    }
    return out;
}

std::vector<std::uint32_t> TileLists::neighbours(const TileGrid& grid) const {
    if (spec_.whole) return {};
    std::vector<std::uint32_t> out(27 * static_cast<std::size_t>(grid.active()), kNoTile);
    for (std::uint32_t slot = 0; slot < grid.active(); ++slot) {
        const std::array<std::uint32_t, 27> near = around(grid, grid.slots()[slot]);
        for (const Side& s : sides_)
            if (const std::uint32_t nb = near[bit(s.d)]; nb != kNoTile) out[27 * static_cast<std::size_t>(slot) + bit(s.d)] = grid.slot_of(nb);
    }
    return out;
}

std::vector<std::uint32_t> TileLists::move_pairs(const TileGrid& grid, const TileMove& m) const {
    std::vector<std::uint32_t> out;
    const std::array<std::uint32_t, 3> T = grid.tile_shape();
    const std::uint32_t n = grid.tile_cells(), g = TileGrid::kGhost, z0 = spec_.dim == 2 ? 0 : g;
    for (std::uint32_t z = z0; z < T[2] - z0; ++z)
        for (std::uint32_t y = g; y < T[1] - g; ++y)
            for (std::uint32_t x = g; x < T[0] - g; ++x) {
                const std::uint32_t c = x + T[0] * (y + T[1] * z);
                out.push_back(m.from * n + c);
                out.push_back(m.to * n + c);
            }
    return out;
}

}
