#include "sim/refine/tiles.hpp"

#include <algorithm>
#include <utility>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/tile_links.hpp"

namespace turbolbm::sim::refine {

namespace {

[[noreturn]] void bad_cfg(const std::string& msg) { throw Error(ErrorKind::Configuration, "amr: " + msg); }
[[noreturn]] void bad_arg(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "amr: " + msg); }

std::string text(const std::array<std::uint32_t, 3>& v) { return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + ")"; }

}

TileGrid::TileGrid(const TileSpec& spec) : spec_(spec) {
    const std::uint32_t B = spec_.block;
    if (spec_.dim != 2 && spec_.dim != 3) bad_cfg("the dimension is 2 or 3");
    if (spec_.level < 1 || spec_.level > 16) bad_cfg("a tile level is between 1 and 16");
    if (B < 4 || B % 2 != 0) bad_cfg("block = " + std::to_string(B) + " is not an even number of at least 4 cells");
    if (spec_.dim == 2 && spec_.root[2] != 1) bad_cfg("a 2D grid has one cell in z");
    std::uint64_t candidates = 1, tile = 1;
    for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) {
        if (spec_.root[a] == 0 || spec_.root[a] % B != 0) bad_cfg("the root shape " + text(spec_.root) + " is not a multiple of block = " + std::to_string(B) + " on axis " + std::to_string(a));
        const std::uint64_t cells = static_cast<std::uint64_t>(spec_.root[a]) << spec_.level;
        if (cells > 0x7fffffffull) bad_cfg("level " + std::to_string(spec_.level) + " has more than 2^31 cells on axis " + std::to_string(a));
        cells_[a] = static_cast<std::uint32_t>(cells);
        n_[a] = static_cast<std::uint32_t>(cells / (2ull * B));
        t_[a] = 2 * B + 2 * kGhost;
        candidates *= n_[a];
        if (candidates >= kNoTile) bad_cfg("level " + std::to_string(spec_.level) + " has more than 2^32 - 2 candidate tiles");
        tile *= t_[a];
    }
    if (spec_.capacity == 0) bad_cfg("level " + std::to_string(spec_.level) + " has no slot for a tile");
    if (spec_.whole) {
        if (stored_cells() >= kNoTile) bad_cfg("level " + std::to_string(spec_.level) + " has more than 2^32 - 2 cells");
        slot_of_.assign(static_cast<std::size_t>(candidates), kNoTile);
        for (std::size_t a = 0; a < 3; ++a)
            for (std::uint32_t c = 0; c < cells_[a]; ++c) parts_[a].push_back(static_cast<std::uint32_t>(model::brick_axis_index(cells_, brick(), static_cast<int>(a), c)));
        return;
    }
    if (spec_.capacity > model::kMaxTiles) bad_cfg("level " + std::to_string(spec_.level) + " has room for " + std::to_string(spec_.capacity) + " tiles, more than " + std::to_string(model::kMaxTiles) + ": use a larger `block` or a smaller `max_tiles`");
    if (tile * spec_.capacity >= kNoTile) bad_cfg("level " + std::to_string(spec_.level) + " with " + std::to_string(spec_.capacity) + " tiles has more than 2^32 - 2 stored cells");
    slot_of_.assign(static_cast<std::size_t>(candidates), kNoTile);
}

std::array<std::uint32_t, 3> TileGrid::brick() const { return spec_.whole ? model::tile_brick(spec_.dim, 2 * spec_.block) : std::array<std::uint32_t, 3>{0, 0, 0}; }

std::array<std::uint32_t, 3> TileGrid::stored_shape() const {
    if (spec_.whole) return cells_;
    std::array<std::uint32_t, 3> s = t_;
    s[static_cast<std::size_t>(spec_.dim - 1)] *= spec_.capacity;
    return s;
}

std::uint64_t TileGrid::stored_cells() const {
    const std::array<std::uint32_t, 3> s = stored_shape();
    return static_cast<std::uint64_t>(s[0]) * s[1] * s[2];
}

std::vector<std::array<std::uint32_t, 4>> TileGrid::places() const {
    std::vector<std::array<std::uint32_t, 4>> v;
    for (const std::uint32_t t : slots_) {
        if (!spec_.whole) break;
        const std::array<std::uint32_t, 3> c = index(t);
        v.push_back({c[0] * 2 * spec_.block, c[1] * 2 * spec_.block, spec_.dim == 3 ? c[2] * 2 * spec_.block : 0, 0});
    }
    return v;
}

std::uint32_t TileGrid::place(std::uint32_t id_, std::array<std::uint32_t, 3> local) const {
    const std::array<std::uint32_t, 3> v = index(id_);
    std::array<std::uint32_t, 3> c{0, 0, 0};
    for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) {
        const std::int64_t n = cells_[a], x = static_cast<std::int64_t>(v[a]) * 2 * spec_.block + local[a] - kGhost;
        if ((x < 0 || x >= n) && !spec_.periodic[a]) return kNoTile;
        c[a] = static_cast<std::uint32_t>((x + n) % n);
    }
    return at(c);
}

std::uint32_t TileGrid::neighbour(std::uint32_t id_, std::array<int, 3> d) const {
    std::array<std::uint32_t, 3> v = index(id_);
    for (std::size_t a = 0; a < 3; ++a) {
        const std::int64_t n = n_[a], x = static_cast<std::int64_t>(v[a]) + d[a];
        if ((x < 0 || x >= n) && !spec_.periodic[a]) return kNoTile;
        v[a] = static_cast<std::uint32_t>((x + n) % n);
    }
    return id(v);
}

std::array<double, 3> TileGrid::coord0(std::uint32_t id_, std::array<std::uint32_t, 3> local) const {
    const std::array<std::uint32_t, 3> v = index(id_);
    const double dx = 1.0 / static_cast<double>(1u << spec_.level);
    std::array<double, 3> x{0.0, 0.0, 0.0};
    for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a)
        x[a] = -0.5 + (static_cast<double>(static_cast<std::int64_t>(v[a]) * 2 * spec_.block + local[a] - kGhost) + 0.5) * dx;
    return x;
}

std::uint32_t TileGrid::locate(std::array<std::uint32_t, 3> c) const {
    std::array<std::uint32_t, 3> tile{0, 0, 0}, local{0, 0, 0};
    for (std::size_t a = 0; a < static_cast<std::size_t>(spec_.dim); ++a) {
        tile[a] = c[a] / (2 * spec_.block);
        local[a] = c[a] % (2 * spec_.block) + kGhost;
    }
    const std::uint32_t s = slot_of_[id(tile)];
    if (s != kNoTile && spec_.whole) return at(c);
    return s == kNoTile ? kNoTile : stored(s, local);
}

void TileGrid::check(std::span<const std::uint32_t> ids) const {
    if (ids.size() > spec_.capacity) bad_arg("level " + std::to_string(spec_.level) + " has " + std::to_string(spec_.capacity) + " slots, " + std::to_string(ids.size()) + " tiles are given");
    std::vector<std::uint32_t> v(ids.begin(), ids.end());
    std::sort(v.begin(), v.end());
    if (!v.empty() && v.back() >= candidate_count()) bad_arg("level " + std::to_string(spec_.level) + " has no tile " + std::to_string(v.back()) + " (it has " + std::to_string(candidate_count()) + " candidates)");
    if (const auto it = std::adjacent_find(v.begin(), v.end()); it != v.end()) bad_arg("tile " + std::to_string(*it) + " of level " + std::to_string(spec_.level) + " is given twice");
}

TileChange TileGrid::plan(std::span<const std::uint32_t> ids) const {
    check(ids);
    std::vector<std::uint32_t> want(ids.begin(), ids.end());
    std::sort(want.begin(), want.end());
    TileChange c;
    if (spec_.whole) {
        for (const std::uint32_t t : want)
            if (slot_of_[t] == kNoTile) c.added.push_back(t);
        for (const std::uint32_t s : slots_)
            if (!std::binary_search(want.begin(), want.end(), s)) c.removed.push_back(s);
        c.slots = std::move(want);
        return c;
    }
    c.slots = slots_;
    for (std::uint32_t& s : c.slots)
        if (!std::binary_search(want.begin(), want.end(), s)) {
            c.removed.push_back(s);
            s = kNoTile;
        }
    std::size_t hole = 0;
    for (const std::uint32_t t : want) {
        if (slot_of_[t] != kNoTile) continue;
        c.added.push_back(t);
        while (hole < c.slots.size() && c.slots[hole] != kNoTile) ++hole;
        if (hole == c.slots.size()) c.slots.push_back(t);
        else c.slots[hole] = t;
    }
    for (std::size_t s = want.size(); s < c.slots.size(); ++s) {   /* every added tile is below want.size() */
        if (c.slots[s] == kNoTile) continue;
        while (c.slots[hole] != kNoTile) ++hole;
        c.moved.push_back({c.slots[s], static_cast<std::uint32_t>(s), static_cast<std::uint32_t>(hole)});
        c.slots[hole] = c.slots[s];
    }
    c.slots.resize(want.size());
    return c;
}

void TileGrid::assign(std::span<const std::uint32_t> slots) {
    check(slots);
    /* `slots` may be a view of slots_ */
    const std::vector<std::uint32_t> now(slots.begin(), slots.end());
    for (const std::uint32_t t : slots_) slot_of_[t] = kNoTile;
    slots_ = now;
    for (std::size_t s = 0; s < slots_.size(); ++s) slot_of_[slots_[s]] = static_cast<std::uint32_t>(s);
}

std::string nesting_error(const TileGrid& parent, std::span<const std::uint32_t> parent_ids, const TileGrid& child, std::span<const std::uint32_t> child_ids) {
    std::vector<std::uint32_t> have(parent_ids.begin(), parent_ids.end());
    std::sort(have.begin(), have.end());
    const std::array<std::uint32_t, 3> n = child.candidates();
    for (const std::uint32_t t : child_ids) {
        const std::array<std::uint32_t, 3> at = child.index(t);
        /* The block grown by 2 cells touches the parent tile of the block and, because a tile is two blocks wide, the one beside it on the side of the block. */
        const auto side = [&](std::size_t a) { return a < static_cast<std::size_t>(child.spec().dim) ? (at[a] % 2 == 0 ? -1 : 1) : 0; };
        const std::uint32_t own = parent.id({at[0] / 2, at[1] / 2, child.spec().dim == 3 ? at[2] / 2 : 0});
        for (int m = 0; m < 8; ++m) {
            const std::array<int, 3> d = {(m & 1) != 0 ? side(0) : 0, (m & 2) != 0 ? side(1) : 0, (m & 4) != 0 ? side(2) : 0};
            const std::uint32_t p = parent.neighbour(own, d);
            if (p == kNoTile || std::binary_search(have.begin(), have.end(), p)) continue;
            return "tile " + text(at) + " of level " + std::to_string(child.spec().level) + " (of " + text(n) + ") needs tile " + text(parent.index(p)) + " of level " + std::to_string(parent.spec().level) +
                   ", which is not in use";
        }
    }
    return {};
}

}
