/* Levels of tiles in MultiLevelEngine: their storage, their lists, the cell types of their walls, and the change of the tiles. */
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "base/parallel.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "model/program/program.hpp"
#include "sim/refine/multilevel.hpp"

namespace turbolbm::sim::refine {

namespace {

[[noreturn]] void bad_cfg(const std::string& msg) { throw Error(ErrorKind::Configuration, "adaptive refinement: " + msg); }
[[noreturn]] void bad_arg(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "adaptive refinement: " + msg); }

constexpr std::size_t kMoveCells = std::size_t{1} << 20;   /* cells of one part of the copies between slots */

const model::FieldSpec& cell_field(const BuiltModel& built, std::string_view name) {
    const model::FieldSpec* f = built.registry.fields.find(name);
    if (f == nullptr || f->kind == model::FieldKind::sparse || f->kind == model::FieldKind::lagrangian) bad_arg("the level has no field '" + std::string(name) + "' with a value per cell");
    return *f;
}

const Lattice* set_lattice(const BuiltModel& built, std::string_view set) {
    for (const model::Module* m : built.active.modules)
        for (const model::SetDecl& sd : m->sets)
            if (sd.name == set) return &turbolbm::lattice(sd.lattice);
    return nullptr;
}

/* The bytes of one plain fluid cell of the field celltype. */
std::vector<std::byte> fluid_word(const BuiltModel& built) {
    const std::uint32_t w = built.registry.celltypes.find("kind")->code("fluid");
    std::vector<std::byte> b(model::elem_bytes(built.registry.celltypes.elem()));
    std::memcpy(b.data(), &w, b.size());
    return b;
}

bool all_fluid(const BuiltModel& built, std::span<const std::byte> words) {
    const std::vector<std::byte> fluid = fluid_word(built);
    for (std::size_t i = 0; i + fluid.size() <= words.size(); i += fluid.size())
        if (std::memcmp(words.data() + i, fluid.data(), fluid.size()) != 0) return false;
    return true;
}

/* A tile holds fluid and walls at rest only: other cells have a prescribed velocity, density or temperature, which does not follow a tile when it is switched on or changes its slot. */
void check_kinds(const BuiltModel& built, std::span<const std::byte> words) {
    const model::BitGroup& kind = *built.registry.celltypes.find("kind");
    const model::BitGroup* thermal = built.registry.celltypes.find("thermal_kind");
    const std::uint32_t mask = kind.mask(), fluid = kind.code("fluid"), wall = kind.code("wall");
    const std::uint32_t heat = thermal != nullptr ? thermal->mask() : 0, fixed = thermal != nullptr ? thermal->code("fixed") : 1;
    const std::size_t w = model::elem_bytes(built.registry.celltypes.elem());
    for (std::size_t i = 0; i + w <= words.size(); i += w) {
        std::uint32_t v = 0;
        std::memcpy(&v, words.data() + i, w);
        if (((v & mask) != fluid && (v & mask) != wall) || (v & heat) == fixed) bad_arg("a cell of a tile is neither fluid nor a wall at rest without a fixed temperature");
    }
}

void repeat(std::span<const std::byte> value, std::span<std::byte> to) {
    for (std::size_t c = 0; c < to.size(); c += value.size()) std::memcpy(to.data() + c, value.data(), value.size());
}

/* The cells of a tile, ghost layers included, in the memory of a level that is stored whole, or (`plain`) in an array of the level with x fastest: per axis their parts of the place, kNoTile beyond the end of the domain. */
struct Box {
    std::array<std::vector<std::uint32_t>, 3> at;
    std::array<std::uint32_t, 3> T;

    Box(const TileGrid& g, std::uint32_t id, bool plain = false) : T(g.tile_shape()) {
        const std::array<std::uint32_t, 3> N = g.cells(), v = g.index(id);
        for (std::size_t a = 0; a < 3; ++a) {
            const bool used = a < static_cast<std::size_t>(g.spec().dim);
            for (std::uint32_t i = 0; i < T[a]; ++i) {
                const std::int64_t n = N[a], x = used ? static_cast<std::int64_t>(v[a]) * 2 * g.spec().block + i - TileGrid::kGhost : 0;
                const std::uint32_t c = static_cast<std::uint32_t>((x + n) % n);
                at[a].push_back((x < 0 || x >= n) && !g.spec().periodic[a] ? kNoTile : !plain ? g.axis_part(a, c) : a == 0 ? c : a == 1 ? c * N[0] : c * N[0] * N[1]);
            }
        }
    }

    /* f(from, to, n) for the pieces of the row from x0 to x1: n cells from `from` in the box are those from `to` in the level. */
    template <class F>
    void row(std::uint32_t x0, std::uint32_t x1, std::uint32_t y, std::uint32_t z, F&& f) const {
        if (at[1][y] == kNoTile || at[2][z] == kNoTile) return;
        const std::size_t from = T[0] * (y + static_cast<std::size_t>(T[1]) * z), to = static_cast<std::size_t>(at[1][y]) + at[2][z];
        for (std::uint32_t x = x0; x < x1;) {
            std::uint32_t n = 1;
            if (at[0][x] != kNoTile) {
                while (x + n < x1 && at[0][x + n] == at[0][x] + n) ++n;
                f(from + x, to + at[0][x], static_cast<std::size_t>(n));
            }
            x += n;
        }
    }
};

/* One component of a field of a level that is stored whole, from the boxes of the tiles `ids`, one after the other. Where boxes overlap, the tile that has the cell inside counts, then one that has it in its
   inner ghost layer. shift: a value belongs to the cell that lies this far before the place that stores it (a population: to the cell that loads it), and that cell decides. */
void scatter(const TileGrid& g, std::span<const std::uint32_t> ids, const std::byte* boxes, std::size_t elem, std::byte* level, std::array<int, 3> shift = {0, 0, 0}) {
    const std::array<std::uint32_t, 3> T = g.tile_shape();
    const std::size_t cells = g.tile_cells();
    const int D = g.spec().dim;
    const auto depth = [&](std::uint32_t v, int a) { return a >= D ? 2u : std::min({v, T[static_cast<std::size_t>(a)] - 1 - v, 2u}); };
    const auto one = [&](std::size_t i, std::uint32_t layer) {
        const Box box(g, ids[i]);
        const std::byte* from = boxes + i * cells * elem;
        const auto put = [&](std::uint32_t x0, std::uint32_t x1, std::int64_t y, std::int64_t z) {
            const std::int64_t a = std::max<std::int64_t>(static_cast<std::int64_t>(x0) + shift[0], 0), b = std::min<std::int64_t>(static_cast<std::int64_t>(x1) + shift[0], T[0]);
            if (a >= b) return;
            box.row(static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(y), static_cast<std::uint32_t>(z), [&](std::size_t f, std::size_t t, std::size_t n) { std::memcpy(level + t * elem, from + f * elem, n * elem); });
        };
        for (std::uint32_t z = 0; z < T[2]; ++z)
            for (std::uint32_t y = 0; y < T[1]; ++y) {
                const std::uint32_t d = std::min(depth(y, 1), depth(z, 2));
                const std::int64_t my = static_cast<std::int64_t>(y) + shift[1], mz = static_cast<std::int64_t>(z) + shift[2];
                if (d < layer || my < 0 || my >= T[1] || mz < 0 || mz >= T[2]) continue;
                if (d == layer) {
                    put(layer, T[0] - layer, my, mz);
                } else {
                    put(layer, layer + 1, my, mz);
                    put(T[0] - 1 - layer, T[0] - layer, my, mz);
                }
            }
    };
    for (std::uint32_t layer = 0; layer < 2; ++layer)
        for (std::size_t i = 0; i < ids.size(); ++i) one(i, layer);
    parallel_for(ids.size(), [&](std::size_t i) { one(i, 2); });
}

/* The other way. What lies beyond the end of the domain is left as it is. */
void gather(const TileGrid& g, std::span<const std::uint32_t> ids, const std::byte* level, std::size_t elem, std::byte* boxes) {
    const std::array<std::uint32_t, 3> T = g.tile_shape();
    parallel_for(ids.size(), [&](std::size_t i) {
        const Box box(g, ids[i]);
        std::byte* to = boxes + i * g.tile_cells() * elem;
        for (std::uint32_t z = 0; z < T[2]; ++z)
            for (std::uint32_t y = 0; y < T[1]; ++y) box.row(0, T[0], y, z, [&](std::size_t f, std::size_t t, std::size_t n) { std::memcpy(to + f * elem, level + t * elem, n * elem); });
    });
}

bool acts(const model::ModelConfig& c, const char* name) {
    const auto it = c.params.find(name);
    return it != c.params.end() && std::any_of(it->second.v.begin(), it->second.v.end(), [](double v) { return v != 0.0; });
}

/* What cannot run with levels of tiles: the settings of any grid, and the modules of a level. The same for both forms of storage, and known before any grid is built. */
void check_model(const model::ModuleRegistry& modules, const model::ModelConfig& c, bool of_tiles) {
    if (const auto no = of_tiles ? model::refused_by_storage(modules, c, true) : std::nullopt) bad_cfg("the module '" + no->module + "' cannot be used (" + no->why + ")");
    if (c.wall != model::WallMode::one_step) bad_cfg("the wall mode 'implicit' keeps reflected populations in the memory of the wall cells, which a change of the tiles does not carry; use 'one_step'");
    if (c.stochastic_rounding) bad_cfg("stochastic rounding draws its numbers from the address of a cell, so that the result would depend on where a tile is stored; use the storage without '_sr'");
    for (const model::Module* m : model::resolve(modules, c).modules) {
        if (m->name == "streaming.two_array") bad_cfg("the streaming with two arrays cannot be used; use 'streaming.inplace'");
        if (!of_tiles) continue;
        for (const model::FieldDecl& f : m->fields) {
            if (f.persistence != model::Persistence::checkpointed || f.kind == model::FieldKind::sparse || f.kind == model::FieldKind::lagrangian || f.name == "wale_nu_t" || f.name == "reg_s") continue;
            bad_cfg("the module '" + m->name + "' cannot be used: its field '" + f.name + "' holds a value per cell between steps, and a new tile has none for it");
        }
    }
    if (acts(c, "beta") && acts(c, "gravity")) bad_cfg("buoyancy (beta != 0 and a non-zero gravity) cannot be used; a passive scalar can");
}

}

PatchGeometry tile_level_geometry(const TileSpec& spec) {
    const TileGrid grid(spec);
    PatchGeometry g;
    g.index = spec.level;
    g.parent = spec.level - 1;
    g.level = spec.level;
    g.shape = g.interior = g.hi = g.hi_padded = grid.stored_shape();
    g.periodic = spec.periodic;
    g.dx = 1.0 / static_cast<double>(1u << spec.level);
    return g;
}

std::uint32_t tile_work_group(const TileSpec& spec, std::uint32_t wanted) {
    if (spec.whole) return wanted == 0 || 256 % wanted == 0 ? 256 : wanted;   // the list of cells is filled up to whole groups, and larger ones cost less per cell
    const TileGrid grid(spec);
    const std::uint32_t n = grid.tile_cells(), T = grid.tile_shape()[0];
    if (wanted != 0 && n % wanted == 0) return wanted;
    for (const std::uint32_t m : {4u, 2u, 1u})   // T is a multiple of 4, so whole rows always fit
        if (m * T <= 256 && n % (m * T) == 0) return m * T;
    return 16;
}

/* Checks the setups of levels of tiles and completes them for their storage. */
void MultiLevelEngine::prepare_tiles(backend::Device& dev, const model::ModuleRegistry& modules, std::vector<PatchSetup>& setups) {
    if (setups[0].tiles) bad_cfg("the unrefined grid does not consist of tiles");
    for (std::size_t l = 1; l < setups.size(); ++l) {
        const PatchSetup& s = setups[l];
        const std::string what = "level " + std::to_string(l);
        if (!s.tiles) bad_cfg("fixed patches cannot be combined with adaptive levels");
        const TileSpec &t = *s.tiles, &first = *setups[1].tiles;
        if (t.level != l || s.geom.index != l || s.geom.parent != l - 1 || s.geom.level != l || s.geom.shape != TileGrid(t).stored_shape()) bad_cfg(what + ": the setups are levels 1, 2, ... in order, with geom = tile_level_geometry(tiles)");
        if (t.dim != first.dim || t.block != first.block || t.root != setups[0].geom.shape || t.periodic != first.periodic) bad_cfg(what + ": the block size, the unrefined grid and the periodic axes are the same on every level");
        if (l > 1 && t.whole && !setups[l - 1].tiles->whole) bad_cfg(what + ": a level cannot be stored whole when its parent is stored tile by tile");
    }
    for (const PatchSetup& s : setups) check_model(modules, s.model_cfg, s.tiles.has_value());

    dev_ = &dev;
    beta_acts_ = acts(setups[0].model_cfg, "beta");
    gravity_acts_ = acts(setups[0].model_cfg, "gravity");
    all_whole_ = std::all_of(setups.begin() + 1, setups.end(), [](const PatchSetup& p) { return p.tiles->whole; });
    if (all_whole_) {   // the unrefined grid takes its cells from a list too, if it can
        model::BlockGeometry block = setups[0].model_cfg.block;
        block.rows = setups[1].tiles->block % 8 == 0 ? 8 : 4;
        if (setups[1].tiles->block % 4 == 0 && model::takes_cell_rows(block)) {
            setups[0].model_cfg.block = block;
            setups[0].model_cfg.shape = model::LaunchShape::linear;
        }
    }
    const std::shared_ptr<backend::Queue> queue = dev.queue();   // an event between two queues costs more time than a small launch
    for (PatchSetup& s : setups) {
        health_.push_back(s.driver_opt.health_interval);
        s.driver_opt.queue = queue;
        if (!s.tiles) continue;
        s.driver_opt.periodic = std::array<bool, 3>{true, true, true};   // the grid in memory only wraps; the ends of the domain are cell types
        s.driver_opt.work_group = tile_work_group(*s.tiles, s.driver_opt.work_group);
        s.model_cfg.shape = model::LaunchShape::linear;
        if (s.tiles->whole) {
            s.model_cfg.block.rows = 8;
            s.model_cfg.block.brick = TileGrid(*s.tiles).brick();
        } else {
            s.model_cfg.tile_edge = s.model_cfg.block.tile = 2 * s.tiles->block + 2 * TileGrid::kGhost;
        }
    }
}

void MultiLevelEngine::init_tiles(backend::Device& dev, PatchNode& node, const TileSpec& spec, std::uint32_t work_group) {
    node.tiles = std::make_unique<TileLevel>(spec, lagged_gradient(*node.built));
    TileLevel& t = *node.tiles;
    t.work_group = work_group;
    node.drv->set_caller_flushes(true);   // advance_level() flushes once per level and step; a flush costs as much as a small launch
    patches_[0].drv->set_caller_flushes(true);
    if (spec.whole) return;
    const model::FieldRegistry& reg = node.built->registry.fields;
    CellCopySpec cs;
    cs.shape = node.geom.shape;
    cs.nut = reg.find("wale_nu_t") != nullptr;
    cs.strain = reg.find("reg_s") != nullptr;
    cs.lat = set_lattice(*node.built, "f");
    cs.lat_g = set_lattice(*node.built, "g");
    cs.elem_f = model::elem_bytes(cell_field(*node.built, "f").elem);
    if (cs.lat_g != nullptr) cs.elem_g = model::elem_bytes(cell_field(*node.built, "g").elem);
    cs.tile_cells = t.grid.tile_cells();
    t.copier = std::make_unique<CellCopier>(dev, cs);
    const auto put = [&](const std::vector<std::uint32_t>& v, std::unique_ptr<backend::Buffer>& b, std::size_t& count, std::size_t per_entry) {
        count = v.size() / per_entry;
        if (count == 0) return;
        b = dev.allocate(backend::BufferDesc{v.size() * sizeof(std::uint32_t), false, true});
        (void)node.drv->queue().write(*b, 0, v.size() * sizeof(std::uint32_t), v.data());
    };
    put(t.lists.sibling_cells(), t.cells, t.ghosts, 2);
    t.neighbours = dev.allocate(backend::BufferDesc{27ull * spec.capacity * sizeof(std::uint32_t), false, true});
    for (std::size_t set = 0; set < (cs.lat_g != nullptr ? 2u : 1u); ++set) {
        const Lattice& lat = set == 0 ? *cs.lat : *cs.lat_g;
        for (std::size_t all = 0; all < 2 && !cs.nut && !cs.strain; ++all) put(t.lists.sibling_slots(lat, all == 1), t.slots[set][all], t.slot_count[set][all], 4);
        put(t.lists.link_slots(lat), t.link_slots[set], t.link_count[set], 4);
        put(t.lists.edge_slots(lat), t.edge_slots[set], t.edge_count[set], 4);
    }
}

const TileGrid& MultiLevelEngine::tile_grid(std::size_t level) const {
    if (level == 0 || level > tile_levels()) bad_arg("there is no level " + std::to_string(level) + " of tiles");
    return patches_[level].tiles->grid;
}

LevelLoad MultiLevelEngine::tile_load(std::size_t level) const {
    const TileGrid& g = tile_grid(level);
    std::uint64_t cells = g.active();
    for (int a = 0; a < g.spec().dim; ++a) cells *= 2ull * g.spec().block;
    return {cells, patches_[level].coupler->ghost_cell_count(), g.spec().whole, false};
}

void MultiLevelEngine::set_tile_cell_types(TileCellTypes words, ListedTiles listed) {
    make_valid();
    tile_words_ = std::move(words);
    listed_tiles_ = std::move(listed);
    for (PatchNode& p : patches_)
        if (p.tiles) p.tiles->typed = false;
}

void MultiLevelEngine::setup_tiles() {
    if (!open_) make_valid();
    const Inside inside(*this);
    for (std::size_t l = 0; l < patches_.size(); ++l) settle_ghosts(l);
    out_of_step_ = true;   // until all of it is done
    patches_first([this](PatchNode& p, std::size_t) {
        p.drv->setup();
        p.restricted_all = true;
        if (!p.tiles) return;
        rest_unused_slots(p);
        p.tiles->layers = 0;
        p.tiles->inner = TileLevel::Inner::unknown;
    });
    for (std::size_t l = 0; l < patches_.size(); ++l) mark_level(l);
    finish();
    started_ = true;
    out_of_step_ = open_ = old_cells_ = false;
}

/* setup() also starts the free slots, from no data. The outer ghost layer of a tile streams from the slot beside it, so they get the state at rest: a shifted population of 0, and for the gradient of the WALE
   model, which is read across the end of the memory too, no velocity and no eddy viscosity. A level that is stored whole has valid numbers everywhere once a tile was uploaded. */
void MultiLevelEngine::rest_unused_slots(PatchNode& node) {
    const TileGrid& g = node.tiles->grid;
    rest_cells(node, g.spec().whole ? (g.active() == 0 ? 0 : g.stored_cells()) : std::uint64_t{g.tile_cells()} * g.active());
}

void MultiLevelEngine::rest_cells(PatchNode& node, std::uint64_t first) {
    const std::uint64_t N = node.tiles->grid.stored_cells();
    if (first == N) return;
    for (const char* name : {"f", "g", "u", "wale_nu_t", "reg_s"}) {
        const model::FieldSpec* f = node.built->registry.fields.find(name);
        if (f == nullptr) continue;
        const std::uint64_t elem = model::elem_bytes(f->elem), part = std::min<std::uint64_t>(N - first, std::uint64_t{1} << 22);
        const std::vector<std::byte> zeros(static_cast<std::size_t>(part * elem));
        for (std::uint32_t c = 0; c < f->components; ++c)
            for (std::uint64_t at = first; at < N; at += part) (void)node.drv->queue().write(node.drv->buffer(name), (c * N + at) * elem, std::min(part, N - at) * elem, zeros.data());
    }
}

MultiLevelEngine::TileInstall MultiLevelEngine::install_for(const PatchNode& node, const TileGrid& grid, const TileGrid* parent) const {
    const TileLists& lists = node.tiles->lists;
    TileInstall t{lists.tables(grid, parent, false, node.tiles->kept), {}};
    if (!node.tiles->whole() && grid.active() != 0) t.neighbours = lists.neighbours(grid);
    if (node.coupler->spec().strain) t.tables.edge = lists.edge_cells(grid, parent);
    return t;
}

void MultiLevelEngine::install_tiles(PatchNode& node, const TileInstall& to) {
    TileLevel& t = *node.tiles;
    backend::Queue& q = node.drv->queue();
    node.coupler->set_tiles(q, to.tables);
    if (!to.neighbours.empty()) (void)q.write(*t.neighbours, 0, to.neighbours.size() * sizeof(std::uint32_t), to.neighbours.data());
    t.siblings = std::any_of(to.neighbours.begin(), to.neighbours.end(), [](std::uint32_t n) { return n != kNoTile; });
    t.links = to.neighbours;
    t.rim_stale = true;
    t.layers = 0;
    t.inner = TileLevel::Inner::unknown;
    t.snapshot = false;
    t.due = TileLevel::Due::nothing;
    if (t.whole()) return;   // install_rows
    node.drv->set_cell_limit(static_cast<std::uint64_t>(t.grid.active()) * t.grid.tile_cells());
    limit_cells(node);
}

/* The cells of a step of a level with the tiles `grids`; none for a level that has no list. */
std::optional<model::CellRowsTable> MultiLevelEngine::rows_of(std::size_t level, std::span<const TileGrid> grids) const {
    const PatchNode& node = patches_[level];
    const model::BlockGeometry& block = node.built->config.block;
    if (block.rows == 0) return std::nullopt;
    TileLists::Resting rest;
    const TileLevel* child = level + 1 < patches_.size() ? patches_[level + 1].tiles.get() : nullptr;
    // With a lagged gradient and tiles of 4 cells every restriction into a level of tiles is a full one (restrict_all).
    if (all_whole_ && child != nullptr && !(level > 0 && child->grid.spec().block < 8 && lagged_gradient(*node.built))) rest = child->lists.resting(grids[level], child->kept);
    return model::cell_rows_table(block, level == 0 ? child->lists.parent_rows(grids[0], rest, block.rows) : node.tiles->lists.rows(grids[level - 1], rest), patches_[1].tiles->work_group);
}

void MultiLevelEngine::install_rows(std::size_t level, const std::optional<model::CellRowsTable>& rows) {
    if (!rows) return;
    PatchNode& node = patches_[level];
    node.drv->set_cell_rows(rows->words);
    node.rest_items = rows->skip_items;
    if (level == 0) {
        node.root_items = rows->all_items;
        node.drv->set_step_items(node.root_items);
        return;
    }
    node.tiles->first_items = rows->first_items;
    node.tiles->all_items = rows->all_items;
    node.drv->set_cell_limit(rows->inside_items);
    limit_cells(node);
}

/* The grids with these sets of tiles, checked but not yet assigned. */
std::vector<TileGrid> MultiLevelEngine::grids_for(std::span<const std::vector<std::uint32_t>> levels) const {
    if (tile_levels() == 0) bad_arg("this run has no levels of tiles");
    if (levels.size() != tile_levels()) bad_arg(std::to_string(levels.size()) + " sets of tiles for " + std::to_string(tile_levels()) + " levels");
    std::vector<TileGrid> g;
    for (std::size_t l = 1; l < patches_.size(); ++l) {
        g.push_back(patches_[l].tiles->grid);
        (void)g.back().plan(levels[l - 1]);
        if (l == 1) continue;
        if (const std::string e = nesting_error(g[l - 2], levels[l - 2], g[l - 1], levels[l - 1]); !e.empty()) bad_arg(e);
    }
    return g;
}

void MultiLevelEngine::assign_tiles(std::span<const std::vector<std::uint32_t>> levels) {
    std::vector<TileGrid> grids = grids_for(levels);
    finish();
    if (!open_) make_valid();
    const Inside inside(*this);
    to_bricks();
    for (std::size_t l = 1; l < patches_.size(); ++l) unlink_level(patches_[l]);
    for (PatchNode& p : patches_) p.restricted_all = true;   // there is no state any more
    started_ = open_ = old_cells_ = false;
    for (std::size_t l = 1; l < patches_.size(); ++l) {
        half_moved_ = l;
        TileGrid& g = patches_[l].tiles->grid;
        g.assign(levels[l - 1]);
        grids[l - 1] = g;
        install_tiles(patches_[l], install_for(patches_[l], g, l > 1 ? &grids[l - 2] : nullptr));
    }
    for (std::size_t l = 0; l < patches_.size(); ++l) install_rows(l, rows_of(l, grids));
    half_moved_ = mixed_order_ ? patches_.size() - 1 : 0;
}

void MultiLevelEngine::upload_tiles(std::size_t level, std::string_view field, std::span<const std::byte> data) {
    make_valid();
    std::optional<Inside> inside;
    if (old_cells_) inside.emplace(*this);   // a new state may be written
    const TileGrid& g = tile_grid(level);
    PatchNode& node = patches_[level];
    const model::FieldSpec& f = cell_field(*node.built, field);
    const bool types = field == "celltype";
    const std::size_t elem = model::elem_bytes(f.elem), tile = static_cast<std::size_t>(g.tile_cells()) * elem, used = tile * g.active(), all = static_cast<std::size_t>(g.stored_cells()) * elem;
    if (data.size() != used * f.components) bad_arg("upload_tiles '" + std::string(field) + "': " + std::to_string(data.size()) + " bytes given, the tiles in use hold " + std::to_string(used * f.components));
    if (types) {
        check_kinds(*node.built, data);
        tile_walls_ = tile_walls_ || !all_fluid(*node.built, data);
        if (tile_walls_ && node.tiles->whole()) node.drv->set_all_fluid(false);
    }
    if (data.empty()) return;
    std::vector<std::byte> full;
    if (types && g.spec().whole) {
        full = whole_types(node);
    } else {
        if (types) list_walls(node);
        full.resize(all * f.components);
    }
    if (types) add_walls(node, data);
    for (std::size_t c = 0; c < f.components; ++c) {   // the other cells repeat the first cell, or the first tile, so that setup() sees valid numbers everywhere
        const std::span<const std::byte> from = data.subspan(c * used, used);
        const std::span<std::byte> to = std::span<std::byte>(full).subspan(c * all, all);
        if (g.spec().whole) {
            if (!types) repeat(from.first(elem), to);
            scatter(g, g.slots(), from.data(), elem, to.data());
        } else {
            repeat(from.first(tile), to);
            std::memcpy(to.data(), from.data(), used);
        }
    }
    node.drv->write_field(field, full);
}

void MultiLevelEngine::list_walls(PatchNode& node) {
    TileLevel& t = *node.tiles;
    t.typed = false;
    t.solid.clear();
    if (tile_words_) {
        const std::vector<std::byte> fluid = fluid_word(*node.built);
        std::vector<std::byte> plain(t.grid.tile_cells() * fluid.size()), words;
        repeat(fluid, plain);
        const std::uint32_t level = node.geom.level;
        const auto ask = [&](std::uint32_t id) {
            words = plain;
            tile_words_(level, id, words);
            if (words == plain) return;
            check_kinds(*node.built, words);
            t.solid.emplace(id, words);
        };
        if (listed_tiles_) {
            for (const std::uint32_t id : listed_tiles_(level)) ask(id);
        } else {
            for (std::uint32_t id = 0; id < t.grid.candidate_count(); ++id) ask(id);
        }
    }
    t.typed = walls_changed_ = true;
}

void MultiLevelEngine::add_walls(PatchNode& node, std::span<const std::byte> boxes) {
    TileLevel& t = *node.tiles;
    const std::size_t box = t.grid.active() == 0 ? 0 : boxes.size() / t.grid.active();
    for (std::uint32_t s = 0; s < t.grid.active(); ++s) {
        const std::span<const std::byte> words = boxes.subspan(s * box, box);
        if (!all_fluid(*node.built, words)) t.solid.insert_or_assign(t.grid.slots()[s], std::vector<std::byte>(words.begin(), words.end()));
    }
}

std::vector<std::byte> MultiLevelEngine::whole_types(PatchNode& node) {
    const TileLevel& t = *node.tiles;
    const std::vector<std::byte> fluid = fluid_word(*node.built);
    std::vector<std::byte> level(static_cast<std::size_t>(t.grid.stored_cells()) * fluid.size()), boxes;
    repeat(fluid, level);
    list_walls(node);
    std::vector<std::uint32_t> ids;
    for (const auto& [id, words] : t.solid) {
        ids.push_back(id);
        boxes.insert(boxes.end(), words.begin(), words.end());
    }
    scatter(t.grid, ids, boxes.data(), fluid.size(), level.data());
    return level;
}

/* Stored whole: writes the cell types of every tile, in use or not. The device has those of the tiles in use. */
void MultiLevelEngine::type_level(PatchNode& node) {
    const TileLevel& t = *node.tiles;
    const std::size_t elem = fluid_word(*node.built).size();
    std::vector<std::byte> boxes(std::size_t{t.grid.active()} * t.grid.tile_cells() * elem);
    const std::vector<std::byte> now = node.drv->read_field("celltype");
    std::vector<std::byte> level = whole_types(node);
    gather(t.grid, t.grid.slots(), now.data(), elem, boxes.data());
    add_walls(node, boxes);
    scatter(t.grid, t.grid.slots(), boxes.data(), elem, level.data());
    (void)node.drv->queue().write(node.drv->buffer("celltype"), 0, level.size(), level.data());
}

/* After type_level(): the words of a tile do not know the cells beside it, so the tags in its outermost layer can be wrong, and that layer is the inside of the next tile. Sets them again. */
void MultiLevelEngine::retag_walls(PatchNode& node) {
    const TileLevel& t = *node.tiles;
    if (t.solid.empty()) return;
    const std::array<std::uint32_t, 3> T = t.grid.tile_shape();
    const std::uint32_t first = t.grid.spec().dim == 2 ? 0 : 1, last = T[2] - first;
    std::vector<std::uint32_t> boxes = t.grid.slots();   // also those without a wall: one may lie just outside
    for (const auto& [id, words] : t.solid)
        if (t.grid.slot_of(id) == kNoTile) boxes.push_back(id);
    node.drv->retag(boxes.size(), [&](std::size_t i, std::vector<std::uint64_t>& cells) {
        const Box box(t.grid, boxes[i]);
        const auto add = [&](std::uint32_t x0, std::uint32_t x1, std::uint32_t y, std::uint32_t z) {
            box.row(x0, x1, y, z, [&](std::size_t, std::size_t to, std::size_t n) {
                for (std::size_t c = 0; c < n; ++c) cells.push_back(to + c);
            });
        };
        for (std::uint32_t z = 0; z < T[2]; ++z)
            for (std::uint32_t y = 0; y < T[1]; ++y) {
                if (z < first || z >= last || y == 0 || y == T[1] - 1) {
                    add(0, T[0], y, z);
                } else {
                    add(0, 1, y, z);
                    add(T[0] - 1, T[0], y, z);
                }
            }
    });
}

/* kept_cells() from the cell types of the level and its parent. */
KeptCells MultiLevelEngine::kept_of(std::size_t level) {
    struct Kind {   /* the unrefined grid may have wider words */
        std::size_t bytes;
        std::uint32_t mask, fluid;
        explicit Kind(const BuiltModel& built) : bytes(model::elem_bytes(built.registry.celltypes.elem())), mask(built.registry.celltypes.find("kind")->mask()), fluid(built.registry.celltypes.find("kind")->code("fluid")) {}
        bool operator()(const std::vector<std::byte>& words, std::size_t cell) const {
            std::uint32_t w = 0;
            std::memcpy(&w, words.data() + cell * bytes, bytes);
            return (w & mask) == fluid;
        }
    };
    const TileLevel& t = *patches_[level].tiles;
    const std::array<std::uint32_t, 3> T = t.grid.tile_shape();
    const bool flat = t.grid.spec().dim == 2;
    const Kind here(*patches_[level].built), there(*patches_[level - 1].built);
    const auto inner = [&](std::array<std::uint32_t, 3> c) {
        const std::uint32_t G = TileGrid::kGhost;
        return G + c[0] + static_cast<std::size_t>(T[0]) * (G + c[1] + static_cast<std::size_t>(T[1]) * (flat ? 0 : G + c[2]));
    };
    std::vector<std::uint32_t> walls;
    for (const auto& [id, words] : t.solid) walls.push_back(id);
    const auto child = [&](std::uint32_t id, std::array<std::uint32_t, 3> c) { return here(t.solid.at(id), inner(c)); };
    const TileLevel* up = level > 1 ? patches_[level - 1].tiles.get() : nullptr;
    std::vector<std::byte> root;   // read when a cell asks for it
    const auto parent = [&](std::array<std::uint32_t, 3> c) {
        if (up == nullptr) {
            if (root.empty()) root = patches_[0].drv->read_field("celltype");
            const auto n = patches_[0].geom.shape;
            return there(root, c[0] + static_cast<std::size_t>(n[0]) * (c[1] + static_cast<std::size_t>(n[1]) * c[2]));
        }
        const std::uint32_t R = 2 * up->grid.spec().block;
        const auto it = up->solid.find(up->grid.id({c[0] / R, c[1] / R, c[2] / R}));   // a tile that is not there holds fluid only
        return it == up->solid.end() || there(it->second, inner({c[0] % R, c[1] % R, c[2] % R}));
    };
    return kept_cells(t.grid, walls, child, parent, up != nullptr ? &up->grid : nullptr, up != nullptr ? up->kept : KeptCells{}, lagged_gradient(*patches_[0].built) ? 2 : 1);
}

bool MultiLevelEngine::kept_changed() {
    for (std::size_t l = 1; l < patches_.size(); ++l) {
        KeptCells kept = kept_of(l);
        kept_stale_ = kept_stale_ || kept != patches_[l].tiles->kept;
        patches_[l].tiles->kept = std::move(kept);
    }
    walls_changed_ = false;
    return kept_stale_;
}

/* Makes the lists again after a change of the walls. */
void MultiLevelEngine::refresh_walls() {
    if ((!walls_changed_ && !kept_stale_) || !kept_changed()) return;
    for (std::size_t l = 1; l < patches_.size(); ++l)
        if (!patches_[l].tiles->whole()) settle_ghosts(l);   // install_tiles forgets the ghost cells that are due
    finish();
    std::vector<TileGrid> grids;
    for (std::size_t l = 1; l < patches_.size(); ++l) grids.push_back(patches_[l].tiles->grid);
    for (std::size_t l = 1; l < patches_.size(); ++l) install_tiles(patches_[l], install_for(patches_[l], grids[l - 1], l > 1 ? &grids[l - 2] : nullptr));
    for (std::size_t l = 0; l < patches_.size(); ++l) install_rows(l, rows_of(l, grids));
    kept_stale_ = false;
}

void MultiLevelEngine::move_tiles(PatchNode& node, std::span<const TileMove> moves) {
    const TileLevel& t = *node.tiles;
    backend::Queue& q = node.drv->queue();
    std::size_t per_tile = 1;
    for (int a = 0; a < t.grid.spec().dim; ++a) per_tile *= 2 * t.grid.spec().block;
    const std::size_t part = std::max<std::size_t>(kMoveCells / per_tile, 1);
    for (std::size_t first = 0; first < moves.size(); first += part) {
        std::vector<std::uint32_t> list;
        for (const TileMove& m : moves.subspan(first, std::min(part, moves.size() - first))) {
            const std::vector<std::uint32_t> one = t.lists.move_pairs(t.grid, m);
            list.insert(list.end(), one.begin(), one.end());
        }
        const std::unique_ptr<backend::Buffer> b = dev_->allocate(backend::BufferDesc{list.size() * sizeof(std::uint32_t), false, true});
        (void)q.write(*b, 0, list.size() * sizeof(std::uint32_t), list.data());
        (void)t.copier->copy_pairs(q, *b, list.size() / 2, cell_fields(node));
        q.finish();
    }
}

/* The cell types of the slots that hold another tile than before; the last one may have had a wall. */
void MultiLevelEngine::type_slots(PatchNode& node, const TileChange& change) {
    const TileLevel& t = *node.tiles;
    if (!tile_words_ && t.solid.empty()) return;
    const std::vector<std::byte> fluid = fluid_word(*node.built);
    std::vector<std::byte> plain(t.grid.tile_cells() * fluid.size());
    repeat(fluid, plain);
    std::vector<std::uint32_t> ids = change.added;
    for (const TileMove& m : change.moved) ids.push_back(m.id);
    for (const std::uint32_t id : ids) {
        const auto it = t.solid.find(id);
        const std::vector<std::byte>& words = it != t.solid.end() ? it->second : plain;
        (void)node.drv->queue().write(node.drv->buffer("celltype"), static_cast<std::uint64_t>(t.grid.slot_of(id)) * words.size(), words.size(), words.data());
    }
}

std::vector<TileChange> MultiLevelEngine::set_tiles(std::span<const std::vector<std::uint32_t>> levels) {
    check_state();
    check_in_step();
    if (!started_) bad_arg("set_tiles before setup(); assign_tiles gives the first tiles");
    std::vector<TileGrid> grids = grids_for(levels);
    std::vector<TileChange> changes;
    for (std::size_t i = 0; i < grids.size(); ++i) changes.push_back(grids[i].plan(levels[i]));
    if (std::all_of(changes.begin(), changes.end(), [](const TileChange& c) { return c.empty(); })) return changes;
    make_valid();   // by the tiles that have made the steps

    for (std::size_t l = 1; l < patches_.size(); ++l) {   // where the walls are not listed yet
        PatchNode& node = patches_[l];
        const TileLevel& t = *node.tiles;
        if (t.typed) continue;
        if (t.whole()) {
            try {
                type_level(node);
                retag_walls(node);
            } catch (...) {
                node.tiles->typed = false;
                throw;
            }
            continue;
        }
        std::vector<std::byte> boxes(std::size_t{t.grid.active()} * t.grid.tile_cells() * fluid_word(*node.built).size());
        if (!boxes.empty()) node.drv->queue().read(node.drv->buffer("celltype"), 0, boxes.size(), boxes.data()).wait();
        list_walls(node);
        add_walls(node, boxes);
    }
    const bool walls = (walls_changed_ || kept_stale_) && kept_changed();

    /* The lists on the host, while the device finishes its steps. A level in slots whose own set stays needs new ones when the tiles of its parent have changed their slots. */
    std::vector<TileInstall> installs(grids.size());
    std::vector<bool> stale(grids.size());
    std::vector<std::optional<model::CellRowsTable>> rows(patches_.size());
    for (std::size_t i = 0; i < grids.size(); ++i) {
        grids[i].assign(changes[i].slots);
        stale[i] = walls || !changes[i].empty() || (i > 0 && !changes[i - 1].empty() && !patches_[i].tiles->whole());
        if (stale[i]) installs[i] = install_for(patches_[i + 1], grids[i], i > 0 ? &grids[i - 1] : nullptr);
    }
    for (std::size_t l = 0; l < patches_.size(); ++l)
        if (walls || (l > 0 && !changes[l - 1].empty()) || (l < grids.size() && !changes[l].empty())) rows[l] = rows_of(l, grids);
    finish();
    for (std::size_t l = 1; l < patches_.size(); ++l) unlink_level(patches_[l]);

    for (std::size_t i = 0; i < grids.size(); ++i) {
        if (!stale[i]) continue;
        const std::size_t l = i + 1;
        PatchNode &node = patches_[l], &par = patches_[l - 1];
        TileLevel& t = *node.tiles;
        half_moved_ = l;   // from here on an error loses the state
        move_tiles(node, changes[i].moved);
        for (const std::uint32_t id : changes[i].added)
            tile_walls_ = tile_walls_ || t.solid.contains(id);
        t.grid = grids[i];
        install_tiles(node, installs[i]);
        install_rows(l, rows[l]);
        if (!t.whole()) type_slots(node, changes[i]);
        if (!changes[i].added.empty()) node.coupler->fill_tiles(node.drv->queue(), t.grid, par.tiles ? &par.tiles->grid : nullptr, changes[i].added, fill_fields(par, node));
        t.due = TileLevel::Due::all;
        if (lagged_gradient(*node.built)) fill_due_ghosts(l);   // the next step reads the stored gradient of ghost cells
        node.drv->queue().finish();
        node.drv->invalidate_derived();
    }
    for (std::size_t l = 0; l < patches_.size(); ++l)
        if (l == 0 || !stale[l - 1]) install_rows(l, rows[l]);
    if (walls) kept_stale_ = false;
    half_moved_ = 0;
    for (std::size_t l = 0; l < patches_.size(); ++l) mark_level(l);   // after the fills, which read the strain of the parent
    for (std::size_t l = 1; l < patches_.size(); ++l)
        if (lagged_gradient(*patches_[l].built)) fill_due_ghosts(l);
    return changes;
}

TileArray MultiLevelEngine::read_tiles(std::size_t level, std::string_view field, bool include_ghost) {
    const TileGrid& g = tile_grid(level);
    check_state();
    finish();
    settle(level);
    TileArray out;
    out.ids = g.slots();
    std::sort(out.ids.begin(), out.ids.end());
    const std::array<std::uint32_t, 3> T = g.tile_shape();
    const HostArray full = patches_[level].access->host(field);
    const std::size_t eb = model::elem_bytes(full.elem), all = static_cast<std::size_t>(g.stored_cells()) * eb;
    std::array<std::uint32_t, 3> pad{0, 0, 0};
    out.shape = T;
    if (!include_ghost)
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.spec().dim); ++a) {
            pad[a] = TileGrid::kGhost;
            out.shape[a] -= 2 * TileGrid::kGhost;
        }
    out.components = full.components;
    out.elem = full.elem;
    const std::size_t row = out.shape[0] * eb, box = row * out.shape[1] * out.shape[2];
    out.bytes.resize(static_cast<std::size_t>(out.components) * out.ids.size() * box);
    parallel_for(out.components * out.ids.size(), [&](std::size_t i) {
        const std::uint32_t id = out.ids[i % out.ids.size()];
        std::byte* to = out.bytes.data() + i * box;
        const std::byte* from = full.bytes.data() + i / out.ids.size() * all;
        const std::optional<Box> b = g.spec().whole ? std::optional<Box>(std::in_place, g, id, true) : std::nullopt;
        for (std::uint32_t z = 0; z < out.shape[2]; ++z)
            for (std::uint32_t y = 0; y < out.shape[1]; ++y, to += row) {
                if (b) b->row(pad[0], pad[0] + out.shape[0], pad[1] + y, pad[2] + z, [&](std::size_t f, std::size_t t, std::size_t n) { std::memcpy(to + (f % T[0] - pad[0]) * eb, from + t * eb, n * eb); });
                else std::memcpy(to, from + g.stored(g.slot_of(id), {pad[0], pad[1] + y, pad[2] + z}) * eb, row);
            }
    });
    return out;
}

void MultiLevelEngine::pack(const PatchNode& node, const model::FieldSpec& f, std::vector<std::byte>& bytes) const {
    const TileGrid& g = node.tiles->grid;
    const std::size_t rows = static_cast<std::size_t>(f.components) * f.copies, row = bytes.size() / rows;
    if (g.spec().whole) {
        const std::size_t elem = model::elem_bytes(f.elem), box = g.tile_cells() * elem;
        std::vector<std::byte> boxes(rows * g.active() * box);
        if (f.name == "celltype" && !boxes.empty()) {   // also beyond the end of the domain
            repeat(fluid_word(*node.built), boxes);
            for (std::size_t s = 0; s < g.active(); ++s)
                if (const auto it = node.tiles->solid.find(g.slots()[s]); it != node.tiles->solid.end()) std::memcpy(boxes.data() + s * box, it->second.data(), box);
        }
        for (std::size_t c = 0; c < rows; ++c) gather(g, g.slots(), bytes.data() + c * row, elem, boxes.data() + c * g.active() * box);
        bytes = std::move(boxes);
        return;
    }
    const std::size_t used = row / g.spec().capacity * g.active();
    for (std::size_t c = 1; c < rows; ++c) std::memmove(bytes.data() + c * used, bytes.data() + c * row, used);
    bytes.resize(rows * used);
    bytes.shrink_to_fit();
}

RawState MultiLevelEngine::unpacked(PatchNode& node, const RawState& s) {
    const TileGrid& g = node.tiles->grid;
    if (s.brick[0] != 0 || s.plain_order) throw Error(ErrorKind::Internal, "restore: the state of level " + std::to_string(node.geom.level) + " is not by tiles");
    RawState full;
    full.step = s.step;
    full.brick = node.built->registry.fields.block().brick;
    full.parity = s.parity;
    full.valid = s.valid;
    full.prepared = s.prepared;
    full.particles = s.particles;
    full.user_lists = s.user_lists;
    for (const auto& [name, bytes] : s.fields) {
        const model::FieldSpec* f = node.built->registry.fields.find(name);
        if (f == nullptr || f->kind == model::FieldKind::sparse) {   // Driver::restore refuses an unknown field
            full.fields.emplace_back(name, bytes);
            continue;
        }
        const std::size_t rows = static_cast<std::size_t>(f->components) * f->copies, used = static_cast<std::size_t>(g.tile_cells()) * model::elem_bytes(f->elem) * g.active();
        if (bytes.size() != rows * used)
            bad_arg("IO-31: field '" + name + "' of level " + std::to_string(node.geom.level) + " has " + std::to_string(bytes.size()) + " bytes, the " + std::to_string(g.active()) + " tiles in use hold " + std::to_string(rows * used));
        if (f->kind == model::FieldKind::ddf) {
            const Lattice* lat = set_lattice(*node.built, name);
            if (lat == nullptr || rows != static_cast<std::size_t>(lat->q) || std::none_of(s.parity.begin(), s.parity.end(), [&](const auto& p) { return p.first == name; }))
                bad_arg("IO-31: no lattice or no parity for the populations '" + name + "'");
        }
        full.fields.emplace_back(name, std::vector<std::byte>{});
        if (name != "celltype") continue;
        check_kinds(*node.built, bytes);
        std::vector<std::byte> level;
        if (g.spec().whole) {
            level = whole_types(node);
        } else {
            level.resize(rows * static_cast<std::size_t>(g.stored_cells()) * model::elem_bytes(f->elem));
            list_walls(node);
            repeat(fluid_word(*node.built), level);
        }
        add_walls(node, bytes);
        unpack(node, s, name, level);
        full.fields.back().second = std::move(level);
    }
    return full;
}

void MultiLevelEngine::unpack(const PatchNode& node, const RawState& s, std::string_view name, std::vector<std::byte>& level) const {
    const TileGrid& g = node.tiles->grid;
    const model::FieldSpec& f = *node.built->registry.fields.find(name);
    const std::vector<std::byte>& bytes = std::find_if(s.fields.begin(), s.fields.end(), [&](const auto& x) { return x.first == name; })->second;
    const std::size_t elem = model::elem_bytes(f.elem), rows = static_cast<std::size_t>(f.components) * f.copies, used = bytes.size() / rows, row = static_cast<std::size_t>(g.stored_cells()) * elem;
    level.resize(rows * row);
    if (!g.spec().whole) {
        for (std::size_t c = 0; c < rows && used != 0; ++c) std::memcpy(level.data() + c * row, bytes.data() + c * used, used);
        return;
    }
    std::vector<std::array<int, 3>> shift(rows, {0, 0, 0});
    if (f.kind == model::FieldKind::ddf) {   // unpacked() has checked the lattice and the parity
        const Lattice& lat = *set_lattice(*node.built, f.name);
        const std::uint8_t parity = std::find_if(s.parity.begin(), s.parity.end(), [&](const auto& p) { return p.first == name; })->second;
        const model::SlotTables st = model::slot_tables(lat);
        for (const model::SlotRef& r : st.load[parity & 1u])
            for (std::size_t a = 0; a < 3; ++a) shift[static_cast<std::size_t>(r.slot)][a] = lat.c[static_cast<std::size_t>(r.dir)][a];
    }
    for (std::size_t c = 0; c < rows; ++c) scatter(g, g.slots(), bytes.data() + c * used, elem, level.data() + c * row, shift[c]);
}

void MultiLevelEngine::restore_tiles(std::span<const RawState> states) {
    if (!open_) make_valid();
    const Inside inside(*this);
    for (std::size_t l = 0; l < patches_.size(); ++l) settle_ghosts(l);
    out_of_step_ = true;   // until the states of all levels are accepted
    if (mixed_order_) {   // every field is written below, in bricks
        patches_.back().drv->set_plain_order(false);
        plain_ = false;
    }
    bool walls = false;
    patches_first([&](PatchNode& p, std::size_t l) {
        if (!p.tiles) {
            p.drv->restore(states[l]);
        } else {
            for (const auto& [name, bytes] : states[l].fields)
                if (name == "celltype") walls = walls || !all_fluid(*p.built, bytes);
            if (p.tiles->whole()) rest_cells(p, 0);   // the state does not hold every field
            p.drv->restore(unpacked(p, states[l]), [&](std::string_view field) {
                std::vector<std::byte> level;
                unpack(p, states[l], field, level);
                return level;
            });
            if (p.tiles->whole()) {
                p.drv->set_all_fluid(false);
                retag_walls(p);
            }
            p.tiles->layers = 0;
            p.tiles->inner = TileLevel::Inner::unknown;
            rest_unused_slots(p);
        }
        p.restricted_all = true;
    });
    for (std::size_t l = 0; l < patches_.size(); ++l) mark_level(l);
    finish();
    mixed_order_ = false;
    half_moved_ = 0;
    tile_walls_ = walls;
    started_ = true;
    out_of_step_ = open_ = old_cells_ = false;
}

}
