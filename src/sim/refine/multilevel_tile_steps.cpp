/* Levels of tiles in MultiLevelEngine: their steps, the exchange between them, and what is left to do after run(). */
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "model/assembler/tile_links.hpp"
#include "sim/refine/multilevel.hpp"

namespace turbolbm::sim::refine {

bool MultiLevelEngine::lagged_gradient(const BuiltModel& built) { return built.registry.fields.find("wale_nu_t") != nullptr || built.registry.fields.find("reg_s") != nullptr; }

/* One step of a level and two of every level below it. A snapshot is not taken again where the one after the last step of this level is still good: the restriction has written into it what it has changed. */
void MultiLevelEngine::advance_level(std::size_t level) {
    PatchNode& par = patches_[level];
    if (par.tiles) sync_siblings(par);
    if (level + 1 == patches_.size()) {
        step_level(par, level);
        return;
    }
    PatchNode& ch = patches_[level + 1];
    const RefinementCoupler::FillFields ff = fill_fields(par, ch);
    const bool ghosts = !idle(ch) && ch.coupler->ghost_cell_count() != 0;
    const auto snapshot = [&](int slot) {
        (void)ch.coupler->snap_coarse(par.drv->queue(), slot, *ff.pop_c, *ff.ct_c, par.drv->next_parity("f"), {}, ff.nut_c, ff.g_c, ch.has_g ? par.drv->next_parity("g") : 0u, ff.u_c);
    };
    if (ghosts) {
        if (ch.tiles->snapshot && !full_coupling_) ch.coupler->swap_snapshots();
        else snapshot(0);
    }
    step_level(par, level);
    mark_level(level);
    const bool every_cell = restrict_all(level);
    if (ghosts) {
        snapshot(1);
        ch.tiles->snapshot = true;
    }
    par.drv->queue().flush();

    if (ghosts) ghosts_from_parent(ch, 0.0f, !whole_ghosts(ch));   // the outer layer is used by the second step only
    advance_level(level + 1);
    if (ghosts) ghosts_from_parent(ch, 0.5f);
    advance_level(level + 1);
    restrict_level(level, every_cell);
}

void MultiLevelEngine::step_level(PatchNode& node, std::size_t level) {
    if (node.tiles) limit_cells(node);
    const bool rest = cells_rest(node), odd = node.drv->step() % 2 != 0;
    const std::uint64_t items = !node.tiles ? node.root_items : odd || whole_ghosts(node) ? node.tiles->all_items : node.tiles->first_items;
    if (rest) node.drv->set_step_items(items, node.rest_items);
    if (before_step_) before_step_(level);
    node.drv->run(1);
    if (rest) node.drv->set_step_items(items);
    if (!node.tiles) return;
    node.tiles->layers = node.tiles->layers == 2 && odd ? 1 : 0;   // only the second step starts with both layers of all ghost cells
    node.tiles->inner = TileLevel::Inner::stepped;
}

/* The rows that the next step covers. Those of the outer ghost layer are left out of the first step after the parent's, which starts from the inner layer only. With WALE the inner layer then gets a wrong
   eddy viscosity, which refine_c2f_nut writes again before the second step reads it. */
void MultiLevelEngine::limit_cells(PatchNode& node) {
    const TileLevel& t = *node.tiles;
    const bool odd = node.drv->step() % 2 != 0;
    if (t.whole()) node.drv->set_step_items(odd || whole_ghosts(node) ? t.all_items : t.first_items);
    else if (!t.linked) node.drv->set_step_items(std::nullopt);
    else node.drv->set_step_items((std::uint64_t{t.rim.interior} + (odd ? t.rim.rows.size() : t.rim.inner)) * t.grid.tile_shape()[0]);
}

CellFields MultiLevelEngine::cell_fields(PatchNode& node) const {
    const model::FieldRegistry& reg = node.built->registry.fields;
    CellFields f;
    f.f = &node.drv->buffer("f");
    f.parity_f = node.drv->next_parity("f");
    if (reg.find("g") != nullptr) {
        f.g = &node.drv->buffer("g");
        f.parity_g = node.drv->next_parity("g");
    }
    if (reg.find("wale_nu_t") != nullptr) f.nut = &node.drv->buffer("wale_nu_t");
    if (reg.find("reg_s") != nullptr) f.strain = &node.drv->buffer("reg_s");
    return f;
}

RefinementCoupler::FillFields MultiLevelEngine::fill_fields(PatchNode& par, PatchNode& ch) const {
    const CellFields c = cell_fields(par), f = cell_fields(ch);
    RefinementCoupler::FillFields ff;
    ff.pop_c = c.f;
    ff.ct_c = &par.drv->buffer("celltype");
    ff.parity_c = c.parity_f;
    ff.nut_c = c.nut;
    ff.g_c = c.g;
    ff.parity_g_c = c.parity_g;
    if (ch.coupler->spec().moving_wall) ff.u_c = &par.drv->buffer("u");
    ff.reg_c = c.strain;
    ff.pop_f = f.f;
    ff.ct_f = &ch.drv->buffer("celltype");
    ff.parity_f = f.parity_f;
    ff.nut_f = f.nut;
    ff.g_f = f.g;
    ff.parity_g_f = f.parity_g;
    ff.reg_f = f.strain;
    return ff;
}

void MultiLevelEngine::ghosts_from_parent(PatchNode& ch, float alpha, bool inner_only) {
    const CellFields f = cell_fields(ch);
    (void)ch.coupler->coarse_to_fine(ch.drv->queue(), alpha, *f.f, ch.drv->buffer("celltype"), f.parity_f, {}, f.g, f.parity_g, f.nut, f.strain, inner_only);
}

/* The ghost cells between tiles in slots, unless they are current. */
void MultiLevelEngine::sync_siblings(PatchNode& node) {
    TileLevel& t = *node.tiles;
    if (!t.siblings || t.linked) return;
    using Inner = TileLevel::Inner;
    const bool whole = whole_ghosts(node), lean = t.slot_count[0][0] != 0 && !whole;
    if (whole ? t.inner == Inner::current && t.layers == 2 : lean ? t.inner == Inner::current : t.layers >= 1) return;
    backend::Queue& q = node.drv->queue();
    if (!lean || t.inner == Inner::unknown) {
        (void)t.copier->copy_siblings(q, *t.cells, t.ghosts, *t.neighbours, t.grid.active(), cell_fields(node));
    } else {
        const std::size_t all = t.inner == Inner::rewritten ? 1 : 0;
        for (std::size_t set = 0; set < 2; ++set)
            if (t.slot_count[set][all] != 0) (void)t.copier->copy_slots(q, set == 1, *t.slots[set][all], t.slot_count[set][all], *t.neighbours, t.grid.active(), cell_fields(node));
    }
    t.layers = lean ? 1 : 2;
    t.inner = Inner::current;
}

void MultiLevelEngine::mark_level(std::size_t level) {
    if (level + 1 == patches_.size()) return;
    PatchNode &par = patches_[level], &ch = patches_[level + 1];
    if (!ch.coupler->spec().strain || idle(ch) || ch.coupler->edge_cell_count() == 0) return;
    (void)ch.coupler->mark_edge(par.drv->queue(), par.drv->buffer("celltype"), par.drv->buffer("reg_s"));
    if (!par.tiles) return;
    par.tiles->layers = 0;   // the ghost cells that stand for a marked cell of a neighbour tile
    par.tiles->inner = TileLevel::Inner::unknown;
}

backend::Event MultiLevelEngine::restrict_from(PatchNode& par, PatchNode& ch, backend::Buffer& f, backend::Buffer* g, bool shell_only) {
    const RefinementCoupler::FillFields ff = fill_fields(par, ch);
    return ch.coupler->fine_to_coarse(ch.drv->queue(), *ff.pop_c, *ff.ct_c, ff.parity_c, f, *ff.ct_f, ff.parity_f, {}, ff.nut_f, ff.g_c, ff.parity_g_c, g, ff.parity_g_f, shell_only, ff.u_c);
}

void MultiLevelEngine::restrict_level(std::size_t level, bool every_cell) {
    PatchNode &par = patches_[level], &ch = patches_[level + 1];
    if (!idle(ch)) {
        if (every_cell || ch.coupler->shell_block_count() != 0) {
            if (level + 2 == patches_.size()) to_bricks();
            sync_siblings(ch);   // the restriction reads one ghost layer
            (void)restrict_from(par, ch, ch.drv->buffer("f"), ch.has_g ? &ch.drv->buffer("g") : nullptr, !every_cell);
            if (every_cell) ch.tiles->snapshot = false;   // a full restriction does not know the places of its cells in the snapshot
            if (par.tiles) {
                par.tiles->layers = 0;
                par.tiles->inner = TileLevel::Inner::rewritten;
            }
        }
        ch.drv->queue().flush();
    }
    par.restricted_all = every_cell;
    par.drv->invalidate_derived();
}

/* Whether the restriction that follows has to write every covered cell. Inside a run only the shell counts: a covered cell further inside cannot reach a cell that is not covered, or the snapshot, before
   it is overwritten. Every cell is written where the state of the parent is read next: before a health check, for a consumer, and before a restriction of the parent itself that reads them. What is read after
   run() waits for make_valid(), but not with a lagged gradient: the one that the last step stores needs the restriction before that step, and the level below has moved on since. Nor when the state was read
   after each of the last two calls: it will be read again, and make_valid() would write the shell a second time. */
bool MultiLevelEngine::restrict_all(std::size_t level) const {
    const PatchNode& par = patches_[level];
    const bool lagged = lagged_gradient(*par.built);
    const std::uint64_t h = health_[level], t = par.drv->step();
    if (full_coupling_ || (h != 0 && ((t + 1) % h == 0 || (lagged && (t + 2) % h == 0)))) return true;
    if (par.drv->observed()) return true;
    if (tile_walls_ && !walls_listed()) return true;   // the cells that no restriction writes (kept_cells) are not known
    /* The restriction of a level of tiles into its own parent reads 5 cells inwards from its edge, 7 with a lagged gradient, and nesting keeps the tiles below `block` cells away from there. With 4 cells the
       one that is reached lies in their own shell, whose gradient is not always up to date. */
    if (par.tiles) return (lagged || t % 2 == 0) && ((lagged && par.tiles->grid.spec().block < 8) || restrict_all(level - 1));
    return lagged ? steps_left_ <= 1 : steps_left_ == 0 && asked_in_row_ >= 2;
}

bool MultiLevelEngine::walls_listed() const {
    return std::all_of(patches_.begin() + 1, patches_.end(), [](const PatchNode& p) { return p.tiles->typed; });
}

/* Whether the covered cells that no restriction inside run() writes make no step: nothing reads them. Only with all levels stored whole, else rest_items is 0. */
bool MultiLevelEngine::cells_rest(const PatchNode& par) const {
    if (par.rest_items == 0 || full_coupling_ || par.drv->observed() || (tile_walls_ && !walls_listed())) return false;
    const std::uint64_t h = health_[par.geom.level];
    if (h != 0 && (par.drv->step() + 1) % h == 0) return false;     // the check after this step reads every cell
    return !(lagged_gradient(*par.built) && par.restricted_all);    // the step leaves a gradient, and where it is read next, the restriction before the step was a full one
}

void MultiLevelEngine::run_tiles(std::uint64_t coarse_steps, std::uint64_t more, std::uint64_t until_read) {
    check_state();
    check_in_step(true);
    if (!started_) throw Error(ErrorKind::InvalidArgument, "adaptive refinement: run() before setup()");
    if (more == 1 || (open_ && coarse_steps != 0 && coarse_steps + std::min<std::uint64_t>(more, 2) < 2)) throw Error(ErrorKind::InvalidArgument, "adaptive refinement: the steps that follow an announcement are at least two");
    const bool due = cells_due();
    for (PatchNode& p : patches_) {
        if (p.tiles) p.tiles->snapshot = false;   // the caller may have changed the unrefined grid between two runs
        if (!open_ && !due) p.restricted_all = true;
    }
    if (coarse_steps == 0) return;
    if (!open_) {
        asked_in_row_ = asked_ ? asked_in_row_ + 1 : 0;
        asked_ = false;
    }
    planned_read_ = until_read > ~std::uint64_t{0} - step() ? ~std::uint64_t{0} : step() + until_read;
    const Inside inside(*this);
    refresh_walls();
    for (std::size_t l = 1; l < patches_.size(); ++l) {
        PatchNode& p = patches_[l];
        if (p.tiles->whole()) {
            p.drv->set_all_fluid(!tile_walls_);
            p.tiles->due = TileLevel::Due::nothing;   // the first step writes the ghost cells
        } else if (use_links_ && !whole_ghosts(p) && (coarse_steps > 1 || p.tiles->linked)) {
            link_level(p);
        } else {   // one step alone is not worth the way there and back
            settle_ghosts(l);
        }
    }
    const bool alone = finest_alone();
    if (!alone) to_bricks();
    out_of_step_ = true;
    bool stepped = false;   // every level has made all steps, and the covered cells can be made valid
    try {
        for (std::uint64_t s = 0; s < coarse_steps; ++s) {
            steps_left_ = coarse_steps - 1 - s + more;
            if (alone && !plain_) to_plain();
            advance_level(0);
            quiet_ += std::uint64_t{1} << tile_levels();
        }
        stepped = more == 0 || !lagged_gradient(*patches_[0].built);
        if (more == 0 && patches_[0].restricted_all) to_bricks();
        finish();
    } catch (...) {
        for (PatchNode& p : patches_) p.drv->settle();
        for (std::size_t i = patches_.size(); i-- > 0;) {   // the failed checks of the other levels end here, so that a read afterwards does not raise them
            try {
                (void)patches_[i].drv->finish();
            } catch (...) {
            }
        }
        for (PatchNode& p : patches_) {
            const std::uint64_t items = !p.tiles ? p.root_items : p.tiles->whole() ? p.tiles->all_items : 0;
            if (items == 0) continue;
            try {
                p.drv->set_step_items(items);
            } catch (...) {
            }
        }
        if (stepped && !patches_[0].restricted_all) {   // only the wait has failed, for a health check mostly: the covered cells still get the state of the last step
            try {
                restrict_covered();
            } catch (...) {
                old_cells_ = true;
            }
        }
        try {   // the fields can still be read
            to_bricks();
            for (std::size_t l = 1; l < patches_.size(); ++l) {
                unlink_level(patches_[l]);
                fill_due_ghosts(l);
            }
            finish();
        } catch (...) {
        }
        throw;
    }
    out_of_step_ = false;
    open_ = more != 0;
    if (spoil_due_ && cells_due()) spoil_due_cells();
}

void MultiLevelEngine::check_state() const {
    if (half_moved_ != 0) throw Error(ErrorKind::Internal, "refinement: the state of this run is lost: a change of level " + std::to_string(half_moved_) + " failed after it had begun to write");
}

void MultiLevelEngine::check_in_step(bool open) const {
    if (open_ && !open) throw Error(ErrorKind::Internal, "refinement: covered cells hold old values after a run() that announced more steps");
    if (out_of_step_) throw Error(ErrorKind::Internal, "refinement: the levels of this run are not at the same step, because run() or setup() has not come to its end (an error or a callback inside it)");
}

bool MultiLevelEngine::cells_due() const { return tile_levels() != 0 && !out_of_step_ && !patches_[0].restricted_all; }

void MultiLevelEngine::shut(bool on) {
    for (PatchNode& p : patches_)
        if (p.drv) p.drv->set_cells_due(on && (!p.children.empty() || plain_ || mixed_order_));
}

void MultiLevelEngine::make_valid() {
    if (tile_levels() == 0 || out_of_step_ || half_moved_ != 0) return;   // a callback inside run(), or after an error in it; or the state is lost, which check_state() tells whoever reads it
    if (open_) check_in_step();
    asked_ = true;
    if (step() != planned_read_ && quiet_ != 0) gap_ = std::exchange(quiet_, 0);
    if (!cells_due()) return;
    const Inside inside(*this);
    try {
        restrict_covered();
    } catch (...) {
        patches_[0].restricted_all = false;
        throw;
    }
}

void MultiLevelEngine::restrict_covered() {
    for (std::size_t l = patches_.size() - 1; l-- > 0;) restrict_level(l, true);
    finish();
}

/* Before anything outside run() reads or writes the cells of a level. */
void MultiLevelEngine::settle(std::size_t level) {
    if (tile_levels() == 0) return;
    if (old_cells_ && !patches_[level].children.empty())
        throw Error(ErrorKind::Internal, "refinement: run() has failed after its last step, and so has the restriction after it; the covered cells of this level hold old values until there is a new state and setup()");
    make_valid();
    settle_ghosts(level);
}

void MultiLevelEngine::settle_ghosts(std::size_t level) {
    if (level + 1 == patches_.size()) to_bricks();
    PatchNode& node = patches_[level];
    if (!node.tiles || out_of_step_) return;
    if (node.tiles->linked || node.tiles->due != TileLevel::Due::nothing) finish();
    unlink_level(node);
    fill_due_ghosts(level);
}

void MultiLevelEngine::fill_due_ghosts(std::size_t level) {
    PatchNode& node = patches_[level];
    TileLevel& t = *node.tiles;
    const TileLevel::Due due = std::exchange(t.due, TileLevel::Due::nothing);
    if (due == TileLevel::Due::nothing || idle(node)) return;
    backend::Queue& q = node.drv->queue();
    if (due == TileLevel::Due::siblings) {   // and the populations that the inner ghost layer beside them gets from there
        const CellFields f = cell_fields(node);
        (void)t.copier->copy_siblings(q, *t.cells, t.ghosts, *t.neighbours, t.grid.active(), f);
        for (std::size_t set = 0; set < 2; ++set)
            if (t.edge_count[set] != 0) (void)t.copier->copy_slots(q, set == 1, *t.edge_slots[set], t.edge_count[set], *t.neighbours, t.grid.active(), f);
    } else {
        if (node.coupler->ghost_cell_count() != 0) {
            const RefinementCoupler::FillFields ff = fill_fields(patches_[level - 1], node);
            (void)node.coupler->snap_coarse(q, 0, *ff.pop_c, *ff.ct_c, ff.parity_c, {}, ff.nut_c, ff.g_c, ff.parity_g_c, ff.u_c);
            t.snapshot = false;
            ghosts_from_parent(node, 0.0f);
        }
        sync_siblings(node);
    }
    q.finish();
}

void MultiLevelEngine::link_level(PatchNode& node) {
    TileLevel& t = *node.tiles;
    if (t.linked || t.grid.active() == 0) return;
    backend::Queue& q = node.drv->queue();
    const model::TileTable at = model::tile_table(node.built->config.block);
    const CellFields f = cell_fields(node);
    for (std::size_t set = 0; set < 2; ++set)
        if (t.siblings && t.link_count[set] != 0) (void)t.copier->copy_slots(q, set == 1, *t.link_slots[set], t.link_count[set], *t.neighbours, t.grid.active(), f, {}, true);
    backend::Buffer& table = *node.drv->tile_links();
    (void)q.write(table, 0, t.links.size() * sizeof(std::uint32_t), t.links.data());
    if (t.rim_stale) {
        t.rim = t.lists.rim(t.grid, t.links);
        if (!t.rim.rows.empty()) (void)q.write(table, std::uint64_t{at.rim} * sizeof(std::uint32_t), t.rim.rows.size() * sizeof(std::uint32_t), t.rim.rows.data());
        t.rim_stale = false;
    }
    const std::uint32_t counts[2] = {t.rim.interior, static_cast<std::uint32_t>(t.rim.rows.size())};
    (void)q.write(table, std::uint64_t{at.inner} * sizeof(std::uint32_t), sizeof counts, counts);
    t.linked = true;
    t.due = TileLevel::Due::nothing;
}

/* The way back; afterwards the ghost cells between tiles are due. */
void MultiLevelEngine::unlink_level(PatchNode& node) {
    TileLevel& t = *node.tiles;
    if (!t.linked) return;
    backend::Queue& q = node.drv->queue();
    const CellFields f = cell_fields(node);
    const std::vector<std::uint32_t> none(t.links.size(), kNoTile);
    const std::uint32_t all = 0;
    (void)q.write(*node.drv->tile_links(), 0, none.size() * sizeof(std::uint32_t), none.data());
    (void)q.write(*node.drv->tile_links(), std::uint64_t{model::tile_table(node.built->config.block).inner} * sizeof(std::uint32_t), sizeof all, &all);
    t.linked = false;
    t.layers = 0;
    t.inner = TileLevel::Inner::unknown;
    limit_cells(node);
    if (!t.siblings) return;
    t.due = TileLevel::Due::siblings;
    for (std::size_t set = 0; set < 2; ++set)
        if (t.link_count[set] != 0) (void)t.copier->copy_slots(q, set == 1, *t.link_slots[set], t.link_count[set], *t.neighbours, t.grid.active(), f);
}

void MultiLevelEngine::spoil_due_cells() {
    const Inside inside(*this);
    const bool plain = plain_;
    to_bricks();
    for (std::size_t l = patches_.size() - 1; l-- > 0;) {
        PatchNode& ch = patches_[l + 1];
        if (idle(ch)) continue;
        std::unique_ptr<backend::Buffer> bad[2];
        for (std::size_t set = 0; set < (ch.has_g ? 2u : 1u); ++set) {
            const std::vector<std::byte> ones(static_cast<std::size_t>(ch.drv->buffer(set == 0 ? "f" : "g").size()), std::byte{0xFF});   // NaN in f32 and f16s, a value far off in f16c
            bad[set] = dev_->allocate({ones.size()});
            (void)ch.drv->queue().write(*bad[set], 0, ones.size(), ones.data());
        }
        (void)restrict_from(patches_[l], ch, *bad[0], bad[1].get(), false);
        restrict_level(l, false);
        finish();
    }
    if (plain) change_order(true);
}

bool MultiLevelEngine::finest_alone() const {
    if (!all_whole_ || plain_off_ || full_coupling_ || (tile_walls_ && !walls_listed())) return false;
    for (const PatchNode& p : patches_) {
        if (p.drv->observed()) return false;
        if (p.tiles && (p.tiles->grid.active() != p.tiles->grid.candidate_count() || p.coupler->ghost_cell_count() != 0 || p.coupler->shell_block_count() != 0)) return false;
    }
    return !(patches_.size() > 2 && patches_[1].tiles->grid.spec().block < 8 && lagged_gradient(*patches_[1].built));   // restrict_all(): always a full one
}

/* The steps of the unrefined grid from now on before a restriction reads the finest level, by the rules of restrict_all(). `beyond`: also those after this run(), if only its caller reads the state, at planned_read_. */
std::uint64_t MultiLevelEngine::steps_alone(bool beyond) const {
    const bool lagged = lagged_gradient(*patches_[0].built);
    const std::uint64_t last = lagged ? 2 : 1, at_end = lagged ? 2 : asked_in_row_ >= 2 ? 1 : 0;
    std::uint64_t n = steps_left_ + 1 > at_end ? steps_left_ + 1 - at_end : 0;
    if (beyond && at_end == 0 && planned_read_ > step()) n = std::max(n, planned_read_ - step());
    for (std::size_t l = 0; l + 1 < patches_.size(); ++l) {
        if (health_[l] == 0) continue;
        const std::uint64_t to_check = health_[l] - patches_[l].drv->step() % health_[l];
        n = std::min(n, (to_check > last + 1 ? to_check - last - 1 : 0) >> l);
    }
    return n;
}

/* Where the steps that this run() still makes pay for the change, or those of the calls that follow, if the state has not been read for that long, or was not for twice as long before the last read. */
void MultiLevelEngine::to_plain() {
    const std::size_t up = patches_.size() - 1;
    const bool beyond = quiet_ >= plain_worth_ || gap_ / 2 >= plain_worth_;
    if (std::min(steps_alone(beyond), ~std::uint64_t{0} >> up) << up < plain_worth_) return;
    PatchNode& p = patches_.back();
    const std::span<const model::FieldSpec> fields = p.built->registry.fields.fields();
    if (!order_) {
        std::uint32_t largest = 1;
        for (const model::FieldSpec& f : fields) largest = std::max(largest, static_cast<std::uint32_t>(model::elem_bytes(f.elem)));
        try {
            order_ = std::make_unique<CellOrder>(*dev_, p.built->config.block, largest);
            for (const model::FieldSpec& f : fields)
                if (f.kind != model::FieldKind::sparse && f.capacity == 0 && model::elem_bytes(f.elem) == largest) {
                    order_->try_out(p.drv->queue(), p.drv->buffer(f.name), largest);
                    break;
                }
        } catch (const Error&) {   // it is a matter of speed only
            order_.reset();
            plain_off_ = true;
            return;
        }
    }
    change_order(true);
}

void MultiLevelEngine::to_bricks() {
    if (plain_ && !mixed_order_) change_order(false);
}

void MultiLevelEngine::change_order(bool plain) {
    PatchNode& p = patches_.back();
    (void)p.drv->finish();   // a health check that is under way names its cells in the present order
    half_moved_ = patches_.size() - 1;
    mixed_order_ = true;
    for (const model::FieldSpec& f : p.built->registry.fields.fields()) {
        if (f.kind == model::FieldKind::sparse || f.capacity != 0) continue;
        order_->change(p.drv->queue(), p.drv->buffer(f.name), model::elem_bytes(f.elem), f.components * f.copies, p.built->config.block.cells_padded(), plain);
    }
    p.drv->set_plain_order(plain);
    plain_ = plain;
    ++order_changes_;
    half_moved_ = 0;
    mixed_order_ = false;
}

}
