#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/parallel.hpp"
#include "sim/refine/coupler_text.hpp"
#include "sim/refine/tile_lists.hpp"

namespace turbolbm::sim::refine {

void tile_signatures(std::vector<backend::KernelSignature>& sigs, const CouplerSpec& sp) {
    using A = ArgType;
    std::vector<std::pair<std::string, ArgType>>&snap = sigs[0].args, &ghosts = sigs[1].args, &cover = sigs[2].args;
    for (auto& a : ghosts)
        if (a.first == "parent_stencil") a.first = "group_cells";
    backend::KernelSignature fill{"refine_fill", ghosts}, nut{"refine_c2f_nut", ghosts};
    for (backend::KernelSignature* k : {&fill, &nut}) {
        if (sp.les_mode == LesMode::wale) k->args.push_back({"nut_f", A::buffer});
        k->args.push_back({"n_snap", A::u64});
    }
    snap.push_back({"n_snap", A::u64});
    if (sp.parent_tiles) snap.push_back({"links_c", A::buffer_const});
    ghosts.push_back({"n_snap", A::u64});
    ghosts.push_back({"inner_only", A::u32});
    nut.args.push_back({"inner_only", A::u32});
    cover.insert(cover.end(), {{"tile_origin", A::buffer_const},
                               {"item_count", A::u32},
                               {"items", A::buffer_const},
                               {"listed", A::u32},
                               {"snap_pop", A::buffer},
                               {"shell_places", A::buffer_const},
                               {"n_snap", A::u64}});
    if (sp.lat_g != nullptr) cover.push_back({"snap_g", A::buffer});
    if (sp.moving_wall) cover.push_back({"u_c", A::buffer_const});
    if (!sp.whole) cover.push_back({"links_f", A::buffer_const});
    if (sp.parent_tiles) cover.push_back({"links_c", A::buffer_const});
    sigs.push_back(std::move(fill));
    if (sp.les_mode == LesMode::wale) sigs.push_back(std::move(nut));
    if (sp.strain) {
        sigs.push_back({"refine_mark_ghosts", {{"ghost_cells", A::buffer_const}, {"ghost_count", A::u32}, {"ct_f", A::buffer_const}, {"reg_f", A::buffer}}});
        sigs.push_back({"refine_fill_strain",
                        {{"fill_cells", A::buffer_const},
                         {"parent_stencil", A::buffer_const},
                         {"fill_count", A::u32},
                         {"valid0", A::buffer_const},
                         {"ct_f", A::buffer_const},
                         {"snap_cells", A::buffer_const},
                         {"reg_c", A::buffer_const},
                         {"reg_f", A::buffer}}});
    }
}

/* Room for the lists and the snapshots of so many cells, groups, slots, blocks and edge cells. A buffer that is too small is replaced by one of at least 1.5 times its size, so that a level that grows
   slowly does not allocate at every regrid. The lists of fill_tiles keep their size. */
void RefinementCoupler::grow_tiles(std::size_t snap, std::size_t groups, std::size_t slots, std::size_t shell, std::size_t edge) {
    const int dim = spec_.lat->dim;
    const std::uint64_t limit = dev_.info().max_alloc, stencil_n = dim == 3 ? 27 : 9;
    const StencilGroup group = StencilGroup::of(dim);
    const auto grown = [&](std::uint64_t need, std::uint64_t have, const char* name) {
        check_size(name, need);
        const std::uint64_t want = std::max<std::uint64_t>(need, have + have / 2);
        return limit != 0 ? std::min(want, limit) : want;
    };
    const auto fit = [&](std::unique_ptr<backend::Buffer>& b, std::uint64_t need, const char* name) {
        need = std::max<std::uint64_t>(need, 16);
        if (b && b->size() >= need) return;
        const std::uint64_t bytes = grown(need, b ? b->size() : 0, name);
        b.reset();
        b = dev_.allocate(backend::BufferDesc{bytes, false, true});
    };
    std::uint64_t cells = 1, covered = 1, box = 1;   /* of a tile */
    for (int a = 0; a < dim; ++a) {
        cells *= 2 * spec_.tiles;
        covered *= spec_.tiles;
        box *= spec_.tiles + 2;
    }
    fill_tiles_ = std::clamp<std::size_t>(262144 / cells, 1, 64);
    snap = std::max<std::size_t>(snap, fill_tiles_ * box);
    fit(snap_cells_buf_, snap * 16ull, "snap_cells");
    fit(group_cells_buf_, groups * group.cells * 4ull, "group_cells");
    fit(ghost_buf_, groups * group.parents * 16ull, "ghost_cells");
    fit(tile_origin_buf_, slots * 16ull, "tile_origin");
    fit(shell_buf_, shell * 8ull, "shell");
    fit(shell_places_buf_, shell * RestrictionBlock::of(dim).cells * 4ull, "shell_places");
    fit(fill_cells_buf_, fill_tiles_ * 16ull, "fill_cells");
    fit(fill_snap_cells_buf_, fill_tiles_ * box * 16ull, "fill_snap_cells");
    if (spec_.strain) {
        fit(edge_buf_, edge * 16ull, "edge_cells");
        fit(fill_strain_cells_buf_, fill_tiles_ * covered * 16ull, "fill_strain_cells");
        fit(fill_strain_stencil_buf_, fill_tiles_ * covered * stencil_n * 4ull, "fill_strain_stencil");
    }
    if (snap > snap_slots_) {
        const std::uint64_t q = static_cast<std::uint64_t>(std::max(spec_.lat->q, spec_.lat_g != nullptr ? spec_.lat_g->q : 0)) * 4u;
        const std::size_t room = static_cast<std::size_t>(grown(snap * q, snap_slots_ * q, "snap_pop") / q);
        snap_slots_ = 0;
        for (int s = 0; s < 2; ++s)
            for (auto* b : {&snap_buf_[s], &snap_valid_[s], &snap_nut_[s], &snap_g_[s]}) b->reset();
        for (int s = 0; s < 2; ++s) {
            snap_buf_[s] = dev_.allocate(backend::BufferDesc{room * static_cast<std::uint64_t>(spec_.lat->q) * 4u, false, false});
            snap_valid_[s] = dev_.allocate(backend::BufferDesc{room, false, false});
            snap_nut_[s] = dev_.allocate(backend::BufferDesc{spec_.les_mode == LesMode::wale ? room * 4ull : 4ull, false, false});
            if (spec_.lat_g != nullptr) snap_g_[s] = dev_.allocate(backend::BufferDesc{room * static_cast<std::uint64_t>(spec_.lat_g->q) * 4u, false, false});
        }
        snap_slots_ = room;
    }
    device_bytes_ = 0;
    for (const auto* b : {&snap_cells_buf_, &group_cells_buf_, &ghost_buf_, &tile_origin_buf_, &shell_buf_, &shell_places_buf_, &fill_cells_buf_, &fill_snap_cells_buf_, &edge_buf_, &fill_strain_cells_buf_,
                          &fill_strain_stencil_buf_, &snap_buf_[0], &snap_buf_[1], &snap_valid_[0], &snap_valid_[1], &snap_nut_[0], &snap_nut_[1], &snap_g_[0], &snap_g_[1]})
        if (*b) device_bytes_ += (*b)->size();
}

backend::Event RefinementCoupler::launch_groups(backend::Queue& q, backend::Kernel& k, std::size_t groups, std::uint32_t items, backend::Deps deps) {
    backend::Launch l;
    l.local = {items, 1, 1};
    l.global = {static_cast<std::uint64_t>(groups) * items, 1, 1};
    return q.launch(k, l, deps);
}

void RefinementCoupler::set_tiles(backend::Queue& q, const TileTables& t) {
    if (spec_.tiles == 0) throw Error(ErrorKind::Internal, "refinement coupler: set_tiles on a coupler without tiles");
    const StencilGroup group = StencilGroup::of(spec_.lat->dim);
    const std::size_t groups = t.group_cells.size() / group.cells;
    if (t.shell_places.size() != t.shell.size() / 2 * RestrictionBlock::of(spec_.lat->dim).cells || t.group_ghosts.size() != groups * group.parents * 4 || (groups == 0) != (t.parent_count == 0))
        throw Error(ErrorKind::Internal, "refinement coupler: lists of tiles that do not belong together");
    if (spec_.strain && groups != 0 && t.edge.empty()) throw Error(ErrorKind::Internal, "refinement coupler: the cells beside the edge of the tiles are missing");
    group_count_ = edge_count_ = shell_count_ = snap_count_ = ghost_count_ = tile_count_ = covered_count_ = 0;   /* also if an allocation fails below */
    grow_tiles(t.snap_cells.size() / 4, groups, t.origins.size() / 4, t.shell.size() / 2, t.edge.size() / 4);
    const auto put = [&](backend::Buffer& b, const auto& v) {
        if (!v.empty()) (void)q.write(b, 0, v.size() * sizeof(v[0]), v.data());
    };
    put(*snap_cells_buf_, t.snap_cells);
    put(*group_cells_buf_, t.group_cells);
    put(*ghost_buf_, t.group_ghosts);
    put(*tile_origin_buf_, t.origins);
    put(*shell_buf_, t.shell);
    put(*shell_places_buf_, t.shell_places);
    if (spec_.strain) put(*edge_buf_, t.edge);
    group_count_ = groups;
    edge_count_ = spec_.strain ? t.edge.size() / 4 : 0;
    shell_count_ = t.shell.size() / 2;
    snap_count_ = t.snap_cells.size() / 4;
    ghost_count_ = t.parent_count * (spec_.lat->dim == 3 ? 8 : 4);
    tile_count_ = covered_count_ = t.origins.size() / 4;
    for (int a = 0; a < spec_.lat->dim; ++a) covered_count_ *= spec_.tiles;
}

void RefinementCoupler::fill_tiles(backend::Queue& q, const TileGrid& child, const TileGrid* parent, std::span<const std::uint32_t> ids, const FillFields& f) {
    const bool wale = spec_.les_mode == LesMode::wale, flat = spec_.lat->dim == 2;
    if (spec_.tiles == 0 || f.pop_c == nullptr || f.ct_c == nullptr || f.pop_f == nullptr || f.ct_f == nullptr || (wale && (f.nut_c == nullptr || f.nut_f == nullptr)) ||
        (spec_.strain && (f.reg_c == nullptr || f.reg_f == nullptr)))
        throw Error(ErrorKind::Internal, "refinement coupler: fill_tiles without tiles or without a buffer of the level pair");
    if (snap_slots_ == 0 || !fill_cells_buf_ || !fill_snap_cells_buf_ || (spec_.strain && (!fill_strain_cells_buf_ || !fill_strain_stencil_buf_))) throw Error(ErrorKind::Internal, "refinement coupler: fill_tiles before set_tiles, or after one that has failed");
    for (const std::uint32_t id : ids)
        if (child.slot_of(id) == kNoTile) throw Error(ErrorKind::Internal, "refinement coupler: fill_tiles for a tile that is not in use");
    /* The snapshot holds per tile the box of the covered cells and one parent cell around them. */
    const std::uint32_t F = spec_.tiles + 2, box_cells = F * F * (flat ? 1 : F), covered = spec_.tiles * spec_.tiles * (flat ? 1 : spec_.tiles);
    for (std::size_t first = 0; first < ids.size(); first += fill_tiles_) {
        const std::size_t count = std::min(ids.size() - first, fill_tiles_);
        std::vector<std::uint32_t> snap_cells(count * box_cells * 4, 0u), tiles(count * 4, 0u);   /* tiles: the slot; of a level stored whole the first cell of the tile */
        parallel_for(count, [&](std::size_t i) {
            const ParentBox box(child, parent, ids[first + i], 1);
            for (std::uint32_t n = 0; n < box_cells; ++n) {
                std::uint32_t* cell = snap_cells.data() + (i * box_cells + n) * 4;
                if (!box.put(n % F, (n / F) % F, n / (F * F), cell)) cell[0] = 0xffffffffu;
                cell[3] = static_cast<std::uint32_t>(i * box_cells + n);
            }
            if (child.spec().whole) {
                const std::array<std::uint32_t, 3> at = child.index(ids[first + i]);
                for (std::size_t a = 0; a < (flat ? 2u : 3u); ++a) tiles[4 * i + a] = at[a] * 2 * spec_.tiles;
            } else {
                tiles[4 * i] = child.slot_of(ids[first + i]);
            }
        }, count * box_cells < 20000 ? 1 : 8);
        (void)q.write(*fill_snap_cells_buf_, 0, snap_cells.size() * sizeof(std::uint32_t), snap_cells.data());
        (void)q.write(*fill_cells_buf_, 0, tiles.size() * sizeof(std::uint32_t), tiles.data());
        backend::Kernel& snap = prog_->kernel("refine_snap_coarse");
        bind_snapshot(snap, *fill_snap_cells_buf_, count * box_cells, 0, *f.pop_c, *f.ct_c, f.parity_c, f.nut_c, f.g_c, f.parity_g_c, f.u_c);
        const backend::Event read[1] = {launch_list(q, snap, count * box_cells, {})};
        backend::Kernel& k = prog_->kernel("refine_fill");
        bind_prolongation(k, *fill_cells_buf_, count * covered, 0.0f, *f.pop_f, *f.ct_f, f.parity_f, f.g_f, f.parity_g_f, wale ? f.nut_f : nullptr);
        const backend::Event filled[1] = {launch_list(q, k, count * covered * (flat ? 4 : 8), read)};
        if (spec_.strain) fill_strain(q, tiles, f, filled);
        q.finish();   /* the next tiles overwrite the snapshot and the lists */
    }
}

/* The strain of the tiles whose snapshot fill_tiles has just taken. */
void RefinementCoupler::fill_strain(backend::Queue& q, const std::vector<std::uint32_t>& tiles, const FillFields& f, backend::Deps deps) {
    const bool flat = spec_.lat->dim == 2;
    const std::uint32_t B = spec_.tiles, F = B + 2, G = TileGrid::kGhost, T = 2 * B + 2 * G, n = flat ? 9 : 27;
    const std::uint32_t box_cells = F * F * (flat ? 1 : F), covered = B * B * (flat ? 1 : B);
    const std::size_t parents = tiles.size() / 4 * covered;
    std::vector<std::uint32_t> cells(parents * 4, 0u);
    std::vector<std::int32_t> stencil(parents * n);
    for (std::size_t p = 0; p < parents; ++p) {
        const std::size_t i = p / covered;
        const std::uint32_t c = static_cast<std::uint32_t>(p % covered), px = c % B, py = (c / B) % B, pz = c / (B * B);
        std::uint32_t* cell = cells.data() + 4 * p;
        if (spec_.whole) {
            cell[0] = tiles[4 * i] + 2 * px;
            cell[1] = tiles[4 * i + 1] + 2 * py;
            cell[2] = flat ? 0u : tiles[4 * i + 2] + 2 * pz;
        } else {   /* the tiles are stacked along the last axis */
            cell[0] = G + 2 * px;
            cell[1] = G + 2 * py + (flat ? tiles[4 * i] * T : 0u);
            cell[2] = flat ? 0u : G + 2 * pz + tiles[4 * i] * T;
        }
        cell[3] = static_cast<std::uint32_t>(p);
        for (std::uint32_t s = 0; s < n; ++s)
            stencil[p * n + s] = static_cast<std::int32_t>(i * box_cells + (px + s % 3) + F * ((py + s / 3 % 3) + (flat ? 0u : F * (pz + s / 9))));
    }
    const std::size_t count = parents * (flat ? 4 : 8);
    (void)q.write(*fill_strain_cells_buf_, 0, cells.size() * sizeof(std::uint32_t), cells.data());
    (void)q.write(*fill_strain_stencil_buf_, 0, stencil.size() * sizeof(std::int32_t), stencil.data());
    backend::Kernel& k = prog_->kernel("refine_fill_strain");
    k.set("fill_cells", *fill_strain_cells_buf_);
    k.set("parent_stencil", *fill_strain_stencil_buf_);
    k.set("fill_count", static_cast<std::uint32_t>(count));
    k.set("valid0", *snap_valid_[place(0)]);
    k.set("ct_f", *f.ct_f);
    k.set("snap_cells", *fill_snap_cells_buf_);
    k.set("reg_c", *f.reg_c);
    k.set("reg_f", *f.reg_f);
    (void)launch_list(q, k, count, deps);
}

}
