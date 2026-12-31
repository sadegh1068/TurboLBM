#include "sim/refine/coupler_text.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "sim/refine/tile_lists.hpp"

namespace turbolbm::sim::refine {

namespace {

void set_relaxation_args(backend::Kernel& k, const CouplerSpec& spec) {
    k.set("tau_c", static_cast<float>(spec.tau_c));
    k.set("tau_f", static_cast<float>(spec.tau_f));
    k.set("trt_lambda", static_cast<float>(spec.trt_lambda));
    k.set("fc_x", static_cast<float>(spec.force_c[0]));
    k.set("fc_y", static_cast<float>(spec.force_c[1]));
    k.set("fc_z", static_cast<float>(spec.force_c[2]));
    k.set("ff_x", static_cast<float>(spec.force_f[0]));
    k.set("ff_y", static_cast<float>(spec.force_f[1]));
    k.set("ff_z", static_cast<float>(spec.force_f[2]));
    if (spec.les_mode == LesMode::smagorinsky) k.set("les_cs2", static_cast<float>(spec.les_cs * spec.les_cs));
    if (spec.buoyancy) {
        k.set("buoy_beta", static_cast<float>(spec.beta));
        k.set("buoy_T0", static_cast<float>(spec.T0));
        k.set("buoy_gc_x", static_cast<float>(spec.gravity_c[0]));
        k.set("buoy_gc_y", static_cast<float>(spec.gravity_c[1]));
        k.set("buoy_gc_z", static_cast<float>(spec.gravity_c[2]));
        k.set("buoy_gf_x", static_cast<float>(spec.gravity_f[0]));
        k.set("buoy_gf_y", static_cast<float>(spec.gravity_f[1]));
        k.set("buoy_gf_z", static_cast<float>(spec.gravity_f[2]));
    }
    if (spec.cumulant) {
        k.set("tau2_c", static_cast<float>(spec.tau2_c));
        k.set("tau2_f", static_cast<float>(spec.tau2_f));
    }
}

std::vector<backend::KernelSignature> coupler_signatures(const CouplerSpec& sp) {
    using A = ArgType;
    std::vector<backend::KernelSignature> sigs = {
        {"refine_snap_coarse",
         {{"snap_cells", A::buffer_const},
          {"snap_count", A::u32},
          {"pop_c", A::buffer_const},
          {"ct_c", A::buffer_const},
          {"nut_c", A::buffer_const},
          {"snap_pop", A::buffer},
          {"snap_valid", A::buffer},
          {"snap_nut", A::buffer},
          {"parity_c", A::u32}}},
        {"refine_c2f",
         {{"ghost_cells", A::buffer_const},
          {"parent_stencil", A::buffer_const},
          {"ghost_count", A::u32},
          {"snap0", A::buffer_const},
          {"valid0", A::buffer_const},
          {"nut0", A::buffer_const},
          {"snap1", A::buffer_const},
          {"valid1", A::buffer_const},
          {"nut1", A::buffer_const},
          {"pop_f", A::buffer},
          {"ct_f", A::buffer_const},
          {"parity_f", A::u32},
          {"alpha_t", A::f32},
          {"tau_c", A::f32},
          {"tau_f", A::f32},
          {"trt_lambda", A::f32},
          {"fc_x", A::f32},
          {"fc_y", A::f32},
          {"fc_z", A::f32},
          {"ff_x", A::f32},
          {"ff_y", A::f32},
          {"ff_z", A::f32}}},
        {"refine_f2c",
         {{"pop_c", A::buffer},
          {"ct_c", A::buffer_const},
          {"parity_c", A::u32},
          {"pop_f", A::buffer_const},
          {"ct_f", A::buffer_const},
          {"nut_f", A::buffer_const},
          {"parity_f", A::u32},
          {"tau_c", A::f32},
          {"tau_f", A::f32},
          {"trt_lambda", A::f32},
          {"fc_x", A::f32},
          {"fc_y", A::f32},
          {"fc_z", A::f32},
          {"ff_x", A::f32},
          {"ff_y", A::f32},
          {"ff_z", A::f32}}},
    };
    if (sp.les_mode == LesMode::smagorinsky) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}}) sigs[s].args.push_back({"les_cs2", A::f32});
    }
    if (sp.buoyancy) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}})
            for (const char* a : {"buoy_beta", "buoy_T0", "buoy_gc_x", "buoy_gc_y", "buoy_gc_z", "buoy_gf_x", "buoy_gf_y", "buoy_gf_z"}) sigs[s].args.push_back({a, A::f32});
    }
    if (sp.cumulant) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}}) sigs[s].args.insert(sigs[s].args.end(), {{"tau2_c", A::f32}, {"tau2_f", A::f32}});
    }
    if (sp.lat_g != nullptr) {
        sigs[0].args.insert(sigs[0].args.end(), {{"snap_g", A::buffer}, {"g_c", A::buffer_const}, {"parity_g_c", A::u32}});
        sigs[1].args.insert(sigs[1].args.end(), {{"gsnap0", A::buffer_const}, {"gsnap1", A::buffer_const}, {"g_f", A::buffer}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
        sigs[2].args.insert(sigs[2].args.end(), {{"g_c", A::buffer}, {"parity_g_c", A::u32}, {"g_f", A::buffer_const}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
    }
    if (sp.moving_wall) sigs[0].args.push_back({"u_c", A::buffer_const});
    if (sp.tiles == 0 && sp.les_mode == LesMode::wale) sigs[1].args.push_back({"nut_f", A::buffer});
    if (sp.strain) {
        if (sp.tiles == 0) sigs[1].args.push_back({"reg_f", A::buffer});
        sigs.push_back({"refine_mark_edge", {{"edge_cells", A::buffer_const}, {"edge_count", A::u32}, {"ct_c", A::buffer_const}, {"reg_c", A::buffer}}});
    }
    if (sp.tiles != 0) tile_signatures(sigs, sp);
    return sigs;
}

}

backend::Event RefinementCoupler::launch_list(backend::Queue& q, backend::Kernel& k, std::size_t count, backend::Deps deps) {
    constexpr std::uint32_t wg = 64;
    backend::Launch l;
    l.dims = 1;
    l.local = {wg, 1, 1};
    l.global = {round_up(count, wg), 1, 1};
    return q.launch(k, l, deps);
}

void RefinementCoupler::check_size(const char* name, std::uint64_t bytes) const {
    const std::uint64_t limit = dev_.info().max_alloc;
    if (limit != 0 && bytes > limit) {
        throw Error(ErrorKind::Configuration, "[MEM-18] refinement coupler buffer '" + std::string(name) +
                                                  "' needs " + std::to_string(bytes) + " bytes, above device limit " +
                                                  std::to_string(limit));
    }
}

RefinementCoupler::RefinementCoupler(backend::Device& dev, CouplerSpec spec) : dev_(dev), spec_(std::move(spec)) {
    if (spec_.lat == nullptr) throw Error(ErrorKind::InvalidArgument, "RefinementCoupler: null lattice");
    if (spec_.tiles != 0) {   /* no tile yet */
        const std::uint32_t pad = TileGrid::kGhost;
        if (spec_.pad_lo != spec_.pad_hi || spec_.pad_lo != std::array<std::uint32_t, 3>{pad, pad, spec_.lat->dim == 3 ? pad : 0u}) throw Error(ErrorKind::Internal, "refinement coupler: tiles with a wrong number of ghost layers");
        grow_tiles(0, 0, 0, 0, 0);
        build_program();
        return;
    }
    const CouplerTables tables = build_coupler_tables(spec_);
    const std::vector<std::uint32_t>& ghosts = tables.ghosts;
    const std::vector<std::uint32_t>& snap_cells = tables.snap_cells;
    const std::vector<std::int32_t>& parent_stencil = tables.parent_stencil;
    ghost_count_ = ghosts.size() / 4;
    snap_count_ = snap_cells.size() / 4;
    covered_count_ = static_cast<std::size_t>(spec_.hi[0] - spec_.lo[0]) *
                     (spec_.hi[1] - spec_.lo[1]) *
                     (spec_.hi[2] - spec_.lo[2]);

    const std::uint64_t snap_bytes = std::max<std::uint64_t>(4, static_cast<std::uint64_t>(spec_.lat->q) * snap_count_ * sizeof(float));
    const std::uint64_t valid_bytes = std::max<std::uint64_t>(1, snap_count_);
    const std::uint64_t nut_bytes = (spec_.les_mode == LesMode::wale)
        ? std::max<std::uint64_t>(4, static_cast<std::uint64_t>(snap_count_) * sizeof(float))
        : 4u;
    const std::uint64_t snap_cells_bytes = std::max<std::uint64_t>(16, snap_cells.size() * sizeof(std::uint32_t));
    const std::uint64_t stencil_bytes = std::max<std::uint64_t>(4, parent_stencil.size() * sizeof(std::int32_t));
    const std::uint64_t ghost_bytes = std::max<std::uint64_t>(16, ghosts.size() * sizeof(std::uint32_t));

    const std::uint64_t snap_g_bytes = (spec_.lat_g != nullptr)
        ? std::max<std::uint64_t>(4, static_cast<std::uint64_t>(spec_.lat_g->q) * snap_count_ * sizeof(float))
        : 0u;
    const std::vector<std::uint32_t> edge = spec_.strain ? edge_cells(spec_) : std::vector<std::uint32_t>{};
    edge_count_ = edge.size() / 4;
    const std::uint64_t edge_bytes = edge.size() * sizeof(std::uint32_t);
    device_bytes_ = 2u * (snap_bytes + valid_bytes + nut_bytes + snap_g_bytes) + snap_cells_bytes + stencil_bytes + ghost_bytes + edge_bytes;

    const std::pair<const char*, std::uint64_t> parts[] = {
        {"snap_pop", snap_bytes},
        {"snap_g", snap_g_bytes},
        {"snap_cells", snap_cells_bytes},
        {"parent_stencil", stencil_bytes},
        {"ghost_cells", ghost_bytes},
        {"edge_cells", edge_bytes},
    };
    for (const auto& [name, bytes] : parts) check_size(name, bytes);

    for (int s = 0; s < 2; ++s) {
        snap_buf_[s] = dev.allocate(backend::BufferDesc{snap_bytes, false, false});
        snap_valid_[s] = dev.allocate(backend::BufferDesc{valid_bytes, false, false});
        snap_nut_[s] = dev.allocate(backend::BufferDesc{nut_bytes, false, false});
        if (spec_.lat_g != nullptr) snap_g_[s] = dev.allocate(backend::BufferDesc{snap_g_bytes, false, false});
    }
    snap_cells_buf_ = dev.allocate(backend::BufferDesc{snap_cells_bytes, false, true});
    parent_stencil_buf_ = dev.allocate(backend::BufferDesc{stencil_bytes, false, true});
    ghost_buf_ = dev.allocate(backend::BufferDesc{ghost_bytes, false, true});
    if (edge_count_ > 0) edge_buf_ = dev.allocate(backend::BufferDesc{edge_bytes, false, true});

    if (!snap_cells.empty() || !parent_stencil.empty() || !ghosts.empty() || !edge.empty()) {
        std::unique_ptr<backend::Queue> q = dev.queue();
        if (!snap_cells.empty()) (void)q->write(*snap_cells_buf_, 0, snap_cells.size() * sizeof(std::uint32_t), snap_cells.data());
        if (!parent_stencil.empty()) (void)q->write(*parent_stencil_buf_, 0, parent_stencil.size() * sizeof(std::int32_t), parent_stencil.data());
        if (!ghosts.empty()) (void)q->write(*ghost_buf_, 0, ghosts.size() * sizeof(std::uint32_t), ghosts.data());
        if (!edge.empty()) (void)q->write(*edge_buf_, 0, edge.size() * sizeof(std::uint32_t), edge.data());
        q->finish();
    }

    build_program();
}

void RefinementCoupler::build_program() {
    const std::string src = generate_coupler_source(spec_, snap_count_);
    backend::BuildOptions bo;
    bo.deterministic = true;
    bo.f16s_variant = std::string(model::variant_name(spec_.f16s_variant));
    prog_ = dev_.build(src, coupler_signatures(spec_), bo);
}

RefinementCoupler::~RefinementCoupler() = default;

void RefinementCoupler::set_forces(std::array<double, 3> force_c, std::array<double, 3> force_f) {
    spec_.force_c = force_c;
    spec_.force_f = force_f;
}

void RefinementCoupler::set_buoyancy(double beta, double T0, std::array<double, 3> gravity_c, std::array<double, 3> gravity_f) {
    spec_.beta = beta;
    spec_.T0 = T0;
    spec_.gravity_c = gravity_c;
    spec_.gravity_f = gravity_f;
}

void RefinementCoupler::set_taus_bulk(double tau2_c, double tau2_f) {
    spec_.tau2_c = tau2_c;
    spec_.tau2_f = tau2_f;
}

void RefinementCoupler::set_taus(double tau_c, double tau_f) {
    spec_.tau_c = tau_c;
    spec_.tau_f = tau_f;
}

void RefinementCoupler::set_taus_T(double tauT_c, double tauT_f) {
    spec_.tauT_c = tauT_c;
    spec_.tauT_f = tauT_f;
}

void RefinementCoupler::set_trt_lambda(double lambda) {
    spec_.trt_lambda = lambda;
}

void RefinementCoupler::set_les_cs(double les_cs) {
    spec_.les_cs = les_cs;
}

backend::Event RefinementCoupler::snap_coarse(
    backend::Queue& coarse_q,
    int slot,
    backend::Buffer& pop_c,
    backend::Buffer& ct_c,
    std::uint32_t parity_c,
    backend::Deps deps,
    backend::Buffer* nut_c,
    backend::Buffer* g_c,
    std::uint32_t parity_g_c,
    backend::Buffer* u_c) {
    if (spec_.tiles != 0 && snap_count_ == 0) return {};
    if (snap_count_ == 0) return coarse_q.copy(*snap_cells_buf_, 0, *snap_buf_[place(slot)], 0, 4, deps);
    backend::Kernel& k = prog_->kernel("refine_snap_coarse");
    bind_snapshot(k, *snap_cells_buf_, snap_count_, slot, pop_c, ct_c, parity_c, nut_c, g_c, parity_g_c, u_c);
    return launch_list(coarse_q, k, snap_count_, deps);
}

/* What a kernel of a tile level reads from one of the two levels: its links, if it consists of linked tiles, and its eddy viscosity. */
void RefinementCoupler::check_level(bool linked, const backend::Buffer* links, const backend::Buffer* nut) const {
    if (linked && links == nullptr) throw Error(ErrorKind::Internal, "refinement coupler: linked tiles without set_links");
    if (spec_.les_mode == LesMode::wale && nut == nullptr) throw Error(ErrorKind::Internal, "refinement coupler: tiles without the eddy viscosity of a level");
}

void RefinementCoupler::bind_snapshot(backend::Kernel& k, backend::Buffer& cells, std::size_t count, int slot, backend::Buffer& pop_c, backend::Buffer& ct_c, std::uint32_t parity_c, backend::Buffer* nut_c,
                                      backend::Buffer* g_c, std::uint32_t parity_g_c, backend::Buffer* u_c) {
    if ((spec_.lat_g != nullptr) != (g_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the snapshot if and only if the coupler has one");
    if (spec_.moving_wall != (u_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the field u is given to the snapshot if and only if the parent level has moving walls");
    if (spec_.tiles != 0) check_level(spec_.parent_tiles, links_c_, nut_c);
    k.set("snap_cells", cells);
    k.set("snap_count", static_cast<std::uint32_t>(count));
    k.set("pop_c", pop_c);
    k.set("ct_c", ct_c);
    k.set("nut_c", nut_c != nullptr ? *nut_c : *snap_nut_[0]);
    k.set("snap_pop", *snap_buf_[place(slot)]);
    k.set("snap_valid", *snap_valid_[place(slot)]);
    k.set("snap_nut", *snap_nut_[place(slot)]);
    k.set("parity_c", parity_c);
    if (g_c != nullptr) {
        k.set("snap_g", *snap_g_[place(slot)]);
        k.set("g_c", *g_c);
        k.set("parity_g_c", parity_g_c);
    }
    if (u_c != nullptr) k.set("u_c", *u_c);
    if (spec_.tiles != 0) k.set("n_snap", static_cast<std::uint64_t>(snap_slots_));
    if (spec_.parent_tiles) k.set("links_c", *links_c_);
}

backend::Event RefinementCoupler::coarse_to_fine(
    backend::Queue& fine_q,
    float alpha,
    backend::Buffer& pop_f,
    backend::Buffer& ct_f,
    std::uint32_t parity_f,
    backend::Deps deps,
    backend::Buffer* g_f,
    std::uint32_t parity_g_f,
    backend::Buffer* nut_f,
    backend::Buffer* reg_f,
    bool inner_only) {
    if (ghost_count_ == 0) return {};
    if (inner_only && spec_.tiles == 0) throw Error(ErrorKind::Internal, "refinement coupler: a part of the ghost cells without tiles");
    if ((spec_.les_mode == LesMode::wale) != (nut_f != nullptr) || spec_.strain != (reg_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the eddy viscosity and the strain of the patch are given to the prolongation if and only if the coupler has them");
    if (spec_.tiles != 0) {
        const std::uint32_t parents = StencilGroup::of(spec_.lat->dim).parents;
        backend::Kernel& k = prog_->kernel(nut_f != nullptr ? "refine_c2f_nut" : "refine_c2f");
        bind_prolongation(k, *ghost_buf_, group_count_ * parents, alpha, pop_f, ct_f, parity_f, g_f, parity_g_f, nut_f);
        k.set("inner_only", inner_only ? 1u : 0u);
        const backend::Event e = launch_groups(fine_q, k, group_count_, parents * (spec_.lat->dim == 3 ? 8 : 4), deps);
        if (reg_f == nullptr) return e;
        const backend::Event after[1] = {e};
        const std::size_t cells = group_count_ * parents * (spec_.lat->dim == 3 ? 8 : 4);
        backend::Kernel& m = prog_->kernel("refine_mark_ghosts");
        m.set("ghost_cells", *ghost_buf_);
        m.set("ghost_count", static_cast<std::uint32_t>(cells));
        m.set("ct_f", ct_f);
        m.set("reg_f", *reg_f);
        return launch_list(fine_q, m, cells, after);
    }
    backend::Kernel& k = prog_->kernel("refine_c2f");
    bind_prolongation(k, *ghost_buf_, ghost_count_, alpha, pop_f, ct_f, parity_f, g_f, parity_g_f, nut_f);
    if (reg_f != nullptr) k.set("reg_f", *reg_f);
    return launch_list(fine_q, k, ghost_count_, deps);
}

void RefinementCoupler::bind_prolongation(backend::Kernel& k, backend::Buffer& cells, std::size_t count, float alpha, backend::Buffer& pop_f, backend::Buffer& ct_f, std::uint32_t parity_f, backend::Buffer* g_f,
                                          std::uint32_t parity_g_f, backend::Buffer* nut_f) {
    if ((spec_.lat_g != nullptr) != (g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the prolongation if and only if the coupler has one");
    k.set("ghost_cells", cells);
    if (spec_.tiles != 0) {
        k.set("group_cells", *group_cells_buf_);
        k.set("n_snap", static_cast<std::uint64_t>(snap_slots_));
    } else {
        k.set("parent_stencil", *parent_stencil_buf_);
    }
    k.set("ghost_count", static_cast<std::uint32_t>(count));
    k.set("snap0", *snap_buf_[place(0)]);
    k.set("valid0", *snap_valid_[place(0)]);
    k.set("nut0", *snap_nut_[place(0)]);
    k.set("snap1", *snap_buf_[place(1)]);
    k.set("valid1", *snap_valid_[place(1)]);
    k.set("nut1", *snap_nut_[place(1)]);
    k.set("pop_f", pop_f);
    k.set("ct_f", ct_f);
    k.set("parity_f", parity_f);
    k.set("alpha_t", alpha);
    set_relaxation_args(k, spec_);
    if (g_f != nullptr) {
        k.set("gsnap0", *snap_g_[place(0)]);
        k.set("gsnap1", *snap_g_[place(1)]);
        k.set("g_f", *g_f);
        k.set("parity_g_f", parity_g_f);
        k.set("tauT_c", static_cast<float>(spec_.tauT_c));
        k.set("tauT_f", static_cast<float>(spec_.tauT_f));
    }
    if (nut_f != nullptr) k.set("nut_f", *nut_f);
}

backend::Event RefinementCoupler::mark_edge(backend::Queue& coarse_q, backend::Buffer& ct_c, backend::Buffer& reg_c, backend::Deps deps) {
    if (edge_count_ == 0) return {};
    backend::Kernel& k = prog_->kernel("refine_mark_edge");
    k.set("edge_cells", *edge_buf_);
    k.set("edge_count", static_cast<std::uint32_t>(edge_count_));
    k.set("ct_c", ct_c);
    k.set("reg_c", reg_c);
    return launch_list(coarse_q, k, edge_count_, deps);
}

backend::Event RefinementCoupler::fine_to_coarse(
    backend::Queue& fine_q,
    backend::Buffer& pop_c,
    backend::Buffer& ct_c,
    std::uint32_t parity_c,
    backend::Buffer& pop_f,
    backend::Buffer& ct_f,
    std::uint32_t parity_f,
    backend::Deps deps,
    backend::Buffer* nut_f,
    backend::Buffer* g_c,
    std::uint32_t parity_g_c,
    backend::Buffer* g_f,
    std::uint32_t parity_g_f,
    bool shell_only,
    backend::Buffer* u_c) {
    if (covered_count_ == 0) return {};
    if (shell_only && spec_.tiles == 0) throw Error(ErrorKind::Internal, "refinement coupler: a part of the covered cells without tiles");
    if (spec_.tiles != 0 && spec_.moving_wall != (u_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the field u is given to the restriction of tiles if and only if the parent level has moving walls");
    if ((spec_.lat_g != nullptr) != (g_c != nullptr && g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the restriction if and only if the coupler has one");
    if (spec_.tiles != 0) {
        check_level(!spec_.whole, links_f_, nut_f);
        check_level(spec_.parent_tiles, links_c_, nut_f);
    }
    backend::Kernel& k = prog_->kernel("refine_f2c");
    k.set("pop_c", pop_c);
    k.set("ct_c", ct_c);
    k.set("parity_c", parity_c);
    k.set("pop_f", pop_f);
    k.set("ct_f", ct_f);
    k.set("nut_f", nut_f != nullptr ? *nut_f : *snap_nut_[0]);
    k.set("parity_f", parity_f);
    set_relaxation_args(k, spec_);
    if (g_c != nullptr) {
        k.set("g_c", *g_c);
        k.set("parity_g_c", parity_g_c);
        k.set("g_f", *g_f);
        k.set("parity_g_f", parity_g_f);
        k.set("tauT_c", static_cast<float>(spec_.tauT_c));
        k.set("tauT_f", static_cast<float>(spec_.tauT_f));
    }
    if (spec_.tiles != 0) {
        const RestrictionBlock block = RestrictionBlock::of(spec_.lat->dim);
        const std::size_t blocks = shell_only ? shell_count_ : tile_count_ * block.per_tile(spec_.tiles);
        k.set("tile_origin", *tile_origin_buf_);
        k.set("item_count", static_cast<std::uint32_t>(blocks));
        k.set("items", *shell_buf_);
        k.set("listed", shell_only ? 1u : 0u);
        k.set("snap_pop", *snap_buf_[place(1)]);
        k.set("shell_places", *shell_places_buf_);
        k.set("n_snap", static_cast<std::uint64_t>(snap_slots_));
        if (g_c != nullptr) k.set("snap_g", *snap_g_[place(1)]);
        if (u_c != nullptr) k.set("u_c", *u_c);
        if (!spec_.whole) k.set("links_f", *links_f_);
        if (spec_.parent_tiles) k.set("links_c", *links_c_);
        return launch_groups(fine_q, k, std::max<std::size_t>(blocks, 1), block.cells * RestrictionBlock::kWorkers, deps);
    }
    return launch_list(fine_q, k, covered_count_, deps);
}

}
