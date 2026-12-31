#include "sim/refine/coupler.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/gen_storage/gen_storage.hpp"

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
    if (spec.cumulant) {
        k.set("tau2_c", static_cast<float>(spec.tau2_c));
        k.set("tau2_f", static_cast<float>(spec.tau2_f));
    }
}

backend::Event launch_list(backend::Queue& q, backend::Kernel& k, std::size_t count, backend::Deps deps) {
    constexpr std::uint32_t wg = 64;
    backend::Launch l;
    l.dims = 1;
    l.local = {wg, 1, 1};
    l.global = {round_up(count, wg), 1, 1};
    return q.launch(k, l, deps);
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
    if (sp.cumulant) {
        for (const std::size_t s : {std::size_t{1}, std::size_t{2}}) sigs[s].args.insert(sigs[s].args.end(), {{"tau2_c", A::f32}, {"tau2_f", A::f32}});
    }
    if (sp.lat_g != nullptr) {
        sigs[0].args.insert(sigs[0].args.end(), {{"snap_g", A::buffer}, {"g_c", A::buffer_const}, {"parity_g_c", A::u32}});
        sigs[1].args.insert(sigs[1].args.end(), {{"gsnap0", A::buffer_const}, {"gsnap1", A::buffer_const}, {"g_f", A::buffer}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
        sigs[2].args.insert(sigs[2].args.end(), {{"g_c", A::buffer}, {"parity_g_c", A::u32}, {"g_f", A::buffer_const}, {"parity_g_f", A::u32}, {"tauT_c", A::f32}, {"tauT_f", A::f32}});
    }
    if (sp.moving_wall) sigs[0].args.push_back({"u_c", A::buffer_const});
    if (sp.les_mode == LesMode::wale) sigs[1].args.push_back({"nut_f", A::buffer});
    if (sp.strain) {
        sigs[1].args.push_back({"reg_f", A::buffer});
        sigs.push_back({"refine_mark_edge", {{"edge_cells", A::buffer_const}, {"edge_count", A::u32}, {"ct_c", A::buffer_const}, {"reg_c", A::buffer}}});
    }
    return sigs;
}

}

RefinementCoupler::RefinementCoupler(backend::Device& dev, CouplerSpec spec) : spec_(std::move(spec)) {
    if (spec_.lat == nullptr) throw Error(ErrorKind::InvalidArgument, "RefinementCoupler: null lattice");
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

    const backend::DeviceInfo& info = dev.info();
    if (info.max_alloc != 0) {
        const std::pair<const char*, std::uint64_t> parts[] = {
            {"snap_pop", snap_bytes},
            {"snap_g", snap_g_bytes},
            {"snap_cells", snap_cells_bytes},
            {"parent_stencil", stencil_bytes},
            {"ghost_cells", ghost_bytes},
            {"edge_cells", edge_bytes},
        };
        for (const auto& [name, bytes] : parts) {
            if (bytes > info.max_alloc) {
                throw Error(ErrorKind::Configuration, "[MEM-18] refinement coupler buffer '" + std::string(name) +
                                                          "' needs " + std::to_string(bytes) + " bytes, above device limit " +
                                                          std::to_string(info.max_alloc));
            }
        }
    }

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

    const std::string src = generate_coupler_source(spec_, snap_count_);
    backend::BuildOptions bo;
    bo.deterministic = true;
    bo.f16s_variant = std::string(model::variant_name(spec_.f16s_variant));
    prog_ = dev.build(src, coupler_signatures(spec_), bo);
}

RefinementCoupler::~RefinementCoupler() = default;

void RefinementCoupler::set_forces(std::array<double, 3> force_c, std::array<double, 3> force_f) {
    spec_.force_c = force_c;
    spec_.force_f = force_f;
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
    if (snap_count_ == 0) return coarse_q.copy(*snap_cells_buf_, 0, *snap_buf_[slot & 1], 0, 4, deps);
    if ((spec_.lat_g != nullptr) != (g_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the snapshot if and only if the coupler has one");
    if (spec_.moving_wall != (u_c != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the field u is given to the snapshot if and only if the parent level has moving walls");
    backend::Kernel& k = prog_->kernel("refine_snap_coarse");
    k.set("snap_cells", *snap_cells_buf_);
    k.set("snap_count", static_cast<std::uint32_t>(snap_count_));
    k.set("pop_c", pop_c);
    k.set("ct_c", ct_c);
    k.set("nut_c", nut_c != nullptr ? *nut_c : *snap_nut_[0]);
    k.set("snap_pop", *snap_buf_[slot & 1]);
    k.set("snap_valid", *snap_valid_[slot & 1]);
    k.set("snap_nut", *snap_nut_[slot & 1]);
    k.set("parity_c", parity_c);
    if (g_c != nullptr) {
        k.set("snap_g", *snap_g_[slot & 1]);
        k.set("g_c", *g_c);
        k.set("parity_g_c", parity_g_c);
    }
    if (u_c != nullptr) k.set("u_c", *u_c);
    return launch_list(coarse_q, k, snap_count_, deps);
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
    backend::Buffer* reg_f) {
    if (ghost_count_ == 0) return {};
    if ((spec_.lat_g != nullptr) != (g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the prolongation if and only if the coupler has one");
    if ((spec_.les_mode == LesMode::wale) != (nut_f != nullptr) || spec_.strain != (reg_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the eddy viscosity and the strain of the patch are given to the prolongation if and only if the coupler has them");
    backend::Kernel& k = prog_->kernel("refine_c2f");
    k.set("ghost_cells", *ghost_buf_);
    k.set("parent_stencil", *parent_stencil_buf_);
    k.set("ghost_count", static_cast<std::uint32_t>(ghost_count_));
    k.set("snap0", *snap_buf_[0]);
    k.set("valid0", *snap_valid_[0]);
    k.set("nut0", *snap_nut_[0]);
    k.set("snap1", *snap_buf_[1]);
    k.set("valid1", *snap_valid_[1]);
    k.set("nut1", *snap_nut_[1]);
    k.set("pop_f", pop_f);
    k.set("ct_f", ct_f);
    k.set("parity_f", parity_f);
    k.set("alpha_t", alpha);
    set_relaxation_args(k, spec_);
    if (g_f != nullptr) {
        k.set("gsnap0", *snap_g_[0]);
        k.set("gsnap1", *snap_g_[1]);
        k.set("g_f", *g_f);
        k.set("parity_g_f", parity_g_f);
        k.set("tauT_c", static_cast<float>(spec_.tauT_c));
        k.set("tauT_f", static_cast<float>(spec_.tauT_f));
    }
    if (nut_f != nullptr) k.set("nut_f", *nut_f);
    if (reg_f != nullptr) k.set("reg_f", *reg_f);
    return launch_list(fine_q, k, ghost_count_, deps);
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
    std::uint32_t parity_g_f) {
    if (covered_count_ == 0) return {};
    if ((spec_.lat_g != nullptr) != (g_c != nullptr && g_f != nullptr)) throw Error(ErrorKind::Internal, "refinement coupler: the scalar set is given to the restriction if and only if the coupler has one");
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
    return launch_list(fine_q, k, covered_count_, deps);
}

}
