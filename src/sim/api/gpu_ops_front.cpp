#include <cstring>
#include <functional>
#include <string>
#include <string_view>

#include "base/error.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm {

namespace {

struct PatchGpuTarget {
    turbolbm::backend::Device* dev = nullptr;
    turbolbm::backend::Queue* q = nullptr;
    const turbolbm::model::FieldRegistry* fields = nullptr;
    turbolbm::sim::GridLayout layout{};
    std::function<turbolbm::backend::Buffer&(std::string_view)> buffer;
    std::function<void(std::string_view)> bring_current;
};

template <class ImplT>
PatchGpuTarget resolve_gpu_target(ImplT& impl, std::size_t patch) {
    PatchGpuTarget t;
    const auto plain_only = [](const turbolbm::model::BlockGeometry& g) {
        if (g.brick[0] != 0 || g.tile != 0) throw turbolbm::Error(turbolbm::ErrorKind::Internal, "gpu_ops on a block of bricks or tiles: the kernels know the plain order of the cells only");
    };
    if (impl.ml_engine) {
        if (patch >= impl.patch_count()) {
            throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument,
                              "gpu_ops: patch index " + std::to_string(patch) + " out of range" + (impl.amr_state ? "; the levels of adaptive refinement are read with amr_field" : ""));
        }
        turbolbm::sim::Driver* drv = &impl.ml_engine->driver(patch);
        const turbolbm::sim::BuiltModel& bm = impl.ml_engine->built_model(patch);
        const turbolbm::sim::refine::PatchGeometry& pg = impl.ml_engine->geometry(patch);
        const turbolbm::model::BlockGeometry& bg = bm.registry.fields.block();
        plain_only(bg);
        const auto bpad = bg.pad();
        t.dev = impl.device.get();
        t.q = &drv->queue();
        t.fields = &bm.registry.fields;
        t.layout.padded = bg.padded();
        t.layout.interior = pg.interior;
        t.layout.pad_lo = {pg.pad_lo[0] + bpad[0], pg.pad_lo[1] + bpad[1], pg.pad_lo[2] + bpad[2]};
        t.buffer = [drv](std::string_view name) -> turbolbm::backend::Buffer& { return drv->buffer(name); };
        t.bring_current = [drv](std::string_view name) { (void)drv->bring_current(name); };
        return t;
    }

    if (patch != 0) {
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument,
                          "gpu_ops: patch index " + std::to_string(patch) + " out of range (no refinements declared)");
    }
    if (impl.engine->block_count() != 1) {
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument,
                          "gpu_ops: single-block engine required (multi-block partitions are not supported yet)");
    }
    turbolbm::render::BlockInputs bi = impl.engine->render_block(0);
    plain_only(bi.geometry);
    t.dev = bi.device;
    t.q = bi.queue;
    t.fields = &bi.registry->fields;
    t.layout.padded = bi.geometry.padded();
    t.layout.interior = bi.geometry.owned;
    t.layout.pad_lo = bi.geometry.pad();
    t.buffer = std::move(bi.buffer);
    t.bring_current = [eng = impl.engine.get()](std::string_view name) { (void)eng->bring_current(name); };
    return t;
}

const turbolbm::model::FieldSpec& checked_f32_field(const turbolbm::model::FieldRegistry& reg, const std::string& name, const char* what) {
    const turbolbm::model::FieldSpec* f = reg.find(name);
    if (f == nullptr) {
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, std::string(what) + ": unknown field '" + name + "'");
    }
    if ((f->kind != turbolbm::model::FieldKind::scalar && f->kind != turbolbm::model::FieldKind::vector) ||
        f->elem != turbolbm::model::Elem::f32) {
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument,
                          std::string(what) + ": field '" + name + "' must be an f32 scalar or vector field");
    }
    return *f;
}

}

FieldArray Simulation::Impl::field_slice(
    const std::string& name,
    const std::vector<std::uint32_t>& z_indices,
    std::size_t patch,
    std::optional<std::array<std::uint32_t, 4>> xy_box)
{
    finalize();
    if (!ml_engine) fs_prepare_read(name);
    PatchGpuTarget t = resolve_gpu_target(*this, patch);
    const turbolbm::model::FieldSpec& f = checked_f32_field(*t.fields, name, "field_slice");
    if (!gpu_ops) gpu_ops = std::make_unique<turbolbm::sim::GpuFieldOps>(*t.dev);

    t.bring_current(name);

    std::array<std::uint32_t, 2> xr{0, t.layout.interior[0]};
    std::array<std::uint32_t, 2> yr{0, t.layout.interior[1]};
    if (xy_box) {
        xr = {(*xy_box)[0], (*xy_box)[2]};
        yr = {(*xy_box)[1], (*xy_box)[3]};
    }

    const std::vector<float> vals = gpu_ops->extract_slice(*t.q, t.buffer(name), t.layout, f.components, xr, yr, z_indices);
    FieldArray a;
    a.field = name;
    a.element = "f32";
    a.shape = {xr[1] - xr[0], yr[1] - yr[0], static_cast<std::uint32_t>(z_indices.size())};
    a.components = f.components;
    a.bytes.resize(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(a.bytes.data(), vals.data(), a.bytes.size());
    return a;
}

ProbeLines Simulation::Impl::probe_lines_z(
    const std::string& name,
    const std::vector<std::array<std::uint32_t, 2>>& ij_list,
    std::size_t patch)
{
    finalize();
    if (!ml_engine) fs_prepare_read(name);
    PatchGpuTarget t = resolve_gpu_target(*this, patch);
    const turbolbm::model::FieldSpec& f = checked_f32_field(*t.fields, name, "probe_lines_z");
    if (!gpu_ops) gpu_ops = std::make_unique<turbolbm::sim::GpuFieldOps>(*t.dev);

    t.bring_current(name);

    ProbeLines out;
    out.n_probes = static_cast<std::uint32_t>(ij_list.size());
    out.nz = t.layout.interior[2];
    out.components = f.components;
    out.data = gpu_ops->extract_probe_lines_z(*t.q, t.buffer(name), t.layout, f.components, ij_list);
    return out;
}

void Simulation::Impl::spanwise_stats_reset(std::size_t patch) {
    finalize();
    PatchGpuTarget t = resolve_gpu_target(*this, patch);
    if (!gpu_ops) gpu_ops = std::make_unique<turbolbm::sim::GpuFieldOps>(*t.dev);
    if (spanwise_stats.size() < patch_count()) spanwise_stats.resize(patch_count());
    gpu_ops->spanwise_reset(*t.q, spanwise_stats[patch], t.layout);
}

void Simulation::Impl::spanwise_stats_accum(std::size_t patch) {
    finalize();
    PatchGpuTarget t = resolve_gpu_target(*this, patch);
    const turbolbm::model::FieldSpec& uf = checked_f32_field(*t.fields, "u", "spanwise_stats_accum");
    (void)checked_f32_field(*t.fields, "rho", "spanwise_stats_accum");
    if (!gpu_ops) gpu_ops = std::make_unique<turbolbm::sim::GpuFieldOps>(*t.dev);
    if (spanwise_stats.size() < patch_count()) spanwise_stats.resize(patch_count());

    t.bring_current("u");
    t.bring_current("rho");
    gpu_ops->spanwise_accum(*t.q, spanwise_stats[patch], t.buffer("u"), t.buffer("rho"), t.layout, uf.components);
}

SpanwiseStats Simulation::Impl::spanwise_stats_read(std::size_t patch) {
    finalize();
    PatchGpuTarget t = resolve_gpu_target(*this, patch);
    SpanwiseStats out;
    if (!gpu_ops || patch >= spanwise_stats.size() || spanwise_stats[patch].count == 0) {
        out.nx = t.layout.interior[0];
        out.ny = t.layout.interior[1];
        out.count = 0;
        const std::size_t n_xy = static_cast<std::size_t>(out.nx) * out.ny;
        out.u.assign(n_xy, 0.0f);
        out.v.assign(n_xy, 0.0f);
        out.w.assign(n_xy, 0.0f);
        out.urms.assign(n_xy, 0.0f);
        out.vrms.assign(n_xy, 0.0f);
        out.wrms.assign(n_xy, 0.0f);
        out.uv.assign(n_xy, 0.0f);
        out.uuv.assign(n_xy, 0.0f);
        out.uvv.assign(n_xy, 0.0f);
        out.rho.assign(n_xy, 0.0f);
        return out;
    }

    turbolbm::sim::SpanwiseStatsResult r = gpu_ops->spanwise_read(*t.q, spanwise_stats[patch]);
    out.nx = r.nx;
    out.ny = r.ny;
    out.count = r.count;
    out.u = std::move(r.u);
    out.v = std::move(r.v);
    out.w = std::move(r.w);
    out.urms = std::move(r.urms);
    out.vrms = std::move(r.vrms);
    out.wrms = std::move(r.wrms);
    out.uv = std::move(r.uv);
    out.uuv = std::move(r.uuv);
    out.uvv = std::move(r.uvv);
    out.rho = std::move(r.rho);
    return out;
}

}
