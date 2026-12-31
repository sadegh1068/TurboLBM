#include <algorithm>
#include <cstring>
#include <utility>

#include "base/error.hpp"
#include "domain/partition.hpp"
#include "model/lattice/lattice.hpp"
#include "model/modules/registry.hpp"
#include "sim/api/engine.hpp"
#include "sim/api/particle_ops.hpp"
#include "sim/core/activation_gather.hpp"
#include "sim/io/checkpoint/partition.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim::api {

namespace {

class SingleEngine final : public Engine {
public:
    SingleEngine(backend::Device& dev, const model::ModuleRegistry& modules, model::ModelConfig cfg, DriverOptions opt) : dev_(&dev), modules_(&modules), periodic_(opt.periodic.value_or(std::array<bool, 3>{true, true, true})) {
        built_ = std::make_unique<BuiltModel>(build_model(dev, modules, std::move(cfg)));
        Schedule sched = make_schedule(program_graph(modules, built_->config), ScheduleOptions{});
        bind_kernels(sched, built_->source);
        drv_ = std::make_unique<Driver>(dev, *built_, std::move(sched), opt);
        access_ = std::make_unique<FieldAccess>(*drv_, *built_);
    }

    void upload_initial(std::string_view field, std::span<const std::byte> global) override {
        const model::FieldSpec* f = built_->registry.fields.find(field);
        if (f == nullptr) throw Error(ErrorKind::InvalidArgument, "ARCH-25: unknown field '" + std::string(field) + "'");
        const model::BlockGeometry& g = built_->registry.fields.block();
        const std::size_t w = model::elem_bytes(f->elem);
        const std::size_t cells = static_cast<std::size_t>(g.owned[0]) * g.owned[1] * g.owned[2];
        if (global.size() != f->components * cells * w) throw Error(ErrorKind::InvalidArgument, "ARCH-25: initial array of '" + std::string(field) + "' has the wrong size");
        const std::uint64_t np = g.cells_padded();
        std::vector<std::byte> dev(static_cast<std::size_t>(f->components) * np * w, std::byte{0});
        std::size_t n = 0;
        for (std::uint32_t k = 0; k < g.owned[2]; ++k)
            for (std::uint32_t j = 0; j < g.owned[1]; ++j)
                for (std::uint32_t i = 0; i < g.owned[0]; ++i, ++n)
                    for (std::uint32_t c = 0; c < f->components; ++c)
                        std::memcpy(&dev[(c * np + owned_to_padded(g, i, j, k)) * w], &global[(c * cells + n) * w], w);
        drv_->write_field(field, dev);
    }
    void setup() override { drv_->setup(); }
    void set_fs_user_types() override { drv_->set_fs_user_types(); }
    void run(std::uint64_t n) override { drv_->run(n); }
    void finish() override { (void)drv_->finish(); }
    std::uint64_t step() const override { return drv_->step(); }
    std::uint64_t known_step() const override { return drv_->known_step(); }
    bool started() const override { return drv_->started(); }
    HostArray host(std::string_view field) override { return access_->host(field); }
    void upload(std::string_view field, const HostArray& base, const HostArray& edited) override { access_->upload(field, base, edited, drv_->started()); }
    std::size_t add_consumer(Consumer c) override { return drv_->add_consumer(std::move(c)); }
    void remove_consumer(std::size_t id) override { drv_->remove_consumer(id); }
    ForceResult force(const ForceBody& b) override {
        const ForceBody bodies[1] = {b};
        std::vector<ForceResult> r = drv_->forces(set_name(), bodies);
        return r.at(0);
    }
    std::size_t add_force_series(ForceSeries s) override {
        s.set = set_name();
        return drv_->add_force_series(std::move(s));
    }
    std::vector<ForceResult> take_force_series(std::size_t id) override { return drv_->take_force_series(id); }
    void require_healthy() override { drv_->require_healthy(); }
    std::optional<HealthReport> health_failure() const override { return drv_->health_failure(); }
    void set_parameter(std::string_view name, std::vector<double> v) override { drv_->set_parameter(name, std::move(v)); }
    void set_parameter_table(std::string_view name, ParamTable table) override { drv_->set_parameter(name, std::move(table)); }
    void set_sparse_list(std::string_view field, std::vector<std::uint64_t> global_cells, std::vector<std::byte> payload) override { drv_->set_sparse_list(field, std::move(global_cells), std::move(payload)); }
    std::vector<std::uint64_t> user_list_cells(std::string_view field) const override { return drv_->user_list_cells(field); }
    std::vector<std::byte> sparse_payload(std::string_view field) override { return drv_->sparse_payload(field); }
    void set_force_point(std::size_t series, std::size_t body, const std::array<double, 3>& R) override { drv_->set_force_series_point(series, body, R); }
    void sample_frame() override { drv_->sample_frame_series(); }
    std::uint64_t empty_activation_count() const override { return empty_; }

    void move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) override { commit_move(prepare_move(body, cells, words)); }

    struct Prepared final : PreparedEngineMove {
        explicit Prepared(ActivationGather&& g) : gather(std::move(g)) {}
        ActivationGather gather;
        PreparedMove move;
        std::string set, tset;
        float T_ref = 0.0f;
        std::vector<std::uint64_t> cells;
        std::vector<std::uint32_t> words;
    };
    std::unique_ptr<PreparedEngineMove> prepare_move(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) override {
        if (words.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(words.size()) + " words");
        if (cells.empty()) return nullptr;
        PreparedMove move = drv_->prepare_move(body, cells, words);
        const model::CelltypeLayout& layout = built_->registry.celltypes;
        const std::size_t width = model::elem_bytes(layout.elem());
        const model::BitGroup* kind = layout.find("kind");
        if (kind == nullptr) throw Error(ErrorKind::Internal, "IO-6 (c): move_body: no cell-type group kind");
        const std::uint32_t kf = kind->code("fluid"), kmask = kind->mask();
        const std::array<std::uint32_t, 3>& g = built_->registry.fields.block().owned;
        const std::uint64_t N = static_cast<std::uint64_t>(g[0]) * g[1] * g[2];
        if (mirror_.size() != N * width) mirror_ = access_->host("celltype").bytes;
        const auto word = [&](std::uint64_t n) {
            std::uint32_t w = 0;
            std::memcpy(&w, mirror_.data() + n * width, width);
            return w;
        };
        const std::string set = set_name();
        const turbolbm::Lattice* lat = nullptr;
        for (const model::Module* mod : built_->active.modules)
            for (const model::SetDecl& sd : mod->sets)
                if (sd.name == set) lat = &turbolbm::lattice(sd.lattice);
        if (lat == nullptr) throw Error(ErrorKind::Internal, "IO-6 (c): move_body: no lattice for the set '" + set + "'");
        const auto changed = [&](std::uint64_t n) -> std::optional<std::size_t> {
            const auto at = std::lower_bound(cells.begin(), cells.end(), n);
            if (at == cells.end() || *at != n) return std::nullopt;
            return static_cast<std::size_t>(at - cells.begin());
        };
        const std::function<bool(std::uint64_t)> fluid_before = [&](std::uint64_t n) { return (word(n) & kmask) == kf; };
        const std::function<bool(std::uint64_t)> fluid_after = [&](std::uint64_t n) {
            const std::optional<std::size_t> i = changed(n);
            return ((i ? words[i.value()] : word(n)) & kmask) == kf;
        };
        std::string tset;
        for (const model::KernelInfo& k : built_->source.kernels)
            if (k.role == model::KernelRole::view && k.name.rfind("activation_scalar_", 0) == 0) tset = k.name.substr(18);
        const turbolbm::Lattice* tlat = nullptr;
        float T_ref = 0.0f;
        for (const model::Module* mod : built_->active.modules)
            for (const model::SetDecl& sd : mod->sets)
                if (!tset.empty() && sd.name == tset) {
                    tlat = &turbolbm::lattice(sd.lattice);
                    T_ref = static_cast<float>(model::resolved_reference(sd, *mod, built_->config));
                }
        std::unique_ptr<Prepared> p;
        if (tlat != nullptr) {
            const bool has_eq = std::find(kind->values.begin(), kind->values.end(), "equilibrium") != kind->values.end();
            const std::uint32_t keq = has_eq ? kind->code("equilibrium") : 0u;
            p = std::make_unique<Prepared>(ActivationGather(
                *lat, *tlat, g, periodic_, cells, fluid_before, fluid_after, [&](std::uint64_t n) { return has_eq && (word(n) & kmask) == keq; },
                [&](std::uint64_t n) {
                    const std::optional<std::size_t> i = changed(n);
                    return has_eq && ((i ? words[i.value()] : word(n)) & kmask) == keq;
                }));
        } else {
            p = std::make_unique<Prepared>(ActivationGather(*lat, g, periodic_, cells, fluid_before, fluid_after));
        }
        p->tset = tset;
        p->T_ref = T_ref;
        p->move = std::move(move);
        p->set = set;
        p->cells.assign(cells.begin(), cells.end());
        p->words.assign(words.begin(), words.end());
        return p;
    }
    void commit_move(std::unique_ptr<PreparedEngineMove> prepared) override {
        if (!prepared) return;
        Prepared& p = static_cast<Prepared&>(*prepared);
        const std::vector<float> dens = p.gather.needed().empty() ? std::vector<float>{} : drv_->body_densities(p.set, p.gather.needed());
        const std::vector<float> rho_a = p.gather.rho_a(std::span<const float>(dens));
        if (p.tset.empty()) {
            drv_->move_body(std::move(p.move), rho_a);
        } else {
            const std::vector<std::uint64_t>& need = p.gather.needed_T();
            std::vector<std::uint64_t> pres;
            for (const std::uint64_t j : need)
                if (p.gather.prescribed(j)) pres.push_back(j);
            const std::vector<float> Tn = need.empty() ? std::vector<float>{} : drv_->body_temperatures(p.tset, need);
            const std::vector<float> Tp = pres.empty() ? std::vector<float>{} : drv_->body_input_temperatures(p.tset, pres);
            const std::vector<float> T_a = p.gather.T_a(
                [&](std::uint64_t j, std::size_t) { return Tn[static_cast<std::size_t>(std::lower_bound(need.begin(), need.end(), j) - need.begin())]; },
                [&](std::uint64_t j) { return Tp[static_cast<std::size_t>(std::lower_bound(pres.begin(), pres.end(), j) - pres.begin())]; }, p.T_ref);
            drv_->move_body(std::move(p.move), rho_a, T_a);
        }
        const std::size_t width = model::elem_bytes(built_->registry.celltypes.elem());
        for (std::size_t i = 0; i < p.cells.size(); ++i) std::memcpy(mirror_.data() + p.cells[i] * width, &p.words[i], width);
        empty_ += p.gather.empty_count();
    }

    std::vector<RawState> raw_states() override {
        std::vector<RawState> v;
        v.push_back(drv_->raw_state());
        return v;
    }
    void restore(std::span<const RawState> s) override {
        mirror_.clear();
        if (s.size() != 1) throw Error(ErrorKind::InvalidArgument, "IO-19: a single-block engine restores one block, the checkpoint has " + std::to_string(s.size()));
        drv_->restore(s[0]);
    }
    std::vector<RawState> repartition(const ckpt::Loaded& loaded) override {
        domain::PartitionSpec spec;
        spec.global = built_->config.block.owned;
        const domain::Partition one(spec);
        const model::FieldRegistry* regs[1] = {&built_->registry.fields};
        return ckpt::repartition(loaded, one, std::span<const model::FieldRegistry* const>(regs, 1), modules_);
    }
    std::vector<ckpt::BlockPlace> partition() const override {
        const model::BlockGeometry& b = built_->config.block;
        ckpt::BlockPlace p;
        p.index = 0;
        p.owned = b.owned;
        p.offset = {0, 0, 0};
        p.split = b.split;
        p.halo = b.halo;
        return {p};
    }
    std::vector<Warning> warnings() const override { return drv_->warning_records(); }
    std::string describe() const override { return drv_->describe(); }
    const model::FieldRegistry& registry() const override { return built_->registry.fields; }
    const model::CelltypeLayout& celltypes() const override { return built_->registry.celltypes; }
    const model::ModelConfig& config() const override { return built_->config; }
    std::string storage_line() const override { return built_->storage.line(); }
    std::vector<DeviceUse> device_infos() const override { return {DeviceUse{dev_->info(), {0}}}; }
    bool bring_current(std::string_view field) override { return drv_->bring_current(field); }
    FsMassSums fs_mass_total() override { return drv_->fs_mass_total(); }
    FsCurvatureSums fs_curvature(float kappa_t) override { return drv_->fs_curvature(kappa_t); }
    std::size_t block_count() const override { return 1; }
    render::BlockInputs render_block(std::size_t b, const std::vector<std::string>& fields) override {
        if (b != 0) throw Error(ErrorKind::InvalidArgument, "GFX-1: a single-block engine has block 0 only, asked for block " + std::to_string(b));
        render::BlockInputs in;
        Driver* d = drv_.get();
        in.device = dev_;
        in.queue = &d->queue();
        in.buffer = render::restricted_lookup([d](std::string_view name) -> backend::Buffer& { return d->buffer(name); }, built_->registry.fields, fields);
        in.registry = &built_->registry;
        in.config = &built_->config;
        in.geometry = built_->registry.fields.block();
        in.offset = {0, 0, 0};
        in.global = in.geometry.owned;
        if (has_particles()) {
            in.particles = [d]() -> backend::Buffer& { return d->particle_set().render_view().arrays; };
            in.particles_owned = [d] { return d->particle_set().render_view().owned_bound; };
        }
        in.periodic = periodic_;
        return in;
    }

    bool has_particles() const override {
        for (const model::FieldSpec& f : built_->registry.fields.fields())
            if (f.kind == model::FieldKind::lagrangian) return true;
        return false;
    }
    std::vector<std::uint64_t> particle_create(std::vector<lagrangian::ParticleRecord> records) override { return ops().create(std::move(records)); }
    lagrangian::ParticleImage particle_image() override { return ops().image(); }
    void particle_set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces) override { ops().set_force(ids, forces); }
    std::size_t particle_sampler_open(std::uint32_t slots, lagrangian::SampleSpec spec) override { return ops().sampler_open(slots, spec); }
    void particle_sample(std::size_t sampler, std::uint64_t step) override { ops().sample(sampler, step); }
    std::uint32_t particle_pending(std::size_t sampler) const override { return const_cast<SingleEngine*>(this)->ops().pending(sampler); }
    std::vector<lagrangian::SampledStep> particle_sample_flush(std::size_t sampler) override { return ops().flush(sampler); }
    std::uint32_t particle_capacity() const override { return const_cast<SingleEngine*>(this)->ops().capacity(); }

private:
    ParticleOps& ops() {
        if (!has_particles()) throw Error(ErrorKind::InvalidArgument, "IO-29: the model has no particle set (declare Particles)");
        if (!ops_) ops_ = std::make_unique<ParticleOps>(std::vector<lagrangian::ParticleSet*>{&drv_->particle_set()}, [](const std::array<std::int32_t, 3>&) { return std::size_t{0}; });
        return *ops_;
    }
    std::string set_name() const { return built_->registry.kinds.empty() ? std::string("f") : built_->registry.kinds.front().set; }

    backend::Device* dev_;
    const model::ModuleRegistry* modules_;
    std::array<bool, 3> periodic_;
    std::vector<std::byte> mirror_;
    std::uint64_t empty_ = 0;
    std::unique_ptr<BuiltModel> built_;
    std::unique_ptr<Driver> drv_;
    std::unique_ptr<FieldAccess> access_;
    std::unique_ptr<ParticleOps> ops_;
};

}

std::unique_ptr<Engine> make_single_engine(backend::Device& dev, const model::ModuleRegistry& modules, model::ModelConfig cfg, DriverOptions opt) {
    return std::make_unique<SingleEngine>(dev, modules, std::move(cfg), opt);
}

}
