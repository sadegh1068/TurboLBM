#include <algorithm>
#include <exception>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

#include "base/error.hpp"
#include "domain/partition.hpp"
#include "sim/api/engine.hpp"
#include "sim/api/particle_ops.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/fields.hpp"
#include "sim/io/checkpoint/partition.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim::api {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

std::string tuple_text(const std::array<std::uint32_t, 3>& c) { return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")"; }

std::string g6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

bool is_name(const model::FieldSpec& f) { return f.name == "celltype" || f.kind == model::FieldKind::scalar || f.kind == model::FieldKind::vector; }

std::uint32_t word_at(const std::vector<std::byte>& ct, std::size_t w, std::uint64_t n) {
    std::uint32_t v = 0;
    std::memcpy(&v, ct.data() + n * w, w);
    return v;
}

class GroupEngine final : public Engine {
public:
    GroupEngine(std::span<backend::Device* const> devices, const model::ModuleRegistry& modules, BlockGroupConfig cfg) : health_interval_(cfg.driver.health_interval), health_velocity_(cfg.driver.health_velocity), policy_(cfg.driver.read_policy) {
        global_ = cfg.partition.global;
        devices_.assign(devices.begin(), devices.end());
        modules_ = &modules;
        group_ = std::make_unique<BlockGroup>(devices, modules, std::move(cfg));
        const BuiltModel& b0 = group_->model(0);
        config_ = b0.config;
        config_.block = model::BlockGeometry{global_, {false, false, false}, 0};
        for (std::size_t d = 0; d < devices.size(); ++d) {
            DeviceUse u{devices[d]->info(), {}};
            for (const domain::Block& blk : group_->partition().blocks())
                if (blk.device == d) u.blocks.push_back(blk.index);
            if (!u.blocks.empty()) uses_.push_back(std::move(u));
        }
        health_ = std::find(config_.modules.begin(), config_.modules.end(), "observe.health") != config_.modules.end();
        const Schedule sched = make_schedule(program_graph(modules, b0.config), ScheduleOptions{});
        for (const StepClass& c : sched.steps) {
            std::string* slot = nullptr;
            if (c.flavour == model::Flavour::writing) slot = c.halo ? &cls_halo_ : &cls_writing_;
            else if (c.flavour == model::Flavour::lean && !c.halo) slot = &cls_lean_;
            if (slot != nullptr && slot->empty()) *slot = c.name;
        }
        for (const model::SetKinds& k : b0.registry.kinds) {
            set_ = k.set;
            break;
        }
        if (set_.empty()) set_ = "f";
    }

    void upload_initial(std::string_view field, std::span<const std::byte> global) override {
        const model::FieldSpec* f = reg().fields.find(field);
        if (f == nullptr) fail("ARCH-25: unknown field '" + std::string(field) + "'");
        const std::size_t cells = static_cast<std::size_t>(global_[0]) * global_[1] * global_[2];
        if (global.size() != f->components * cells * model::elem_bytes(f->elem)) fail("ARCH-25: initial array of '" + std::string(field) + "' has the wrong size");
        group_->write_field(field, global);
    }
    void set_fs_user_types() override { group_->set_fs_user_types(); }
    void setup() override {
        group_->setup();
        consumers_.reset();
        health_fail_.reset();
    }
    void finish() override {
        for (std::size_t b = 0; b < group_->size(); ++b) (void)group_->driver(b).finish();
    }
    std::uint64_t step() const override { return group_->step(); }
    std::uint64_t known_step() const override { return group_->known_step(); }
    bool started() const override { return group_->driver(0).started(); }

    void run(std::uint64_t n) override {
        if (!started()) fail("ARCH-25: run before setup");
        const std::uint64_t t_end = step() + n;
        while (step() < t_end) {
            const std::uint64_t t = step();
            std::span<const std::size_t> due = consumers_.due(t);
            {
                std::vector<std::size_t> up;
                bool stale = false;
                for (const std::size_t id : due)
                    if (consumers_.at(id).bring_up) {
                        up.push_back(id);
                        stale = stale || !all_valid(id, t);
                    }
                if (!up.empty()) {
                    if (stale) group_->run_record("moments");
                    serve_all(up, t, false);
                    due = consumers_.due(t);
                }
            }
            if (serve_all(due, t, true)) due = consumers_.due(t);
            const std::vector<std::size_t> served(due.begin(), due.end());
            std::string cls = !cls_lean_.empty() ? cls_lean_ : cls_writing_;
            std::uint64_t k = 1;
            if (!due.empty()) {
                bool halo = false;
                for (const std::size_t id : due) halo = halo || consumers_.at(id).halo;
                cls = halo ? cls_halo_ : cls_writing_;
            } else {
                const std::uint64_t limit = std::min(t_end, next_health(t));
                while (t + k < limit && consumers_.due(t + k).empty()) ++k;
            }
            if (cls.empty()) throw Error(ErrorKind::Configuration, "ARCH-19: the schedule has no step class for step " + std::to_string(t) + (due.empty() ? " (lean or writing)" : " (writing or writing+halo)"));
            group_->run(k, cls);
            if (!served.empty()) serve_all(served, t, false);
            if (health_ && health_interval_ != 0 && step() % health_interval_ == 0) check_health_now();
        }
        const std::span<const std::size_t> end_due = consumers_.due(step());
        if (!end_due.empty()) {
            const std::vector<std::size_t> ids(end_due.begin(), end_due.end());
            bool stale = false;
            for (const std::size_t id : ids) stale = stale || !all_valid(id, step());
            if (stale) group_->run_record("moments");
            serve_all(ids, step(), false);
        }
    }

    HostArray host(std::string_view field) override {
        const model::FieldSpec& f = spec(field);
        if (f.persistence == model::Persistence::derived) {
            const std::optional<std::uint64_t> vt = group_->driver(0).valid_time(field);
            if (!vt || *vt != step()) {
                if (policy_ == ReadPolicy::strict)
                    throw Error(ErrorKind::InvalidArgument, "ARCH-9: strict read of '" + std::string(field) + "': valid_time is " + (vt ? std::to_string(*vt) : std::string("never written")) + ", the step is " + std::to_string(step()));
                group_->run_record("moments");
                const std::optional<std::uint64_t> now = group_->driver(0).valid_time(field);
                if (!now || *now != step()) fail("ARCH-9: the moments sequence does not write derived field '" + std::string(field) + "'");
            }
        }
        HostArray h;
        h.field = f.name;
        h.elem = f.elem;
        h.shape = global_;
        h.components = f.components;
        h.step = step();
        if (f.persistence == model::Persistence::derived) h.valid_time = group_->driver(0).valid_time(field);
        h.bytes = group_->read_field(field);
        return h;
    }

    void upload(std::string_view field, const HostArray& base, const HostArray& edited) override {
        const model::FieldSpec& f = spec(field);
        const bool finalised = started();
        if (finalised && f.name == "celltype") fail("IO-6: cell types cannot change after finalisation here");
        if (base.step != step()) fail("ARCH-25: base array of '" + f.name + "' was read at step " + std::to_string(base.step) + ", the driver is at step " + std::to_string(step()));
        const std::size_t w = model::elem_bytes(f.elem);
        const std::size_t cells = static_cast<std::size_t>(global_[0]) * global_[1] * global_[2];
        for (const HostArray* a : {&base, &edited})
            if (a->shape != global_ || a->elem != f.elem || a->components != f.components || a->bytes.size() != f.components * cells * w)
                fail("ARCH-25: array of '" + f.name + "' does not match the field (shape, element, components or size)");
        const std::vector<std::byte> dev = group_->read_field(field);
        if (dev.size() != base.bytes.size() || std::memcmp(dev.data(), base.bytes.data(), dev.size()) != 0) fail("ARCH-25: base array of '" + f.name + "' no longer matches the device");

        if (finalised)
            for (const FrameworkWrite& wr : framework_writes(group_->model(0).active, f.name)) {
                std::vector<std::uint64_t> listed = group_->user_list_cells(wr.list);
                if (listed.empty()) listed = rule_list_cells(group_->model(0).active, group_->model(0).registry.celltypes, wr.list, group_->read_field("celltype"));
                for (const std::uint64_t n : listed) {
                    if (n >= cells) continue;
                    bool differs = false;
                    for (std::uint32_t c = 0; c < f.components && !differs; ++c) differs = std::memcmp(&base.bytes[(c * cells + n) * w], &edited.bytes[(c * cells + n) * w], w) != 0;
                    if (differs)
                        fail(framework_edit_message(wr, f.name, tuple_text({static_cast<std::uint32_t>(n % global_[0]), static_cast<std::uint32_t>((n / global_[0]) % global_[1]),
                                                                           static_cast<std::uint32_t>(n / (static_cast<std::size_t>(global_[0]) * global_[1]))})));
                }
            }

        const bool input_cells = finalised && f.persistence == model::Persistence::derived;
        bool input_changed = false;
        if (input_cells) {
            const BuiltModel& b0 = group_->model(0);
            const std::vector<std::byte> ct = group_->read_field("celltype");
            const std::size_t ctw = model::elem_bytes(b0.registry.celltypes.elem());
            const model::SetKinds* sk = nullptr;
            for (const model::SetKinds& s : b0.registry.kinds)
                if (sk == nullptr && b0.active.provides("velocity:" + s.set)) sk = &s;
            if (sk == nullptr && !b0.registry.kinds.empty()) sk = &b0.registry.kinds.front();
            const model::BitGroup* kg = b0.registry.celltypes.find("kind");
            std::uint32_t eq_code = 0;
            bool has_eq = false;
            if (sk != nullptr && kg != nullptr && writes_prescribed(b0.active, sk->set) && std::find(kg->values.begin(), kg->values.end(), "equilibrium") != kg->values.end()) {
                eq_code = kg->code("equilibrium");
                has_eq = true;
            }
            const auto is_input = [&](std::uint64_t n) {
                if (sk == nullptr) return false;
                const std::uint32_t word = word_at(ct, ctw, n);
                if (!model::is_updated(*sk, b0.registry.celltypes, word)) return true;
                return has_eq && (word & kg->mask()) == eq_code;
            };
            for (std::size_t n = 0; n < cells; ++n) {
                bool differs = false;
                for (std::uint32_t c = 0; c < f.components && !differs; ++c) differs = std::memcmp(&base.bytes[(c * cells + n) * w], &edited.bytes[(c * cells + n) * w], w) != 0;
                if (!differs) continue;
                if (!is_input(n)) {
                    const std::array<std::uint32_t, 3> cell{static_cast<std::uint32_t>(n % global_[0]), static_cast<std::uint32_t>((n / global_[0]) % global_[1]), static_cast<std::uint32_t>(n / (static_cast<std::size_t>(global_[0]) * global_[1]))};
                    fail("ARCH-25: field '" + f.name + "' is an output at cell " + tuple_text(cell) + "; only cells where it is an input (wall, moving wall, pressure, equilibrium) may be edited");
                }
                input_changed = true;
            }
        }
        group_->write_field(field, edited.bytes);
        if (input_changed) group_->invalidate_derived();
    }

    std::size_t add_consumer(Consumer c) override {
        if (c.on_frame && !c.bring_up) fail("IO-14: consumer '" + c.name + "' has on_frame without bring_up, the hook would never be called");
        if (c.bring_up && c.halo) fail("IO-14: consumer '" + c.name + "' has bring_up and halo, a frame reads no derived halo");
        if (c.bring_up && c.on_sample) fail("IO-14: consumer '" + c.name + "' has bring_up and on_sample, a consumer is served in one way (and a group has no Driver for a callback)");
        if (c.on_sample) fail("IO-14: consumer '" + c.name + "' has a callback, which takes the Driver of one block; on a block group give the consumer without a callback and read the fields with host()");
        for (const std::string& f : c.fields) {
            const model::FieldSpec* s = reg().fields.find(f);
            if (s == nullptr || s->persistence != model::Persistence::derived) fail("IO-14: consumer '" + c.name + "' reads '" + f + "', which is not a derived output field");
        }
        if (c.halo && cls_halo_.empty()) fail("IO-14: consumer '" + c.name + "' reads halos, the schedule has no writing+halo class (ARCH-19)");
        const std::vector<std::string> fields = c.fields;
        const std::size_t id = consumers_.add(std::move(c));
        consumer_fields_.push_back(fields);
        return id;
    }
    void remove_consumer(std::size_t id) override { consumers_.remove(id); }

    ForceResult force(const ForceBody& b) override {
        const ForceBody bodies[1] = {b};
        return group_->forces(set_, bodies).at(0);
    }
    std::size_t add_force_series(ForceSeries s) override {
        s.set = set_;
        return group_->add_force_series(std::move(s));
    }
    std::vector<ForceResult> take_force_series(std::size_t id) override { return group_->take_force_series(id); }

    void require_healthy() override {
        if (health_) check_health_now();
    }
    std::optional<HealthReport> health_failure() const override { return health_fail_; }
    void set_parameter(std::string_view name, std::vector<double> v) override {
        std::vector<std::optional<Reassembly>> prepared;
        for (std::size_t b = 0; b < group_->size(); ++b) prepared.push_back(group_->driver(b).prepare_parameter(name, group_->block_parameter(b, name, v)));
        for (std::size_t b = 0; b < group_->size(); ++b) group_->driver(b).set_parameter(name, group_->block_parameter(b, name, v), std::move(prepared[b]));
        config_.params = group_->model(0).config.params;
    }

    void set_parameter_table(std::string_view name, ParamTable table) override {
        for (std::size_t b = 0; b < group_->size(); ++b) group_->driver(b).set_parameter(name, table);
    }
    void set_sparse_list(std::string_view field, std::vector<std::uint64_t> global_cells, std::vector<std::byte> payload) override { group_->set_sparse_list(field, std::move(global_cells), std::move(payload)); }
    std::vector<std::uint64_t> user_list_cells(std::string_view field) const override { return group_->user_list_cells(field); }
    std::vector<std::byte> sparse_payload(std::string_view field) override {
        if (group_->size() != 1) throw Error(ErrorKind::Configuration, "sparse_payload: more than one block");
        return group_->driver(0).sparse_payload(field);
    }
    void move_body(std::uint32_t body, std::span<const std::uint64_t> global_cells, std::span<const std::uint32_t> words) override { group_->move_body(body, global_cells, words); }
    struct Prepared final : PreparedEngineMove {
        PreparedGroupMove move;
    };
    std::unique_ptr<PreparedEngineMove> prepare_move(std::uint32_t body, std::span<const std::uint64_t> global_cells, std::span<const std::uint32_t> words) override {
        auto p = std::make_unique<Prepared>();
        p->move = group_->prepare_move(body, global_cells, words);
        return p;
    }
    void commit_move(std::unique_ptr<PreparedEngineMove> prepared) override { group_->move_body(std::move(static_cast<Prepared&>(*prepared).move)); }
    void set_force_point(std::size_t series, std::size_t body, const std::array<double, 3>& R) override { group_->set_force_series_point(series, body, R); }
    void sample_frame() override { group_->sample_frame_series(); }
    std::uint64_t empty_activation_count() const override { return group_->empty_activation_count(); }

    std::vector<RawState> raw_states() override { return group_->raw_states(); }
    void restore(std::span<const RawState> s) override {
        group_->restore(s);
        consumers_.reset();
        health_fail_.reset();
    }
    std::vector<RawState> repartition(const ckpt::Loaded& loaded) override {
        std::vector<const model::FieldRegistry*> regs;
        for (std::size_t b = 0; b < group_->size(); ++b) regs.push_back(&group_->model(b).registry.fields);
        return ckpt::repartition(loaded, group_->partition(), std::span<const model::FieldRegistry* const>(regs.data(), regs.size()), modules_);
    }
    std::vector<ckpt::BlockPlace> partition() const override {
        std::vector<ckpt::BlockPlace> v;
        for (const domain::Block& b : group_->partition().blocks()) {
            ckpt::BlockPlace p;
            p.index = b.index;
            p.owned = b.owned;
            p.offset = b.origin;
            p.split = b.split;
            p.halo = b.split[0] || b.split[1] || b.split[2] ? b.halo : 0;
            v.push_back(p);
        }
        return v;
    }
    std::vector<Warning> warnings() const override {
        std::vector<Warning> out;
        for (std::size_t b = 0; b < group_->size(); ++b)
            for (const Warning& w : group_->driver(b).warning_records()) {
                const bool known = std::any_of(out.begin(), out.end(), [&](const Warning& o) { return o.requirement == w.requirement && o.subject == w.subject; });
                if (!known) out.push_back(w);
            }
        return out;
    }
    std::string describe() const override {
        std::string text = group_->describe();
        std::string up;
        for (std::size_t id = 0; id < consumer_fields_.size(); ++id) {
            try {
                const Consumer& c = consumers_.at(id);
                if (c.bring_up) up += (up.empty() ? "" : ",") + c.name;
            } catch (const Error&) {
            }
        }
        if (!up.empty()) text += "bring-up: moments-only before the frame when a field is stale (consumers " + up + ")\n";
        return text;
    }
    const model::FieldRegistry& registry() const override { return reg().fields; }
    const model::CelltypeLayout& celltypes() const override { return reg().celltypes; }
    const model::ModelConfig& config() const override { return config_; }
    std::string storage_line() const override { return group_->model(0).storage.line(); }
    std::vector<DeviceUse> device_infos() const override { return uses_; }
    bool bring_current(std::string_view field) override {
        const model::FieldSpec& f = spec(field);
        if (f.persistence != model::Persistence::derived) return false;
        const std::optional<std::uint64_t> vt = group_->driver(0).valid_time(field);
        if (!vt || *vt != step()) {
            if (policy_ == ReadPolicy::strict)
                throw Error(ErrorKind::InvalidArgument, "ARCH-9: strict read of '" + std::string(field) + "': valid_time is " + (vt ? std::to_string(*vt) : std::string("never written")) + ", the step is " + std::to_string(step()));
            group_->run_record("moments");
            const std::optional<std::uint64_t> now = group_->driver(0).valid_time(field);
            if (!now || *now != step()) fail("ARCH-9: the moments sequence does not write derived field '" + std::string(field) + "'");
        }
        return true;
    }
    FsMassSums fs_mass_total() override { return group_->fs_mass_total(); }
    FsCurvatureSums fs_curvature(float kappa_t) override { return group_->fs_curvature(kappa_t); }
    std::size_t block_count() const override { return group_->size(); }
    render::BlockInputs render_block(std::size_t b, const std::vector<std::string>& fields) override {
        if (b >= group_->size()) throw Error(ErrorKind::InvalidArgument, "GFX-1: block " + std::to_string(b) + " of " + std::to_string(group_->size()) + " blocks");
        const domain::Block& blk = group_->partition().blocks()[b];
        const BuiltModel& m = group_->model(b);
        Driver* d = &group_->driver(b);
        render::BlockInputs in;
        in.device = devices_.at(blk.device);
        in.queue = &d->queue();
        in.buffer = render::restricted_lookup([d](std::string_view name) -> backend::Buffer& { return d->buffer(name); }, m.registry.fields, fields);
        in.registry = &m.registry;
        in.config = &m.config;
        in.geometry = m.registry.fields.block();
        in.offset = blk.origin;
        in.global = group_->partition().spec().global;
        if (has_particles()) {
            in.particles = [d]() -> backend::Buffer& { return d->particle_set().render_view().arrays; };
            in.particles_owned = [d] { return d->particle_set().render_view().owned_bound; };
        }
        in.periodic = group_->partition().spec().periodic;
        return in;
    }

    bool has_particles() const override {
        for (const model::FieldSpec& f : reg().fields.fields())
            if (f.kind == model::FieldKind::lagrangian) return true;
        return false;
    }
    std::vector<std::uint64_t> particle_create(std::vector<lagrangian::ParticleRecord> records) override { return ops().create(std::move(records)); }
    lagrangian::ParticleImage particle_image() override { return ops().image(); }
    void particle_set_force(std::span<const std::uint64_t> ids, std::span<const std::array<float, 3>> forces) override { ops().set_force(ids, forces); }
    std::size_t particle_sampler_open(std::uint32_t slots, lagrangian::SampleSpec spec) override { return ops().sampler_open(slots, spec); }
    void particle_sample(std::size_t sampler, std::uint64_t step) override { ops().sample(sampler, step); }
    std::uint32_t particle_pending(std::size_t sampler) const override { return const_cast<GroupEngine*>(this)->ops().pending(sampler); }
    std::vector<lagrangian::SampledStep> particle_sample_flush(std::size_t sampler) override { return ops().flush(sampler); }
    std::uint32_t particle_capacity() const override { return const_cast<GroupEngine*>(this)->ops().capacity(); }

private:
    ParticleOps& ops() {
        if (!has_particles()) fail("IO-29: the model has no particle set (declare Particles)");
        if (!ops_) {
            std::vector<lagrangian::ParticleSet*> sets;
            for (std::size_t b = 0; b < group_->size(); ++b) sets.push_back(&group_->driver(b).particle_set());
            BlockGroup* g = group_.get();
            ops_ = std::make_unique<ParticleOps>(std::move(sets), [g](const std::array<std::int32_t, 3>& index) {
                const domain::PartitionSpec& ps = g->partition().spec();
                std::array<std::uint32_t, 3> key{};
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t L = ps.global[a], i = index[a];
                    key[a] = static_cast<std::uint32_t>(ps.periodic[a] ? ((i % L) + L) % L : std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1));
                }
                return static_cast<std::size_t>(g->partition().owner(key));
            });
        }
        return *ops_;
    }
    const model::ModelRegistry& reg() const { return group_->model(0).registry; }

    const model::FieldSpec& spec(std::string_view field) const {
        const model::FieldSpec* f = reg().fields.find(field);
        if (f == nullptr) fail("ARCH-25: unknown field '" + std::string(field) + "'");
        if (!is_name(*f)) fail("ARCH-25: field '" + std::string(field) + "' is a population or sparse field and has no host array");
        return *f;
    }

    std::uint64_t next_health(std::uint64_t t) const {
        if (!health_ || health_interval_ == 0) return ~std::uint64_t{0};
        return (t / health_interval_ + 1) * health_interval_;
    }

    bool all_valid(std::size_t id, std::uint64_t t) const {
        for (const std::string& f : consumer_fields_[id]) {
            const std::optional<std::uint64_t> vt = group_->driver(0).valid_time(f);
            if (!vt || *vt != t) return false;
        }
        return true;
    }

    bool serve_all(std::span<const std::size_t> ids, std::uint64_t t, bool only_valid) {
        bool any = false;
        std::exception_ptr first;
        for (const std::size_t id : ids) {
            if (only_valid && !all_valid(id, t)) continue;
            const Consumer& c = consumers_.at(id);
            try {
                if (c.on_frame) c.on_frame(t);
            } catch (...) {
                if (!first) first = std::current_exception();
            }
            consumers_.served(id, t);
            any = true;
        }
        if (first) std::rethrow_exception(first);
        return any;
    }

    void check_health_now() {
        const std::vector<HealthReport> reports = group_->check_health();
        const std::vector<domain::Block> blocks(group_->partition().blocks().begin(), group_->partition().blocks().end());
        HealthReport sum;
        sum.step = step();
        std::uint32_t block_invalid = 0, block_fast = 0;
        std::array<std::uint32_t, 3> g_invalid{}, g_fast{};
        std::uint64_t lin_invalid = ~std::uint64_t{0}, lin_fast = ~std::uint64_t{0}, lin_thermal = ~std::uint64_t{0};
        std::uint32_t block_thermal = 0;
        std::array<std::uint32_t, 3> g_thermal{};
        const auto lin = [&](const std::array<std::uint32_t, 3>& c) { return c[0] + static_cast<std::uint64_t>(global_[0]) * (c[1] + static_cast<std::uint64_t>(global_[1]) * c[2]); };
        const auto to_global = [&](std::size_t b, const std::array<std::uint32_t, 3>& c) { return std::array<std::uint32_t, 3>{blocks[b].origin[0] + c[0], blocks[b].origin[1] + c[1], blocks[b].origin[2] + c[2]}; };
        for (std::size_t b = 0; b < reports.size(); ++b) {
            const HealthReport& r = reports[b];
            sum.invalid += r.invalid;
            sum.fast += r.fast;
            sum.max_speed = std::max(sum.max_speed, r.max_speed);
            if (r.first_invalid && r.first_invalid_thermal) {
                const std::array<std::uint32_t, 3> c = to_global(b, *r.first_invalid);
                if (lin(c) < lin_thermal) {
                    lin_thermal = lin(c);
                    g_thermal = c;
                    block_thermal = static_cast<std::uint32_t>(b);
                }
            }
            if (r.first_invalid) {
                const std::array<std::uint32_t, 3> c = to_global(b, *r.first_invalid);
                if (lin(c) < lin_invalid) {
                    lin_invalid = lin(c);
                    g_invalid = c;
                    block_invalid = static_cast<std::uint32_t>(b);
                }
            }
            if (r.first_fast) {
                const std::array<std::uint32_t, 3> c = to_global(b, *r.first_fast);
                if (lin(c) < lin_fast) {
                    lin_fast = lin(c);
                    g_fast = c;
                    block_fast = static_cast<std::uint32_t>(b);
                }
            }
        }
        if (lin_invalid != ~std::uint64_t{0}) sum.first_invalid = g_invalid;
        if (lin_fast != ~std::uint64_t{0}) sum.first_fast = g_fast;
        sum.block = sum.invalid > 0 && sum.first_invalid ? block_invalid : block_fast;
        if (sum.ok()) return;
        if (lin_thermal != ~std::uint64_t{0}) {
            sum.first_invalid = g_thermal;
            sum.first_invalid_thermal = true;
            sum.block = block_thermal;
            health_fail_ = sum;
            throw Error(ErrorKind::Numerical, "ARCH-30: numerical failure at step " + std::to_string(sum.step) + ", block " + std::to_string(sum.block) + ", cell " + tuple_text(g_thermal) +
                                                  ": non-finite thermal population (EXT-21: moving adiabatic rule with a >= 1/2, or another non-finite value)");
        }
        health_fail_ = sum;
        std::string text = "[ARCH-30] health check at step " + std::to_string(sum.step) + " failed on block " + std::to_string(sum.block) + ": ";
        if (sum.invalid > 0)
            text += std::to_string(sum.invalid) + " cell(s) with a population out of range or a density not above 0, first at " + tuple_text(*sum.first_invalid) +
                    (std::any_of(config_.modules.begin(), config_.modules.end(), [](const std::string& m) { return m.rfind("phasefield.", 0) == 0; })
                         ? " (PF-14: a phase-field cell with rho(phi) <= 0 or a non-finite phi counts here)"
                         : "");
        if (sum.fast > 0)
            text += std::string(sum.invalid > 0 ? "; " : "") + std::to_string(sum.fast) + " cell(s) with |u| > " + g6(health_velocity_) + ", first at " + tuple_text(*sum.first_fast);
        text += "; max |u| " + g6(sum.max_speed) + "; the driver is at step " + std::to_string(step());
        throw Error(ErrorKind::Numerical, text);
    }

    std::unique_ptr<BlockGroup> group_;
    std::array<std::uint32_t, 3> global_{};
    std::vector<backend::Device*> devices_;
    const model::ModuleRegistry* modules_ = nullptr;
    model::ModelConfig config_;
    std::vector<DeviceUse> uses_;
    std::string set_, cls_lean_, cls_writing_, cls_halo_;
    bool health_ = false;
    std::uint32_t health_interval_ = 0;
    double health_velocity_ = 0.0;
    ReadPolicy policy_ = ReadPolicy::automatic;
    std::optional<HealthReport> health_fail_;
    ConsumerTable consumers_;
    std::vector<std::vector<std::string>> consumer_fields_;
    std::unique_ptr<ParticleOps> ops_;
};

std::vector<std::uint32_t> equal_cuts(std::uint32_t n, std::uint32_t b) {
    std::vector<std::uint32_t> cuts;
    std::uint64_t at = 0;
    for (std::uint32_t i = 0; i + 1 < b; ++i) {
        at += n / b + (i < n % b ? 1u : 0u);
        cuts.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(at, ~std::uint32_t{0})));
    }
    return cuts;
}

}

std::unique_ptr<Engine> make_group_engine(std::span<backend::Device* const> devices, const model::ModuleRegistry& modules, BlockGroupConfig cfg) {
    return std::make_unique<GroupEngine>(devices, modules, std::move(cfg));
}

std::unique_ptr<Engine> make_engine(const std::array<std::uint32_t, 3>& blocks, const std::array<bool, 3>& periodic, std::span<backend::Device* const> devices, const model::ModuleRegistry& modules, model::ModelConfig cfg,
                                    DriverOptions opt) {
    if (devices.empty()) throw Error(ErrorKind::InvalidArgument, "DEV-1: an engine needs at least one device");
    if (opt.periodic && *opt.periodic != periodic) throw Error(ErrorKind::InvalidArgument, "DEV-1: DriverOptions::periodic differs from the periodic flags of the call; one of them must be left unset or both must be equal");
    if (blocks == std::array<std::uint32_t, 3>{1, 1, 1}) {
        if (!opt.periodic) opt.periodic = periodic;
        return make_single_engine(*devices[0], modules, std::move(cfg), opt);
    }
    for (const std::uint32_t b : blocks)
        if (b == 0) throw Error(ErrorKind::InvalidArgument, "DEV-1: Options::blocks needs at least one block per axis");
    BlockGroupConfig g;
    g.partition.global = cfg.block.owned;
    for (std::size_t a = 0; a < 3; ++a) g.partition.cuts[a] = equal_cuts(g.partition.global[a], blocks[a]);
    g.partition.periodic = periodic;
    g.partition.devices = static_cast<std::uint32_t>(devices.size());
    const std::size_t nb = static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2];
    if (devices.size() > 1)
        for (std::size_t b = 0; b < nb; ++b) g.partition.device_of_block.push_back(static_cast<std::uint32_t>(b % devices.size()));
    g.model = std::move(cfg);
    g.driver = opt;
    return make_group_engine(devices, modules, std::move(g));
}

}
