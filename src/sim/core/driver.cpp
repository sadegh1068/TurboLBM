#include "sim/core/driver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/bricks.hpp"
#include "model/assembler/cell_rows.hpp"
#include "model/assembler/classes.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/tile_links.hpp"
#include "model/gen_particles/particle_step.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/program/health.hpp"
#include "model/program/host_finalise.hpp"
#include "model/program/reduce.hpp"
#include "model/registry/sparse.hpp"
#include "sim/core/driver_diag.hpp"
#include "sim/core/fs_setup.hpp"
#include "sim/lagrangian/particle_runtime.hpp"
#include "sim/scheduler/describe.hpp"

namespace turbolbm::sim {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kZeroChunk = 16ull << 20;
constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct ParityArg {
    std::string name;
    std::uint8_t add = 0;
};

struct Resolved {
    backend::Kernel* kernel = nullptr;
    backend::Launch launch;
    std::vector<ParityArg> parity;
    std::vector<std::string> step;
    std::vector<std::size_t> valid;
    std::vector<std::string> field_writes;
    std::string list_field;
    bool prepares = false;
    bool rows = false;   // the kernel reads the list of rows
    bool writes_force_spread = false;   // and is not the spreading of the particle forces
    std::vector<std::size_t> invalidates;
    const ScheduledPass* exchange = nullptr;
    lagrangian::LagPass lag = lagrangian::LagPass::none;
};

struct ParamBinding {
    backend::Kernel* kernel = nullptr;
    std::string arg;
    ArgType type = ArgType::f32;
    std::uint32_t component = 0;
    std::uint32_t last = 0;
    bool known = false;
};

struct ParamState {
    std::string name, module;
    const model::ParamDecl* decl = nullptr;
    bool folded = false;
    std::vector<double> constant;
    std::optional<ParamTable> table;
    bool pending = true;
    std::vector<ParamBinding> bindings;
    std::unique_ptr<backend::Buffer> buffer;
};

struct SparseState {
    std::unique_ptr<backend::Buffer> payload, list, keys, values;
    std::uint64_t entries = 0, payload_bytes = 0;
    std::uint32_t bits = 0;
};

struct ActBuffers {
    std::unique_ptr<backend::Buffer> cell, val;
    std::uint64_t capacity = 0;
};

struct CallbackScope {
    bool& flag;
    explicit CallbackScope(bool& f) : flag(f) { flag = true; }
    ~CallbackScope() { flag = false; }
};

bool is_numerical(const std::exception& e) {
    const Error* err = dynamic_cast<const Error*>(&e);
    return err != nullptr && err->kind() == ErrorKind::Numerical;
}

}

ForceResult decode_force(const std::uint64_t* w, std::uint64_t step, const std::array<double, 3>& R, int s_t) {
    ForceResult res;
    res.step = step;
    res.links = w[2 * 12];
    res.s_force = 60;
    res.s_torque = s_t;
    for (std::size_t a = 0; a < 3; ++a) res.R[a] = static_cast<float>(R[a]);
    res.point = R;
    for (std::size_t c = 0; c < 12; ++c) res.raw[c] = Fixed128::from_limbs(w[2 * c], w[2 * c + 1]);
    for (std::size_t a = 0; a < 3; ++a) {
        Fixed128 f = res.raw[a];
        f += res.raw[6 + a];
        Fixed128 t = res.raw[3 + a];
        t += res.raw[9 + a];
        res.force[a] = f.to_double(60);
        res.torque[a] = t.to_double(res.s_torque);
        res.force_rel[a] = res.raw[a].to_double(60);
        res.torque_rel[a] = res.raw[3 + a].to_double(res.s_torque);
    }
    return res;
}

struct Driver::Impl {
    backend::Device& dev;
    BuiltModel& built;
    Schedule sched;
    DriverOptions opts;
    std::vector<SetParity> initial_sets;
    std::shared_ptr<backend::Queue> queue;
    std::map<std::string, std::unique_ptr<backend::Buffer>, std::less<>> buffers;
    std::map<std::string, SparseState, std::less<>> sparse;
    std::vector<Warning> records;
    bool fs_user_types = false;
    std::vector<model::HostWarning> external_host_warnings;
    double u_max = 0.0;
    double patch_speed = 0.0;
    std::set<std::string> prepared;
    std::map<std::string, std::unique_ptr<backend::Buffer>, std::less<>> views;
    std::unique_ptr<backend::Buffer> celltype_next;
    std::map<std::string, ActBuffers, std::less<>> act;
    std::unique_ptr<backend::Buffer> red_part, red_res;
    std::unique_ptr<backend::Buffer> fw_part, fw_params;
    std::vector<std::uint32_t> fw_params_words;
    std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<std::byte>>, std::less<>> user_lists;
    std::array<std::uint32_t, 3> force_extent{0, 0, 0};
    std::map<std::uint32_t, std::array<double, 3>> centroids;
    std::vector<Resolved> setup_passes;
    std::vector<std::vector<Resolved>> step_passes;
    std::vector<Resolved> moments_passes;
    std::size_t idx_lean = npos, idx_writing = npos, idx_halo = npos;
    std::vector<ParamState> params;
    std::vector<std::string> derived;
    std::vector<std::optional<std::uint64_t>> valid;
    ConsumerTable consumers;
    std::vector<std::vector<std::size_t>> consumer_slots;
    bool in_callback = false;
    bool cells_due = false;
    std::uint64_t callback_time = 0;
    std::uint64_t step = 0;
    std::uint64_t ended = 0;   // steps whose work the device has surely finished: `step` runs ahead of it
    bool stale_celltype = false;
    bool started = false;
    bool caller_flushes = false;
    std::unique_ptr<backend::Buffer> tile_links;
    std::unique_ptr<backend::Buffer> cell_rows;
    bool rows_all = true, rows_now_all = true;   // the list names every cell; the flag kRowsAll as the device has it now
    bool plain_order = false;
    bool all_fluid = false;
    std::optional<std::uint64_t> step_items;
    std::uint64_t step_skip = 0;
    std::optional<std::uint64_t> cell_limit;
    std::uint64_t steps_window = 0, writing_window = 0, moments_window = 0;
    double host_window = 0.0;
    double wait_window = 0.0;
    std::deque<std::pair<std::uint64_t, backend::Event>> kept;
    std::string failure;
    Clock::time_point window_start;
    struct PendingCheck { std::uint64_t step; std::uint32_t slot; backend::Event event; };
    static constexpr std::uint32_t kHealthRing = 64;
    std::string health_kernel;
    std::string health_set_name;
    std::string health_scalar_kernel;
    std::string health_scalar_set;
    std::unique_ptr<backend::Buffer> hc_part, hc_res;
    std::array<std::uint64_t, (kHealthRing + 1) * model::kHealthComponents> health_host{};
    std::deque<PendingCheck> health_pending;
    std::uint64_t health_launched = 0;
    std::optional<HealthReport> health_fail;
    struct FsPlan { std::uint32_t body = 0, mask = 0, value = 0; std::array<double, 3> R{}; int s_t = 0; };
    struct SeriesState {
        ForceSeries cfg;
        std::string invalid;
        std::vector<FsPlan> plans;
        std::unique_ptr<backend::Buffer> ring;
        std::vector<std::uint64_t> pending;
        std::vector<std::vector<FsPlan>> pending_plans;
        std::unique_ptr<backend::Buffer> params;
        std::vector<std::uint32_t> params_words;
        void clear_pending() {
            pending.clear();
            pending_plans.clear();
        }
        std::vector<ForceResult> done;
    };
    std::map<std::size_t, SeriesState> series;
    std::size_t next_series = 0;
    std::uint64_t series_handled = 0;
    bool body_deferral();
    bool seg_open = false;
    std::string seg_record;
    std::size_t seg_class = npos, seg_pos = 0;
    std::optional<backend::Event> seg_event;

    std::shared_ptr<void> moving;
    std::unique_ptr<backend::Buffer> hc_lag;
    std::array<std::uint32_t, (kHealthRing + 1) * 4> lag_host{};
    std::unique_ptr<lagrangian::ParticleRuntime> lag;
    void create_particles();
    std::array<bool, 3> body_periodic();
    void ensure_ct_mirror();
    void bump_body_generation();
    void drop_ct_mirror();
    void check_body_ids(std::span<const std::byte> payload) const;
    void launch_body_velocity(std::uint64_t t);
    void setup_prologue(bool& enqueued);
    std::size_t setup_moments_start() const {
        for (std::size_t i = 0; i < setup_passes.size(); ++i)
            if (setup_passes[i].kernel != nullptr && std::any_of(moments_passes.begin(), moments_passes.end(), [&](const Resolved& q) { return q.kernel == setup_passes[i].kernel; })) return i;
        return npos;
    }
    bool any_split() const {
        const std::array<bool, 3>& split = built.registry.fields.block().split;
        return split[0] || split[1] || split[2];
    }
    void check_not_segmented(const char* what) const {
        if (opts.segments && any_split())
            throw Error(ErrorKind::Configuration, std::string("ARCH-20: ") + what + " on a split block of a block group: the group runs the exchange points (next_segment)");
    }

    Impl(backend::Device& d, BuiltModel& b, Schedule s, DriverOptions o) : dev(d), built(b), sched(std::move(s)), opts(o), initial_sets(sched.sets) {}

    void check_failure() const {
        if (!failure.empty()) throw Error(ErrorKind::InvalidArgument, "driver is unusable after an earlier failure: " + failure);
    }
    void check_cells_due() const {
        if (cells_due) throw Error(ErrorKind::Internal, "cells of this grid hold old values after a run of several levels");
    }
    void check_usable() const {
        check_failure();
        check_cells_due();
    }

    void wait_all() {
        queue->finish();
        ended = step;
    }

    void check_outside_callback(const char* what, const char* req = "IO-14") const {
        if (in_callback) throw Error(ErrorKind::InvalidArgument, std::string(req) + ": " + what + " is not allowed inside on_sample");
    }

    // For everything on the host that finds cells by their place in the memory.
    void check_order(const char* what) const {
        if (plain_order) throw Error(ErrorKind::Internal, std::string(what) + " on a block of bricks that is in the plain order for a while");
    }

    backend::Buffer& field_buffer(std::string_view name) {
        const auto it = buffers.find(name);
        if (it == buffers.end()) throw Error(ErrorKind::InvalidArgument, "driver: unknown field '" + std::string(name) + "'");
        return *it->second;
    }

    bool is_sparse(std::string_view name) const {
        const model::FieldSpec* f = built.registry.fields.find(name);
        return f != nullptr && f->kind == model::FieldKind::sparse;
    }

    backend::Buffer& io_buffer(std::string_view name, std::uint64_t& bytes) {
        if (is_sparse(name)) {
            const auto it = sparse.find(name);
            if (it == sparse.end()) throw Error(ErrorKind::InvalidArgument, "driver: sparse field '" + std::string(name) + "' is not built before setup()");
            bytes = it->second.payload_bytes;
            return *it->second.payload;
        }
        backend::Buffer& b = field_buffer(name);
        bytes = b.size();
        return b;
    }

    std::vector<std::byte> read_buffer(backend::Buffer& b, std::uint64_t bytes) {
        std::vector<std::byte> out(static_cast<std::size_t>(bytes));
        if (bytes != 0) {
            backend::Event e = queue->read(b, 0, bytes, out.data());
            e.wait();
        }
        return out;
    }

    const model::KernelInfo* find_info(std::string_view name) const {
        for (const model::KernelInfo& k : built.source.kernels)
            if (k.name == name) return &k;
        return nullptr;
    }

    std::uint8_t phase_of(const std::string& set) const {
        for (const SetParity& s : sched.sets)
            if (s.set == set) return static_cast<std::uint8_t>(s.phase & 1u);
        return 0;
    }

    std::size_t derived_slot(std::string_view name) const {
        const auto it = std::find(derived.begin(), derived.end(), name);
        return it == derived.end() ? npos : static_cast<std::size_t>(it - derived.begin());
    }

    backend::Buffer& view_buffer(std::string_view set, std::string_view prefix, const model::KernelInfo*& info, std::uint64_t& bytes) {
        const std::string what(prefix.substr(0, prefix.size() - 1));
        info = nullptr;
        for (const model::KernelInfo& k : built.source.kernels)
            if (k.role == model::KernelRole::view && k.name == std::string(prefix) + std::string(set)) info = &k;
        const model::FieldSpec* pop = built.registry.fields.find(set);
        if (info == nullptr || pop == nullptr)
            throw Error(ErrorKind::InvalidArgument, what + ": the program has no view kernel for set '" + std::string(set) + "'");
        const model::KernelArg* oarg = nullptr;
        for (const model::KernelArg& a : info->args)
            if (a.src.kind == model::ArgSource::Kind::output) oarg = &a;
        if (oarg == nullptr) throw Error(ErrorKind::InvalidArgument, what + ": kernel '" + info->name + "' has no output argument");
        bytes = 4ull * pop->components * built.registry.fields.block().cells_padded();
        auto it = views.find(oarg->name);
        if (it == views.end()) {
            const std::uint64_t max_alloc = dev.info().max_alloc;
            if (max_alloc != 0 && bytes > max_alloc)
                throw Error(ErrorKind::Configuration, what + ": the view buffer of set '" + std::string(set) + "' needs " + std::to_string(bytes) +
                                                          " bytes, the largest allocation of the device is " + std::to_string(max_alloc));
            backend::BufferDesc d;
            d.bytes = bytes;
            it = views.emplace(oarg->name, dev.allocate(d)).first;
        }
        for (const char* name : {"view_incoming_", "view_outgoing_", "write_incoming_"}) {
            const std::string kn = name + std::string(set);
            if (find_info(kn) != nullptr) built.program->kernel(kn).set(oarg->name, *it->second);
        }
        return *it->second;
    }

    void launch_view(const model::KernelInfo& info, std::string_view set) {
        Resolved r = resolve(ScheduledPass{"view", info.name, "cells", {}, {}});
        for (ParityArg& pa : r.parity) pa.add = phase_of(std::string(set));
        (void)enqueue(r, step);
    }
    void begin_run() {
        check_usable();
        check_outside_callback("run");
        check_not_segmented("run()");
        check_lists_current();
        check_series_valid();
        sync_particle_periodic();
    }
    std::vector<float> read_view(std::string_view set, std::string_view prefix) {
        check_usable();
        check_lists_current();
        check_sample_valid(set);
        const model::KernelInfo* info = nullptr;
        std::uint64_t bytes = 0;
        backend::Buffer& buf = view_buffer(set, prefix, info, bytes);
        launch_view(*info, set);
        queue->finish();
        std::vector<float> v(static_cast<std::size_t>(bytes / 4));
        backend::Event e = queue->read(buf, 0, bytes, v.data());
        e.wait();
        return v;
    }

    std::vector<std::string> reduction_names() const {
        std::vector<std::string> v;
        for (const model::KernelInfo& k : built.source.kernels)
            if (k.role == model::KernelRole::view && (k.name.rfind("sum_incoming_", 0) == 0 || k.name.rfind("force_", 0) == 0 || k.name.rfind("fwall_", 0) == 0 || k.name == "exact_combine")) v.push_back(k.name);
        return v;
    }
    std::uint64_t reduction_components() const {
        std::uint64_t n = model::kSumComponents;
        for (const model::KernelInfo& k : built.source.kernels) {
            if (k.role == model::KernelRole::view && k.name.rfind("force_", 0) == 0) return model::kForceComponents;
            if (k.role == model::KernelRole::view && k.name == "fs_mass_total") n = std::max<std::uint64_t>(n, model::kFsMassComponents);
        }
        return n;
    }
    std::uint64_t owned_cells() const {
        const model::BlockGeometry& b = built.registry.fields.block();
        return static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    }

    void ensure_reduction_buffers(std::uint64_t groups, std::uint64_t slots) {
        const std::uint64_t part_bytes = groups * reduction_components() * 16;
        const std::uint64_t max_alloc = dev.info().max_alloc;
        if (!red_part) {
            if (max_alloc != 0 && part_bytes > max_alloc)
                throw Error(ErrorKind::Configuration, "ARCH-33: partial sums need " + std::to_string(part_bytes) + " bytes, the largest allocation of the device is " + std::to_string(max_alloc) +
                                                          "; use a larger reduce_work_group");
            backend::BufferDesc d;
            d.bytes = part_bytes;
            red_part = dev.allocate(d);
        }
        const std::uint64_t res_bytes = slots * reduction_components() * 16;
        if (!red_res || red_res->size() < res_bytes) {
            backend::BufferDesc r;
            r.bytes = res_bytes;
            red_res = dev.allocate(r);
        }
    }
    std::uint32_t check_reduce_wg() const {
        const std::uint32_t L = opts.reduce_work_group;
        if (L == 0 || L > 256 || (L & (L - 1)) != 0)
            throw Error(ErrorKind::InvalidArgument, "ARCH-33: reduce_work_group " + std::to_string(L) + " is not a power of two between 1 and 256");
        return L;
    }
    Resolved resolve_reduction(const std::string& name, std::uint64_t groups, const std::string& set = {}) {
        Resolved r = resolve(ScheduledPass{"view", name, "cells", {}, {}});
        if (!set.empty())
            for (ParityArg& pa : r.parity) pa.add = phase_of(set);
        r.launch = reduce_launch(groups, opts.reduce_work_group);
        return r;
    }
    void launch_combine(backend::Kernel& combine, std::uint32_t slot) {
        combine.set("red_slot", slot);
        (void)queue->launch(combine, reduce_launch(1, opts.reduce_work_group));
    }
    void read_results(void* out, std::uint64_t bytes) {
        queue->finish();
        backend::Event e = queue->read(*red_res, 0, bytes, out);
        e.wait();
    }

    std::map<std::uint32_t, std::array<double, 3>> centroids_of(const std::vector<model::SparseList>& lists) const {
        std::map<std::uint32_t, std::array<double, 3>> out;
        const auto it = std::find_if(lists.begin(), lists.end(), [](const model::SparseList& l) { return l.field == "body_id"; });
        if (it == lists.end()) return out;
        const model::BlockGeometry& b = built.registry.fields.block();
        const std::array<std::uint32_t, 3> pad = b.pad();
        std::map<std::uint32_t, std::pair<std::array<std::int64_t, 3>, std::int64_t>> sums;
        for (std::size_t e = 0; e < it->cells.size() && (e + 1) * 4 <= it->payload.size(); ++e) {
            std::uint32_t id = 0;
            std::memcpy(&id, it->payload.data() + e * 4, 4);
            const std::array<std::uint32_t, 3> xyz = b.coords(it->cells[e]);
            auto& acc = sums[id];
            for (std::size_t a = 0; a < 3; ++a) acc.first[a] += static_cast<std::int64_t>(xyz[a]) - static_cast<std::int64_t>(pad[a]);
            ++acc.second;
        }
        for (const auto& [id, acc] : sums)
            out[id] = {static_cast<double>(acc.first[0]) / static_cast<double>(acc.second), static_cast<double>(acc.first[1]) / static_cast<double>(acc.second),
                             static_cast<double>(acc.first[2]) / static_cast<double>(acc.second)};
        return out;
    }
    void update_centroids(const std::vector<model::SparseList>& lists) { centroids = centroids_of(lists); }

    int set_dim(std::string_view set) const {
        for (const model::Module* mod : built.active.modules)
            for (const model::SetDecl& sd : mod->sets)
                if (sd.name == set) return turbolbm::lattice(sd.lattice).dim;
        return 0;
    }

    std::vector<model::UserList> user_list_inputs() const {
        std::vector<model::UserList> v;
        for (const auto& [field, l] : user_lists) v.push_back(model::UserList{field, l.first, l.second});
        return v;
    }

    void re_resolve() {
        setup_passes = resolve_all(sched.setup);
        for (std::size_t i = 0; i < sched.steps.size(); ++i) step_passes[i] = resolve_all(sched.steps[i].passes);
        moments_passes = resolve_all(sched.moments);
    }

    std::vector<std::pair<const model::FieldSpec*, std::uint64_t>> raw_fields(const std::vector<model::SparseList>* lists = nullptr) const {
        std::vector<std::pair<const model::FieldSpec*, std::uint64_t>> v;
        for (const model::FieldSpec& f : built.registry.fields.fields()) {
            if (f.persistence == model::Persistence::scratch) continue;
            if (f.kind == model::FieldKind::lagrangian) continue;
            if (f.kind == model::FieldKind::sparse) {
                if (f.persistence != model::Persistence::checkpointed) throw Error(ErrorKind::Configuration, "IO-19: raw state of sparse field '" + f.name + "' that is not checkpointed");
                std::uint64_t bytes = 0;
                if (lists != nullptr) {
                    const auto it = std::find_if(lists->begin(), lists->end(), [&](const model::SparseList& l) { return l.field == f.name; });
                    if (it == lists->end()) throw Error(ErrorKind::InvalidArgument, "IO-20: restore: no rebuilt list for sparse field '" + f.name + "'");
                    bytes = it->payload.size();
                } else {
                    const auto it = sparse.find(f.name);
                    if (it == sparse.end()) throw Error(ErrorKind::InvalidArgument, "IO-19: sparse field '" + f.name + "' is not built before setup() or restore()");
                    bytes = it->second.payload_bytes;
                }
                v.emplace_back(&f, bytes);
                continue;
            }
            v.emplace_back(&f, built.registry.fields.buffer_bytes(f.name) * f.copies);
        }
        return v;
    }

    bool lists_depend_on_celltype() const {
        for (const model::FieldSpec& f : built.registry.fields.fields())
            if (f.kind == model::FieldKind::sparse) return true;
        for (const model::Module* m : built.active.modules)
            for (const model::BitGroupDecl& g : m->celltypes)
                if (g.rule) return true;
        return false;
    }

    void check_lists_current() const {
        if (stale_celltype) throw Error(ErrorKind::InvalidArgument, "[ARCH-47] cell types written after setup(); call setup() again (a restore also rebuilds the lists)");
    }

    bool has_sparse_state() const {
        for (const model::FieldSpec& f : built.registry.fields.fields())
            if (f.kind == model::FieldKind::sparse && f.persistence != model::Persistence::scratch) return true;
        return false;
    }

    void build_params() {
        for (const model::Module* mod : built.active.modules)
            for (const model::ParamDecl& d : mod->params) {
                ParamState p;
                p.name = d.name;
                p.module = mod->name;
                p.decl = &d;
                const auto it = built.config.params.find(d.name);
                if (it != built.config.params.end()) {
                    p.folded = it->second.fold;
                    p.constant = it->second.v;
                }
                if (p.constant.empty()) p.constant = d.def;
                params.push_back(std::move(p));
            }
    }

    ParamState* find_param(std::string_view name) {
        for (ParamState& p : params)
            if (p.name == name) return &p;
        return nullptr;
    }

    void check_shear_rate() const {
        const ParamState* first = nullptr;
        for (const ParamState& p : params) {
            if (!p.decl->shear_rate) continue;
            if (first != nullptr)
                throw Error(ErrorKind::Configuration, "ARCH-29: more than one shear-rate parameter: '" + first->module + "." + first->name + "', '" + p.module + "." + p.name + "'");
            first = &p;
        }
    }

    const ParamState* shear_param() const {
        for (const ParamState& p : params)
            if (p.decl->shear_rate) return &p;
        return nullptr;
    }

    /* p, v: the value v in place of that of parameter p */
    std::optional<Warning> odd_rate_warning(double u, std::uint64_t t, const ParamState* p = nullptr, const std::vector<double>* v = nullptr) const {
        if (!opts.refined_root) return std::nullopt;
        u = std::max(u, patch_speed);
        const auto value = [&](const ParamState* q) { return q == nullptr ? std::vector<double>{} : q == p ? *v : q->table ? evaluate(*q->table, t) : q->constant; };
        const ParamState* magic = nullptr;
        for (const ParamState& q : params)
            if (q.name == "trt_lambda") magic = &q;
        const std::vector<double> lambda = value(magic), omega = value(shear_param());
        if (!lambda.empty() && !omega.empty()) return refined_trt_warning(lambda[0], (1.0 / omega[0] - 0.5) / 3.0, u);
        if (opts.mrt_trt) return refined_trt_warning(opts.mrt_trt->lambda, opts.mrt_trt->nu, u);
        return std::nullopt;
    }

    std::vector<Warning> setup_stability_warnings(double u, std::uint64_t t) const {
        std::vector<Warning> out;
        if (const ParamState* s = shear_param()) {
            const std::vector<double> v = s->table ? evaluate(*s->table, t) : s->constant;
            if (!v.empty())
                for (Warning& w : core29_warnings(static_cast<float>(v[0]), u)) out.push_back(std::move(w));
        }
        if (std::optional<Warning> w = odd_rate_warning(u, t)) out.push_back(std::move(*w));
        for (const ParamState& p : params) {
            if (!p.decl->warn_range) continue;
            const std::vector<double> v = p.table ? evaluate(*p.table, t) : p.constant;
            if (v.empty()) continue;
            if (std::optional<Warning> w = warn_range_warning(*p.decl, p.module, v[0])) out.push_back(std::move(*w));
        }
        return out;
    }

    std::vector<Warning> value_warnings(const ParamState& p, const std::vector<double>& v, std::uint64_t t, std::optional<double> point) const {
        std::vector<Warning> out;
        if (p.decl->warn_range && !v.empty())
            if (std::optional<Warning> w = warn_range_warning(*p.decl, p.module, v[0], point)) out.push_back(std::move(*w));
        if (p.decl->shear_rate && !v.empty())
            for (Warning& w : core29_warnings(static_cast<float>(v[0]), u_max)) out.push_back(std::move(w));
        if ((p.decl->shear_rate || p.name == "trt_lambda") && !v.empty())
            if (std::optional<Warning> w = odd_rate_warning(u_max, t, &p, &v)) out.push_back(std::move(*w));
        if (p.decl->force && p.decl->type == model::ParamType::vec3) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (const ParamState& q : params) {
                if (!q.decl->force || q.decl->type != model::ParamType::vec3) continue;
                const std::vector<double> x = &q == &p ? v : (q.table ? evaluate(*q.table, t) : q.constant);
                for (std::size_t a = 0; a < 3; ++a) sum[a] = sum[a] + static_cast<float>(x.at(a));
            }
            if (std::optional<Warning> w = core11_parameter_warning({sum[0], sum[1], sum[2]}, p.name, t)) out.push_back(std::move(*w));
        }
        for (Warning& w : out) w.step = step;
        return out;
    }

    static void add_new(std::vector<Warning>& out, std::vector<Warning> fresh, const std::vector<Warning>& known) {
        for (Warning& w : fresh) {
            const auto same = [&](const Warning& r) { return r.requirement == w.requirement && r.subject == w.subject; };
            if (std::none_of(known.begin(), known.end(), same) && std::none_of(out.begin(), out.end(), same)) out.push_back(std::move(w));
        }
    }

    std::vector<Warning> host_records(const std::vector<model::HostWarning>& host, double u, std::uint64_t at) const {
        std::vector<Warning> found;
        for (const model::HostWarning& w : host) found.push_back(Warning{w.requirement, w.subject.empty() ? w.text : w.subject, w.text, at});
        for (Warning& w : setup_stability_warnings(u, at)) {
            w.step = at;
            found.push_back(std::move(w));
        }
        std::vector<Warning> out;
        add_new(out, std::move(found), {});
        return out;
    }

    void note_warnings(std::vector<Warning> fresh) {
        if (opts.checks == CheckPolicy::strict && !fresh.empty()) throw Error(ErrorKind::Configuration, fresh.front().text);
        for (Warning& w : fresh) records.push_back(std::move(w));
    }

    void validate() {
        using K = model::ArgSource::Kind;
        for (const model::KernelInfo& info : built.source.kernels)
            for (const model::KernelArg& a : info.args) {
                if (a.src.kind == K::parity && a.type != ArgType::u32)
                    throw Error(ErrorKind::InvalidArgument, "kernel '" + info.name + "': parity argument '" + a.name + "' is not u32");
                if (a.src.kind == K::step && a.type != ArgType::u64)
                    throw Error(ErrorKind::InvalidArgument, "kernel '" + info.name + "': step argument '" + a.name + "' is not u64");
                if (a.src.kind != K::param && a.src.kind != K::param_array) continue;
                ParamState* p = find_param(a.src.name);
                if (p == nullptr)
                    throw Error(ErrorKind::Configuration, "kernel '" + info.name + "': argument '" + a.name + "' takes parameter '" + a.src.name + "', which no enabled module declares");
                if (a.src.kind == K::param_array) {
                    if (p->constant.size() != p->decl->len)
                        throw Error(ErrorKind::Configuration, "array parameter '" + p->name + "' of module '" + p->module + "' needs " + std::to_string(p->decl->len) +
                                                                  " value(s), has " + std::to_string(p->constant.size()));
                    continue;
                }
                if (p->constant.empty()) throw Error(ErrorKind::Configuration, "parameter '" + a.src.name + "' has neither a configured value nor a default");
                if (a.src.component >= p->constant.size())
                    throw Error(ErrorKind::Configuration, "parameter '" + a.src.name + "' has " + std::to_string(p->constant.size()) + " component(s), kernel argument '" + a.name +
                                                              "' needs component " + std::to_string(a.src.component));
                ParamBinding b;
                b.kernel = &built.program->kernel(info.name);
                b.arg = a.name;
                b.type = a.type;
                b.component = a.src.component;
                p->bindings.push_back(std::move(b));
            }
    }

    bool two_d_lattice() const {
        for (const model::Module* mod : built.active.modules)
            if (!mod->sets.empty()) return turbolbm::lattice(mod->sets.front().lattice).dim == 2;
        return false;
    }

    bool moments_read(std::string_view field) const {
        for (const ScheduledPass& p : sched.moments) {
            const model::KernelInfo* info = find_info(p.kernel);
            if (info == nullptr) continue;
            for (const model::KernelArg& a : info->args)
                if (a.src.kind == model::ArgSource::Kind::field && a.src.name == field) return true;
        }
        return false;
    }

    void invalidate_current() {
        for (std::optional<std::uint64_t>& v : valid)
            if (v && *v == step) v.reset();
    }

    ParamState& settable_param(std::string_view name) {
        ParamState* p = find_param(name);
        if (p == nullptr) throw Error(ErrorKind::InvalidArgument, "set_parameter: no enabled module declares a parameter '" + std::string(name) + "'");
        if (p->folded && p->decl->type != model::ParamType::f32_array)
            throw Error(ErrorKind::Configuration, "set_parameter: parameter '" + p->name + "' of module '" + p->module + "' is folded into the kernel text and cannot change");
        for (const model::Module* mod : built.active.modules)
            for (const model::SetDecl& sd : mod->sets)
                if (const auto* ref = std::get_if<std::string>(&sd.reference); ref != nullptr && mod->name == p->module && ref->substr(2) == p->name)
                    throw Error(ErrorKind::Configuration, "set_parameter: parameter '" + p->name + "' of module '" + p->module + "' is the shifting reference of population set '" + sd.name +
                                                              "', a finalisation constant (EXT-36, IO-29): the stored shifted populations would be reinterpreted");
        return *p;
    }

    void push(ParamState& p, const std::vector<double>& v) {
        for (ParamBinding& b : p.bindings) {
            const double x = v[b.component];
            std::uint32_t bits = 0;
            if (b.type == ArgType::i32) {
                const std::int32_t i = static_cast<std::int32_t>(x);
                std::memcpy(&bits, &i, sizeof bits);
                if (b.known && bits == b.last) continue;
                b.kernel->set(b.arg, i);
            } else {
                const float f = static_cast<float>(x);
                std::memcpy(&bits, &f, sizeof bits);
                if (b.known && bits == b.last) continue;
                b.kernel->set(b.arg, f);
            }
            b.last = bits;
            b.known = true;
        }
        if (p.buffer) {
            std::vector<float> f(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) f[i] = static_cast<float>(v[i]);
            (void)queue->write(*p.buffer, 0, 4ull * f.size(), f.data());
        }
    }

    void apply_params(std::uint64_t t) {
        for (ParamState& p : params) {
            if ((p.bindings.empty() && !p.buffer) || (!p.table && !p.pending)) continue;
            push(p, p.table ? evaluate(*p.table, t) : p.constant);
            p.pending = false;
        }
    }

    void allocate_buffers() {
        std::uint64_t biggest = 0;
        for (const model::FieldSpec& f : built.registry.fields.fields())
            if (f.kind != model::FieldKind::sparse) biggest = std::max(biggest, built.registry.fields.buffer_bytes(f.name) * f.copies);
        const std::vector<std::byte> zeros(static_cast<std::size_t>(std::min(biggest, kZeroChunk)), std::byte{0});
        for (const model::FieldSpec& f : built.registry.fields.fields()) {
            if (f.kind == model::FieldKind::sparse) continue;
            const std::uint64_t bytes = built.registry.fields.buffer_bytes(f.name) * f.copies;
            backend::BufferDesc d;
            d.bytes = bytes;
            std::unique_ptr<backend::Buffer> b = dev.allocate(d);
            for (std::uint64_t off = 0; off < bytes; off += zeros.size())
                (void)queue->write(*b, off, std::min<std::uint64_t>(zeros.size(), bytes - off), zeros.data());
            buffers[f.name] = std::move(b);
        }
    }

    // A change of several buffers that stops half-way leaves a state that no step may use.
    template <class F>
    void all_or_fail(const F& change) {
        try {
            change();
        } catch (const std::exception& e) {
            failure = e.what();
            throw;
        }
    }

    void put_cell_rows(const std::vector<std::uint32_t>& words) {
        const std::uint64_t bytes = 4ull * words.size();
        if (!cell_rows || cell_rows->size() < bytes) {
            backend::BufferDesc d;
            d.bytes = cell_rows ? std::max(bytes, cell_rows->size() + cell_rows->size() / 2) : bytes;
            d.device_read_only = true;
            if (cell_rows) queue->finish();
            cell_rows = dev.allocate(d);
            for (const model::KernelInfo& info : built.source.kernels)
                for (const model::KernelArg& a : info.args)
                    if (a.src.kind == model::ArgSource::Kind::cell_rows) built.program->kernel(info.name).set(a.name, *cell_rows);
        }
        (void)queue->write(*cell_rows, 0, bytes, words.data());
        all_fluid = words[model::kRowsFluid] != 0;
        rows_all = rows_now_all = words[model::kRowsAll] != 0;
        plain_order = words[model::kRowsPlain] != 0;
    }
    void rows_for(bool whole) {
        static constexpr std::uint32_t kFlag[2] = {0u, 1u};
        if (!cell_rows || rows_all || rows_now_all == whole) return;
        (void)queue->write(*cell_rows, std::uint64_t{model::kRowsAll} * 4, 4, &kFlag[whole ? 1 : 0]);
        rows_now_all = whole;
    }

    void make_tile_links() {
        const model::TileTable table = model::tile_table(built.config.block);
        std::vector<std::uint32_t> none(table.entries, model::kNoLink);
        none[table.inner] = 0;
        backend::BufferDesc d;
        d.bytes = 4ull * none.size();
        d.device_read_only = true;
        tile_links = dev.allocate(d);
        (void)queue->write(*tile_links, 0, d.bytes, none.data());
    }

    void bind_all() {
        for (const model::KernelInfo& info : built.source.kernels) {
            backend::Kernel& k = built.program->kernel(info.name);
            for (const model::KernelArg& a : info.args) {
                using K = model::ArgSource::Kind;
                switch (a.src.kind) {
                    case K::population: k.set(a.name, field_buffer(a.src.name)); break;
                    case K::field:
                        if (!is_sparse(a.src.name)) k.set(a.name, field_buffer(a.src.name));
                        break;
                    case K::sparse_key:
                    case K::sparse_value:
                    case K::sparse_bits:
                    case K::sparse_count:
                    case K::sparse_list: break;
                    case K::output: break;
                    case K::param: break;
                    case K::param_array: {
                        ParamState* p = find_param(a.src.name);
                        if (!p->buffer) {
                            backend::BufferDesc d;
                            d.bytes = 4ull * p->decl->len;
                            d.device_read_only = true;
                            p->buffer = dev.allocate(d);
                        }
                        k.set(a.name, *p->buffer);
                        break;
                    }
                    case K::parity:
                    case K::step: break;
                    case K::tile_links:
                        if (!tile_links) make_tile_links();
                        k.set(a.name, *tile_links);
                        break;
                    case K::cell_rows:
                        if (!cell_rows) put_cell_rows(model::cell_rows_table(built.config.block, model::CellRows{{}, 0, 0, true}, opts.work_group).words);
                        k.set(a.name, *cell_rows);
                        break;
                }
            }
        }
    }

    Resolved resolve(const ScheduledPass& p) {
        const model::KernelInfo* info = find_info(p.kernel);
        if (info == nullptr)
            throw Error(ErrorKind::InvalidArgument, "pass '" + p.name + "' names kernel '" + p.kernel + "', which the program does not have");
        Resolved r;
        r.prepares = info->instance == "prepare" && info->role == model::KernelRole::pass;
        for (const model::KernelArg& a : info->args)
            if (a.src.kind == model::ArgSource::Kind::field && a.type == ArgType::buffer) r.field_writes.push_back(a.src.name);
        r.kernel = &built.program->kernel(p.kernel);
        r.launch = model::launch_for(*info, opts.work_group);
        if (p.domain.rfind("entries(", 0) == 0 && p.domain.back() == ')') r.list_field = p.domain.substr(8, p.domain.size() - 9);
        if (lag) r.lag = lagrangian::ParticleRuntime::pass_of(p.kernel);
        r.writes_force_spread = lag && r.lag == lagrangian::LagPass::none && std::find(r.field_writes.begin(), r.field_writes.end(), "force_spread") != r.field_writes.end();
        for (const model::KernelArg& a : info->args) {
            if (a.src.kind == model::ArgSource::Kind::parity) {
                ParityArg pa{a.name, 0};
                if (!p.parity.empty()) {
                    const auto ref = std::find_if(p.parity.begin(), p.parity.end(), [&](const ParityRef& q) { return q.set == a.src.name; });
                    if (ref == p.parity.end())
                        throw Error(ErrorKind::InvalidArgument, "ARCH-22: pass '" + p.name + "': the record has no parity for argument '" + a.name + "' (set '" + a.src.name + "')");
                    pa.add = static_cast<std::uint8_t>((ref->shift + phase_of(a.src.name)) & 1u);
                } else {
                    pa.add = phase_of(a.src.name);
                }
                r.parity.push_back(std::move(pa));
            } else if (a.src.kind == model::ArgSource::Kind::step) {
                r.step.push_back(a.name);
            }
            r.rows = r.rows || a.src.kind == model::ArgSource::Kind::cell_rows;
        }
        for (const ParityArg& pa : r.parity) r.kernel->set(pa.name, std::uint32_t{0});
        for (const std::string& n : r.step) r.kernel->set(n, std::uint64_t{0});
        std::vector<std::string> initialises;
        if (info->role == model::KernelRole::pass)
            for (const model::Module* mod : built.active.modules) {
                std::string prefix = mod->name;
                std::replace(prefix.begin(), prefix.end(), '.', '_');
                for (const model::PassDecl& pd : mod->passes)
                    if ("mp_" + prefix + "_" + pd.name == p.kernel) initialises.insert(initialises.end(), pd.initialises.begin(), pd.initialises.end());
            }
        for (const std::string& w : p.writes) {
            if (std::find(initialises.begin(), initialises.end(), w.substr(0, w.find(':'))) != initialises.end()) continue;
            const std::size_t slot = derived_slot(std::string_view(w).substr(0, w.find(':')));
            std::vector<std::size_t>& to = info->role == model::KernelRole::pass ? r.invalidates : r.valid;
            if (slot != npos && std::find(to.begin(), to.end(), slot) == to.end()) to.push_back(slot);
        }
        return r;
    }

    std::vector<Resolved> resolve_all(const std::vector<ScheduledPass>& passes) {
        const std::array<bool, 3>& split = built.registry.fields.block().split;
        std::vector<Resolved> v;
        for (const ScheduledPass& p : passes) {
            if (p.role == PassRole::exchange) {
                if (p.name == kParticleExchange && !(split[0] || split[1] || split[2])) {
                    Resolved e2;
                    e2.lag = lagrangian::LagPass::exchange;
                    v.push_back(std::move(e2));
                    continue;
                }
                if (split[0] || split[1] || split[2]) {
                    if (!opts.segments)
                        throw Error(ErrorKind::Configuration, "ARCH-20: exchange point '" + p.name + "' on a block split along an axis: several blocks are not supported");
                    Resolved marker;
                    marker.exchange = &p;
                    v.push_back(std::move(marker));
                }
                continue;
            }
            v.push_back(resolve(p));
        }
        return v;
    }

    std::uint64_t limited_cells() const { return cell_limit ? std::min(*cell_limit, owned_cells()) : owned_cells(); }

    backend::Launch limited(backend::Launch l) const {
        if (step_items) {
            l.offset[0] = step_skip;
            l.global[0] = cell_rows ? round_up(*step_items - step_skip, l.local[0]) : std::min(l.global[0], round_up(*step_items, l.local[0]));
            return l;
        }
        const model::BlockGeometry& b = built.registry.fields.block();
        if (l.dims == 1) {
            l.global[0] = std::min(l.global[0], round_up(limited_cells(), l.local[0]));
        } else {
            const std::size_t last = b.owned[2] > 1 ? 2 : 1;
            const std::uint64_t slice = last == 2 ? static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] : b.owned[0];
            l.global[last] = std::min(l.global[last], (limited_cells() + slice - 1) / slice);
        }
        return l;
    }

    // in_step: a pass that a cell limit and step items cut short; inside: a kernel that takes its cells from row_inside (health check).
    backend::Event enqueue(const Resolved& r, std::uint64_t t, bool in_step = false, bool inside = false) {
        if (r.lag == lagrangian::LagPass::exchange) return lag->exchange_single();
        if (plain_order && !r.rows) throw Error(ErrorKind::Internal, "a kernel that knows the cells in bricks only, while the block is stored in the plain order");
        rows_for(!(inside || (in_step && step_items)));
        for (const ParityArg& pa : r.parity) r.kernel->set(pa.name, static_cast<std::uint32_t>((t + pa.add) & 1u));
        for (const std::string& n : r.step) r.kernel->set(n, t);
        backend::Launch launch = r.launch;
        if (!r.list_field.empty()) {
            const auto it = sparse.find(r.list_field);
            if (it == sparse.end()) throw Error(ErrorKind::Internal, "pass over entries(" + r.list_field + "): the list is not built");
            const std::uint64_t entries = std::max<std::uint64_t>(it->second.entries, 1);
            launch.dims = 1;
            launch.global = {(entries + opts.work_group - 1) / opts.work_group * opts.work_group, 1, 1};
            launch.local = {opts.work_group, 1, 1};
        } else if (in_step && (cell_limit || step_items)) {
            launch = limited(launch);
            if (launch.global[0] * launch.global[1] * launch.global[2] == 0) {
                for (const std::size_t slot : r.valid) valid[slot] = t;
                for (const std::size_t slot : r.invalidates) valid[slot] = std::nullopt;
                return {};
            }
        }
        if (r.writes_force_spread) lag->stored_force_written(false);
        backend::Event e = r.lag != lagrangian::LagPass::none ? lag->launch(r.lag, *r.kernel) : queue->launch(*r.kernel, launch);
        for (const std::size_t slot : r.valid) valid[slot] = t;
        for (const std::size_t slot : r.invalidates) valid[slot] = std::nullopt;
        return e;
    }

    bool has_health_kernel() const { return !health_kernel.empty(); }
    std::uint64_t health_groups() const { return (owned_cells() + opts.reduce_work_group - 1) / opts.reduce_work_group; }

    std::uint64_t held_device_bytes() const {
        std::uint64_t total = built.registry.fields.footprint_bytes();
        const auto add = [&](const std::unique_ptr<backend::Buffer>& b) { if (b) total += b->size(); };
        for (const auto& [name, st] : sparse) { add(st.payload); add(st.list); add(st.keys); add(st.values); }
        for (const auto& [name, b] : views) add(b);
        add(celltype_next);
        add(tile_links);
        add(cell_rows);
        for (const auto& [name, a] : act) { add(a.cell); add(a.val); }
        add(red_part);
        add(red_res);
        add(fw_part);
        add(fw_params);
        add(hc_part);
        add(hc_res);
        for (const auto& [id, s] : series) {
            add(s.ring);
            add(s.params);
        }
        return total;
    }

    void allocate_health_buffers() {
        const std::uint64_t part = health_groups() * model::kHealthComponents * 8;
        const std::uint64_t res = static_cast<std::uint64_t>(kHealthRing + 1) * model::kHealthComponents * 8;
        const std::uint64_t max_alloc = dev.info().max_alloc;
        if (max_alloc != 0 && part > max_alloc)
            throw Error(ErrorKind::Configuration, "ARCH-30: health partials need " + std::to_string(part) + " bytes, the device allows " + std::to_string(max_alloc));
        const std::uint64_t need = held_device_bytes() + part + res;
        if (need > dev.info().mem_bytes)
            throw Error(ErrorKind::Configuration, "ARCH-30: the model and the health buffers need " + std::to_string(need) + " bytes, the device has " + std::to_string(dev.info().mem_bytes) + " bytes available");
        backend::BufferDesc d;
        d.bytes = part;
        hc_part = dev.allocate(d);
        backend::BufferDesc r;
        r.bytes = res;
        hc_res = dev.allocate(r);
    }

    backend::Event launch_health(std::uint32_t slot, std::uint64_t t) {
        const std::uint32_t L = opts.reduce_work_group;
        const std::uint64_t groups = (limited_cells() + L - 1) / L;
        if (groups == 0) {
            std::uint64_t* w = health_host.data() + static_cast<std::size_t>(slot) * model::kHealthComponents;
            std::fill(w, w + model::kHealthComponents, std::uint64_t{0});
            w[2] = w[3] = ~std::uint64_t{0};
            return {};
        }
        backend::Kernel& hk = built.program->kernel(health_kernel);
        hk.set("hc_part", *hc_part);
        hk.set("hc_lim2", static_cast<float>(opts.health_velocity * opts.health_velocity));
        Resolved r = resolve(ScheduledPass{"view", health_kernel, "cells", {}, {}});
        for (ParityArg& pa : r.parity) pa.add = phase_of(health_set_name);
        r.launch.dims = 1;
        r.launch.global = {groups * L, 1, 1};
        r.launch.local = {L, 1, 1};
        (void)enqueue(r, t, false, true);
        backend::Kernel& combine = built.program->kernel("health_combine");
        combine.set("hc_part", *hc_part);
        combine.set("hc_res", *hc_res);
        combine.set("hc_groups", groups);
        combine.set("hc_slot", slot);
        backend::Launch cl;
        cl.dims = 1;
        cl.global = {L, 1, 1};
        cl.local = {L, 1, 1};
        (void)queue->launch(combine, cl);
        if (!health_scalar_kernel.empty()) {
            backend::Kernel& hs = built.program->kernel(health_scalar_kernel);
            hs.set("hc_part", *hc_part);
            Resolved rs = resolve(ScheduledPass{"view", health_scalar_kernel, "cells", {}, {}});
            for (ParityArg& pa : rs.parity) pa.add = phase_of(pa.name == "parity_" + health_set_name ? health_set_name : health_scalar_set);
            rs.launch.dims = 1;
            rs.launch.global = {groups * L, 1, 1};
            rs.launch.local = {L, 1, 1};
            (void)enqueue(rs, t, false, true);
            backend::Kernel& merge = built.program->kernel("health_combine_" + health_scalar_set);
            merge.set("hc_part", *hc_part);
            merge.set("hc_res", *hc_res);
            merge.set("hc_groups", groups);
            merge.set("hc_slot", slot);
            (void)queue->launch(merge, cl);
        }
        return queue->read(*hc_res, static_cast<std::uint64_t>(slot) * model::kHealthComponents * 8, model::kHealthComponents * 8,
                           health_host.data() + static_cast<std::size_t>(slot) * model::kHealthComponents);
    }

    HealthReport decode_health(std::uint32_t slot, std::uint64_t t) const {
        const std::uint64_t* w = health_host.data() + static_cast<std::size_t>(slot) * model::kHealthComponents;
        const model::BlockGeometry& b = built.registry.fields.block();
        const auto coords = [&](std::uint64_t i) {
            if (model::has_bricks(b.brick)) return b.coords(i);
            const std::uint64_t nx = b.owned[0], ny = b.owned[1];
            return std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(i % nx), static_cast<std::uint32_t>((i / nx) % ny), static_cast<std::uint32_t>(i / (nx * ny))};
        };
        HealthReport r;
        r.step = t;
        r.block = 0;
        r.invalid = w[0];
        r.fast = w[1];
        if (w[2] != ~std::uint64_t{0}) {
            r.first_invalid = coords(w[2] & ~(std::uint64_t{1} << 63));
            r.first_invalid_thermal = (w[2] >> 63) != 0;
        }
        if (w[3] != ~std::uint64_t{0}) r.first_fast = coords(w[3]);
        r.max_speed = std::sqrt(static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(w[4]))));
        return r;
    }

    bool phase_field() const {
        return std::any_of(built.active.modules.begin(), built.active.modules.end(), [](const model::Module* m) { return m->name.rfind("phasefield.", 0) == 0; });
    }

    [[noreturn]] void fail_health(const HealthReport& r) {
        queue->finish();
        health_pending.clear();
        health_fail = r;
        const auto at = [](const std::array<std::uint32_t, 3>& c) { return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")"; };
        if (r.first_invalid_thermal)
            throw Error(ErrorKind::Numerical, "ARCH-30: numerical failure at step " + std::to_string(r.step) + ", block " + std::to_string(r.block) + ", cell " + at(*r.first_invalid) +
                                                  ": non-finite thermal population (EXT-21: moving adiabatic rule with a >= 1/2, or another non-finite value)");
        std::string text = "[ARCH-30] health check at step " + std::to_string(r.step) + " failed on block 0: ";
        if (r.invalid > 0)
            text += std::to_string(r.invalid) + " cell(s) with a population out of range or a density not above 0, first at " + at(*r.first_invalid) +
                    (phase_field() ? " (PF-14: a phase-field cell with rho(phi) <= 0 or a non-finite phi counts here)" : "");
        if (r.fast > 0)
            text += std::string(r.invalid > 0 ? "; " : "") + std::to_string(r.fast) + " cell(s) with |u| > " + g6(opts.health_velocity) + ", first at " + at(*r.first_fast);
        text += "; max |u| " + g6(r.max_speed) + "; the driver is at step " + std::to_string(step);
        throw Error(ErrorKind::Numerical, text);
    }

    backend::Event launch_particle_health(std::uint32_t slot) {
        lag->copy_health(*hc_lag, static_cast<std::uint64_t>(slot) * lagrangian::ParticleRuntime::health_bytes());
        return queue->read(*hc_lag, static_cast<std::uint64_t>(slot) * lagrangian::ParticleRuntime::health_bytes(), lagrangian::ParticleRuntime::health_bytes(),
                           lag_host.data() + static_cast<std::size_t>(slot) * 4);
    }

    void take_health_front() {
        const PendingCheck p = health_pending.front();
        health_pending.pop_front();
        if (has_health_kernel()) {
            const HealthReport r = decode_health(p.slot, p.step);
            if (!r.ok()) fail_health(r);
        }
        if (lag) {
            const std::uint32_t* h = lag_host.data() + static_cast<std::size_t>(p.slot) * 4;
            if (h[0] != 0u || h[3] != 0u) {
                queue->finish();
                health_pending.clear();
                lag->raise_health(h);
            }
        }
    }

    void poll_particles() {
        if (lag) lag->check_health();
    }

    void drain_particle_checks(double& waited) {
        if (!lag || health_pending.empty()) return;
        const Clock::time_point w0 = Clock::now();
        while (!health_pending.empty()) {
            health_pending.front().event.wait();
            take_health_front();
        }
        waited += seconds(w0, Clock::now());
    }

    void sync_particle_periodic() {
        if (lag) lag->set_periodic(body_periodic());
    }

    void poll_health() {
        while (!health_pending.empty() && health_pending.front().event.done()) take_health_front();
    }

    void health_after_step(double& waited) {
        if ((!has_health_kernel() && !lag) || opts.health_interval == 0 || step % opts.health_interval != 0) return;
        if (health_pending.size() >= kHealthRing) {
            const Clock::time_point w0 = Clock::now();
            health_pending.front().event.wait();
            waited += seconds(w0, Clock::now());
            take_health_front();
        }
        const std::uint32_t slot = static_cast<std::uint32_t>(health_launched % kHealthRing);
        ++health_launched;
        backend::Event e = has_health_kernel() ? launch_health(slot, step) : backend::Event{};
        if (lag) e = launch_particle_health(slot);
        health_pending.push_back(PendingCheck{step, slot, std::move(e)});
        queue->flush();
    }

    void drop_health() {
        for (PendingCheck& p : health_pending) p.event.wait();
        health_pending.clear();
        health_fail.reset();
        health_launched = 0;
        if (lag) lag->clear_health();
    }

    void check_force_set(const std::string& set) const {
        const model::KernelInfo* info = find_info("force_" + set);
        if (info == nullptr || info->role != model::KernelRole::view)
            throw Error(ErrorKind::InvalidArgument, "CORE-23: the program has no force pass for set '" + set + "' (module observe.force)");
    }

    std::vector<FsPlan> make_force_plans(const std::string& set, std::span<const ForceBody> bodies) const {
        const model::BlockGeometry& block = built.registry.fields.block();
        const int dim = set_dim(set);
        const model::BitGroup* user_group = built.registry.celltypes.find("user");
        const bool has_ids = built.registry.fields.find("body_id") != nullptr;
        std::vector<FsPlan> plans;
        for (std::size_t j = 0; j < bodies.size(); ++j) {
            const ForceBody& b = bodies[j];
            const std::string who = "body " + std::to_string(j);
            const bool by_id = b.id >= 1, by_user = b.user >= 1 && b.user <= 3;
            if (by_id == by_user || (b.user != 0 && !by_user))
                throw Error(ErrorKind::InvalidArgument, "CORE-23: " + who + ": exactly one of id >= 1 and user in 1 to 3 is required (id " + std::to_string(b.id) + ", user " + std::to_string(b.user) + ")");
            if (by_id && !has_ids) throw Error(ErrorKind::InvalidArgument, "CORE-23: body id " + std::to_string(b.id) + " needs module observe.body_ids");
            FsPlan p;
            if (b.R) {
                p.R = *b.R;
            } else if (by_user) {
                throw Error(ErrorKind::InvalidArgument, "CORE-24: a body selected by the user group needs R");
            } else if (opts.segments && any_split()) {
                throw Error(ErrorKind::InvalidArgument, "CORE-24: " + who + ": on a block of a group the torque point comes from the group (give R)");
            } else {
                const auto c = centroids.find(b.id);
                if (c == centroids.end()) throw Error(ErrorKind::InvalidArgument, "CORE-24: body " + std::to_string(b.id) + " has no listed cell");
                p.R = c->second;
            }
            for (const double r : p.R)
                if (!std::isfinite(r)) throw Error(ErrorKind::InvalidArgument, "CORE-24: " + who + ": R is not finite");
            if (dim == 2 && p.R[2] != 0.0) throw Error(ErrorKind::InvalidArgument, "CORE-24: " + who + ": R_z must be 0 on a two-dimensional set");
            if (by_id) {
                p.body = b.id;
            } else {
                if (user_group == nullptr) throw Error(ErrorKind::InvalidArgument, "CORE-23: the model has no user group");
                p.mask = user_group->mask();
                p.value = user_group->code("u" + std::to_string(b.user));
            }
            double L = 0.0;
            for (std::size_t a = 0; a < 3; ++a) L = std::max(L, static_cast<double>(force_extent[a] != 0 ? force_extent[a] : block.owned[a]) + 1.0 + std::ceil(std::fabs(p.R[a])));
            p.s_t = exact_scale(8.0 * L);
            plans.push_back(p);
        }
        return plans;
    }

    void refresh_series_plans() {
        for (auto& [id, s] : series) {
            try {
                s.plans = make_force_plans(s.cfg.set, s.cfg.bodies);
                s.invalid.clear();
            } catch (const Error& e) {
                s.invalid = e.what();
            }
            if (s.invalid.empty()) upload_series_params(s);
        }
    }

    void check_series_valid() const {
        for (const auto& [id, s] : series)
            if (!s.invalid.empty()) throw Error(ErrorKind::InvalidArgument, "IO-13: force series " + std::to_string(id) + " no longer validates: " + s.invalid + "; remove it or repair the bodies and call setup() or restore()");
    }

    [[noreturn]] void fail_series(const SeriesState& s, std::uint64_t flagged, std::uint64_t t, std::size_t j) {
        try {
            wait_all();
        } catch (const std::exception&) {
        }
        const std::string text = "ARCH-33: " + std::to_string(flagged) + " contribution(s) of 'force_" + s.cfg.set + "' exceed their bound (2^2 per force component) or are not finite (body " +
                                 std::to_string(j) + ") at step " + std::to_string(t >> opts.level);
        failure = text;
        throw Error(ErrorKind::Numerical, text);
    }

    struct SeriesFlag { std::uint64_t t = 0, count = 0; std::size_t j = 0; };
    std::optional<SeriesFlag> read_series(SeriesState& s, std::vector<std::uint64_t>& raw) {
        raw.clear();
        if (s.pending.empty()) return std::nullopt;
        const std::size_t K = s.plans.size(), n = s.pending.size();
        raw.resize(n * K * 2 * model::kForceComponents);
        backend::Event e = queue->read(*s.ring, 0, raw.size() * sizeof(std::uint64_t), raw.data());
        e.wait();
        ended = std::max(ended, s.pending.back());
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < K; ++j) {
                const std::uint64_t* w = raw.data() + (i * K + j) * 2 * model::kForceComponents;
                if (w[2 * 13] != 0) return SeriesFlag{s.pending[i], w[2 * 13], j};
            }
        return std::nullopt;
    }

    void decode_series(SeriesState& s, const std::vector<std::uint64_t>& raw) {
        const std::size_t K = s.plans.size(), n = s.pending.size();
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < K; ++j)
                s.done.push_back(decode_force(raw.data() + (i * K + j) * 2 * model::kForceComponents, s.pending[i], s.pending_plans[i][j].R, s.pending_plans[i][j].s_t));
        s.clear_pending();
    }

    void drain_series(SeriesState& s) {
        std::vector<std::uint64_t> raw;
        if (const std::optional<SeriesFlag> f = read_series(s, raw)) {
            s.clear_pending();
            fail_series(s, f->count, f->t, f->j);
        }
        decode_series(s, raw);
    }

    void drain_all_series() {
        std::vector<std::vector<std::uint64_t>> raws;
        const SeriesState* first = nullptr;
        SeriesFlag best;
        for (auto& [id, s] : series) {
            raws.emplace_back();
            if (const std::optional<SeriesFlag> f = read_series(s, raws.back()); f && (first == nullptr || f->t < best.t)) {
                first = &s;
                best = *f;
            }
        }
        if (first != nullptr) {
            for (auto& [id, s] : series) s.clear_pending();
            fail_series(*first, best.count, best.t, best.j);
        }
        std::size_t k = 0;
        for (auto& [id, s] : series) decode_series(s, raws[k++]);
    }

    void set_force_origin(backend::Kernel& fk) {
        const bool local = opts.geometry_fault == GeometryFault::block_local_lever;
        static constexpr const char* names[3] = {"fp_ox", "fp_oy", "fp_oz"};
        for (std::size_t a = 0; a < 3; ++a) fk.set(names[a], local ? std::int32_t{0} : opts.origin[a]);
        if (is_sparse("body_cells")) {
            static constexpr const char* gnames[3] = {"fp_gx", "fp_gy", "fp_gz"};
            const std::array<bool, 3> per = body_periodic();
            const model::BlockGeometry& block = built.registry.fields.block();
            for (std::size_t a = 0; a < 3; ++a) fk.set(gnames[a], static_cast<std::int32_t>(per[a] ? (force_extent[a] != 0 ? force_extent[a] : block.owned[a]) : 0u));
        }
    }

    bool use_fwall(const std::string& set) const { return opts.force_pass != ForcePass::full && find_info("fwall_" + set) != nullptr; }
    std::uint64_t fwall_groups() const {
        const std::uint64_t L = opts.reduce_work_group;
        const auto it = sparse.find("force_cells");
        const std::uint64_t entries = it == sparse.end() ? 0 : it->second.entries;
        return std::max<std::uint64_t>(1, (entries + L - 1) / L);
    }
    std::uint64_t fwall_part_bytes(std::uint64_t bodies) const { return fwall_groups() * bodies * model::kForceComponents * 16; }
    void ensure_fwall_part(std::uint64_t bodies) {
        const std::uint64_t bytes = fwall_part_bytes(bodies);
        if (fw_part && fw_part->size() >= bytes) return;
        const std::uint64_t max_alloc = dev.info().max_alloc;
        if (max_alloc != 0 && bytes > max_alloc)
            throw Error(ErrorKind::Configuration, "ARCH-33: the partial sums of fwall need " + std::to_string(bytes) + " bytes, the largest allocation of the device is " + std::to_string(max_alloc) +
                                                      "; use a larger reduce_work_group or fewer bodies per call");
        if (fw_part) queue->finish();
        backend::BufferDesc d;
        d.bytes = bytes;
        fw_part = dev.allocate(d);
    }
    static std::vector<std::uint32_t> fwall_words(const std::vector<FsPlan>& plans) {
        std::vector<std::uint32_t> w;
        w.reserve(plans.size() * 8);
        for (const FsPlan& p : plans) {
            w.push_back(p.body);
            w.push_back(p.mask);
            w.push_back(p.value);
            w.push_back(static_cast<std::uint32_t>(static_cast<std::int32_t>(p.s_t)));
            for (std::size_t a = 0; a < 3; ++a) {
                const float r = static_cast<float>(p.R[a]);
                std::uint32_t bits = 0;
                std::memcpy(&bits, &r, 4);
                w.push_back(bits);
            }
            w.push_back(0u);
        }
        return w;
    }
    void upload_series_params(SeriesState& s) {
        if (!s.params || !use_fwall(s.cfg.set)) return;
        std::vector<std::uint32_t> w = fwall_words(s.plans);
        if (w == s.params_words) return;
        if (w.size() * 4 > s.params->size()) throw Error(ErrorKind::InvalidArgument, "the body records of a force series outgrew their buffer");
        (void)queue->write(*s.params, 0, w.size() * 4, w.data());
        s.params_words = std::move(w);
    }
    void launch_fwall(const std::string& set, backend::Buffer& body_params, std::uint64_t bodies, std::uint32_t slot, backend::Buffer& res) {
        const std::string name = "fwall_" + set;
        const std::uint64_t groups = fwall_groups();
        if (!fw_part || fw_part->size() < fwall_part_bytes(bodies)) throw Error(ErrorKind::InvalidArgument, "the partial buffer of fwall is not allocated for " + std::to_string(bodies) + " bodies");
        backend::Kernel& fk = built.program->kernel(name);
        Resolved r = resolve_reduction(name, groups, set);
        fk.set("red_part", *fw_part);
        set_force_origin(fk);
        fk.set("fp_sf", std::int32_t{60});
        fk.set("fw_bodies", body_params);
        fk.set("fw_nbody", static_cast<std::uint32_t>(bodies));
        (void)enqueue(r, step);
        launch_combine(bind_exact_combine(built.program->kernel("exact_combine"), *fw_part, res, groups, static_cast<std::uint32_t>(bodies * model::kForceComponents)), slot);
    }

    void launch_force_bodies(const std::string& set, const std::vector<FsPlan>& plans, std::uint64_t base, backend::Buffer& res) {
        const std::string name = "force_" + set;
        const std::uint32_t L = opts.reduce_work_group;
        const std::uint64_t groups = (owned_cells() + L - 1) / L;
        backend::Kernel& fk = built.program->kernel(name);
        Resolved r = resolve_reduction(name, groups, set);
        fk.set("red_part", *red_part);
        set_force_origin(fk);
        fk.set("fp_sf", std::int32_t{60});
        backend::Kernel& combine = bind_exact_combine(built.program->kernel("exact_combine"), *red_part, res, groups, model::kForceComponents);
        for (std::size_t j = 0; j < plans.size(); ++j) {
            const FsPlan& p = plans[j];
            fk.set("fp_body", p.body);
            fk.set("fp_mask", p.mask);
            fk.set("fp_value", p.value);
            fk.set("fp_rx", static_cast<float>(p.R[0]));
            fk.set("fp_ry", static_cast<float>(p.R[1]));
            fk.set("fp_rz", static_cast<float>(p.R[2]));
            fk.set("fp_st", static_cast<std::int32_t>(p.s_t));
            (void)enqueue(r, step);
            launch_combine(combine, static_cast<std::uint32_t>(base + j));
        }
    }

    void launch_series_sample(SeriesState& s) {
        if (use_fwall(s.cfg.set)) {
            s.pending_plans.push_back(s.plans);
            launch_fwall(s.cfg.set, *s.params, s.plans.size(), static_cast<std::uint32_t>(s.pending.size()), *s.ring);
            return;
        }
        const std::uint64_t base = static_cast<std::uint64_t>(s.pending.size()) * s.plans.size();
        launch_force_bodies(s.cfg.set, s.plans, base, *s.ring);
        s.pending_plans.push_back(s.plans);
    }

    void series_after_step() {
        if (body_deferral()) return;
        for (auto& [id, s] : series) {
            if (step < s.cfg.start || (step - s.cfg.start) % s.cfg.every != 0) continue;
            launch_series_sample(s);
            s.pending.push_back(step);
            if (s.pending.size() >= s.cfg.flush) drain_series(s);
        }
    }

    void sample_series_due(std::uint64_t t) {
        if (t <= series_handled) return;
        series_handled = t;
        for (auto& [id, s] : series) {
            if (t < s.cfg.start || (t - s.cfg.start) % s.cfg.every != 0) continue;
            launch_series_sample(s);
            s.pending.push_back(t);
            if (!opts.segments && s.pending.size() >= s.cfg.flush) drain_series(s);
        }
    }

    void wait_ahead(std::uint64_t t, double& waited) {
        while (!kept.empty() && kept.front().first + opts.max_ahead <= t) {
            if (!kept.front().second.done()) {
                const Clock::time_point w0 = Clock::now();
                kept.front().second.wait();
                waited += seconds(w0, Clock::now());
            }
            kept.pop_front();
        }
    }

    void launch_class(const std::vector<Resolved>& passes, std::uint64_t t, bool& enqueued) {
        const bool keep = t % std::max<std::uint64_t>(opts.event_stride, 1) == 0;
        apply_params(t);
        launch_body_velocity(t);
        if (body_deferral()) sample_series_due(t);
        for (std::size_t i = 0; i < passes.size(); ++i) {
            enqueued = true;
            for (const std::string& w : passes[i].field_writes) prepared.erase(w);
            backend::Event ev = enqueue(passes[i], t, true);
            if (keep && i + 1 == passes.size()) kept.emplace_back(t, std::move(ev));
        }
    }

    void run_moments(std::uint64_t t) {
        check_lists_current();
        if (moments_passes.empty()) throw Error(ErrorKind::Configuration, "ARCH-19: the schedule has no moments sequence (no moments-only kernel)");
        for (const Resolved& r : moments_passes)
            if (r.exchange != nullptr) throw Error(ErrorKind::Configuration, "ARCH-19: the on-demand moments sequence has an exchange point '" + r.exchange->name + "': not supported on a block of a group");
        bool enqueued = false;
        try {
            apply_params(t);
            if (!seg_open) launch_body_velocity(t);
            for (const Resolved& r : moments_passes) {
                enqueued = true;
                for (const std::string& w : r.field_writes) prepared.erase(w);
                (void)enqueue(r, t, true);
            }
        } catch (const std::exception& e) {
            if (enqueued) failure = e.what();
            throw;
        }
        ++moments_window;
    }

    void check_sample_valid(std::string_view field) const {
        if (!in_callback) return;
        const std::size_t slot = derived_slot(field);
        if (slot == npos) {
            if (step != callback_time)
                throw Error(ErrorKind::InvalidArgument, "IO-14: '" + std::string(field) + "' is not derived and describes time " + std::to_string(step) +
                                                            ", the sample time is " + std::to_string(callback_time));
            return;
        }
        if (!valid[slot] || *valid[slot] != callback_time)
            throw Error(ErrorKind::InvalidArgument, "IO-14: '" + std::string(field) + "' is not valid at the sample time " + std::to_string(callback_time) +
                                                        " (valid_time " + (valid[slot] ? std::to_string(*valid[slot]) : std::string("never written")) +
                                                        "); add it to the fields of the consumer");
    }

    bool all_valid(std::size_t id, std::uint64_t t) const {
        for (const std::size_t slot : consumer_slots[id])
            if (!valid[slot] || *valid[slot] != t) return false;
        return true;
    }

    void check_sparse_fit(const std::vector<model::SparseList>& lists) const {
        const bool index64 = built.registry.fields.block().index64();
        const backend::DeviceInfo& info = dev.info();
        std::uint64_t total = built.registry.fields.footprint_bytes();
        std::string names;
        for (const model::SparseList& l : lists) {
            const model::FieldSpec& f = *built.registry.fields.find(l.field);
            const model::SparseBytes b = model::sparse_bytes(l.cells.size(), f.components, f.elem, index64);
            const std::uint64_t slots = l.table.keys.size();
            const std::pair<const char*, std::uint64_t> parts[] = {
                {"payload", b.payload}, {"list", b.list}, {"table keys", slots * (index64 ? 8u : 4u)}, {"table values", slots * 4u}};
            for (const auto& [what, bytes] : parts)
                if (info.max_alloc != 0 && bytes > info.max_alloc)
                    throw Error(ErrorKind::Configuration, "[MEM-18] sparse field '" + f.name + "' needs a single buffer of " + std::to_string(bytes) + " bytes (" + what +
                                                              "), above the device limit of " + std::to_string(info.max_alloc) + " bytes");
            const auto at_least_4 = [](std::uint64_t v) { return std::max<std::uint64_t>(v, 4); };
            total += at_least_4(b.payload) + at_least_4(b.list) + at_least_4(slots * (index64 ? 8u : 4u)) + at_least_4(slots * 4u);
            names += (names.empty() ? "'" : ", '") + f.name + "'";
        }
        if (total > info.mem_bytes)
            throw Error(ErrorKind::Configuration, "[MEM-18] the model needs " + std::to_string(total) + " bytes with the lists of the sparse fields " + names + ", the device has " +
                                                      std::to_string(info.mem_bytes) + " bytes available");
    }

    // The cells of a list in the order of its entries, by their places in the memory; of a block of bricks always by their places in the bricks.
    std::vector<std::uint64_t> list_cells(const SparseState& s) {
        const model::BlockGeometry& b = built.registry.fields.block();
        std::vector<std::uint64_t> out(static_cast<std::size_t>(s.entries));
        if (out.empty()) return out;
        if (b.index64()) {
            queue->read(*s.list, 0, 8ull * out.size(), out.data()).wait();
        } else {
            std::vector<std::uint32_t> list(out.size());
            queue->read(*s.list, 0, 4ull * list.size(), list.data()).wait();
            std::copy(list.begin(), list.end(), out.begin());
        }
        const std::uint64_t nx = b.owned[0], ny = b.owned[1];
        if (plain_order)
            for (std::uint64_t& c : out) c = b.owned_index(static_cast<std::uint32_t>(c % nx), static_cast<std::uint32_t>(c / nx % ny), static_cast<std::uint32_t>(c / (nx * ny)));
        return out;
    }

    // Writes a list again with its cells (places in the bricks, in the order of the entries) in the present order of the block.
    void put_list(SparseState& s, const std::vector<std::uint64_t>& bricks) {
        if (bricks.empty()) return;
        const model::BlockGeometry& b = built.registry.fields.block();
        const bool index64 = b.index64();
        std::vector<std::uint64_t> cells = bricks;
        if (plain_order)
            for (std::uint64_t& n : cells) {
                const std::array<std::uint32_t, 3> c = b.coords(n);
                n = c[0] + b.owned[0] * (c[1] + std::uint64_t{b.owned[1]} * c[2]);
            }
        std::vector<std::uint32_t> entry(cells.size());
        for (std::size_t e = 0; e < entry.size(); ++e) entry[e] = static_cast<std::uint32_t>(e);
        std::sort(entry.begin(), entry.end(), [&](std::uint32_t x, std::uint32_t y) { return cells[x] < cells[y]; });
        std::vector<std::uint64_t> keys(cells.size());
        for (std::size_t e = 0; e < keys.size(); ++e) keys[e] = cells[entry[e]];
        model::SparseTable table = model::build_sparse_table(keys, index64);
        for (std::size_t i = 0; i < table.keys.size(); ++i)
            if (table.keys[i] != model::sparse_empty_key(index64)) table.values[i] = entry[table.values[i]];
        const auto put = [&](backend::Buffer& to, const std::vector<std::uint64_t>& v) {
            if (index64) {
                (void)queue->write(to, 0, 8ull * v.size(), v.data());
                return;
            }
            std::vector<std::uint32_t> narrow;
            narrow.reserve(v.size());
            for (const std::uint64_t x : v) narrow.push_back(static_cast<std::uint32_t>(x));
            (void)queue->write(to, 0, 4ull * narrow.size(), narrow.data());
        };
        put(*s.list, cells);
        put(*s.keys, table.keys);
        (void)queue->write(*s.values, 0, 4ull * table.values.size(), table.values.data());
    }

    void install_sparse(const std::vector<model::SparseList>& lists, bool partial = false, const std::map<std::uint32_t, std::array<double, 3>>* centroids_in = nullptr) {
        if (!partial) sparse.clear();
        std::map<std::string, SparseState, std::less<>> previous;
        for (const model::SparseList& l : lists) {
            if (partial) {
                const auto old = sparse.find(l.field);
                if (old != sparse.end()) previous.emplace(l.field, std::move(old->second));
            }
            sparse.erase(l.field);
        }
        if (!partial || std::any_of(lists.begin(), lists.end(), [](const model::SparseList& l) { return l.field == "body_id"; })) {
            if (centroids_in != nullptr) centroids = *centroids_in;
            else update_centroids(lists);
        }
        refresh_series_plans();
        const bool index64 = built.registry.fields.block().index64();
        const auto upload = [&](const void* data, std::uint64_t bytes, std::unique_ptr<backend::Buffer>* reuse = nullptr) {
            backend::BufferDesc d;
            d.bytes = std::max<std::uint64_t>(bytes, 4);
            std::unique_ptr<backend::Buffer> b = reuse != nullptr && *reuse && (*reuse)->size() >= d.bytes ? std::move(*reuse) : dev.allocate(d);
            const std::uint32_t zero = 0;
            if (bytes != 0) (void)queue->write(*b, 0, bytes, data);
            else (void)queue->write(*b, 0, 4, &zero);
            return b;
        };
        for (const model::SparseList& l : lists) {
            SparseState s;
            SparseState none;
            SparseState& old = previous.count(l.field) != 0 ? previous.at(l.field) : none;
            s.entries = l.cells.size();
            s.bits = l.table.bits;
            s.payload_bytes = l.payload.size();
            s.payload = upload(l.payload.data(), l.payload.size(), &old.payload);
            if (index64) {
                s.list = upload(l.cells.data(), 8ull * l.cells.size(), &old.list);
                s.keys = upload(l.table.keys.data(), 8ull * l.table.keys.size(), &old.keys);
            } else {
                std::vector<std::uint32_t> list32, keys32;
                list32.reserve(l.cells.size());
                keys32.reserve(l.table.keys.size());
                for (const std::uint64_t c : l.cells) list32.push_back(static_cast<std::uint32_t>(c));
                for (const std::uint64_t k : l.table.keys) keys32.push_back(static_cast<std::uint32_t>(k));
                s.list = upload(list32.data(), 4ull * list32.size(), &old.list);
                s.keys = upload(keys32.data(), 4ull * keys32.size(), &old.keys);
                if (!partial) queue->finish();
            }
            s.values = upload(l.table.values.data(), 4ull * l.table.values.size(), &old.values);
            sparse.emplace(l.field, std::move(s));
        }
        for (const model::KernelInfo& info : built.source.kernels) {
            backend::Kernel& k = built.program->kernel(info.name);
            for (const model::KernelArg& a : info.args) {
                using K = model::ArgSource::Kind;
                if (a.src.kind != K::field && a.src.kind != K::sparse_key && a.src.kind != K::sparse_value && a.src.kind != K::sparse_bits && a.src.kind != K::sparse_count && a.src.kind != K::sparse_list) continue;
                const auto it = sparse.find(a.src.name);
                if (it == sparse.end()) continue;
                SparseState& s = it->second;
                switch (a.src.kind) {
                    case K::field: k.set(a.name, *s.payload); break;
                    case K::sparse_key: k.set(a.name, *s.keys); break;
                    case K::sparse_value: k.set(a.name, *s.values); break;
                    case K::sparse_bits: k.set(a.name, s.bits); break;
                    case K::sparse_count: k.set(a.name, static_cast<std::uint32_t>(s.entries)); break;
                    case K::sparse_list: k.set(a.name, *s.list); break;
                    default: break;
                }
            }
        }
        std::uint64_t fw_bodies = 0;
        for (const auto& [id, s] : series)
            if (use_fwall(s.cfg.set)) fw_bodies = std::max<std::uint64_t>(fw_bodies, s.plans.size());
        if (fw_bodies != 0) ensure_fwall_part(fw_bodies);
    }

    std::vector<std::array<float, 3>> force_values() const {
        std::vector<std::array<float, 3>> force_params;
        for (const ParamState& p : params) {
            if (!p.decl->force || p.decl->type != model::ParamType::vec3) continue;
            const std::vector<double> v = p.table ? evaluate(*p.table, 0) : p.constant;
            force_params.push_back({static_cast<float>(v.at(0)), static_cast<float>(v.at(1)), static_cast<float>(v.at(2))});
        }
        return force_params;
    }

    void host_step(bool& enqueued) {
        if (built.modules == nullptr) {
            for (const model::FieldSpec& f : built.registry.fields.fields())
                if (f.kind == model::FieldKind::sparse)
                    throw Error(ErrorKind::Configuration, "setup(): sparse field '" + f.name + "' needs the host step, and the model has no module registry (BuiltModel::modules)");
            for (const model::Module* m : built.active.modules)
                for (const model::BitGroupDecl& g : m->celltypes)
                    if (g.rule)
                        throw Error(ErrorKind::Configuration, "setup(): cell-type group '" + g.name + "' of module '" + m->name + "' has a rule, and the model has no module registry (BuiltModel::modules)");
            records.clear();
            u_max = 0.0;
            fs_user_types = false;
            return;
        }
        queue->finish();
        backend::Buffer& ct = field_buffer("celltype");
        std::vector<std::byte> words = read_buffer(ct, ct.size());
        std::optional<FsFields> fs;
        const bool user_types = std::exchange(fs_user_types, false);
        std::vector<model::HostWarning> fs_warnings = std::move(external_host_warnings);
        external_host_warnings.clear();
        if (!opts.segments && fs_enabled(built.registry)) {
            const model::BlockGeometry& block = built.registry.fields.block();
            FsFields f;
            f.celltype = words;
            f.user_types = user_types;
            f.fill_level = read_buffer(field_buffer("fill_level"), field_buffer("fill_level").size());
            f.rho = read_buffer(field_buffer("rho"), field_buffer("rho").size());
            f.u = read_buffer(field_buffer("u"), field_buffer("u").size());
            const ParamState* sp = find_param("sigma");
            const double sigma = sp == nullptr ? fs_sigma(built.config, built.active) : (sp->table ? evaluate(*sp->table, 0) : sp->constant).at(0);
            const model::fs::FsInitReport rep = fs_run(built.registry, fs_lattice(built.active), block.owned, opts.periodic ? *opts.periodic : fs_infer_periodic(built.registry, block.owned, words), sigma, f, false,
                                                             opts.fs_init_promote ? model::fs::FsRepair::promote : model::fs::FsRepair::demote);
            const std::string text = model::fs::fs_init_warning(rep);
            if (!text.empty()) fs_warnings.push_back(model::HostWarning{"FS-4", text});
            const std::string notice = model::fs::fs_init_notice(rep);
            if (!notice.empty() && opts.checks != CheckPolicy::strict) fs_warnings.push_back(model::HostWarning{"FS-4", notice});
            words = f.celltype;
            fs = std::move(f);
        }
        std::vector<std::array<float, 3>> force_params = force_values();
        const model::FinaliseInput in{*built.modules, built.active, built.registry, built.config, std::span<const std::byte>(words.data(), words.size()),
                                      [&](std::string_view f) {
                                          if (fs && f == "rho") return fs->rho;
                                          if (fs && f == "u") return fs->u;
                                          backend::Buffer& b = field_buffer(f);
                                          return read_buffer(b, b.size());
                                      },
                                      std::move(force_params), user_list_inputs()};
        model::FinaliseOutput out = model::host_finalise(in);
        for (model::HostWarning& w : fs_warnings) out.warnings.push_back(std::move(w));
        for (const std::string& name : prepared)
            out.warnings.push_back(model::HostWarning{"CORE-35", "[CORE-35] setup() repeated while field '" + name + "' still holds the prepared velocity of the previous setup(); upload the initial velocity again"});
        std::vector<Warning> found = host_records(out.warnings, out.u_max, 0);
        if (opts.checks == CheckPolicy::strict && !found.empty()) throw Error(ErrorKind::Configuration, found.front().text);
        check_sparse_fit(out.sparse);
        records = std::move(found);
        u_max = out.u_max;
        if (fs) {
            enqueued = true;
            const std::vector<std::byte>& ct_words = out.celltype_changed ? out.celltype : words;
            (void)queue->write(ct, 0, ct.size(), ct_words.data());
            for (const auto& [name, bytes] : {std::pair<const char*, const std::vector<std::byte>*>{"fill_level", &fs->fill_level}, {"mass", &fs->mass}, {"excess_mass", &fs->excess_mass}, {"rho", &fs->rho}, {"u", &fs->u}}) {
                backend::Buffer& b = field_buffer(name);
                (void)queue->write(b, 0, b.size(), bytes->data());
            }
        } else if (out.celltype_changed) {
            enqueued = true;
            (void)queue->write(ct, 0, ct.size(), out.celltype.data());
        }
        if (!out.sparse.empty()) {
            enqueued = true;
            install_sparse(out.sparse);
        }
        queue->finish();
    }
};

namespace {

void refuse_lagrangian(const BuiltModel& built, const DriverOptions& options) {
    if (options.allow_lagrangian) return;
    for (const model::FieldSpec& f : built.registry.fields.fields())
        if (f.kind == model::FieldKind::lagrangian)
            throw Error(ErrorKind::Configuration, "EXT-44: the model has the particle record '" + f.name + "' (module '" + f.module +
                                                      "'); running particles is not available yet: the particle pass, the driver storage and the checkpoint of particles are not available in this driver (IO-26)");
}

}

Driver::Driver(backend::Device& dev, BuiltModel& built, Schedule schedule, DriverOptions options)
    : impl_((refuse_lagrangian(built, options), std::make_unique<Impl>(dev, built, std::move(schedule), options))) {
    Impl& m = *impl_;
    if (!(options.health_velocity > 0.0))
        throw Error(ErrorKind::InvalidArgument, "ARCH-30: health_velocity must be a positive number or +inf, got " + g6(options.health_velocity));
    for (const model::KernelInfo& k : built.source.kernels)
        if (k.role == model::KernelRole::view && k.name.rfind("health_", 0) == 0 && k.name.rfind("health_combine", 0) != 0) {
            if (m.health_kernel.empty()) {
                m.health_kernel = k.name;
                m.health_set_name = k.name.substr(7);
            } else {
                m.health_scalar_kernel = k.name;
                m.health_scalar_set = k.name.substr(7);
            }
        }
    if (m.has_health_kernel()) (void)m.check_reduce_wg();
    m.queue = options.queue ? options.queue : dev.queue();
    for (const model::FieldSpec& f : built.registry.fields.fields())
        if (f.persistence == model::Persistence::derived) m.derived.push_back(f.name);
    m.valid.assign(m.derived.size(), std::nullopt);
    m.build_params();
    m.check_shear_rate();
    m.validate();
    if (m.has_health_kernel()) m.allocate_health_buffers();
    m.create_particles();
    m.setup_passes = m.resolve_all(m.sched.setup);
    for (std::size_t i = 0; i < m.sched.steps.size(); ++i) {
        const StepClass& c = m.sched.steps[i];
        m.step_passes.push_back(m.resolve_all(c.passes));
        std::size_t* slot = nullptr;
        if (c.flavour == model::Flavour::writing) slot = c.halo ? &m.idx_halo : &m.idx_writing;
        else if (c.flavour == model::Flavour::lean && !c.halo) slot = &m.idx_lean;
        if (slot != nullptr && *slot == npos) *slot = i;
    }
    m.moments_passes = m.resolve_all(m.sched.moments);
    m.allocate_buffers();
    m.bind_all();
    m.apply_params(0);
    m.queue->finish();
    m.window_start = Clock::now();
    diag_ = std::make_unique<DiagState>(*this, dev, built, options.reduce_work_group);
}

void Driver::Impl::create_particles() {
    const model::FieldSpec* rec = nullptr;
    for (const model::FieldSpec& f : built.registry.fields.fields())
        if (f.kind == model::FieldKind::lagrangian) {
            rec = &f;
            break;
        }
    if (rec == nullptr) return;
    const model::BlockGeometry& blk = built.registry.fields.block();
    lagrangian::ParticleRuntimeConfig c;
    c.shape = blk.owned;
    c.domain = opts.global_shape;
    c.origin = opts.origin;
    c.pad = blk.pad();
    c.block = opts.block_index;
    c.ghosts_before_advection = opts.test_ghosts_before_advection;
    c.bin_highest_storage_cell_only = opts.test_bin_highest_storage_cell_only;
    c.periodic = opts.periodic ? *opts.periodic : std::array<bool, 3>{true, true, true};
    c.capacity = static_cast<std::uint32_t>(rec->capacity);
    c.kernel = model::particle_step_options(built.config).kernel;
    c.gather = find_info("spread_gather") != nullptr;
    c.scatter = find_info("spread_scatter") != nullptr;
    lag = std::make_unique<lagrangian::ParticleRuntime>(dev, *queue, *built.program, c);
    hc_lag = dev.allocate(backend::BufferDesc{static_cast<std::uint64_t>(kHealthRing + 1) * lagrangian::ParticleRuntime::health_bytes()});
    lag->set().set_read_guard([this] { poll_particles(); });
}

Driver::~Driver() {
    if (impl_ && impl_->queue) {
        try {
            impl_->queue->finish();
        } catch (...) {
        }
    }
}

void Driver::write_field(std::string_view field, std::span<const std::byte> data) {
    impl_->check_usable();
    if (const model::FieldSpec* f = impl_->built.registry.fields.find(field); f != nullptr && f->halo == model::HaloMode::sum)
        throw Error(ErrorKind::InvalidArgument, "EXT-28: write_field '" + std::string(field) + "': in the fast spreading mode force_spread is written only by the particle passes; a host write is refused");
    if (field == "celltype") impl_->drop_ct_mirror();
    std::uint64_t bytes = 0;
    backend::Buffer& b = impl_->io_buffer(field, bytes);
    if (data.size() != bytes)
        throw Error(ErrorKind::InvalidArgument, "write_field '" + std::string(field) + "': " + std::to_string(data.size()) + " bytes given, the buffer has " + std::to_string(bytes));
    if (bytes != 0) (void)impl_->queue->write(b, 0, bytes, data.data());
    if (field == "force_spread" && impl_->lag) impl_->lag->stored_force_written(false);
    if (field == "celltype" && impl_->started && impl_->lists_depend_on_celltype()) impl_->stale_celltype = true;
    impl_->prepared.erase(std::string(field));
    if (impl_->derived_slot(field) == npos && impl_->moments_read(field)) impl_->invalidate_current();
}

std::vector<std::byte> Driver::read_field(std::string_view field) {
    impl_->check_usable();
    std::uint64_t bytes = 0;
    backend::Buffer& b = impl_->io_buffer(field, bytes);
    impl_->check_sample_valid(field);
    impl_->wait_all();
    return impl_->read_buffer(b, bytes);
}

bool Driver::bring_current(std::string_view field) {
    Impl& m = *impl_;
    m.check_usable();
    const std::size_t slot = m.derived_slot(field);
    if (slot == npos) return false;
    if (m.in_callback) return true;
    if (!m.valid[slot] || *m.valid[slot] != m.step) {
        if (m.opts.read_policy == ReadPolicy::strict)
            throw Error(ErrorKind::InvalidArgument, "ARCH-9: strict read of '" + std::string(field) + "': valid_time is " +
                                                        (m.valid[slot] ? std::to_string(*m.valid[slot]) : std::string("never written")) + ", the step is " + std::to_string(m.step));
        m.run_moments(m.step);
        if (!m.valid[slot] || *m.valid[slot] != m.step)
            throw Error(ErrorKind::InvalidArgument, "ARCH-9: the moments sequence does not write derived field '" + std::string(field) + "'");
    }
    return true;
}

void Driver::check_diagnostic(const char* what, bool outside_callback) {
    Impl& m = *impl_;
    m.check_usable();
    if (outside_callback) m.check_outside_callback(what, "IO-10");
    m.check_order(what);
    m.check_lists_current();
}

std::vector<std::byte> Driver::read(std::string_view field) {
    impl_->check_usable();
    (void)bring_current(field);
    return read_field(field);
}

std::optional<std::uint64_t> Driver::valid_time(std::string_view field) const {
    impl_->check_usable();
    const std::size_t slot = impl_->derived_slot(field);
    if (slot == npos) throw Error(ErrorKind::InvalidArgument, "valid_time: '" + std::string(field) + "' is not a derived output field");
    return impl_->valid[slot];
}

void Driver::invalidate_derived() {
    impl_->check_usable();
    impl_->invalidate_current();
}

bool Driver::started() const { return impl_->started; }

std::vector<std::uint64_t> Driver::sparse_cells(std::string_view field) {
    Impl& m = *impl_;
    m.check_usable();
    if (!m.is_sparse(field)) throw Error(ErrorKind::InvalidArgument, "driver: '" + std::string(field) + "' is not a sparse field");
    std::uint64_t bytes = 0;
    (void)m.io_buffer(field, bytes);
    return m.list_cells(m.sparse.find(field)->second);
}

void Driver::set_cell_limit(std::optional<std::uint64_t> cells) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_cell_limit");
    if (cells && (m.any_split() || m.lag)) throw Error(ErrorKind::Configuration, "a cell limit on a block of a group or on a model with particles is not supported");
    m.cell_limit = cells;
}

void Driver::set_step_items(std::optional<std::uint64_t> items, std::uint64_t skip) {
    Impl& m = *impl_;
    if (items && !m.tile_links && !m.cell_rows) throw Error(ErrorKind::Internal, "step items for a block without tiles and without a list of rows");
    if (skip != 0 && (!m.cell_rows || !items || skip > *items || skip % m.opts.work_group != 0)) throw Error(ErrorKind::Internal, "a step cannot start at work item " + std::to_string(skip));
    m.step_items = items;
    m.step_skip = skip;
}

void Driver::set_caller_flushes(bool on) { impl_->caller_flushes = on; }

backend::Buffer* Driver::tile_links() { return impl_->tile_links.get(); }

void Driver::set_cell_rows(const std::vector<std::uint32_t>& words) {
    Impl& m = *impl_;
    m.check_usable();
    if (!m.cell_rows || words.size() < model::kRowsHeader) throw Error(ErrorKind::Internal, "a list of rows for a block that takes none");
    if (m.plain_order != (words[model::kRowsPlain] != 0)) throw Error(ErrorKind::Internal, "a list of rows does not change the order of the cells");
    m.all_or_fail([&] { m.put_cell_rows(words); });
}

void Driver::set_plain_order(bool on) {
    Impl& m = *impl_;
    m.check_usable();
    const model::BlockGeometry& block = m.built.registry.fields.block();
    if (!m.cell_rows || !m.rows_all || !model::has_bricks(block.brick)) throw Error(ErrorKind::Internal, "the plain order is for a block of bricks that is stepped as a whole");
    if (m.plain_order == on) return;
    if (on && observed()) throw Error(ErrorKind::Internal, "the plain order while a consumer or a series takes samples");
    std::map<std::string, std::vector<std::uint64_t>, std::less<>> lists;
    for (const auto& [name, s] : m.sparse) lists.emplace(name, m.list_cells(s));
    const std::uint32_t flag = on ? 1u : 0u;
    m.all_or_fail([&] {
        (void)m.queue->write(*m.cell_rows, std::uint64_t{model::kRowsPlain} * 4, 4, &flag);
        m.plain_order = on;
        // Every entry keeps its place, because the payloads are in this order: a list is no longer ascending in the plain order.
        for (const auto& [name, cells] : lists) m.put_list(m.sparse.find(name)->second, cells);
    });
}

void Driver::set_all_fluid(bool on) {
    Impl& m = *impl_;
    m.check_usable();
    if (!m.cell_rows) throw Error(ErrorKind::Internal, "cells known to be fluid for a block without a list of rows");
    if (m.all_fluid == on) return;
    static constexpr std::uint32_t kFlag[2] = {0u, 1u};
    (void)m.queue->write(*m.cell_rows, std::uint64_t{model::kRowsFluid} * 4, 4, &kFlag[on ? 1 : 0]);
    m.all_fluid = on;
}

bool Driver::plain_order() const { return impl_->plain_order; }

bool Driver::observed() const { return impl_->consumers.any() || !impl_->series.empty(); }

void Driver::set_cells_due(bool on) { impl_->cells_due = on; }

bool Driver::rules_see(std::span<const std::byte> words) const {
    const Impl& m = *impl_;
    const model::CelltypeLayout& layout = m.built.registry.celltypes;
    const std::size_t w = model::elem_bytes(layout.elem());
    for (const model::Module* mod : m.built.active.modules)
        for (const model::BitGroupDecl& g : mod->celltypes) {
            if (!g.rule) continue;
            if (g.rule->near.empty() || m.built.modules == nullptr) return true;
            const model::CellClass near = model::parse_class(g.rule->near, {*m.built.modules, layout, m.built.registry.kinds}, mod->name, g.rule->pos);
            for (std::size_t i = 0; i < words.size() / w; ++i) {
                std::uint32_t v = 0;
                std::memcpy(&v, words.data() + i * w, w);
                if (model::matches(near, layout, v)) return true;
            }
        }
    return false;
}

std::size_t Driver::add_consumer(Consumer c) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("add_consumer");
    std::vector<std::size_t> slots;
    for (const std::string& f : c.fields) {
        const std::size_t slot = m.derived_slot(f);
        if (slot == npos) throw Error(ErrorKind::InvalidArgument, "IO-14: consumer '" + c.name + "' reads '" + f + "', which is not a derived output field");
        slots.push_back(slot);
    }
    if (c.halo && m.idx_halo == npos)
        throw Error(ErrorKind::InvalidArgument, "IO-14: consumer '" + c.name + "' reads halos, the schedule has no writing+halo class (ARCH-19)");
    if (c.on_frame && !c.bring_up) throw Error(ErrorKind::InvalidArgument, "IO-14: consumer '" + c.name + "' has on_frame without bring_up, the hook would never be called");
    if (c.bring_up && c.halo) throw Error(ErrorKind::InvalidArgument, "IO-14: consumer '" + c.name + "' has bring_up and halo, a frame reads no derived halo");
    if (c.bring_up && c.on_sample) throw Error(ErrorKind::InvalidArgument, "IO-14: consumer '" + c.name + "' has bring_up and on_sample, a consumer is served in one way");
    const std::size_t id = m.consumers.add(std::move(c));
    m.consumer_slots.push_back(std::move(slots));
    return id;
}

void Driver::remove_consumer(std::size_t id) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("remove_consumer");
    m.consumers.remove(id);
}

std::vector<float> Driver::incoming(std::string_view set) { return impl_->read_view(set, "view_incoming_"); }

std::vector<float> Driver::outgoing(std::string_view set) { return impl_->read_view(set, "view_outgoing_"); }

void Driver::write_incoming(std::string_view set, std::span<const float> v) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("write_incoming", "IO-14");
    m.check_lists_current();
    const model::KernelInfo* info = nullptr;
    std::uint64_t bytes = 0;
    const model::FieldSpec* pop = m.built.registry.fields.find(set);
    if (pop != nullptr && v.size() != static_cast<std::size_t>(pop->components) * m.built.registry.fields.block().cells_padded())
        throw Error(ErrorKind::InvalidArgument, "write_incoming '" + std::string(set) + "': " + std::to_string(v.size()) + " values given, the view has " +
                                                    std::to_string(static_cast<std::uint64_t>(pop->components) * m.built.registry.fields.block().cells_padded()));
    backend::Buffer& buf = m.view_buffer(set, "write_incoming_", info, bytes);
    (void)m.queue->write(buf, 0, bytes, v.data());
    m.launch_view(*info, set);
    m.invalidate_current();
    m.queue->finish();
}

IncomingSums Driver::sum_incoming(std::string_view set, ExactScale scale) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("sum_incoming", "IO-14");
    m.check_lists_current();
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "ARCH-33: sum_incoming before the first setup() or restore()");
    const std::string name = "sum_incoming_" + std::string(set);
    const model::KernelInfo* info = m.find_info(name);
    if (info == nullptr || info->role != model::KernelRole::view)
        throw Error(ErrorKind::InvalidArgument, "ARCH-33: the program has no exact sum for set '" + std::string(set) + "' (module observe.sums)");
    if (scale.bound && scale.s) throw Error(ErrorKind::InvalidArgument, "ARCH-33: sum_incoming: a bound and a scale are both given, only one of them is allowed");
    const int s = scale.s ? *scale.s : exact_scale(scale.bound ? *scale.bound : 1.0);
    if (s < -128 || s > 256) throw Error(ErrorKind::InvalidArgument, "ARCH-33: scale " + std::to_string(s) + " is outside [-128, 256]");
    const std::uint32_t L = m.check_reduce_wg();
    const std::uint64_t groups = (m.owned_cells() + L - 1) / L;
    m.ensure_reduction_buffers(groups, 1);
    backend::Kernel& sum = m.built.program->kernel(name);
    sum.set("red_part", *m.red_part);
    sum.set("red_s", static_cast<std::int32_t>(s));
    Resolved r = m.resolve_reduction(name, groups, std::string(set));
    (void)m.enqueue(r, m.step);
    m.launch_combine(bind_exact_combine(m.built.program->kernel("exact_combine"), *m.red_part, *m.red_res, groups, model::kSumComponents), 0);
    std::array<std::uint64_t, 2 * model::kSumComponents> raw{};
    m.read_results(raw.data(), sizeof raw);
    if (raw[2 * 5] != 0)
        throw Error(ErrorKind::InvalidArgument, "ARCH-33: " + std::to_string(raw[2 * 5]) + " contribution(s) of '" + name + "' exceed 2^" + std::to_string(62 - s) + " in magnitude or are not finite");
    IncomingSums out;
    out.step = m.step;
    out.cells = raw[2 * 4];
    out.s = s;
    out.mass_raw = Fixed128::from_limbs(raw[0], raw[1]);
    for (std::size_t a = 0; a < 3; ++a) out.momentum_raw[a] = Fixed128::from_limbs(raw[2 * (1 + a)], raw[2 * (1 + a) + 1]);
    return out;
}

FsCurvatureSums Driver::fs_curvature(float kappa_t) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("fs_curvature", "IO-14");
    m.check_lists_current();
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "FS-56: fs_curvature before the first setup() or restore()");
    const model::KernelInfo* info = m.find_info("fs_curvature");
    if (info == nullptr || info->role != model::KernelRole::view)
        throw Error(ErrorKind::InvalidArgument, "FS-56: the program has no kernel fs_curvature (module free_surface)");
    if (!std::isfinite(kappa_t) || std::fabs(kappa_t) > 1.0f)
        throw Error(ErrorKind::InvalidArgument, "FS-56: fs_curvature: the target curvature must be finite with |kappa_t| <= 1 (the sum of |kappa - kappa_t| has the bound 2)");
    const std::uint32_t L = m.check_reduce_wg();
    const int s_abs = exact_scale(2.0), s_sum = exact_scale(1.0);
    const std::uint64_t groups = (m.owned_cells() + L - 1) / L;
    m.ensure_reduction_buffers(groups, 1);
    backend::Kernel& fk = m.built.program->kernel("fs_curvature");
    fk.set("red_part", *m.red_part);
    fk.set("fs_kt", kappa_t);
    fk.set("fs_s_abs", static_cast<std::int32_t>(s_abs));
    fk.set("fs_s_sum", static_cast<std::int32_t>(s_sum));
    Resolved r = m.resolve_reduction("fs_curvature", groups);
    (void)m.enqueue(r, m.step);
    m.launch_combine(bind_exact_combine(m.built.program->kernel("exact_combine"), *m.red_part, *m.red_res, groups, model::kFsCurvatureComponents), 0);
    std::array<std::uint64_t, 2 * model::kFsCurvatureComponents> raw{};
    m.read_results(raw.data(), sizeof raw);
    if (raw[2 * 3] != 0)
        throw Error(ErrorKind::InvalidArgument, "ARCH-33: " + std::to_string(raw[2 * 3]) + " contribution(s) of 'fs_curvature' exceed their bound (2^" + std::to_string(62 - s_abs) + " and 2^" + std::to_string(62 - s_sum) + ") or are not finite");
    FsCurvatureSums out;
    out.abs_dev_raw = Fixed128::from_limbs(raw[0], raw[1]);
    out.sum_raw = Fixed128::from_limbs(raw[2], raw[3]);
    out.count = raw[4];
    out.abs_dev = out.abs_dev_raw.to_double(s_abs);
    out.sum = out.sum_raw.to_double(s_sum);
    return out;
}

FsMassSums Driver::fs_mass_total() {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("fs_mass_total", "IO-14");
    m.check_lists_current();
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "FS-56: fs_mass_total before the first setup() or restore()");
    const model::KernelInfo* info = m.find_info("fs_mass_total");
    if (info == nullptr || info->role != model::KernelRole::view)
        throw Error(ErrorKind::InvalidArgument, "FS-56: the program has no kernel fs_mass_total (module free_surface)");
    const std::uint32_t L = m.check_reduce_wg();
    constexpr int kScale = 40;
    const std::uint64_t groups = (m.owned_cells() + L - 1) / L;
    m.ensure_reduction_buffers(groups, 1);
    backend::Kernel& fk = m.built.program->kernel("fs_mass_total");
    fk.set("red_part", *m.red_part);
    fk.set("fs_ms", static_cast<std::int32_t>(kScale));
    Resolved r = m.resolve_reduction("fs_mass_total", groups);
    (void)m.enqueue(r, m.step);
    m.launch_combine(bind_exact_combine(m.built.program->kernel("exact_combine"), *m.red_part, *m.red_res, groups, model::kFsMassComponents), 0);
    std::array<std::uint64_t, 2 * model::kFsMassComponents> raw{};
    m.read_results(raw.data(), sizeof raw);
    if (raw[2 * 6] != 0)
        throw Error(ErrorKind::InvalidArgument, "ARCH-33: " + std::to_string(raw[2 * 6]) + " contribution(s) of 'fs_mass_total' exceed their bound (2^" + std::to_string(62 - kScale) + ") or are not finite");
    FsMassSums out;
    out.s = kScale;
    out.mass_raw = Fixed128::from_limbs(raw[0], raw[1]);
    out.mass = out.mass_raw.to_double(kScale);
    out.fluid_mass_raw = Fixed128::from_limbs(raw[2], raw[3]);
    out.fluid_mass = out.fluid_mass_raw.to_double(kScale);
    out.n_f = raw[2 * 2];
    out.n_i = raw[2 * 3];
    out.n_g = raw[2 * 4];
    out.n_inv5 = raw[2 * 5];
    return out;
}

void Driver::run_pass_in_order_for_test(std::string_view pass, std::span<const std::uint32_t> cells) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("run_pass_in_order_for_test");
    const StepClass& cls = m.sched.step_class("writing");
    for (const ScheduledPass& p : cls.passes) {
        if (p.name != pass || p.role != PassRole::pass) continue;
        const Resolved r = m.resolve(p);
        const model::KernelInfo* info = m.find_info(p.kernel);
        const std::array<std::uint32_t, 3>& dom = info->domain;
        const std::uint64_t owned = static_cast<std::uint64_t>(dom[0]) * dom[1] * dom[2];
        m.apply_params(m.step);
        for (const ParityArg& pa : r.parity) r.kernel->set(pa.name, static_cast<std::uint32_t>((m.step + pa.add) & 1u));
        for (const std::string& n : r.step) r.kernel->set(n, m.step);
        for (const std::uint32_t c : cells) {
            if (c >= owned) throw Error(ErrorKind::InvalidArgument, "run_pass_in_order_for_test: cell " + std::to_string(c) + " is outside the owned box of " + std::to_string(owned) + " cells");
            backend::Launch l;
            l.global = {1, 1, 1};
            l.local = {1, 1, 1};
            if (info->shape == model::LaunchShape::linear) {
                l.dims = 1;
                l.offset = {c, 0, 0};
            } else {
                l.dims = 3;
                l.offset = {c % dom[0], (c / dom[0]) % dom[1], c / (static_cast<std::uint64_t>(dom[0]) * dom[1])};
            }
            (void)m.queue->launch(*r.kernel, l);
        }
        for (const std::size_t slot : r.valid) m.valid[slot] = m.step;
        for (const std::size_t slot : r.invalidates) m.valid[slot] = std::nullopt;
        m.queue->finish();
        return;
    }
    throw Error(ErrorKind::InvalidArgument, "run_pass_in_order_for_test: the step class 'writing' has no pass '" + std::string(pass) + "'");
}

void Driver::set_sparse_list(std::string_view field, std::vector<std::uint64_t> cells, std::vector<std::byte> payload) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_sparse_list", "IO-14");
    const model::FieldSpec* f = m.built.registry.fields.find(field);
    if (f == nullptr || f->kind != model::FieldKind::sparse || !f->entries || !f->entries->user)
        throw Error(ErrorKind::InvalidArgument, "ARCH-47: field '" + std::string(field) + "' has no user-written list");
    const model::BlockGeometry& b = m.built.registry.fields.block();
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::string at = "ARCH-47: list of '" + std::string(field) + "', position " + std::to_string(i) + " (cell " + std::to_string(cells[i]) + "): ";
        if (cells[i] >= b.cells_padded()) throw Error(ErrorKind::InvalidArgument, at + "the cell is outside the block");
        if (i > 0 && cells[i] <= cells[i - 1]) throw Error(ErrorKind::InvalidArgument, at + "the cells are not strictly ascending");
    }
    const std::uint64_t want = static_cast<std::uint64_t>(cells.size()) * f->components * elem_bytes(f->elem);
    if (payload.size() != want)
        throw Error(ErrorKind::InvalidArgument, "ARCH-47: list of '" + std::string(field) + "': the payload has " + std::to_string(payload.size()) + " bytes, " + std::to_string(cells.size()) +
                                                    " entries of " + std::to_string(f->components) + " element(s) need " + std::to_string(want));
    m.bump_body_generation();
    if (field == "body_cells") m.check_body_ids(payload);
    const auto in_place = m.user_lists.find(std::string(field));
    const bool same = in_place == m.user_lists.end() ? (cells.empty() && payload.empty()) : (in_place->second.first == cells && in_place->second.second == payload);
    if (same) return;
    m.user_lists[std::string(field)] = {std::move(cells), std::move(payload)};
    if (m.started) m.stale_celltype = true;
}

std::vector<std::uint64_t> Driver::user_list_cells(std::string_view field) const {
    const auto it = impl_->user_lists.find(field);
    return it == impl_->user_lists.end() ? std::vector<std::uint64_t>{} : it->second.first;
}

std::vector<std::byte> Driver::sparse_payload(std::string_view field) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("sparse_payload");
    if (!m.is_sparse(field)) throw Error(ErrorKind::InvalidArgument, "ARCH-47: field '" + std::string(field) + "' is not a sparse field");
    m.queue->finish();
    std::uint64_t bytes = 0;
    backend::Buffer& b = m.io_buffer(field, bytes);
    return m.read_buffer(b, bytes);
}

std::vector<ForceResult> Driver::forces(std::string_view set, std::span<const ForceBody> bodies) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("forces", "IO-14");
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "CORE-23: forces() before setup()");
    m.check_lists_current();
    const std::string name = "force_" + std::string(set);
    m.check_force_set(std::string(set));
    const std::vector<Impl::FsPlan> plans = m.make_force_plans(std::string(set), bodies);
    if (plans.empty()) return {};
    if (!m.seg_open && m.body_deferral()) {
        m.apply_params(m.step);
        m.launch_body_velocity(m.step);
    }

    const std::uint32_t L = m.check_reduce_wg();
    const std::uint64_t ncomp = model::kForceComponents;
    const std::uint64_t groups = (m.owned_cells() + L - 1) / L;
    m.ensure_reduction_buffers(groups, plans.size());
    if (m.use_fwall(std::string(set))) {
        std::vector<std::uint32_t> words = Impl::fwall_words(plans);
        if (!m.fw_params || m.fw_params->size() < words.size() * 4) {
            if (m.fw_params) m.queue->finish();
            backend::BufferDesc d;
            d.bytes = words.size() * 4;
            m.fw_params = m.dev.allocate(d);
            m.fw_params_words.clear();
        }
        m.ensure_fwall_part(plans.size());
        if (words != m.fw_params_words) {
            (void)m.queue->write(*m.fw_params, 0, words.size() * 4, words.data());
            m.fw_params_words = std::move(words);
        }
        m.launch_fwall(std::string(set), *m.fw_params, plans.size(), 0, *m.red_res);
    } else {
        m.launch_force_bodies(std::string(set), plans, 0, *m.red_res);
    }
    std::vector<std::uint64_t> raw(plans.size() * 2 * ncomp);
    m.read_results(raw.data(), raw.size() * sizeof(std::uint64_t));
    std::vector<ForceResult> out;
    for (std::size_t j = 0; j < plans.size(); ++j) {
        const std::uint64_t* w = raw.data() + j * 2 * ncomp;
        if (w[2 * 13] != 0)
            throw Error(ErrorKind::InvalidArgument, "ARCH-33: " + std::to_string(w[2 * 13]) + " contribution(s) of '" + name + "' exceed their bound (2^2 per force component) or are not finite (body " +
                                                        std::to_string(j) + ")");
        out.push_back(decode_force(w, m.step, plans[j].R, plans[j].s_t));
    }
    return out;
}

std::string Driver::force_pass_kind(std::string_view set) const {
    impl_->check_force_set(std::string(set));
    return impl_->use_fwall(std::string(set)) ? "fwall" : "full";
}

void Driver::set_force_extent(std::array<std::uint32_t, 3> extent) {
    Impl& m = *impl_;
    m.check_usable();
    m.force_extent = extent;
    m.refresh_series_plans();
}

std::size_t Driver::add_force_series(ForceSeries cfg) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("add_force_series", "IO-14");
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "IO-13: add_force_series() before setup() or restore()");
    m.check_lists_current();
    if (cfg.every == 0) throw Error(ErrorKind::InvalidArgument, "IO-13: a force series needs every >= 1");
    if (cfg.flush == 0) throw Error(ErrorKind::InvalidArgument, "IO-13: a force series needs flush >= 1");
    if (cfg.bodies.empty()) throw Error(ErrorKind::InvalidArgument, "IO-13: a force series needs at least one body");
    m.check_force_set(cfg.set);
    std::vector<Impl::FsPlan> plans = m.make_force_plans(cfg.set, cfg.bodies);
    const std::uint32_t L = m.check_reduce_wg();
    const std::uint64_t ring_bytes = static_cast<std::uint64_t>(cfg.flush) * plans.size() * model::kForceComponents * 16;
    const std::uint64_t max_alloc = m.dev.info().max_alloc;
    if (max_alloc != 0 && ring_bytes > max_alloc)
        throw Error(ErrorKind::Configuration, "ARCH-24: the ring of the force series needs " + std::to_string(ring_bytes) + " bytes (flush " + std::to_string(cfg.flush) + " x " + std::to_string(plans.size()) +
                                                  " bodies x 224), the largest allocation of the device is " + std::to_string(max_alloc) + "; use a smaller flush");
    const std::uint64_t groups = (m.owned_cells() + L - 1) / L;
    std::uint64_t need = m.held_device_bytes() + ring_bytes;
    if (!m.red_part) need += groups * model::kForceComponents * 16;
    if (!m.red_res) need += model::kForceComponents * 16;
    const bool fwall = m.use_fwall(cfg.set);
    if (fwall) {
        need += plans.size() * 32;
        const std::uint64_t part = m.fwall_part_bytes(plans.size());
        if (!m.fw_part || m.fw_part->size() < part) need += part - (m.fw_part ? m.fw_part->size() : 0);
    }
    if (need > m.dev.info().mem_bytes)
        throw Error(ErrorKind::Configuration, "ARCH-24: the model, the reduction buffers and the rings of the force series need " + std::to_string(need) + " bytes, the device has " +
                                                  std::to_string(m.dev.info().mem_bytes) + " bytes available");
    m.ensure_reduction_buffers(groups, 1);
    Impl::SeriesState s;
    backend::BufferDesc d;
    d.bytes = ring_bytes;
    s.ring = m.dev.allocate(d);
    if (fwall) {
        m.ensure_fwall_part(plans.size());
        backend::BufferDesc pd;
        pd.bytes = plans.size() * 32;
        s.params = m.dev.allocate(pd);
    }
    s.cfg = std::move(cfg);
    s.plans = std::move(plans);
    m.upload_series_params(s);
    const std::size_t id = m.next_series++;
    m.series.emplace(id, std::move(s));
    return id;
}

std::vector<ForceResult> Driver::take_force_series(std::size_t id) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("take_force_series", "IO-14");
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: take_force_series: no force series with id " + std::to_string(id));
    m.drain_series(it->second);
    std::vector<ForceResult> out = std::move(it->second.done);
    it->second.done.clear();
    return out;
}

void Driver::remove_force_series(std::size_t id) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("remove_force_series", "IO-14");
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: remove_force_series: no force series with id " + std::to_string(id));
    m.queue->finish();
    m.series.erase(it);
}

RawState Driver::raw_state(const std::function<void(const model::FieldSpec&, std::vector<std::byte>&)>& shorten) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_lists_current();
    diag_->drain_all();
    const auto fields = m.raw_fields();
    m.wait_all();
    m.kept.clear();
    while (!m.health_pending.empty()) m.take_health_front();
    m.poll_particles();
    RawState s;
    s.step = m.step;
    s.brick = m.built.registry.fields.block().brick;
    s.plain_order = m.plain_order;
    for (const model::FieldSpec& f : m.built.registry.fields.fields())
        if (f.kind == model::FieldKind::ddf) s.parity.emplace_back(f.name, static_cast<std::uint8_t>((m.step + m.phase_of(f.name)) & 1u));
    for (const auto& [f, bytes] : fields) {
        const bool sparse = f->kind == model::FieldKind::sparse;
        s.fields.emplace_back(f->name, m.read_buffer(sparse ? *m.sparse.at(f->name).payload : m.field_buffer(f->name), bytes));
        if (shorten && !sparse) shorten(*f, s.fields.back().second);
    }
    for (std::size_t i = 0; i < m.derived.size(); ++i) s.valid.emplace_back(m.derived[i], m.valid[i]);
    s.prepared.assign(m.prepared.begin(), m.prepared.end());
    if (m.lag) s.particles = m.lag->set().checkpoint_image();
    for (const model::FieldSpec& f : m.built.registry.fields.fields())
        if (f.kind == model::FieldKind::sparse && f.entries && f.entries->user) {
            const auto it = m.user_lists.find(f.name);
            s.user_lists.push_back(UserListState{f.name, it == m.user_lists.end() ? std::vector<std::uint64_t>{} : it->second.first});
        }
    return s;
}

void Driver::restore(const RawState& s, const std::function<std::vector<std::byte>(std::string_view)>& lengthen) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("restore", "IO-20");
    if (m.seg_open) throw Error(ErrorKind::InvalidArgument, "IO-20: restore while a record is open");
    m.check_order("restore");
    if (s.plain_order || s.brick != m.built.registry.fields.block().brick) throw Error(ErrorKind::Internal, "restore: the cells of the state are in another order than the cells of the block");
    m.drop_ct_mirror();
    m.drain_all_series();
    diag_->drain_all();
    model::FinaliseOutput rebuilt;
    const bool with_sparse = m.has_sparse_state();
    const bool lists_needed = with_sparse || (m.built.modules != nullptr && m.lists_depend_on_celltype());
    const bool host_step_needed = lists_needed || m.built.modules != nullptr;
    std::vector<model::UserList> state_lists;
    for (const model::FieldSpec& f : m.built.registry.fields.fields())
        if (f.kind == model::FieldKind::sparse && f.entries && f.entries->user) {
            model::UserList l;
            l.field = f.name;
            const auto u = std::find_if(s.user_lists.begin(), s.user_lists.end(), [&](const UserListState& x) { return x.field == f.name; });
            if (u != s.user_lists.end()) l.cells = u->cells;
            const auto p = std::find_if(s.fields.begin(), s.fields.end(), [&](const auto& x) { return x.first == f.name; });
            if (p != s.fields.end()) l.payload = p->second;
            state_lists.push_back(std::move(l));
        }
    const auto run_host_step = [&] {
        const auto ct = std::find_if(s.fields.begin(), s.fields.end(), [](const auto& f) { return f.first == "celltype"; });
        if (ct == s.fields.end() || ct->second.size() != m.built.registry.fields.buffer_bytes("celltype"))
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state has no cell-type field of the right size to rebuild the sparse lists from");
        if (m.built.modules == nullptr) throw Error(ErrorKind::Configuration, "IO-20: restore: the sparse fields need the host step, and the model has no module registry (BuiltModel::modules)");
        const model::FinaliseInput in{*m.built.modules, m.built.active, m.built.registry, m.built.config, std::span<const std::byte>(ct->second.data(), ct->second.size()),
                                      [&](std::string_view f) {
                                          const auto it = std::find_if(s.fields.begin(), s.fields.end(), [&](const auto& x) { return x.first == f; });
                                          if (it == s.fields.end()) throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state has no field '" + std::string(f) + "'");
                                          return lengthen && it->second.empty() ? lengthen(f) : it->second;
                                      },
                                      m.force_values(), state_lists};
        rebuilt = model::host_finalise(in);
    };
    if (lists_needed) run_host_step();
    const auto fields = m.raw_fields(with_sparse ? &rebuilt.sparse : nullptr);
    if (s.fields.size() != fields.size())
        throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state has " + std::to_string(s.fields.size()) + " fields, the model has " + std::to_string(fields.size()));
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (s.fields[i].first != fields[i].first->name)
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: field " + std::to_string(i) + " is '" + s.fields[i].first + "', the model has '" + fields[i].first->name + "'");
        if (s.fields[i].second.size() != fields[i].second && !(lengthen && s.fields[i].second.empty() && fields[i].first->kind != model::FieldKind::sparse))
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: field '" + s.fields[i].first + "' has " + std::to_string(s.fields[i].second.size()) + " bytes, the model has " +
                                                        std::to_string(fields[i].second));
    }
    std::vector<std::string> sets;
    for (const model::FieldSpec& f : m.built.registry.fields.fields())
        if (f.kind == model::FieldKind::ddf) sets.push_back(f.name);
    if (s.parity.size() != sets.size())
        throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state has " + std::to_string(s.parity.size()) + " parity entries, the model has " + std::to_string(sets.size()) + " population fields");
    for (std::size_t i = 0; i < sets.size(); ++i) {
        if (s.parity[i].first != sets[i])
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: parity entry " + std::to_string(i) + " is '" + s.parity[i].first + "', the model has '" + sets[i] + "'");
        if (s.parity[i].second > 1)
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: parity of set '" + sets[i] + "' is " + std::to_string(s.parity[i].second) + ", not 0 or 1");
    }
    if (s.valid.size() != m.derived.size())
        throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state has " + std::to_string(s.valid.size()) + " valid times, the model has " + std::to_string(m.derived.size()) + " derived fields");
    for (std::size_t i = 0; i < m.derived.size(); ++i)
        if (s.valid[i].first != m.derived[i])
            throw Error(ErrorKind::InvalidArgument, "IO-20: restore: valid time " + std::to_string(i) + " is '" + s.valid[i].first + "', the model has '" + m.derived[i] + "'");
    if (host_step_needed && !lists_needed) run_host_step();
    std::vector<Warning> new_records;
    if (host_step_needed) new_records = m.host_records(rebuilt.warnings, rebuilt.u_max, s.step);
    if (with_sparse) {
        for (model::SparseList& l : rebuilt.sparse) {
            const auto f = std::find_if(s.fields.begin(), s.fields.end(), [&](const auto& x) { return x.first == l.field; });
            if (f != s.fields.end()) l.payload = f->second;
        }
        m.check_sparse_fit(rebuilt.sparse);
    } else if (!rebuilt.sparse.empty()) {
        m.check_sparse_fit(rebuilt.sparse);
    }
    if (m.lag && !s.particles) throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the model has a particle set (module particles) and the state holds no particle record");
    if (!m.lag && s.particles) throw Error(ErrorKind::InvalidArgument, "IO-20: restore: the state holds a particle record and the model has no particle set");
    if (m.lag) m.lag->set().restore(*s.particles);
    if (m.lag) m.lag->stored_force_written(false);
    m.queue->finish();
    m.drop_health();
    bool enqueued = false;
    try {
        for (std::size_t i = 0; i < fields.size(); ++i) {
            if (fields[i].first->kind == model::FieldKind::sparse || fields[i].second == 0) continue;
            const std::vector<std::byte>& held = s.fields[i].second;
            const std::vector<std::byte> given = held.empty() ? lengthen(s.fields[i].first) : std::vector<std::byte>{};
            const std::vector<std::byte>& bytes = held.empty() ? given : held;
            if (bytes.size() != fields[i].second) throw Error(ErrorKind::Internal, "restore: field '" + s.fields[i].first + "' was given with " + std::to_string(bytes.size()) + " bytes, the model has " + std::to_string(fields[i].second));
            enqueued = true;
            (void)m.queue->write(m.field_buffer(s.fields[i].first), 0, fields[i].second, bytes.data());
        }
        enqueued = true;
        if (!rebuilt.sparse.empty()) m.install_sparse(rebuilt.sparse);
        if (!state_lists.empty()) {
            m.user_lists.clear();
            for (model::UserList& l : state_lists) m.user_lists[l.field] = {std::move(l.cells), std::move(l.payload)};
        }
        m.step = s.step;
    m.series_handled = m.step;
        m.started = true;
        m.prepared = std::set<std::string>(s.prepared.begin(), s.prepared.end());
        for (std::size_t i = 0; i < sets.size(); ++i) {
            const std::uint8_t phase = static_cast<std::uint8_t>((s.parity[i].second + s.step) & 1u);
            const auto it = std::find_if(m.sched.sets.begin(), m.sched.sets.end(), [&](const SetParity& p) { return p.set == sets[i]; });
            if (it != m.sched.sets.end()) it->phase = phase;
            else m.sched.sets.push_back(SetParity{sets[i], phase});
        }
        m.re_resolve();
        m.kept.clear();
        m.consumers.reset();
        for (std::size_t i = 0; i < m.derived.size(); ++i) m.valid[i] = s.valid[i].second;
        m.apply_params(s.step);
        m.wait_all();
        m.stale_celltype = false;
        if (host_step_needed) {
            m.records = std::move(new_records);
            m.u_max = rebuilt.u_max;
        }
    } catch (const std::exception& e) {
        if (enqueued) m.failure = e.what();
        throw;
    }
}

void Driver::retag(std::size_t parts, const std::function<void(std::size_t part, std::vector<std::uint64_t>& cells)>& add) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("retag");
    m.check_order("retag");
    m.drop_ct_mirror();
    const bool rules = std::any_of(m.built.active.modules.begin(), m.built.active.modules.end(), [](const model::Module* mod) {
        return std::any_of(mod->celltypes.begin(), mod->celltypes.end(), [](const model::BitGroupDecl& g) { return g.rule.has_value(); });
    });
    if (rules && parts != 0) {
        if (m.built.modules == nullptr) throw Error(ErrorKind::Configuration, "the rules of the cell types need the module registry (BuiltModel::modules)");
        backend::Buffer& ct = m.field_buffer("celltype");
        m.queue->finish();
        const std::vector<std::byte> old = m.read_buffer(ct, ct.size());
        std::vector<std::byte> types = old;
        const model::FinaliseInput in{*m.built.modules, m.built.active, m.built.registry, m.built.config, std::span<const std::byte>(old), {}, {}, {}};
        constexpr std::size_t kCells = std::size_t{1} << 22;
        std::vector<std::uint64_t> cells;
        for (std::size_t i = 0; i < parts; ++i) {
            add(i, cells);
            if (cells.size() < kCells && i + 1 < parts) continue;
            model::host_retag(in, types, cells);
            cells.clear();
        }
        if (types != old) m.queue->write(ct, 0, types.size(), types.data());
    }
    if (m.find_info("tag_wall_adjacent") != nullptr) (void)m.enqueue(m.resolve(ScheduledPass{"view", "tag_wall_adjacent", "cells", {}, {}}), m.step);
}

void Driver::change_cells(std::span<const std::byte> words, std::span<const Activation> acts) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("change_cells", "MEM-16");
    m.check_order("change_cells");
    m.drop_ct_mirror();
    m.check_lists_current();
    const model::BlockGeometry& block = m.built.registry.fields.block();
    const bool split_block = block.split[0] || block.split[1] || block.split[2];
    if (split_block && !m.opts.segments)
        throw Error(ErrorKind::Configuration, "IO-6 (c): change_cells on a block split along an axis: several blocks are not supported");
    for (const model::FieldSpec& f : m.built.registry.fields.fields())
        if (f.kind == model::FieldKind::sparse)
            throw Error(ErrorKind::Configuration, "IO-6 (c): change_cells: sparse field '" + f.name + "' would need its list rebuilt (item 5)");
    for (const model::Module* mod : m.built.active.modules)
        for (const model::BitGroupDecl& g : mod->celltypes)
            if (g.rule)
                throw Error(ErrorKind::Configuration, "IO-6 (c): change_cells: cell-type group '" + g.name + "' of module '" + mod->name + "' has a rule that would need rebuilding (item 5)");
    if (!m.started)
        throw Error(ErrorKind::InvalidArgument, "MEM-20: change_cells before the first setup(): until then the geometry is uploaded as a field");
    backend::Buffer& ct = m.field_buffer("celltype");
    const std::uint64_t ct_bytes = ct.size();
    if (words.size() != ct_bytes)
        throw Error(ErrorKind::InvalidArgument, "change_cells: " + std::to_string(words.size()) + " bytes of cell types given, the buffer has " + std::to_string(ct_bytes));
    m.queue->finish();
    const std::vector<std::byte> old = m.read_buffer(ct, ct_bytes);

    struct Plan {
        std::string set;
        std::uint64_t q = 0;
        const Activation* act = nullptr;
    };
    std::vector<Plan> plans;
    for (const model::KernelInfo& k : m.built.source.kernels)
        if (k.role == model::KernelRole::view && k.name.rfind("refile_", 0) == 0) {
            const std::string set = k.name.substr(7);
            const model::FieldSpec* pop = m.built.registry.fields.find(set);
            if (pop != nullptr) plans.push_back(Plan{set, pop->components, nullptr});
        }
    for (const Activation& a : acts) {
        const auto it = std::find_if(plans.begin(), plans.end(), [&](const Plan& p) { return p.set == a.set; });
        if (it == plans.end()) throw Error(ErrorKind::InvalidArgument, "change_cells: activation entry for set '" + a.set + "', which has no re-filing kernel");
        if (it->act != nullptr) throw Error(ErrorKind::InvalidArgument, "change_cells: two activation entries for set '" + a.set + "'");
        it->act = &a;
    }
    const model::CelltypeLayout& layout = m.built.registry.celltypes;
    const std::size_t width = model::elem_bytes(layout.elem());
    const auto word = [&](const std::byte* base, std::uint64_t n) {
        std::uint32_t w = 0;
        std::memcpy(&w, base + n * width, width);
        return w;
    };
    const std::uint64_t cells = block.cells_padded();
    const auto activates = [&](std::uint64_t n) {
        if (!split_block) return true;
        const std::array<std::uint32_t, 3> c = block.coords(n), pad = block.pad();
        for (std::size_t a = 0; a < 3; ++a)
            if (block.split[a] && (c[a] < pad[a] || c[a] >= pad[a] + block.owned[a])) return false;
        return true;
    };
    const auto where = [&](std::uint64_t n) {
        const std::array<std::uint32_t, 3> c = block.coords(n);
        return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")";
    };
    for (const Plan& p : plans) {
        const model::SetKinds* kinds = nullptr;
        for (const model::SetKinds& k : m.built.registry.kinds)
            if (k.set == p.set) kinds = &k;
        if (kinds == nullptr) throw Error(ErrorKind::Internal, "change_cells: no cell kinds for set '" + p.set + "'");
        std::vector<std::uint8_t> need(cells, 0);
        std::uint64_t first_need = cells;
        for (std::uint64_t n = 0; n < cells; ++n)
            if (activates(n) && !model::is_updated(*kinds, layout, word(old.data(), n)) && model::is_updated(*kinds, layout, word(words.data(), n))) {
                need[n] = 1;
                if (first_need == cells) first_need = n;
            }
        const std::uint64_t listed = p.act != nullptr ? p.act->cells.size() : 0;
        if (listed > std::numeric_limits<std::uint32_t>::max())
            throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + p.set + "': " + std::to_string(listed) + " activation entries do not fit the 32-bit count of the kernel");
        if (p.act != nullptr && p.act->values.size() != listed * p.q)
            throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + p.set + "': " + std::to_string(p.act->values.size()) + " activation values for " + std::to_string(listed) +
                                                        " cells, " + std::to_string(p.q) + " each");
        for (std::uint64_t i = 0; i < listed; ++i) {
            const std::uint64_t n = p.act->cells[i];
            if (n >= cells || need[n] != 1)
                throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + p.set + "': cell " + (n < cells ? where(n) : std::to_string(n)) +
                                                            (n < cells && need[n] == 2 ? " is listed twice" : " does not become updated"));
            need[n] = 2;
        }
        for (std::uint64_t n = first_need; n < cells; ++n)
            if (need[n] == 1)
                throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + p.set + "': cell " + where(n) + " becomes updated and has no activation entry (MEM-20)");
    }
    if (std::memcmp(words.data(), old.data(), old.size()) == 0) return;

    bool enqueued = false;
    try {
        if (!m.celltype_next) {
            backend::BufferDesc d;
            d.bytes = ct_bytes;
            m.celltype_next = m.dev.allocate(d);
        }
        enqueued = true;
        (void)m.queue->write(*m.celltype_next, 0, ct_bytes, words.data());
        if (m.opts.geometry_fault != GeometryFault::no_refile)
            for (const Plan& p : plans) {
                m.built.program->kernel("refile_" + p.set).set("celltype_next", *m.celltype_next);
                if (split_block)
                    m.built.program->kernel("refile_" + p.set).set("owned_only", static_cast<std::uint32_t>(m.opts.geometry_fault == GeometryFault::refile_owned_only ? 1 : 0));
                m.launch_view(*m.find_info("refile_" + p.set), p.set);
            }
        const auto types = [&] { (void)m.queue->copy(*m.celltype_next, 0, ct, 0, ct_bytes); };
        const auto activate = [&] {
            const std::uint64_t idx_bytes = block.index64() ? 8 : 4;
            for (const Plan& p : plans) {
                if (p.act == nullptr || p.act->cells.empty()) continue;
                const std::uint64_t e = p.act->cells.size();
                ActBuffers& ab = m.act[p.set];
                if (e > ab.capacity) {
                    backend::BufferDesc dc, dv;
                    dc.bytes = e * idx_bytes;
                    dv.bytes = e * p.q * 4;
                    ab.cell = m.dev.allocate(dc);
                    ab.val = m.dev.allocate(dv);
                    ab.capacity = e;
                }
                std::vector<std::byte> list(static_cast<std::size_t>(e * idx_bytes));
                for (std::uint64_t i = 0; i < e; ++i) {
                    if (idx_bytes == 8) {
                        std::memcpy(list.data() + i * 8, &p.act->cells[i], 8);
                    } else {
                        const std::uint32_t c32 = static_cast<std::uint32_t>(p.act->cells[i]);
                        std::memcpy(list.data() + i * 4, &c32, 4);
                    }
                }
                (void)m.queue->write(*ab.cell, 0, list.size(), list.data());
                (void)m.queue->write(*ab.val, 0, e * p.q * 4, p.act->values.data());
                backend::Kernel& k = m.built.program->kernel("activate_" + p.set);
                k.set("act_cell_" + p.set, *ab.cell);
                k.set("act_val_" + p.set, *ab.val);
                k.set("act_count_" + p.set, static_cast<std::uint32_t>(e));
                Resolved r = m.resolve(ScheduledPass{"view", "activate_" + p.set, "cells", {}, {}});
                for (ParityArg& pa : r.parity) pa.add = m.phase_of(p.set);
                r.launch.dims = 1;
                r.launch.global = {(e + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
                r.launch.local = {m.opts.work_group, 1, 1};
                (void)m.enqueue(r, m.step);
            }
        };
        if (m.opts.geometry_fault == GeometryFault::store_before_types) {
            activate();
            types();
        } else {
            types();
            activate();
        }
        if (m.find_info("tag_wall_adjacent") != nullptr) {
            const Resolved r = m.resolve(ScheduledPass{"view", "tag_wall_adjacent", "cells", {}, {}});
            (void)m.enqueue(r, m.step);
        }
        m.invalidate_current();
        m.queue->finish();
    } catch (const std::exception& e) {
        if (enqueued) m.failure = e.what();
        throw;
    }
}

void Driver::Impl::setup_prologue(bool& enqueued) {
    Impl& m = *this;
    m.drop_ct_mirror();
    m.host_step(enqueued);
    m.drop_health();
    m.stale_celltype = false;
    if (m.lag && m.buffers.find("force_spread") != m.buffers.end()) {
        backend::Buffer& fs = *m.buffers.find("force_spread")->second;
        const std::vector<std::byte> zeros(fs.size());
        m.queue->write(fs, 0, zeros.size(), zeros.data()).wait();
        m.lag->stored_force_written(true);
    }
    m.step = m.ended = 0;
    m.series_handled = 0;
    m.started = true;
    const bool rephase = !std::equal(m.sched.sets.begin(), m.sched.sets.end(), m.initial_sets.begin(), m.initial_sets.end(),
                                     [](const SetParity& x, const SetParity& y) { return x.set == y.set && x.phase == y.phase; });
    if (rephase) {
        m.sched.sets = m.initial_sets;
        m.re_resolve();
    }
    m.kept.clear();
    std::fill(m.valid.begin(), m.valid.end(), std::nullopt);
    m.consumers.reset();
    m.apply_params(0);
    m.prepared.clear();
}

void Driver::setup() {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("setup");
    m.check_order("setup");
    m.check_not_segmented("setup()");
    m.drain_all_series();
    diag_->drain_all();
    const Clock::time_point t0 = Clock::now();
    bool enqueued = false;
    try {
        m.setup_prologue(enqueued);
        const std::size_t mom0 = m.setup_moments_start();
        std::size_t si = 0;
        for (const Resolved& r : m.setup_passes) {
            if (si++ == mom0) m.launch_body_velocity(0);
            enqueued = true;
            for (const std::string& w : r.field_writes) m.prepared.erase(w);
            (void)m.enqueue(r, 0);
            if (r.prepares) m.prepared.insert(r.field_writes.begin(), r.field_writes.end());
        }
        m.queue->flush();
    } catch (const std::exception& e) {
        if (enqueued) m.failure = e.what();
        m.host_window += seconds(t0, Clock::now());
        throw;
    }
    m.host_window += seconds(t0, Clock::now());
}

void Driver::run_pass_for_test(std::string_view pass) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("run_pass_for_test");
    const StepClass& cls = m.sched.step_class("writing");
    for (const ScheduledPass& p : cls.passes) {
        if (p.name != pass || (p.role != PassRole::pass && p.role != PassRole::fused)) continue;
        const Resolved r = m.resolve(p);
        m.apply_params(m.step);
        (void)m.enqueue(r, m.step);
        m.queue->finish();
        if (p.role == PassRole::fused) ++m.step;
        return;
    }
    throw Error(ErrorKind::InvalidArgument, "run_pass_for_test: the step class 'writing' has no pass '" + std::string(pass) + "'");
}

void Driver::run(std::uint64_t n, std::string_view step_class) {
    Impl& m = *impl_;
    m.begin_run();
    (void)m.sched.step_class(step_class);
    std::size_t idx = 0;
    while (m.sched.steps[idx].name != step_class) ++idx;
    const std::vector<Resolved>& passes = m.step_passes[idx];
    const bool passes_writing = m.sched.steps[idx].flavour == model::Flavour::writing;
    const Clock::time_point t0 = Clock::now();
    double waited = 0.0;
    bool enqueued = false;
    const auto account = [&] {
        m.wait_window += waited;
        m.host_window += seconds(t0, Clock::now()) - waited;
    };
    try {
        const std::uint64_t t_end = m.step + n;
        while (m.step < t_end) {
            const std::uint64_t t = m.step;
            m.poll_health();
            m.wait_ahead(t, waited);
            m.launch_class(passes, t, enqueued);
            ++m.step;
            if (t == t_end - n) m.queue->flush();
            ++m.steps_window;
            if (passes_writing) ++m.writing_window;
            m.health_after_step(waited);
            m.series_after_step();
        }
        m.queue->flush();
        m.drain_particle_checks(waited);
    } catch (const std::exception& e) {
        if (enqueued && !is_numerical(e)) m.failure = e.what();
        account();
        throw;
    }
    account();
}

void Driver::run(std::uint64_t n) {
    Impl& m = *impl_;
    m.begin_run();
    diag_->begin_run(m.step);
    const Clock::time_point t0 = Clock::now();
    double waited = 0.0;
    bool enqueued = false;
    bool from_user = false;
    const auto account = [&] {
        m.wait_window += waited;
        m.host_window += seconds(t0, Clock::now()) - waited;
    };
    const auto serve = [&](std::size_t id, std::uint64_t t) {
        const Consumer& c = m.consumers.at(id);
        try {
            if (c.on_frame) {
                const CallbackScope scope(m.in_callback);
                m.callback_time = t;
                c.on_frame(t);
            }
            if (c.on_sample) {
                const CallbackScope scope(m.in_callback);
                m.callback_time = t;
                c.on_sample(*this, t);
            }
        } catch (...) {
            m.consumers.served(id, t);
            throw;
        }
        m.consumers.served(id, t);
    };
    const auto serve_all = [&](std::span<const std::size_t> ids, std::uint64_t t, bool only_valid) {
        bool any = false;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (only_valid && !m.all_valid(ids[i], t)) continue;
            try {
                serve(ids[i], t);
                any = true;
            } catch (...) {
                from_user = true;
                for (++i; i < ids.size(); ++i) {
                    if (only_valid && !m.all_valid(ids[i], t)) continue;
                    try {
                        serve(ids[i], t);
                    } catch (...) {
                    }
                }
                try {
                    m.queue->flush();
                } catch (const std::exception& e) {
                    m.failure = e.what();
                }
                throw;
            }
        }
        return any;
    };
    try {
        const std::uint64_t t_end = m.step + n;
        bool first_step = true;
        while (m.step < t_end) {
            const std::uint64_t t = m.step;
            m.poll_health();
            m.wait_ahead(t, waited);
            std::span<const std::size_t> due = m.consumers.due(t);
            {
                std::vector<std::size_t> up;
                bool stale = false;
                for (const std::size_t id : due)
                    if (m.consumers.at(id).bring_up) {
                        up.push_back(id);
                        stale = stale || !m.all_valid(id, t);
                    }
                if (!up.empty()) {
                    if (stale) {
                        enqueued = true;
                        m.run_moments(t);
                    }
                    (void)serve_all(up, t, false);
                    due = m.consumers.due(t);
                }
            }
            if (serve_all(due, t, true)) due = m.consumers.due(t);
            std::size_t cls = m.idx_lean != npos ? m.idx_lean : m.idx_writing;
            if (!due.empty()) {
                bool halo = false;
                for (const std::size_t id : due) halo = halo || m.consumers.at(id).halo;
                cls = halo ? m.idx_halo : m.idx_writing;
            }
            if (cls == npos) throw Error(ErrorKind::Configuration, "ARCH-19: the schedule has no step class for step " + std::to_string(t) + (due.empty() ? " (lean or writing)" : " (writing or writing+halo)"));
            m.launch_class(m.step_passes[cls], t, enqueued);
            ++m.step;
            if (first_step && !m.caller_flushes) m.queue->flush();
            first_step = false;
            ++m.steps_window;
            m.health_after_step(waited);
            m.series_after_step();
            if (!due.empty()) {
                ++m.writing_window;
                (void)serve_all(due, t, false);
            }
        }
        const std::span<const std::size_t> end_due = m.consumers.due(m.step);
        if (!end_due.empty()) {
            bool stale = false;
            for (const std::size_t id : end_due) stale = stale || !m.all_valid(id, m.step);
            if (stale) {
                enqueued = true;
                m.run_moments(m.step);
            }
            (void)serve_all(end_due, m.step, false);
        }
        if (!m.caller_flushes) m.queue->flush();
        m.drain_particle_checks(waited);
    } catch (const std::exception& e) {
        if (enqueued && !from_user && !is_numerical(e)) m.failure = e.what();
        account();
        throw;
    }
    account();
}

lagrangian::ParticleSet& Driver::particle_set() {
    if (!impl_->lag) throw Error(ErrorKind::InvalidArgument, "EXT-44: the model has no particle set (module 'particles') or the driver was built without allow_lagrangian");
    return impl_->lag->set();
}

void Driver::check_particle_health() {
    impl_->poll_particles();
}

RunStats Driver::finish() {
    Impl& m = *impl_;
    m.check_failure();
    m.wait_all();
    m.kept.clear();
    while (!m.health_pending.empty()) m.take_health_front();
    m.poll_particles();
    const Clock::time_point now = Clock::now();
    const model::BlockGeometry& b = m.built.registry.fields.block();
    RunStats s;
    s.step = m.step;
    s.steps = m.steps_window;
    s.writing_steps = m.writing_window;
    s.moments_passes = m.moments_window;
    s.cells = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    s.wall_seconds = seconds(m.window_start, now);
    s.host_seconds = m.host_window;
    s.wait_seconds = m.wait_window;
    m.window_start = now;
    m.steps_window = 0;
    m.writing_window = 0;
    m.moments_window = 0;
    m.host_window = 0.0;
    m.wait_window = 0.0;
    return s;
}

std::uint64_t Driver::step() const {
    impl_->check_failure();
    return impl_->step;
}

bool Driver::failed() const { return !impl_->failure.empty(); }

void Driver::settle() noexcept {
    if (failed()) return;
    try {
        impl_->wait_all();
    } catch (...) {   // `ended` stays
    }
}

std::uint64_t Driver::known_step(bool others_failed) const { return impl_->failure.empty() && !others_failed ? impl_->step : impl_->ended; }

double Driver::setup_speed() const { return impl_->u_max; }
void Driver::set_patch_speed(double u) { impl_->patch_speed = u; }

static bool same_float_bits(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<std::uint32_t>(static_cast<float>(a[i])) != std::bit_cast<std::uint32_t>(static_cast<float>(b[i]))) return false;
    return true;
}

std::optional<Reassembly> Driver::prepare_parameter(std::string_view name, const std::vector<double>& value) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_parameter", "ARCH-41");
    ParamState& p = m.settable_param(name);
    check_constant(value, *p.decl, p.module, m.two_d_lattice());
    if (!p.folded || same_float_bits(p.constant, value)) return std::nullopt;
    model::ModelConfig cfg = m.built.config;
    cfg.params[p.name] = model::ParamValue{value, true};
    return prepare_reassembly(m.dev, m.built, std::move(cfg));
}

void Driver::set_parameter(std::string_view name, std::vector<double> value) {
    std::optional<Reassembly> r = prepare_parameter(name, value);
    set_parameter(name, std::move(value), std::move(r));
}

void Driver::set_parameter(std::string_view name, std::vector<double> value, std::optional<Reassembly> prepared) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_parameter", "ARCH-41");
    ParamState& p = m.settable_param(name);
    check_constant(value, *p.decl, p.module, m.two_d_lattice());
    if (p.folded && !same_float_bits(p.constant, value) && !prepared)
        throw Error(ErrorKind::Internal, "set_parameter: the folded parameter '" + p.name + "' changes without a prepared re-assembly");
    {
        std::vector<Warning> fresh;
        Impl::add_new(fresh, m.value_warnings(p, value, m.step, std::nullopt), m.records);
        m.note_warnings(std::move(fresh));
    }
    if (p.table || p.constant != value) m.invalidate_current();
    if (prepared) {
        m.queue->finish();
        commit_reassembly(m.built, std::move(*prepared));
    }
    p.constant = std::move(value);
    p.table.reset();
    p.pending = true;
}

void Driver::set_parameter(std::string_view name, ParamTable table) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("set_parameter", "ARCH-41");
    ParamState& p = m.settable_param(name);
    check_table(table, *p.decl, p.module, m.two_d_lattice());
    {
        std::vector<Warning> fresh;
        for (std::size_t k = 0; k < table.times.size(); ++k) {
            const double tk = std::min(std::ceil(std::max(0.0, table.times[k])), 9.0e18);
            Impl::add_new(fresh, m.value_warnings(p, table.values[k], static_cast<std::uint64_t>(tk), table.times[k]), m.records);
        }
        m.note_warnings(std::move(fresh));
    }
    m.invalidate_current();
    p.table = std::move(table);
}

std::vector<std::string> Driver::warnings() const {
    std::vector<std::string> texts;
    for (const Warning& w : impl_->records) texts.push_back(w.text);
    return texts;
}

std::vector<Warning> Driver::warning_records() const { return impl_->records; }

void Driver::set_fs_user_types() { impl_->fs_user_types = true; }
void Driver::add_host_warning(std::string requirement, std::string text) { impl_->external_host_warnings.push_back(model::HostWarning{std::move(requirement), std::move(text)}); }

std::string Driver::describe() const {
    const Impl& m = *impl_;
    std::vector<Consumer> live;
    for (std::size_t id = 0; id < m.consumer_slots.size(); ++id) {
        try {
            live.push_back(m.consumers.at(id));
        } catch (const Error&) {
        }
    }
    DescribeContext ctx;
    ctx.work_group = m.opts.work_group;
    ctx.consumers = live;
    for (const ParamState& p : m.params)
        if (p.name == "reg_sigma" && !p.table && p.constant.size() == 1) ctx.reg_sigma = p.constant[0];
        else if (p.name == "cum_omega_bulk" && !p.table && p.constant.size() == 1) ctx.cum_omega_bulk = p.constant[0];
    for (const model::FieldSpec& f : m.built.registry.fields.fields()) {
        const auto it = m.sparse.find(f.name);
        if (it != m.sparse.end()) ctx.sparse.push_back({f.name, it->second.entries});
    }
    if (const std::vector<std::string> red = m.reduction_names(); !red.empty()) {
        const std::uint64_t L = m.opts.reduce_work_group;
        std::string names;
        for (const std::string& n : red) names += (names.empty() ? "" : ", ") + n;
        ctx.reductions = "reductions: " + names + ", work group " + std::to_string(L) + ", partial sums " +
                         std::to_string(L == 0 ? 0 : (m.owned_cells() + L - 1) / L * m.reduction_components() * 16) + " bytes";
        if (L != 0 && m.find_info("fwall_f") != nullptr)
            ctx.reductions += ", fwall partial sums " + std::to_string(m.fwall_part_bytes(1)) + " bytes per body (" + std::to_string(m.fw_part ? m.fw_part->size() : 0) + " held)";
    }
    std::string text = turbolbm::sim::describe(m.sched, m.built.registry, m.built.config, ctx);
    const std::string storage = m.built.storage.line();
    if (!storage.empty()) text += storage + '\n';
    if (m.has_health_kernel()) {
        const std::uint64_t L = m.opts.reduce_work_group;
        text += "health: " + m.health_kernel + ", health_combine every " + std::to_string(m.opts.health_interval) + " steps, |u| limit " + g6(m.opts.health_velocity) +
                ", population bound 2 - 2^-11, partial sums " + std::to_string(L == 0 ? 0 : m.health_groups() * model::kHealthComponents * 8) + " bytes\n";
    }
    return text;
}

HealthReport Driver::check_health() {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("check_health", "IO-14");
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "ARCH-30: check_health() before setup()");
    m.poll_particles();
    if (!m.has_health_kernel()) throw Error(ErrorKind::InvalidArgument, "ARCH-30: the program has no health check (module observe.health)");
    m.check_lists_current();
    const std::uint32_t slot = Impl::kHealthRing;
    backend::Event e = m.launch_health(slot, m.step);
    e.wait();
    return m.decode_health(slot, m.step);
}

void Driver::require_healthy() {
    if (!impl_->has_health_kernel()) return;
    const HealthReport r = check_health();
    if (!r.ok()) impl_->fail_health(r);
}

std::optional<HealthReport> Driver::health_failure() const { return impl_->health_fail; }

Segment Driver::next_segment(std::string_view record) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("next_segment");
    if (!m.opts.segments) throw Error(ErrorKind::InvalidArgument, "ARCH-20: next_segment needs DriverOptions::segments");
    const bool is_setup = record == "setup";
    const bool is_moments = record == "moments";
    bool enqueued = false;
    if (!m.seg_open) {
        std::size_t idx = npos;
        if (is_moments) {
            m.check_lists_current();
            if (m.moments_passes.empty()) throw Error(ErrorKind::Configuration, "ARCH-19: the schedule has no moments sequence (no moments-only kernel)");
        } else if (!is_setup) {
            m.check_lists_current();
            m.check_series_valid();
            (void)m.sched.step_class(record);
            idx = 0;
            while (m.sched.steps[idx].name != record) ++idx;
        } else {
            m.drain_all_series();
        }
        try {
            if (is_setup) {
                m.setup_prologue(enqueued);
            } else if (is_moments) {
                m.apply_params(m.step);
                m.launch_body_velocity(m.step);
            } else {
                double waited = 0.0;
                m.wait_ahead(m.step, waited);
                m.apply_params(m.step);
                m.launch_body_velocity(m.step);
                if (m.body_deferral()) m.sample_series_due(m.step);
            }
        } catch (const std::exception& e) {
            if (enqueued) m.failure = e.what();
            throw;
        }
        m.seg_open = true;
        m.seg_record = std::string(record);
        m.seg_class = idx;
        m.seg_pos = 0;
        m.seg_event.reset();
    } else if (m.seg_record != record) {
        throw Error(ErrorKind::InvalidArgument, "ARCH-20: next_segment('" + std::string(record) + "') while the record '" + m.seg_record + "' is open");
    }
    const std::vector<Resolved>& passes = is_setup ? m.setup_passes : is_moments ? m.moments_passes : m.step_passes[m.seg_class];
    const std::uint64_t t = is_setup ? 0 : m.step;
    try {
        while (m.seg_pos < passes.size()) {
            const Resolved& r = passes[m.seg_pos++];
            if (r.exchange != nullptr) {
                Segment seg;
                seg.exchange = r.exchange;
                seg.t = t;
                for (const ParityRef& p : r.exchange->parity) seg.parity.emplace_back(p.set, static_cast<std::uint32_t>((t + p.shift + m.phase_of(p.set)) & 1u));
                m.queue->flush();
                return seg;
            }
            enqueued = true;
            if (is_setup && m.seg_pos - 1 == m.setup_moments_start()) m.launch_body_velocity(0);
            for (const std::string& w : r.field_writes) m.prepared.erase(w);
            backend::Event ev = m.enqueue(r, t);
            if (is_setup) {
                if (r.prepares) m.prepared.insert(r.field_writes.begin(), r.field_writes.end());
            } else if (!is_moments) {
                m.seg_event = std::move(ev);
            }
        }
        m.queue->flush();
        if (is_moments) {
            ++m.moments_window;
        } else if (!is_setup) {
            if (t % std::max<std::uint64_t>(m.opts.event_stride, 1) == 0 && m.seg_event) m.kept.emplace_back(t, *m.seg_event);
            ++m.step;
            ++m.steps_window;
            if (m.sched.steps[m.seg_class].flavour == model::Flavour::writing) ++m.writing_window;
            if (!m.body_deferral())
                for (auto& [id, s] : m.series) {
                    if (m.step < s.cfg.start || (m.step - s.cfg.start) % s.cfg.every != 0) continue;
                    m.launch_series_sample(s);
                    s.pending.push_back(m.step);
                }
        }
    } catch (const std::exception& e) {
        if (enqueued) m.failure = e.what();
        throw;
    }
    m.seg_open = false;
    m.seg_event.reset();
    Segment done;
    done.t = t;
    return done;
}

std::uint32_t Driver::next_parity(std::string_view set) const {
    const Impl& m = *impl_;
    const model::FieldSpec* f = m.built.registry.fields.find(set);
    if (f == nullptr || f->kind != model::FieldKind::ddf) throw Error(ErrorKind::InvalidArgument, "next_parity: '" + std::string(set) + "' is not a population set");
    return static_cast<std::uint32_t>((m.step + m.phase_of(std::string(set))) & 1u);
}

backend::Queue& Driver::queue() {
    impl_->check_usable();
    return *impl_->queue;
}

backend::Kernel& Driver::kernel(std::string_view name) {
    impl_->check_cells_due();
    if (impl_->find_info(name) == nullptr) throw Error(ErrorKind::InvalidArgument, "driver: the program has no kernel '" + std::string(name) + "'");
    return impl_->built.program->kernel(name);
}

backend::Buffer& Driver::buffer(std::string_view field) {
    impl_->check_cells_due();
    return impl_->field_buffer(field);
}

#include "sim/core/driver_segments_front.inl"

}

#include "sim/core/driver_bodies.inl"
