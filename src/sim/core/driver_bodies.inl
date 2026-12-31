// Implements spec chapter 08 IO-6 (a) to (c) and chapter 03 MEM-20 (work package M3-11a, docs/briefs/M3.md "M3-11 Moving bodies", fix round rulings 65 to 72): Driver::body_densities, Driver::move_body and the per-frame launch of the wall velocity of the body cells.
// Implements spec chapter 05 section 1.4 "Moving bodies" (EXT-50) and section 1.4B (work package M4-5): Driver::body_temperatures, Driver::move_body with the activation temperature T_a of a scalar (thermal) set, the temperature of the
// cells covered by a fixed-temperature body, and the amended ruling 67 (a move changes the groups kind and thermal_kind).
// This file is included by driver.cpp (it needs the private Driver::Impl); it is not a translation unit of its own.
// Host work of a move (ruling 72): no readback of a field, no scan of the grid. The host keeps a mirror of the cell types (read once, then kept by the moves; every other writer drops it), the rule tags are recomputed
// over the changed cells and their neighbours only, the lists body_cells and body_id and the rule lists (outlet_u_prev) are merged, and the changed words are written to the device as runs of consecutive cells.

#include "model/registry/celltype.hpp"
#include "model/registry/sparse.hpp"

namespace turbolbm::sim {

namespace {

// The state the body functions keep between calls.
struct BodyState {
    struct Lists {
        std::unique_ptr<backend::Buffer> cell, val;
        std::uint64_t capacity = 0;   // entries
    };
    Lists density;                                     // body_densities: cells, densities
    Lists cover;                                       // M4-5 (EXT-50): the covered cells of a fixed-temperature body (the value T_w is a kernel argument)
    std::map<std::string, Lists, std::less<>> store;   // per set: cells, rho_a of the activation
    bool checked = false, has_velocity = false;        // the program has the kernel body_velocity
    Resolved velocity;                                 // its pass (resolved once)
    std::vector<std::byte> mirror;                     // the cell types as the host knows them (padded block, element width)
    std::array<bool, 3> per{true, true, true};         // body_periodic, inferred from the mirror
    bool per_ok = false;
    std::unique_ptr<backend::Buffer> scatter;          // M3-11c: the (cell, word) pairs of a move, one upload; grown, never reallocated per move
    std::uint64_t scatter_bytes = 0;
    bool has_validated = false;                        // check_move_body passed for the move with this fingerprint
    std::uint64_t validated = 0;
    std::uint64_t gen = 0;                             // M3-11c stage 2: the generation of the cell-type and list state; every writer advances it, a prepared move is valid for one generation
    bool mirror_ok = false;                            // the mirror and the buffer celltype_next equal the device buffer (but for the tag wall_adjacent)
};

BodyState& body_state(std::shared_ptr<void>& p) {
    if (!p) p = std::make_shared<BodyState>();
    return *static_cast<BodyState*>(p.get());
}

std::uint32_t word_at(const std::byte* base, std::uint64_t n, std::size_t width) {
    std::uint32_t w = 0;
    std::memcpy(&w, base + n * width, width);   // little endian
    return w;
}
void put_word(std::byte* base, std::uint64_t n, std::size_t width, std::uint32_t w) { std::memcpy(base + n * width, &w, width); }

// The cell indices of a list in the index width of the block.
std::vector<std::byte> index_bytes(std::span<const std::uint64_t> cells, bool index64) {
    std::vector<std::byte> out(cells.size() * (index64 ? 8 : 4));
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (index64) {
            std::memcpy(out.data() + i * 8, &cells[i], 8);
        } else {
            const std::uint32_t c32 = static_cast<std::uint32_t>(cells[i]);
            std::memcpy(out.data() + i * 4, &c32, 4);
        }
    }
    return out;
}

// Grows the two buffers of `l` to `e` entries (index width, 4 bytes).
void grow(backend::Device& dev, BodyState::Lists& l, std::uint64_t e, std::uint64_t idx_bytes) {
    if (e <= l.capacity) return;
    backend::BufferDesc dc, dv;
    dc.bytes = e * idx_bytes;
    dv.bytes = e * 4;
    l.cell = dev.allocate(dc);
    l.val = dev.allocate(dv);
    l.capacity = e;
}

// The lists of a prepared move.
struct NewList {
    std::string field;
    std::vector<std::uint64_t> cells;
    std::vector<std::byte> payload;
};
struct RuleChange {
    std::string field;
    std::vector<std::uint64_t> removed, added;
};
struct PlanData {
    std::string set;
    bool scalar = false;              // M4-5 (EXT-50): a scalar (thermal) set: its activation value is T_a, not rho_a
    std::vector<std::uint64_t> act;   // padded owned cells that become fluid
    std::vector<std::size_t> pos;     // their positions in the conversion (the index of rho_a or T_a)
};

// The wall velocity u_a of IO-6 (a) at a cell of body `id` at the driver time (host, f32, the operations of the kernel); the start of a new entry of a list that is initialised from u. `Im` is the driver's Impl.
template <class Im>
std::array<float, 3> body_wall_u(Im& m, const model::BlockGeometry& block, const turbolbm::Lattice* lat, const std::array<bool, 3>& per, std::uint64_t n, std::uint32_t id) {
    const std::array<std::uint32_t, 3> c = block.coords(n), pad = block.pad();
    const auto param = [&](const char* q) {
        const ParamState* p = m.find_param("body" + std::to_string(id) + "_" + q);
        std::array<float, 3> v{0.0f, 0.0f, 0.0f};
        if (p != nullptr) {
            const std::vector<double> d = p->table ? evaluate(*p->table, m.step) : p->constant;
            for (std::size_t a = 0; a < 3 && a < d.size(); ++a) v[a] = static_cast<float>(d[a]);
        }
        return v;
    };
    const std::array<float, 3> U = param("U"), Om = param("Omega"), R = param("R");
    float r[3] = {0.0f, 0.0f, 0.0f};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::int64_t g = m.force_extent[a] != 0 ? m.force_extent[a] : block.owned[a];
        std::int64_t gi = static_cast<std::int64_t>(c[a]) - pad[a] + m.opts.origin[a];
        gi = ((gi % g) + g) % g;
        const float gf = static_cast<float>(g);
        if (per[a]) {
            r[a] = static_cast<float>(gi) - (R[a] - gf * std::floor(R[a] / gf));
            if (r[a] > gf / 2.0f) r[a] -= gf;
            if (r[a] < -(gf / 2.0f)) r[a] += gf;
        } else {
            r[a] = static_cast<float>(gi) - R[a];
        }
    }
    if (lat->dim == 2) return std::array<float, 3>{U[0] - Om[2] * r[1], U[1] + Om[2] * r[0], 0.0f};
    return std::array<float, 3>{U[0] + (Om[1] * r[2] - Om[2] * r[1]), U[1] + (Om[2] * r[0] - Om[0] * r[2]), U[2] + (Om[0] * r[1] - Om[1] * r[0])};
}

}  // namespace

struct PreparedMove::Data {
    std::uint32_t body = 0;
    std::uint64_t generation = 0;
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> words;
    std::vector<PlanData> plans;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> delta;   // (cell, final word) of the converted and the retagged cells
    std::vector<std::uint32_t> pairs;                             // delta as the pairs of the scatter kernel
    std::vector<NewList> user_lists;                              // body_cells, body_id when they change
    std::vector<model::SparseList> user_sparse;                   // the same with their hash tables
    std::vector<RuleChange> rules;                                // rule lists whose membership changes
    bool has_centroids = false;                                   // body_id changes: the centroids of its ids, summed in prepare_move
    std::map<std::uint32_t, std::array<double, 3>> centroids;
};
PreparedMove::PreparedMove() = default;
PreparedMove::~PreparedMove() = default;
PreparedMove::PreparedMove(PreparedMove&&) noexcept = default;
PreparedMove& PreparedMove::operator=(PreparedMove&&) noexcept = default;

namespace {

// FNV-1a over a conversion list (body, cells, words): the identity of a move that has been checked.
std::uint64_t fingerprint(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) {
    std::uint64_t h = 1469598103934665603ull ^ body;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        h = (h ^ cells[i]) * 1099511628211ull;
        h = (h ^ words[i]) * 1099511628211ull;
    }
    return h;
}

// The cell-type bits a move does not compare: the kind, the rule tags and the tag wall_adjacent (rebuilt by the host step and the tag pass).
std::uint32_t tag_mask(const model::ModelRegistry& reg, const std::vector<const model::Module*>& modules) {
    std::uint32_t mask = 0;
    for (const model::Module* mod : modules)
        for (const model::BitGroupDecl& g : mod->celltypes)
            if (g.rule)
                if (const model::BitGroup* bg = reg.celltypes.find(g.name)) mask |= bg->mask();
    if (const model::BitGroup* bg = reg.celltypes.find("wall_adjacent")) mask |= bg->mask();
    return mask;
}

std::string cell_text(const model::BlockGeometry& block, std::uint64_t n) {
    const std::array<std::uint32_t, 3> c = block.coords(n), pad = block.pad();
    return "(" + std::to_string(static_cast<std::int64_t>(c[0]) - pad[0]) + ", " + std::to_string(static_cast<std::int64_t>(c[1]) - pad[1]) + ", " + std::to_string(static_cast<std::int64_t>(c[2]) - pad[2]) + ")";
}

// Ruling 67: the legal conversions of body `body`. Nothing is changed.
void validate_conversions(const model::ModelRegistry& reg, const std::vector<const model::Module*>& modules, const model::BlockGeometry& block, const std::vector<std::byte>& mirror, std::size_t width,
                          const std::vector<std::uint64_t>& list_cells, const std::vector<std::byte>& list_payload, std::uint32_t body, std::span<const std::uint64_t> cells,
                          std::span<const std::uint32_t> words) {
    const model::BitGroup* kind = reg.celltypes.find("kind");
    if (kind == nullptr) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body needs the cell-type group kind");
    const std::uint32_t kf = kind->code("fluid"), km = kind->code("moving_wall"), kmask = kind->mask();
    const model::BitGroup* tk = reg.celltypes.find("thermal_kind");   // M3 ruling 67 amended (R4-05-4): a move changes the groups kind and thermal_kind
    const std::uint32_t tkmask = tk != nullptr ? tk->mask() : 0u;
    const std::uint32_t other = ~(kmask | tkmask | tag_mask(reg, modules));
    const auto fail = [&](std::size_t i, const std::string& why) {   // the text is built only on failure
        throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body, cell " + cell_text(block, cells[i]) + ": " + why);
    };
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::uint32_t o = word_at(mirror.data(), cells[i], width), w = words[i];
        const std::uint32_t ko = o & kmask, kn = w & kmask;
        if ((ko != kf && ko != km) || (kn != kf && kn != km)) fail(i, "only a conversion between the kinds fluid and moving_wall is allowed");
        if (ko == kn) {
            if (((o ^ w) & tkmask) != 0 && ((o ^ w) & other) == 0)
                fail(i, "only the group thermal_kind changes; a change of thermal_kind alone is a cell-type request of a module, not a re-voxelisation (EXT-50)");
            fail(i, "the kind does not change");
        }
        if (((o ^ w) & other) != 0) fail(i, tk != nullptr ? "a bit group other than kind and thermal_kind changes" : "a bit group other than kind changes");
        if (tk != nullptr) {   // EXT-50: a covered cell takes the thermal_kind of the body, an uncovered cell thermal_kind adiabatic (code 0)
            const std::uint32_t tn = w & tkmask;
            if (kn == kf && tn != 0u) fail(i, "an uncovered cell takes thermal_kind adiabatic (code 0), the word has another value (EXT-50)");
            if (kn == km && tn == tk->code("conjugate")) fail(i, "the thermal_kind of a body is conjugate solid, which is refused (05-Q16: conjugate heat transfer is not in version 1)");
            if (kn == km && tn != tk->code("adiabatic") && tn != tk->code("fixed")) fail(i, "the thermal_kind of a body is adiabatic or fixed temperature (EXT-50)");
        }
        if (ko == km) {
            const auto at_id = std::lower_bound(list_cells.begin(), list_cells.end(), cells[i]);
            // a cell that is not listed has no fluid neighbour in the storage (interior of a body, or at the edge of the storage of a block): its owner is not recorded and the conversion is accepted
            if (at_id != list_cells.end() && *at_id == cells[i]) {
                std::uint32_t id = 0;
                std::memcpy(&id, list_payload.data() + static_cast<std::size_t>(at_id - list_cells.begin()) * 4, 4);
                if (id != body) fail(i, "the cell belongs to body " + std::to_string(id) + ", not to body " + std::to_string(body));
            }
        }
    }
}

}  // namespace

void Driver::Impl::ensure_ct_mirror() {
    BodyState& b = body_state(moving);
    if (b.mirror_ok) return;
    backend::Buffer& ct = field_buffer("celltype");
    queue->finish();
    b.mirror = read_buffer(ct, ct.size());
    if (!celltype_next) {
        backend::BufferDesc d;
        d.bytes = ct.size();
        celltype_next = dev.allocate(d);
    }
    (void)queue->copy(ct, 0, *celltype_next, 0, ct.size());   // once: celltype_next equals the cell types; the moves keep it so
    queue->finish();
    b.mirror_ok = true;
}

std::array<bool, 3> Driver::Impl::body_periodic() {
    if (opts.periodic) return *opts.periodic;
    ensure_ct_mirror();   // inferred: an axis is not periodic when both of its end faces consist of stationary walls
    BodyState& b = body_state(moving);
    if (b.per_ok) return b.per;
    const model::BitGroup* kind = built.registry.celltypes.find("kind");
    const model::BlockGeometry& block = built.registry.fields.block();
    const std::size_t width = model::elem_bytes(built.registry.celltypes.elem());
    const std::array<std::uint32_t, 3> pad = block.pad();
    std::array<bool, 3> per{true, true, true};
    if (kind == nullptr) return per;
    for (std::size_t a = 0; a < 3; ++a) {
        if (block.owned[a] < 2 || block.split[a]) continue;
        bool walls = true;
        for (const std::uint32_t at : {std::uint32_t{0}, block.owned[a] - 1}) {
            const std::size_t u = (a + 1) % 3, v = (a + 2) % 3;
            for (std::uint32_t j = 0; j < block.owned[u] && walls; ++j)
                for (std::uint32_t i = 0; i < block.owned[v] && walls; ++i) {
                    std::uint32_t c[3];
                    c[a] = at + pad[a];
                    c[u] = j + pad[u];
                    c[v] = i + pad[v];
                    walls = (word_at(b.mirror.data(), block.index(c[0], c[1], c[2]), width) & kind->mask()) == kind->code("wall");
                }
        }
        per[a] = !walls;
    }
    b.per = per;
    b.per_ok = true;
    return per;
}

void Driver::Impl::bump_body_generation() {
    if (!moving) return;
    BodyState& b = body_state(moving);
    ++b.gen;
    b.has_validated = false;   // a list changed: the check of the last conversion no longer holds
}

void Driver::Impl::drop_ct_mirror() {
    if (!moving) return;
    BodyState& b = body_state(moving);
    b.mirror_ok = false;
    ++b.gen;
    b.has_validated = false;
    b.per_ok = false;
    b.mirror.clear();
}

void Driver::Impl::check_body_ids(std::span<const std::byte> payload) const {
    for (std::size_t e = 0; e * 4 + 4 <= payload.size(); ++e) {
        std::uint32_t id = 0;
        std::memcpy(&id, payload.data() + e * 4, 4);
        if (id < 1 || id > 3)
            throw Error(ErrorKind::InvalidArgument, "IO-6: the list body_cells has the body id " + std::to_string(id) + " at position " + std::to_string(e) + "; the ids of moving bodies are 1 to 3");
    }
}

// IO-6 (a), decision 5 and 8 of the brief: the wall velocity of the body cells, written before the first pass of the frame t (after the parameters of the frame are set).
void Driver::Impl::launch_body_velocity(std::uint64_t t) {
    if (!body_deferral()) return;
    BodyState& b = body_state(moving);
    const auto it = sparse.find("body_cells");
    if (it == sparse.end() || it->second.entries == 0) return;
    const model::BlockGeometry& block = built.registry.fields.block();
    static constexpr const char* o_names[3] = {"bv_ox", "bv_oy", "bv_oz"};
    static constexpr const char* g_names[3] = {"bv_gx", "bv_gy", "bv_gz"};
    static constexpr const char* p_names[3] = {"bv_px", "bv_py", "bv_pz"};
    const std::array<bool, 3> per = body_periodic();
    for (std::size_t a = 0; a < 3; ++a) {
        b.velocity.kernel->set(p_names[a], static_cast<std::int32_t>(per[a] ? 1 : 0));
        b.velocity.kernel->set(o_names[a], opts.origin[a]);
        b.velocity.kernel->set(g_names[a], static_cast<std::int32_t>(force_extent[a] != 0 ? force_extent[a] : block.owned[a]));
    }
    b.velocity.launch.dims = 1;
    b.velocity.launch.global = {(it->second.entries + opts.work_group - 1) / opts.work_group * opts.work_group, 1, 1};
    b.velocity.launch.local = {opts.work_group, 1, 1};
    (void)enqueue(b.velocity, t);
}

bool Driver::Impl::body_deferral() {
    BodyState& b = body_state(moving);
    if (!b.checked) {
        b.checked = true;
        b.has_velocity = find_info("body_velocity") != nullptr;
        if (b.has_velocity) b.velocity = resolve(ScheduledPass{"view", "body_velocity", "cells", {}, {}});
    }
    return b.has_velocity;
}

// Ruling 102 (CORE-25): after the re-voxelisation that follows the pass that reached the driver time t, the wall velocity of the frame t is written and the series samples due at t are taken (once).
void Driver::sample_frame_series() {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("sample_frame_series", "IO-6");
    if (!m.started || m.seg_open || !m.body_deferral() || m.step <= m.series_handled) return;
    bool due = false;
    for (const auto& [id, sr] : m.series) due = due || (m.step >= sr.cfg.start && (m.step - sr.cfg.start) % sr.cfg.every == 0);
    if (!due) return;   // nothing to sample: the fields stay as the pass left them
    m.apply_params(m.step);
    m.launch_body_velocity(m.step);
    m.sample_series_due(m.step);
    m.queue->flush();
}

std::size_t Driver::pending_series_samples(std::size_t id) const {
    const auto it = impl_->series.find(id);
    return it == impl_->series.end() ? 0 : it->second.pending.size();
}

bool Driver::celltype_mirror_matches() {
    Impl& m = *impl_;
    m.check_usable();
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "IO-6: celltype_mirror_matches before setup()");
    const bool had = body_state(m.moving).mirror_ok;
    m.ensure_ct_mirror();
    BodyState& b = body_state(m.moving);
    if (!had) return true;   // read just now
    backend::Buffer& ct = m.field_buffer("celltype");
    m.queue->finish();
    const std::vector<std::byte> dev = m.read_buffer(ct, ct.size());
    const std::size_t width = model::elem_bytes(m.built.registry.celltypes.elem());
    std::uint32_t wa = 0;
    if (const model::BitGroup* bg = m.built.registry.celltypes.find("wall_adjacent")) wa = bg->mask();
    for (std::uint64_t n = 0; n * width < dev.size(); ++n)
        if (((word_at(dev.data(), n, width) ^ word_at(b.mirror.data(), n, width)) & ~wa) != 0) return false;
    return true;
}

namespace {

// The scalar (thermal) set of the model, the one with the kernel activation_scalar_<set>; empty without one.
std::string scalar_set_of(const BuiltModel& built) {
    for (const model::KernelInfo& k : built.source.kernels)
        if (k.role == model::KernelRole::view && k.name.rfind("activation_scalar_", 0) == 0) return k.name.substr(18);
    return "";
}

// body_densities (scalar = false: rho = (sum_i f_i) + 1, kernel activation_density_<set>) and body_temperatures (scalar = true: T = (sum_i g_i) + T_ref, kernel activation_scalar_<set>, EXT-50): the cells
// are owned and updated, the kernel reads the populations of the pass just completed (load_out), one blocking read of one float per cell.
template <class Im>
std::vector<float> activation_values(Im& m, std::string_view set, std::span<const std::uint64_t> cells, bool scalar) {
    const char* api = scalar ? "body_temperatures" : "body_densities";
    m.check_usable();
    m.check_outside_callback(api, "IO-6");
    const std::string name = std::string(scalar ? "activation_scalar_" : "activation_density_") + std::string(set);
    if (m.find_info(name) == nullptr)
        throw Error(ErrorKind::InvalidArgument, std::string(scalar ? "EXT-50" : "IO-6 (b)") + ": the program has no kernel '" + name + "' (module body.moving, " + (scalar ? "scalar" : "population") + " set '" + std::string(set) + "')");
    if (!m.started) throw Error(ErrorKind::InvalidArgument, std::string("IO-6 (b): ") + api + " before setup()");
    if (m.seg_open) throw Error(ErrorKind::InvalidArgument, std::string("IO-6 (b): ") + api + " inside a segment of a record (between records only)");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    const std::uint64_t padded = block.cells_padded();
    const std::array<std::uint32_t, 3> pad = block.pad();
    std::vector<float> out(cells.size(), 0.0f);
    if (cells.empty()) return out;
    m.ensure_ct_mirror();
    BodyState& b = body_state(m.moving);
    const model::SetKinds* kinds = nullptr;
    for (const model::SetKinds& sk : m.built.registry.kinds)
        if (sk.set == set) kinds = &sk;
    const model::CelltypeLayout& layout = m.built.registry.celltypes;
    const std::size_t width = model::elem_bytes(layout.elem());
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::string at = std::string("IO-6 (b): ") + api + ", position " + std::to_string(i) + " (cell " + std::to_string(cells[i]) + "): ";
        if (cells[i] >= padded) throw Error(ErrorKind::InvalidArgument, at + "the cell is outside the block");
        const std::array<std::uint32_t, 3> c = block.coords(cells[i]);
        for (std::size_t a = 0; a < 3; ++a)
            if (block.split[a] && (c[a] < pad[a] || c[a] >= pad[a] + block.owned[a])) throw Error(ErrorKind::InvalidArgument, at + "the cell is not owned by the block");
        if (kinds != nullptr && !model::is_updated(*kinds, layout, word_at(b.mirror.data(), cells[i], width))) throw Error(ErrorKind::InvalidArgument, at + "the cell is not updated (no populations)");
    }
    const std::uint64_t idx_bytes = block.index64() ? 8 : 4;
    grow(m.dev, b.density, cells.size(), idx_bytes);
    const std::vector<std::byte> list = index_bytes(cells, block.index64());
    (void)m.queue->write(*b.density.cell, 0, list.size(), list.data());   // blocking write on an in-order queue: `list` may be freed on return (and the reused buffer is written only after the kernels that read it)
    backend::Kernel& k = m.built.program->kernel(name);
    k.set("act_cell_" + std::string(set), *b.density.cell);
    k.set("act_rho_" + std::string(set), *b.density.val);
    k.set("act_count_" + std::string(set), static_cast<std::uint32_t>(cells.size()));
    Resolved r = m.resolve(ScheduledPass{"view", name, "cells", {}, {}});
    for (ParityArg& pa : r.parity) pa.add = m.phase_of(std::string(set));
    r.launch.dims = 1;
    r.launch.global = {(cells.size() + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
    r.launch.local = {m.opts.work_group, 1, 1};
    try {
        (void)m.enqueue(r, m.step);
        backend::Event e = m.queue->read(*b.density.val, 0, out.size() * sizeof(float), out.data());
        e.wait();
    } catch (const std::exception& ex) {
        m.failure = ex.what();
        throw;
    }
    return out;
}

}  // namespace

std::vector<float> Driver::body_densities(std::string_view set, std::span<const std::uint64_t> cells) { return activation_values(*impl_, set, cells, false); }

// Implements spec chapter 05 EXT-50: T(n) of the listed owned cells from the populations of the pass just completed, never from the temperature field.
std::vector<float> Driver::body_temperatures(std::string_view set, std::span<const std::uint64_t> cells) { return activation_values(*impl_, set, cells, true); }

bool Driver::has_scalar_set() const { return !scalar_set_of(impl_->built).empty(); }

// Implements spec chapter 05 EXT-50: the input temperature (the temperature field of the scalar set, f32) of owned cells at which it is an input (prescribed equilibrium); one small read per cell.
std::vector<float> Driver::body_input_temperatures(std::string_view set, std::span<const std::uint64_t> cells) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("body_input_temperatures", "IO-6");
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "EXT-50: body_input_temperatures before setup()");
    std::string field;
    for (const model::KernelInfo& k : m.built.source.kernels)
        if (k.name == "activation_cover_" + std::string(set))
            for (const model::KernelArg& a : k.args)
                if (a.src.kind == model::ArgSource::Kind::field) field = a.src.name;
    if (field.empty()) throw Error(ErrorKind::InvalidArgument, "EXT-50: the set '" + std::string(set) + "' has no temperature field");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    std::vector<float> out(cells.size(), 0.0f);
    if (cells.empty()) return out;
    for (std::size_t i = 0; i < cells.size(); ++i)
        if (cells[i] >= block.cells_padded()) throw Error(ErrorKind::InvalidArgument, "EXT-50: body_input_temperatures, cell " + std::to_string(cells[i]) + " is outside the block");
    BodyState& b = body_state(m.moving);
    const std::uint64_t idx_bytes = block.index64() ? 8 : 4;
    grow(m.dev, b.density, cells.size(), idx_bytes);
    const std::vector<std::byte> list = index_bytes(cells, block.index64());
    (void)m.queue->write(*b.density.cell, 0, list.size(), list.data());
    backend::Kernel& k = m.built.program->kernel("activation_input_" + std::string(set));
    k.set("inp_cell_" + std::string(set), *b.density.cell);
    k.set("inp_val_" + std::string(set), *b.density.val);
    k.set("inp_count_" + std::string(set), static_cast<std::uint32_t>(cells.size()));
    Resolved r = m.resolve(ScheduledPass{"view", "activation_input_" + std::string(set), "cells", {}, {}});
    r.launch.dims = 1;
    r.launch.global = {(cells.size() + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
    r.launch.local = {m.opts.work_group, 1, 1};
    (void)m.enqueue(r, m.step);
    m.queue->read(*b.density.val, 0, out.size() * sizeof(float), out.data()).wait();   // one device-to-host transfer for any number of cells
    return out;
}

void Driver::check_move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) {
    Impl& m = *impl_;
    m.check_usable();
    try {
        m.check_lists_current();
    } catch (const Error& e) {   // the lists or cell types were written since setup(): the move names IO-6
        throw Error(e.kind(), std::string("IO-6 (c): move_body: ") + e.what());
    }
    if (!m.started) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body before the first setup()");
    if (!m.is_sparse("body_cells")) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body needs the module body.moving");
    if (body == 0 || body > 3) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: body id " + std::to_string(body) + " (ids are 1 to 3)");
    if (words.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(words.size()) + " words");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const bool outside = cells[i] >= block.cells_padded(), unordered = i > 0 && cells[i] <= cells[i - 1];
        if (outside || unordered)
            throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body, position " + std::to_string(i) + " (cell " + std::to_string(cells[i]) + "): " + (outside ? "the cell is outside the block" : "the cells are not strictly ascending"));
    }
    if (cells.empty()) return;
    m.ensure_ct_mirror();
    BodyState& b = body_state(m.moving);
    const std::vector<std::uint64_t> no_cells;
    const std::vector<std::byte> no_bytes;
    const auto it = m.user_lists.find("body_cells");
    validate_conversions(m.built.registry, m.built.active.modules, block, b.mirror, model::elem_bytes(m.built.registry.celltypes.elem()), it != m.user_lists.end() ? it->second.first : no_cells,
                         it != m.user_lists.end() ? it->second.second : no_bytes, body, cells, words);
    b.validated = fingerprint(body, cells, words);   // move_body does not check again
    b.has_validated = true;
}

namespace {

// The lattice with the most directions among the sets of the plans (the hydrodynamic stencil of a model with a thermal set; its stencil contains the thermal one).
const turbolbm::Lattice* widest_lattice(const BuiltModel& built, const std::vector<PlanData>& plans) {
    const turbolbm::Lattice* lat = nullptr;
    for (const PlanData& p : plans)
        for (const model::Module* mod : built.active.modules)
            for (const model::SetDecl& sd : mod->sets)
                if (sd.name == p.set && (lat == nullptr || turbolbm::lattice(sd.lattice).q > lat->q)) lat = &turbolbm::lattice(sd.lattice);
    return lat;
}

}  // namespace

PreparedMove Driver::prepare_move(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("move_body", "IO-6");
    m.check_order("move_body");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    const bool split_block = block.split[0] || block.split[1] || block.split[2];
    if (split_block && !m.opts.segments) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body on a block split along an axis needs the segments mode of a block group");
    if (m.seg_open) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body inside a segment of a record (between records only)");
    if (m.built.modules == nullptr) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body needs the module registry of the built model");
    BodyState& b = body_state(m.moving);
    if (!(b.has_validated && b.validated == fingerprint(body, cells, words))) check_move_body(body, cells, words);   // ruling 67: once per move (the group has checked already)
    b.has_validated = false;
    if (cells.empty()) return PreparedMove();
    std::vector<std::byte>& mirror = b.mirror;
    const model::CelltypeLayout& layout = m.built.registry.celltypes;
    const std::size_t width = model::elem_bytes(layout.elem());
    const model::BitGroup* kind = layout.find("kind");
    const std::uint32_t kf = kind->code("fluid"), km = kind->code("moving_wall"), kmask = kind->mask();

    // ---- the host side: the plans per set, the neighbourhood of the change, the types, the rule tags, the lists; the mirror is restored when something throws ----
    std::vector<PlanData> plans;
    for (const model::KernelInfo& k : m.built.source.kernels)
        if (k.role == model::KernelRole::view && k.name.rfind("refile_", 0) == 0) {
            PlanData p;
            p.set = k.name.substr(7);
            p.scalar = p.set == scalar_set_of(m.built);   // EXT-50
            plans.push_back(std::move(p));
        }
    if (plans.empty()) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body: the program has no re-filing kernel");
    const auto owned = [&](std::uint64_t n) {
        const std::array<std::uint32_t, 3> c = block.coords(n), pad = block.pad();
        for (std::size_t a = 0; a < 3; ++a)
            if (block.split[a] && (c[a] < pad[a] || c[a] >= pad[a] + block.owned[a])) return false;
        return true;
    };
    std::vector<std::uint64_t> covered, uncovered;   // converted cells by direction
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const bool to_fluid = (words[i] & kmask) == kf;
        (to_fluid ? uncovered : covered).push_back(cells[i]);
        if (to_fluid && owned(cells[i]))
            for (PlanData& p : plans) {
                p.act.push_back(cells[i]);
                p.pos.push_back(i);
            }
    }

    const turbolbm::Lattice* lat = widest_lattice(m.built, plans);   // the neighbourhood of the change: the stencil of the hydrodynamic set (the thermal stencil is a subset, EXT-50)
    if (lat == nullptr) throw Error(ErrorKind::Internal, "move_body: the lattice of set '" + plans.front().set + "' is unknown");
    const std::array<std::uint32_t, 3> padded = block.padded();
    const auto neighbour = [&](std::uint64_t n, int k) -> std::optional<std::uint64_t> {
        const std::array<std::uint32_t, 3> c = block.coords(n);
        std::int64_t q[3];
        for (std::size_t a = 0; a < 3; ++a) {
            std::int64_t p = static_cast<std::int64_t>(c[a]) + lat->c[static_cast<std::size_t>(k)][a];
            const std::int64_t len = padded[a];
            if (block.split[a]) {
                if (p < 0 || p >= len) return std::nullopt;   // beyond the storage of a split axis
            } else {
                p = ((p % len) + len) % len;   // periodic wrap on an unsplit axis, as the generated index does
            }
            q[a] = p;
        }
        return block.index(static_cast<std::uint32_t>(q[0]), static_cast<std::uint32_t>(q[1]), static_cast<std::uint32_t>(q[2]));
    };
    std::vector<std::uint64_t> touched(cells.begin(), cells.end());   // the converted cells and their neighbours: the only cells whose rule bits or list membership can change
    for (const std::uint64_t n : cells)
        for (int k = 1; k < lat->q; ++k)
            if (const std::optional<std::uint64_t> j = neighbour(n, k)) touched.push_back(*j);
    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

    const std::vector<std::uint64_t> no_cells;
    const std::vector<std::byte> no_bytes;
    const model::FinaliseInput fin_in{*m.built.modules, m.built.active, m.built.registry, m.built.config, std::span<const std::byte>(mirror.data(), mirror.size()),
                                      [](std::string_view) -> std::vector<std::byte> { throw Error(ErrorKind::Internal, "move_body: the host retag reads no field"); }};
    std::vector<std::uint32_t> saved;
    for (const std::uint64_t n : touched) saved.push_back(word_at(mirror.data(), n, width));
    const std::map<std::string, std::vector<bool>> entries_old = model::host_entries(fin_in, mirror, touched);   // on the types before the change

    std::vector<std::pair<std::uint64_t, std::uint32_t>> delta;
    std::map<std::string, std::vector<bool>> entries_new;
    std::vector<NewList> new_lists;
    const auto restore_mirror = [&] {
        for (std::size_t i = 0; i < touched.size(); ++i) put_word(mirror.data(), touched[i], width, saved[i]);
    };
    const auto old_list = [&](const char* field, const std::vector<std::uint64_t>*& c, const std::vector<std::byte>*& p) {
        const auto it = m.user_lists.find(field);
        c = it != m.user_lists.end() ? &it->second.first : &no_cells;
        p = it != m.user_lists.end() ? &it->second.second : &no_bytes;
    };
    try {
        for (std::size_t i = 0; i < cells.size(); ++i) {
            put_word(mirror.data(), cells[i], width, words[i]);
        }
        model::host_retag(fin_in, mirror, touched);   // the rule tags over the neighbourhood only
        entries_new = model::host_entries(fin_in, mirror, touched);
        for (std::size_t i = 0; i < touched.size(); ++i) {
            const std::uint32_t w = word_at(mirror.data(), touched[i], width);
            if (w != saved[i]) delta.emplace_back(touched[i], w);
        }

        // body_cells: kind moving_wall with a neighbour of kind fluid; a kept entry keeps its id, a covered cell gets `body`, a wall cell that only now has a fluid neighbour inherits the id of a listed neighbour
        const std::vector<std::uint64_t>* oc = nullptr;
        const std::vector<std::byte>* op = nullptr;
        old_list("body_cells", oc, op);
        const auto old_id = [&](std::uint64_t n) -> std::optional<std::uint32_t> {
            const auto at = std::lower_bound(oc->begin(), oc->end(), n);
            if (at == oc->end() || *at != n) return std::nullopt;
            std::uint32_t id = 0;
            std::memcpy(&id, op->data() + static_cast<std::size_t>(at - oc->begin()) * 4, 4);
            return id;
        };
        const auto in_list = [&](std::uint64_t n) {
            if ((word_at(mirror.data(), n, width) & kmask) != km) return false;
            for (int k = 1; k < lat->q; ++k) {
                const std::optional<std::uint64_t> j = neighbour(n, k);
                if (j && (word_at(mirror.data(), *j, width) & kmask) == kf) return true;
            }
            return false;
        };
        std::vector<std::pair<std::uint64_t, std::uint32_t>> kept, added, merged;   // two ascending runs, merged linearly (the result is the sorted list)
        kept.reserve(oc->size());
        std::size_t ti = 0;
        for (std::size_t e = 0; e < oc->size(); ++e) {
            while (ti < touched.size() && touched[ti] < (*oc)[e]) ++ti;
            if (ti < touched.size() && touched[ti] == (*oc)[e]) continue;   // decided again below
            std::uint32_t id = 0;
            std::memcpy(&id, op->data() + e * 4, 4);
            kept.emplace_back((*oc)[e], id);
        }
        for (const std::uint64_t n : touched) {
            if (!in_list(n)) continue;
            std::optional<std::uint32_t> id = old_id(n);
            if (!id && std::binary_search(covered.begin(), covered.end(), n)) id = body;
            for (int k = 1; k < lat->q && !id; ++k)
                if (const std::optional<std::uint64_t> j = neighbour(n, k)) id = old_id(*j);
            added.emplace_back(n, id.value_or(body));
        }
        merged.resize(kept.size() + added.size());
        std::merge(kept.begin(), kept.end(), added.begin(), added.end(), merged.begin());
        NewList bc;
        bc.field = "body_cells";
        bc.payload.resize(merged.size() * 4);
        for (std::size_t e = 0; e < merged.size(); ++e) {
            bc.cells.push_back(merged[e].first);
            std::memcpy(bc.payload.data() + e * 4, &merged[e].second, 4);
        }
        if (bc.cells != *oc || bc.payload != *op) new_lists.push_back(std::move(bc));

        // body_id (observe.body_ids): the wall and moving-wall cells; the uncovered cells leave, the covered cells enter with the id of the body, the others keep their entries
        if (m.is_sparse("body_id")) {
            const std::vector<std::uint64_t>* ic = nullptr;
            const std::vector<std::byte>* ip = nullptr;
            old_list("body_id", ic, ip);
            std::vector<std::pair<std::uint64_t, std::uint32_t>> keep_ids, enter, ids;   // the old entries but the uncovered ones, and the covered ones: two ascending runs, merged linearly
            keep_ids.reserve(ic->size());
            std::size_t ui = 0;
            for (std::size_t e = 0; e < ic->size(); ++e) {
                while (ui < uncovered.size() && uncovered[ui] < (*ic)[e]) ++ui;
                if (ui < uncovered.size() && uncovered[ui] == (*ic)[e]) continue;
                std::uint32_t id = 0;
                std::memcpy(&id, ip->data() + e * 4, 4);
                keep_ids.emplace_back((*ic)[e], id);
            }
            for (const std::uint64_t n : covered) enter.emplace_back(n, body);
            ids.resize(keep_ids.size() + enter.size());
            std::merge(keep_ids.begin(), keep_ids.end(), enter.begin(), enter.end(), ids.begin());
            NewList bi;
            bi.field = "body_id";
            bi.payload.resize(ids.size() * 4);
            for (std::size_t e = 0; e < ids.size(); ++e) {
                bi.cells.push_back(ids[e].first);
                std::memcpy(bi.payload.data() + e * 4, &ids[e].second, 4);
            }
            if (bi.cells != *ic || bi.payload != *ip) new_lists.push_back(std::move(bi));
        }
        restore_mirror();   // the prepared move changes no state: the commit updates the mirror
    } catch (...) {
        restore_mirror();
        throw;
    }


    auto data = std::make_unique<PreparedMove::Data>();
    data->body = body;
    data->generation = b.gen;
    data->cells.assign(cells.begin(), cells.end());
    data->words.assign(words.begin(), words.end());
    data->plans = std::move(plans);
    data->delta = std::move(delta);
    // the pairs of the scatter: (cell, word) as uint pairs, triples with 64-bit indices
    const std::size_t stride = block.index64() ? 3 : 2;
    data->pairs.resize(data->delta.size() * stride);
    for (std::size_t i = 0; i < data->delta.size(); ++i) {
        if (block.index64()) {
            data->pairs[3 * i] = static_cast<std::uint32_t>(data->delta[i].first & 0xFFFFFFFFull);
            data->pairs[3 * i + 1] = static_cast<std::uint32_t>(data->delta[i].first >> 32);
        } else {
            data->pairs[2 * i] = static_cast<std::uint32_t>(data->delta[i].first);
        }
        data->pairs[stride * i + stride - 1] = data->delta[i].second;
    }
    for (const auto& [field, old_in] : entries_old) {   // the rule lists whose membership changes: the commit rebuilds them from the device payload
        const std::vector<bool>& now = entries_new.at(field);
        RuleChange rc;
        rc.field = field;
        for (std::size_t i = 0; i < touched.size(); ++i) {
            if (old_in[i] && !now[i]) rc.removed.push_back(touched[i]);
            if (!old_in[i] && now[i]) rc.added.push_back(touched[i]);
        }
        if (!rc.removed.empty() || !rc.added.empty()) data->rules.push_back(std::move(rc));
    }
    for (NewList& nl : new_lists) {   // the user lists with their hash tables
        model::SparseList l;
        l.field = nl.field;
        l.cells = nl.cells;
        l.payload = nl.payload;
        l.table = model::build_sparse_table(l.cells, block.index64());
        data->user_sparse.push_back(std::move(l));
    }
    data->user_lists = std::move(new_lists);
    for (const model::SparseList& l : data->user_sparse)
        if (l.field == "body_id") {
            data->centroids = m.centroids_of(data->user_sparse);   // host sums over the new list, not in the commit
            data->has_centroids = true;
        }
    PreparedMove out;
    out.d_ = std::move(data);
    return out;
}

void Driver::move_body(PreparedMove&& prepared, std::span<const float> rho_a) {
    if (prepared.d_ && has_scalar_set())
        throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body on a model with a thermal population set needs the activation temperatures T_a; use the form with T_a");
    move_body(std::move(prepared), rho_a, std::span<const float>());
}

void Driver::move_body(PreparedMove&& prepared, std::span<const float> rho_a, std::span<const float> T_a) {
    Impl& m = *impl_;
    m.check_usable();
    m.check_outside_callback("move_body", "IO-6");
    m.check_order("move_body");
    if (!prepared.d_) {
        if (!rho_a.empty() || !T_a.empty()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: densities for an empty move");
        return;
    }
    BodyState& b = body_state(m.moving);
    PreparedMove::Data& d = *prepared.d_;
    if (d.generation != b.gen || !b.mirror_ok)
        throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: the prepared move is stale (another move, restore, setup, or a write of cell types or lists happened since prepare_move)");
    if (m.seg_open) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body inside a segment of a record (between records only)");
    if (rho_a.size() != d.cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(d.cells.size()) + " cells, " + std::to_string(rho_a.size()) + " densities");
    const bool thermal = std::any_of(d.plans.begin(), d.plans.end(), [](const PlanData& p) { return p.scalar; });
    if (thermal && T_a.size() != d.cells.size())
        throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: " + std::to_string(d.cells.size()) + " cells, " + std::to_string(T_a.size()) + " activation temperatures");
    if (!thermal && !T_a.empty()) throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: activation temperatures for a model without a thermal population set");
    const model::BlockGeometry& block = m.built.registry.fields.block();
    const bool split_block = block.split[0] || block.split[1] || block.split[2];
    const std::size_t width = model::elem_bytes(m.built.registry.celltypes.elem());
    std::vector<std::vector<float>> rhos(d.plans.size());   // the activation values of every plan (rho_a, or T_a of the scalar set), in the order of its cells
    for (std::size_t pi = 0; pi < d.plans.size(); ++pi)
        for (const std::size_t i : d.plans[pi].pos) {
            if (d.plans[pi].scalar) {   // EXT-50: any finite temperature (the shifted populations of a negative T are legal)
                if (!std::isfinite(T_a[i]))
                    throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: the activation temperature of cell " + cell_text(block, d.cells[i]) + " is " + std::to_string(T_a[i]) + ", not a finite number");
                rhos[pi].push_back(T_a[i]);
                continue;
            }
            if (!(rho_a[i] > 0.0f) || !std::isfinite(rho_a[i]))
                throw Error(ErrorKind::InvalidArgument, "IO-6 (b): move_body: the activation density of cell " + cell_text(block, d.cells[i]) + " is " + std::to_string(rho_a[i]) + ", not a positive number");
            rhos[pi].push_back(rho_a[i]);
        }
    const std::uint32_t body = d.body;
    const std::array<bool, 3> per = m.body_periodic();
    const turbolbm::Lattice* lat = widest_lattice(m.built, d.plans);
    if (lat == nullptr) throw Error(ErrorKind::Internal, "move_body: the lattice of set '" + d.plans.front().set + "' is unknown");
    // EXT-50 (chapter 05 l. 192): the temperature field of a cell covered by a fixed-temperature body is set to the body's T_w; decided before anything is written
    std::vector<std::uint64_t> cover;
    float T_w = 0.0f;
    std::string cover_set;
    if (thermal) {
        const model::CelltypeLayout& lay = m.built.registry.celltypes;
        const model::BitGroup* kg = lay.find("kind");
        const model::BitGroup* tg = lay.find("thermal_kind");
        for (std::size_t i = 0; tg != nullptr && i < d.cells.size(); ++i)
            if ((d.words[i] & kg->mask()) == kg->code("moving_wall") && (d.words[i] & tg->mask()) == tg->code("fixed")) cover.push_back(d.cells[i]);
        if (m.opts.geometry_fault == GeometryFault::t_w_owned_only) {   // test fault (N9): the ghost copies keep the old value
            const std::array<std::uint32_t, 3> pad = block.pad();
            std::vector<std::uint64_t> own;
            for (const std::uint64_t n : cover) {
                const std::array<std::uint32_t, 3> cc = block.coords(n);
                bool in = true;
                for (std::size_t a = 0; a < 3; ++a)
                    if (block.split[a] && (cc[a] < pad[a] || cc[a] >= pad[a] + block.owned[a])) in = false;
                if (in) own.push_back(n);
            }
            cover = std::move(own);
        }
        for (const PlanData& p : d.plans)
            if (p.scalar) cover_set = p.set;
        if (!cover.empty()) {
            const std::string pname = "body" + std::to_string(d.body) + "_T_w";
            const ParamState* ps = m.built.config.params.count(pname) != 0 ? m.find_param(pname) : nullptr;
            if (ps == nullptr)
                throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: a covered cell has thermal_kind fixed and the parameter " + pname + " (the temperature T_w of body " + std::to_string(d.body) + ") is not set");
            if (ps->table)
                throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: the parameter " + pname + " is a time table; the wall temperature of a moving body must be constant (the cells covered earlier would keep the old value)");
            T_w = ps->constant.empty() ? 0.0f : static_cast<float>(ps->constant[0]);
        }
    }
    const std::unique_ptr<PreparedMove::Data> used = std::move(prepared.d_);   // the prepared move is used up from here on
    const std::vector<std::pair<std::uint64_t, std::uint32_t>>& delta = d.delta;
    for (const auto& [n, w] : delta) put_word(b.mirror.data(), n, width, w);   // the mirror follows the device from here on
    bool enqueued = false;
    const std::uint64_t idx_bytes = block.index64() ? 8 : 4;
    std::vector<std::vector<std::byte>> keep;   // host buffers that the queue may still read
    backend::Buffer& ct = m.field_buffer("celltype");
    try {
        enqueued = true;
        // (1) one upload of the changed (cell, word) pairs; one scatter kernel per buffer (celltype_next before the refile, which needs the new kinds there; the cell types after it)
        if (!delta.empty()) {
            const std::uint64_t bytes = d.pairs.size() * 4;
            if (!b.scatter || b.scatter_bytes < bytes) {   // grown, never allocated per move
                backend::BufferDesc bd;
                bd.bytes = std::max<std::uint64_t>(bytes, 1024);
                b.scatter = m.dev.allocate(bd);
                b.scatter_bytes = bd.bytes;
            }
            (void)m.queue->write(*b.scatter, 0, bytes, d.pairs.data());   // the one host-to-device transfer of the cell types; the code depends on the write being blocking on an in-order queue (d.pairs is read once, the reused buffer is not overwritten before the earlier scatters have run)
        }
        const auto scatter = [&](backend::Buffer& dst) {
            if (delta.empty()) return;
            backend::Kernel& k = m.built.program->kernel("scatter_celltype");
            k.set("sc_dst", dst);
            k.set("sc_pairs", *b.scatter);
            k.set("sc_count", static_cast<std::uint32_t>(delta.size()));
            Resolved r = m.resolve(ScheduledPass{"view", "scatter_celltype", "cells", {}, {}});
            r.launch.dims = 1;
            r.launch.global = {(delta.size() + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
            r.launch.local = {m.opts.work_group, 1, 1};
            (void)m.enqueue(r, m.step);
        };
        scatter(*m.celltype_next);   // celltype_next: the words after the move (the refile looks at the kinds only)
        if (m.opts.geometry_fault != GeometryFault::no_refile)               // (2) refile with the old types
            for (const PlanData& p : d.plans) {
                m.built.program->kernel("refile_" + p.set).set("celltype_next", *m.celltype_next);
                if (split_block) m.built.program->kernel("refile_" + p.set).set("owned_only", static_cast<std::uint32_t>(m.opts.geometry_fault == GeometryFault::refile_owned_only ? 1 : 0));
                m.launch_view(*m.find_info("refile_" + p.set), p.set);
            }
        scatter(ct);                 // (3) the changed words, with the rule tags; the in-order queue puts them after the refile
        if (!cover.empty()) {        // EXT-50: T_w into the temperature field of the covered cells of a fixed-temperature body (owned and ghost cells of the storage, as the words)
            BodyState::Lists& cl = b.cover;
            grow(m.dev, cl, cover.size(), idx_bytes);
            keep.push_back(index_bytes(cover, block.index64()));
            (void)m.queue->write(*cl.cell, 0, keep.back().size(), keep.back().data());
            backend::Kernel& k = m.built.program->kernel("activation_cover_" + cover_set);
            k.set("cov_cell_" + cover_set, *cl.cell);
            k.set("cov_count_" + cover_set, static_cast<std::uint32_t>(cover.size()));
            k.set("cov_value_" + cover_set, T_w);
            Resolved r = m.resolve(ScheduledPass{"view", "activation_cover_" + cover_set, "cells", {}, {}});
            r.launch.dims = 1;
            r.launch.global = {(cover.size() + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
            r.launch.local = {m.opts.work_group, 1, 1};
            (void)m.enqueue(r, m.step);
        }
        bool finished = false;
        const auto wait = [&] {
            if (!finished) m.queue->finish();
            finished = true;
        };
        // the rule lists whose membership changed (ruling 65): kept entries keep their device payload, new entries start at u_a
        std::vector<model::SparseList> install;
        for (const RuleChange& rc : d.rules) {
            const std::string& field = rc.field;
            wait();   // the payload of the rule list is read after the passes that wrote it
            const model::FieldSpec& f = *m.built.registry.fields.find(field);
            const SparseState& s = m.sparse.at(field);
            const std::vector<std::byte> lb = m.read_buffer(*s.list, s.entries * idx_bytes), pb = m.read_buffer(*s.payload, s.payload_bytes);
            std::vector<std::uint64_t> oldc(s.entries);
            for (std::uint64_t e = 0; e < s.entries; ++e) {
                if (idx_bytes == 8) std::memcpy(&oldc[e], lb.data() + e * 8, 8);
                else {
                    std::uint32_t c32 = 0;
                    std::memcpy(&c32, lb.data() + e * 4, 4);
                    oldc[e] = c32;
                }
            }
            std::vector<std::pair<std::uint64_t, std::int64_t>> next;   // (cell, old entry or -1)
            for (std::uint64_t e = 0; e < s.entries; ++e)
                if (!std::binary_search(rc.removed.begin(), rc.removed.end(), oldc[e])) next.emplace_back(oldc[e], static_cast<std::int64_t>(e));
            for (const std::uint64_t n : rc.added) next.emplace_back(n, -1);
            std::sort(next.begin(), next.end());
            model::SparseList l;
            l.field = field;
            const std::uint64_t E = next.size(), Eo = s.entries;
            l.payload.assign(E * f.components * 4, std::byte{0});
            for (std::uint64_t e = 0; e < E; ++e) {
                l.cells.push_back(next[e].first);
                std::array<float, 3> start{0.0f, 0.0f, 0.0f};
                if (next[e].second < 0 && f.initial == "u") start = body_wall_u(m, block, lat, per, next[e].first, body);
                if (next[e].second < 0 && f.initial == "T" && thermal) {   // EXT-50: a newly listed cell of the thermal outlet state starts at T' = T_a (an uncovered cell)
                    const auto at = std::lower_bound(d.cells.begin(), d.cells.end(), next[e].first);
                    if (at == d.cells.end() || *at != next[e].first)
                        throw Error(ErrorKind::Internal, "EXT-50: move_body: the new entry of the thermal outlet state at cell " + cell_text(block, next[e].first) + " is not among the changed cells, so it has no activation temperature");
                    start[0] = T_a[static_cast<std::size_t>(at - d.cells.begin())];
                }
                for (std::uint32_t c = 0; c < f.components; ++c) {
                    if (next[e].second >= 0) std::memcpy(l.payload.data() + (c * E + e) * 4, pb.data() + (c * Eo + static_cast<std::uint64_t>(next[e].second)) * 4, 4);
                    else if (c < 3) std::memcpy(l.payload.data() + (c * E + e) * 4, &start[c], 4);
                }
            }
            l.table = model::build_sparse_table(l.cells, block.index64());
            install.push_back(std::move(l));
        }
        for (model::SparseList& l : d.user_sparse) install.push_back(std::move(l));
        if (!install.empty()) {
            m.check_sparse_fit(install);
            m.install_sparse(install, true, d.has_centroids ? &d.centroids : nullptr);   // only the lists that changed; the centroids were summed in prepare_move
            for (NewList& nl : d.user_lists) m.user_lists[nl.field] = {std::move(nl.cells), std::move(nl.payload)};
        }

        m.apply_params(m.step);                                  // the body parameters at the driver time (ARCH-41), for u_a
        std::vector<std::size_t> order;   // EXT-50: the stores of the scalar set first, then those of the hydrodynamic set (the buffers differ; the order is the convention of chapter 05 l. 198)
        for (std::size_t pi = 0; pi < d.plans.size(); ++pi)
            if (d.plans[pi].scalar) order.push_back(pi);
        for (std::size_t pi = 0; pi < d.plans.size(); ++pi)
            if (!d.plans[pi].scalar) order.push_back(pi);
        for (const std::size_t pi : order) {                     // (4) activation_store on the owned uncovered cells
            const PlanData& p = d.plans[pi];
            if (p.act.empty()) continue;
            BodyState::Lists& l = b.store[p.set];
            grow(m.dev, l, p.act.size(), idx_bytes);
            keep.push_back(index_bytes(p.act, block.index64()));
            (void)m.queue->write(*l.cell, 0, keep.back().size(), keep.back().data());   // both writes are blocking on an in-order queue: the host vectors (keep, rhos) are not read after the call returns, and the reused buffers
            (void)m.queue->write(*l.val, 0, rhos[pi].size() * sizeof(float), rhos[pi].data());   // are written only after the activation kernels of the earlier move have run
            backend::Kernel& k = m.built.program->kernel("activation_store_" + p.set);
            k.set("act_cell_" + p.set, *l.cell);
            k.set("act_rho_" + p.set, *l.val);
            if (!p.scalar && !cover_set.empty() && m.find_info("activation_store_" + p.set) != nullptr) {   // EXT-50: the hydrodynamic store reads T_a of the same cells from the buffer of the scalar set (stored just before)
                for (const model::KernelArg& ka : m.find_info("activation_store_" + p.set)->args)
                    if (ka.name == "act_temp_" + p.set) k.set(ka.name, *b.store[cover_set].val);
            }
            k.set("act_count_" + p.set, static_cast<std::uint32_t>(p.act.size()));
            k.set("act_body_" + p.set, body);
            static constexpr const char* o_names[3] = {"bv_ox", "bv_oy", "bv_oz"};
            static constexpr const char* g_names[3] = {"bv_gx", "bv_gy", "bv_gz"};
            static constexpr const char* p_names[3] = {"bv_px", "bv_py", "bv_pz"};
            for (std::size_t a = 0; a < 3; ++a) {
                k.set(p_names[a], static_cast<std::int32_t>(per[a] ? 1 : 0));
                k.set(o_names[a], m.opts.origin[a]);
                k.set(g_names[a], static_cast<std::int32_t>(m.force_extent[a] != 0 ? m.force_extent[a] : block.owned[a]));
            }
            Resolved r = m.resolve(ScheduledPass{"view", "activation_store_" + p.set, "cells", {}, {}});
            for (ParityArg& pa : r.parity) pa.add = m.phase_of(p.set);
            r.launch.dims = 1;
            r.launch.global = {(p.act.size() + m.opts.work_group - 1) / m.opts.work_group * m.opts.work_group, 1, 1};
            r.launch.local = {m.opts.work_group, 1, 1};
            (void)m.enqueue(r, m.step);
        }
        if (m.find_info("tag_wall_adjacent") != nullptr) {       // (5) MEM-6: the tag is recomputed after every geometry change
            const Resolved r = m.resolve(ScheduledPass{"view", "tag_wall_adjacent", "cells", {}, {}});
            (void)m.enqueue(r, m.step);
        }
        m.invalidate_current();
        ++b.gen;   // every prepared move of the earlier state is stale
        b.has_validated = false;
    } catch (const std::exception& e) {
        m.drop_ct_mirror();
        if (enqueued) m.failure = e.what();
        throw;
    }
}

void Driver::move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words, std::span<const float> rho_a) {
    if (rho_a.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(rho_a.size()) + " densities");
    move_body(prepare_move(body, cells, words), rho_a);
}

void Driver::move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words, std::span<const float> rho_a, std::span<const float> T_a) {
    if (rho_a.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(rho_a.size()) + " densities");
    if (T_a.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "EXT-50: move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(T_a.size()) + " activation temperatures");
    move_body(prepare_move(body, cells, words), rho_a, T_a);
}

bool Driver::is_current(const PreparedMove& prepared) const {
    if (!prepared.d_ || !impl_->moving) return false;
    const BodyState& b = *static_cast<const BodyState*>(impl_->moving.get());
    return prepared.d_->generation == b.gen && b.mirror_ok;
}

}  // namespace turbolbm::sim
