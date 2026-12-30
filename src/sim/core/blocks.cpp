#include "sim/core/blocks.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "base/error.hpp"
#include "domain/scatter.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks_impl.hpp"
#include "sim/core/fs_setup.hpp"
#include "sim/stg/stg.hpp"

namespace turbolbm::sim {

namespace {

std::string tuple_text(const std::array<std::uint32_t, 3>& v) { return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + ")"; }

}

void BlockGroup::Impl::usable() const {
    if (!failure.empty()) throw Error(ErrorKind::InvalidArgument, "block group is unusable after an earlier failure: " + failure);
}

const model::FieldSpec& BlockGroup::Impl::field(std::string_view name) const {
    const model::FieldSpec* f = built[0]->registry.fields.find(name);
    if (f == nullptr) throw Error(ErrorKind::InvalidArgument, "block group: unknown field '" + std::string(name) + "'");
    if (f->kind == model::FieldKind::sparse) throw Error(ErrorKind::InvalidArgument, "block group: sparse field '" + f->name + "' has no global array");
    return *f;
}

std::uint64_t BlockGroup::Impl::global_cells() const {
    const std::array<std::uint32_t, 3>& g = part->spec().global;
    return static_cast<std::uint64_t>(g[0]) * g[1] * g[2];
}

void zero_sum_ghosts(const domain::Block& blk, std::uint32_t comps, std::uint32_t eb, std::vector<std::byte>& local) {
    const std::array<std::uint32_t, 3> pad = blk.pad(), pd = blk.padded();
    const std::uint64_t n = blk.cells_padded();
    for (std::uint64_t c = 0; c < comps; ++c)
        for (std::uint32_t z = 0; z < pd[2]; ++z)
            for (std::uint32_t y = 0; y < pd[1]; ++y)
                for (std::uint32_t x = 0; x < pd[0]; ++x) {
                    const bool owned = x >= pad[0] && x < pad[0] + blk.owned[0] && y >= pad[1] && y < pad[1] + blk.owned[1] && z >= pad[2] && z < pad[2] + blk.owned[2];
                    if (owned) continue;
                    const std::uint64_t at = (c * n + x + static_cast<std::uint64_t>(pd[0]) * (y + static_cast<std::uint64_t>(pd[1]) * z)) * eb;
                    if (at + eb <= local.size()) std::memset(local.data() + at, 0, eb);
                }
}

std::vector<std::byte> BlockGroup::Impl::beyond_word(const model::FieldSpec& f) const {
    std::vector<std::byte> w(model::elem_bytes(f.elem), std::byte{0});
    if (f.name == "celltype") {
        const model::BitGroup* kind = built[0]->registry.celltypes.find("kind");
        if (kind != nullptr) {
            const std::uint32_t code = kind->code("wall");
            std::memcpy(w.data(), &code, std::min<std::size_t>(w.size(), sizeof code));
        }
    }
    return w;
}

std::vector<std::byte> BlockGroup::Impl::gather_field(const model::FieldSpec& f, std::vector<std::vector<std::byte>>& locals) const {
    const std::uint32_t eb = model::elem_bytes(f.elem), comps = f.components * f.copies;
    std::vector<std::byte> out(static_cast<std::size_t>(eb) * comps * global_cells());
    for (std::uint32_t b = 0; b < drivers.size(); ++b) domain::gather(*part, b, locals[b], out, eb, comps);
    return out;
}

std::vector<float> BlockGroup::Impl::gather_floats(std::uint32_t comps, const std::vector<std::vector<float>>& locals) const {
    std::vector<float> out(static_cast<std::size_t>(comps) * global_cells());
    for (std::uint32_t b = 0; b < drivers.size(); ++b)
        domain::gather(*part, b, std::as_bytes(std::span<const float>(locals[b])), std::as_writable_bytes(std::span<float>(out)), 4, comps);
    return out;
}

BlockGroup::BlockGroup(std::span<backend::Device* const> devices, const model::ModuleRegistry& modules, BlockGroupConfig config) : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    if (devices.empty()) throw Error(ErrorKind::InvalidArgument, "DEV-1: a block group needs at least one device");
    m.devices.assign(devices.begin(), devices.end());
    m.cfg = std::move(config);

    const auto halo_width_of = [&](model::ModelConfig probe) {
        probe.block = model::BlockGeometry{m.cfg.partition.global, {false, false, false}, 0};
        const model::ActiveSet active = model::resolve(modules, probe);
        const model::ModelRegistry reg = model::build_registry(active, probe);
        std::uint32_t h = 1;
        for (const model::FieldSpec& f : reg.fields.fields())
            if (f.halo != model::HaloMode::none) h = std::max(h, f.halo_width);
        return h;
    };
    m.cfg.partition.halo = halo_width_of(m.cfg.model);
    try {
        m.part = std::make_unique<domain::Partition>(m.cfg.partition);
    } catch (const Error& e) {
        if (m.cfg.model.component_halos.empty()) throw;
        std::uint32_t without = 0;
        bool probe_ok = false;
        try {
            model::ModelConfig plain = m.cfg.model;
            plain.component_halos.clear();
            without = halo_width_of(std::move(plain));
            if (without < m.cfg.partition.halo) {
                domain::PartitionSpec spec = m.cfg.partition;
                spec.halo = without;
                (void)domain::Partition(spec);
                probe_ok = true;
            }
        } catch (const Error&) {
        }
        if (!probe_ok) throw;
        throw Error(e.kind(), std::string(e.what()) + " (DEV-15: the halo width is raised from " + std::to_string(without) + " to " + std::to_string(m.cfg.partition.halo) + " by graphics, GFX-14 and GFX-26)");
    }
    const std::span<const domain::Block> blocks = m.part->blocks();
    const std::size_t nb = blocks.size();
    m.split = blocks[0].split[0] || blocks[0].split[1] || blocks[0].split[2];

    struct HaloFault {
        explicit HaloFault(bool on) { if (on) model::set_test_u_halo_width(1); }
        ~HaloFault() { model::set_test_u_halo_width(0); }
    } halo_fault(m.cfg.fault == ExchangeFault::u_halo_width_one);
    for (const domain::Block& blk : blocks) {
        if (blk.device >= m.devices.size()) throw Error(ErrorKind::Configuration, "DEV-1: block " + std::to_string(blk.index) + " names device " + std::to_string(blk.device) + ", the group has " + std::to_string(m.devices.size()));
        model::ModelConfig mc = m.cfg.model;
        mc.block = model::BlockGeometry{blk.owned, blk.split, m.split ? blk.halo : 0u};
        try {
            m.built.push_back(std::make_unique<BuiltModel>(build_model(*m.devices[blk.device], modules, std::move(mc), StorageFaults{model::F16sFault::none, model::F16cFault::none, m.cfg.fault == ExchangeFault::no_second_generation ? model::InitFault::no_second_generation : model::InitFault::none})));
        } catch (const Error& e) {
            throw Error(e.kind(), "block " + std::to_string(blk.index) + ": " + e.what());
        }
    }

    for (const model::FieldSpec& f : m.built[0]->registry.fields.fields()) m.particles = m.particles || f.kind == model::FieldKind::lagrangian;
    if (m.particles)
        for (const model::KernelInfo& k : m.built[0]->source.kernels) m.particle_gather = m.particle_gather || k.name == "spread_gather";

    const Schedule base = make_schedule(program_graph(modules, m.built[0]->config), m.cfg.schedule);
    m.schedule = base;
    for (std::size_t b = 0; b < nb; ++b) {
        Schedule s = base;
        bind_kernels(s, m.built[b]->source);
        DriverOptions o = m.cfg.driver;
        o.segments = m.split;
        o.periodic = m.cfg.partition.periodic;
        o.origin = {static_cast<std::int32_t>(blocks[b].origin[0]), static_cast<std::int32_t>(blocks[b].origin[1]), static_cast<std::int32_t>(blocks[b].origin[2])};
        o.global_shape = m.cfg.partition.global;
        o.block_index = static_cast<std::uint32_t>(b);
        o.test_ghosts_before_advection = m.cfg.fault == ExchangeFault::ghosts_before_advection;
        o.test_bin_highest_storage_cell_only = m.cfg.fault == ExchangeFault::bin_highest_storage_cell_only;
        m.drivers.push_back(std::make_unique<Driver>(*m.devices[blocks[b].device], *m.built[b], std::move(s), o));
        m.drivers.back()->set_force_extent(m.cfg.partition.global);
        if (m.split)
            for (const char* name : {"stg_meta", "stg_bc_meta"})
                if (const auto it = m.cfg.model.params.find(name); it != m.cfg.model.params.end()) m.drivers.back()->set_parameter(name, block_parameter(b, name, it->second.v));
    }
    m.counters.assign(nb, ExchangeCounters{});
    bool sum_halo = false;
    for (const model::FieldSpec& f : m.built[0]->registry.fields.fields()) sum_halo = sum_halo || f.halo == model::HaloMode::sum;
    if (m.split && (m.cfg.exchange_path == ExchangePath::per_message || sum_halo)) m.build_links();
    for (const model::FieldSpec& f : m.built[0]->registry.fields.fields()) {
        m.field_index.emplace(f.name, m.field_index.size());
        if (f.kind == model::FieldKind::ddf && m.first_set.empty()) m.first_set = f.name;
    }
    m.field_points.assign(m.field_index.size(), 0);
    for (const model::Module* mod : m.built[0]->active.modules)
        for (const model::FieldDecl& fd : mod->fields) {
            const model::FieldSpec* spec = m.built[0]->registry.fields.find(fd.name);
            if (spec == nullptr || spec->halo != model::HaloMode::read) continue;
            for (const auto& cu : fd.classes)
                if (cu.second == model::ClassUse::input) m.host_input.insert(fd.name);
        }
    if (m.split && m.cfg.exchange_path != ExchangePath::per_message) m.build_merged();
}

BlockGroup::~BlockGroup() = default;

std::size_t BlockGroup::size() const { return impl_->drivers.size(); }
const domain::Partition& BlockGroup::partition() const { return *impl_->part; }
Driver& BlockGroup::driver(std::size_t block) {
    if (block >= impl_->drivers.size()) throw Error(ErrorKind::InvalidArgument, "block group: block " + std::to_string(block) + " of " + std::to_string(impl_->drivers.size()));
    return *impl_->drivers[block];
}
const BuiltModel& BlockGroup::model(std::size_t block) const {
    if (block >= impl_->built.size()) throw Error(ErrorKind::InvalidArgument, "block group: block " + std::to_string(block) + " of " + std::to_string(impl_->built.size()));
    return *impl_->built[block];
}
std::vector<double> BlockGroup::block_parameter(std::size_t block, std::string_view name, std::vector<double> value) const {
    if ((name != "stg_meta" && name != "stg_bc_meta") || value.size() != stg::kMetaLen) return value;
    const domain::Block& blk = impl_->part->blocks()[block];
    const std::array<std::uint32_t, 3> pad = blk.pad();
    for (std::size_t a = 0; a < 3; ++a) value[9 + a] += (static_cast<double>(blk.origin[a]) - static_cast<double>(pad[a])) * value[12];
    return value;
}

void BlockGroup::write_field(std::string_view name, std::span<const std::byte> global) {
    Impl& m = *impl_;
    m.usable();
    const model::FieldSpec& f = m.field(name);
    if (name == "celltype") {
        m.ct_mirror_ok = false;
        ++m.ct_gen;
    }
    if (f.halo == model::HaloMode::sum)
        throw Error(ErrorKind::InvalidArgument, "EXT-28: write_field '" + std::string(name) + "': in the fast spreading mode force_spread is written only by the particle passes; a host write is refused");
    if (m.split && f.kind == model::FieldKind::ddf)
        throw Error(ErrorKind::InvalidArgument, "write_field '" + std::string(name) + "': raw populations on a split group are refused; scattering raw slots into ghost cells is not the restart ghost fill");
    const std::uint32_t eb = model::elem_bytes(f.elem), comps = f.components * f.copies;
    const std::uint64_t want = static_cast<std::uint64_t>(eb) * comps * m.global_cells();
    if (global.size() != want)
        throw Error(ErrorKind::InvalidArgument, "write_field '" + std::string(name) + "': " + std::to_string(global.size()) + " bytes given, the global array has " + std::to_string(want));
    if (m.split && m.host_input.count(std::string(name)) != 0) m.host_dirty.insert(std::string(name));
    const std::vector<std::byte> beyond = m.beyond_word(f);
    try {
        for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
            const std::vector<std::byte> local = domain::scatter(*m.part, b, global, eb, comps, beyond);
            m.drivers[b]->write_field(name, local);
        }
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<std::byte> BlockGroup::read_field(std::string_view name) {
    Impl& m = *impl_;
    m.usable();
    const model::FieldSpec& f = m.field(name);
    try {
        std::vector<std::vector<std::byte>> locals;
        for (std::uint32_t b = 0; b < m.drivers.size(); ++b) locals.push_back(m.drivers[b]->read_field(name));
        return m.gather_field(f, locals);
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::set_fs_user_types() {
    Impl& m = *impl_;
    if (m.split) m.fs_user_types = true;
    else m.drivers[0]->set_fs_user_types();
}

void BlockGroup::setup() {
    Impl& m = *impl_;
    m.usable();
    m.ct_mirror_ok = false;
    ++m.ct_gen;
    if (m.split && fs_enabled(m.built[0]->registry)) {
        const model::ModelRegistry& reg = m.built[0]->registry;
        const std::array<std::uint32_t, 3>& dims = m.part->spec().global;
        FsFields f;
        f.celltype = read_field("celltype");
        f.user_types = std::exchange(m.fs_user_types, false);
        f.fill_level = read_field("fill_level");
        f.rho = read_field("rho");
        f.u = read_field("u");
        const std::string lattice = fs_lattice(m.built[0]->active);
        const double sigma = fs_sigma(m.cfg.model, m.built[0]->active);
        model::fs::FsInitReport rep;
        if (m.cfg.fs_init_fault == FsInitFault::per_block_s2) {
            for (const domain::Block& blk : m.part->blocks()) {
                FsFields box = fs_extract(reg, f, dims, blk.origin, blk.owned);
                rep = fs_run(reg, lattice, blk.owned, {false, false, false}, sigma, box, true);
                fs_insert(reg, f, dims, blk.origin, blk.owned, box);
            }
        } else {
            rep = fs_run(reg, lattice, dims, m.part->spec().periodic, sigma, f, false, m.cfg.driver.fs_init_promote ? model::fs::FsRepair::promote : model::fs::FsRepair::demote);
        }
        const std::string text = model::fs::fs_init_warning(rep);
        if (!text.empty() && m.cfg.driver.checks == CheckPolicy::strict) {
            m.failure = text;
            throw Error(ErrorKind::Configuration, text);
        }
        write_field("celltype", f.celltype);
        write_field("fill_level", f.fill_level);
        write_field("mass", f.mass);
        write_field("excess_mass", f.excess_mass);
        write_field("rho", f.rho);
        write_field("u", f.u);
        if (!text.empty()) m.drivers[0]->add_host_warning("FS-4", text);
        const std::string notice = model::fs::fs_init_notice(rep);
        if (!notice.empty() && m.cfg.driver.checks != CheckPolicy::strict) m.drivers[0]->add_host_warning("FS-4", notice);
    }
    try {
        if (!m.split) m.drivers[0]->setup();
        else m.run_record("setup");
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::run(std::uint64_t n, std::string_view step_class) {
    Impl& m = *impl_;
    m.usable();
    if (m.split) m.check_particle_health();
    const std::uint64_t chunk_max = m.particles && m.split && m.cfg.driver.health_interval != 0 ? m.cfg.driver.health_interval : n;
    for (std::uint64_t done = 0; done < n || (done == 0 && n == 0);) {
        const std::uint64_t chunk = std::min<std::uint64_t>(n - done, std::max<std::uint64_t>(chunk_max, 1));
        try {
            if (!m.split) {
                m.drivers[0]->run(chunk, step_class);
            } else {
                for (std::uint64_t i = 0; i < chunk; ++i) {
                    m.run_record(step_class);
                    m.after_step();
                }
            }
        } catch (const std::exception& e) {
            m.failure = e.what();
            for (const auto& d : m.drivers) d->settle();
            throw;
        }
        done += chunk;
        if (m.split) m.check_particle_health();
        if (n == 0) break;
    }
}

std::uint64_t BlockGroup::step() const {
    impl_->usable();
    return impl_->drivers[0]->step();
}

std::uint64_t BlockGroup::known_step() const {
    std::uint64_t t = impl_->drivers[0]->known_step();
    for (const auto& d : impl_->drivers) t = std::min(t, d->known_step(!impl_->failure.empty()));
    return t;
}

std::vector<float> BlockGroup::incoming(std::string_view set) {
    Impl& m = *impl_;
    m.usable();
    const std::uint32_t q = m.field(set).components;
    try {
        std::vector<std::vector<float>> locals;
        for (const auto& d : m.drivers) locals.push_back(d->incoming(set));
        return m.gather_floats(q, locals);
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<float> BlockGroup::outgoing(std::string_view set) {
    Impl& m = *impl_;
    m.usable();
    const std::uint32_t q = m.field(set).components;
    try {
        std::vector<std::vector<float>> locals;
        for (const auto& d : m.drivers) locals.push_back(d->outgoing(set));
        return m.gather_floats(q, locals);
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<std::byte> BlockGroup::raw_owned(std::string_view set) {
    Impl& m = *impl_;
    m.usable();
    const model::FieldSpec& f = m.field(set);
    if (f.kind != model::FieldKind::ddf) throw Error(ErrorKind::InvalidArgument, "raw_owned: '" + std::string(set) + "' is not a population set");
    try {
        std::vector<std::vector<std::byte>> locals;
        for (const auto& d : m.drivers) locals.push_back(d->read_field(set));
        return m.gather_field(f, locals);
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::change_cells(std::span<const std::byte> celltype_global, std::span<const Activation> activations) {
    Impl& m = *impl_;
    m.usable();
    m.ct_mirror_ok = false;
    ++m.ct_gen;
    const model::FieldSpec& ct = m.field("celltype");
    const std::uint64_t want = static_cast<std::uint64_t>(model::elem_bytes(ct.elem)) * m.global_cells();
    if (celltype_global.size() != want)
        throw Error(ErrorKind::InvalidArgument, "change_cells: " + std::to_string(celltype_global.size()) + " bytes of cell types given, the global array has " + std::to_string(want));
    const std::uint32_t eb = model::elem_bytes(ct.elem);
    const std::array<std::uint32_t, 3>& g = m.part->spec().global;
    std::vector<std::vector<Activation>> per_block(m.drivers.size());
    for (const Activation& a : activations) {
        const model::FieldSpec& pop = m.field(a.set);
        const std::uint64_t q = pop.components;
        if (a.values.size() != a.cells.size() * q)
            throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + a.set + "': " + std::to_string(a.values.size()) + " activation values for " + std::to_string(a.cells.size()) + " cells, " + std::to_string(q) + " each");
        std::vector<Activation> mine(m.drivers.size());
        for (std::size_t i = 0; i < a.cells.size(); ++i) {
            const std::uint64_t n = a.cells[i];
            if (n >= m.global_cells()) throw Error(ErrorKind::InvalidArgument, "change_cells: set '" + a.set + "': global cell " + std::to_string(n) + " is outside the grid");
            const std::array<std::uint32_t, 3> xyz{static_cast<std::uint32_t>(n % g[0]), static_cast<std::uint32_t>((n / g[0]) % g[1]), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(g[0]) * g[1]))};
            const std::uint32_t owner = m.part->owner(xyz);
            const std::optional<std::uint64_t> local = m.part->local_owned(owner, xyz);
            if (!local) throw Error(ErrorKind::Internal, "change_cells: the owner of a cell does not hold it");
            Activation& dst = mine[owner];
            dst.cells.push_back(*local);
            dst.values.insert(dst.values.end(), a.values.begin() + static_cast<std::ptrdiff_t>(i * q), a.values.begin() + static_cast<std::ptrdiff_t>((i + 1) * q));
        }
        for (std::size_t b = 0; b < mine.size(); ++b)
            if (!mine[b].cells.empty()) {
                mine[b].set = a.set;
                per_block[b].push_back(std::move(mine[b]));
            }
    }
    const std::vector<std::byte> beyond = m.beyond_word(ct);
    try {
        for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
            const std::vector<std::byte> local = domain::scatter(*m.part, b, celltype_global, eb, 1, beyond);
            m.drivers[b]->change_cells(local, per_block[b]);
        }
        if (m.split) m.full_ddf_exchange();
        if (m.split) invalidate_derived();
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<ExchangeCounters> BlockGroup::counters() const { return impl_->counters; }

std::uint64_t BlockGroup::field_exchanges(std::string_view field) const {
    const auto it = impl_->field_index.find(field);
    return it == impl_->field_index.end() ? 0 : impl_->field_points[it->second];
}

std::string BlockGroup::describe() const {
    const Impl& m = *impl_;
    const std::span<const domain::Block> blocks = m.part->blocks();
    const std::array<std::uint32_t, 3> nb = m.part->blocks_per_axis();
    const std::array<bool, 3>& per = m.part->spec().periodic;
    const auto b2s = [](bool v) { return v ? "true" : "false"; };
    std::string out = "blocks: " + std::to_string(blocks.size()) + " (" + std::to_string(nb[0]) + " x " + std::to_string(nb[1]) + " x " + std::to_string(nb[2]) + "), periodic x " + b2s(per[0]) + " y " + b2s(per[1]) + " z " + b2s(per[2]) + "\n";
    std::vector<domain::TransportKind> kinds;
    for (const domain::Block& blk : blocks) {
        out += "block " + std::to_string(blk.index) + ": origin " + tuple_text(blk.origin) + ", owned " + tuple_text(blk.owned) + ", padded " + tuple_text(blk.padded()) + ", halo " + (m.split ? std::to_string(blk.halo) : "0 (configured width " + std::to_string(blk.halo) + ")") + ", device " + std::to_string(blk.device) + ", neighbours";
        bool any = false;
        for (const domain::Offset& o : m.part->offsets(blk.index)) {
            const std::optional<std::uint32_t> n = m.part->neighbour(blk.index, o);
            if (!n) continue;
            out += " " + std::to_string(domain::offset_code(o)) + ":" + std::to_string(*n);
            any = true;
            const domain::TransportKind k = m.cfg.exchange_path == ExchangePath::merged ? domain::choose_transport(*m.devices[blk.device], *m.devices[blocks[*n].device]) : domain::TransportKind::host_staged;
            if (std::find(kinds.begin(), kinds.end(), k) == kinds.end()) kinds.push_back(k);
        }
        if (!any) out += " none";
        out += "\n";
    }
    std::stable_sort(kinds.begin(), kinds.end(), [](domain::TransportKind x, domain::TransportKind y) { return (x == domain::TransportKind::same_context) && (y != domain::TransportKind::same_context); });
    out += "transport:";
    if (kinds.empty()) out += " none";
    for (std::size_t i = 0; i < kinds.size(); ++i) out += (i != 0 ? ", " : " ") + domain::transport_name(kinds[i]);
    out += "\n";
    for (const StepClass& c : m.schedule.steps) {
        std::size_t points = 0;
        for (const ScheduledPass& p : c.passes) points += p.role == PassRole::exchange ? 1u : 0u;
        out += "exchange points per step: " + c.name + " " + std::to_string(points) + "\n";
    }
    return out + m.drivers[0]->describe();
}

}
