#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <optional>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/celltype.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/activation_gather.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

std::uint64_t BlockGroup::empty_activation_count() const { return impl_->empty_activations; }

struct PreparedGroupMove::Data {
    Data(ActivationGather&& gt) : gather(std::move(gt)) {}
    std::uint32_t body = 0;
    std::uint64_t generation = 0;
    std::string set;
    std::size_t width = 4;
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> words;
    ActivationGather gather;
    std::vector<PreparedMove> pms;
    std::vector<std::vector<std::uint64_t>> local_cells;
    std::vector<std::vector<std::uint32_t>> local_words;
    std::vector<std::vector<std::size_t>> global_index;
    std::map<std::uint64_t, std::pair<std::uint32_t, std::uint64_t>> where;
    std::map<std::uint32_t, std::vector<std::uint64_t>> need;
    std::string tset;
    float T_ref = 0.0f;
    std::map<std::uint64_t, std::pair<std::uint32_t, std::uint64_t>> where_T;
    std::map<std::uint32_t, std::vector<std::uint64_t>> need_T, need_Tin;
    std::vector<std::uint32_t> former;
};
PreparedGroupMove::PreparedGroupMove() = default;
PreparedGroupMove::~PreparedGroupMove() = default;
PreparedGroupMove::PreparedGroupMove(PreparedGroupMove&&) noexcept = default;
PreparedGroupMove& PreparedGroupMove::operator=(PreparedGroupMove&&) noexcept = default;

PreparedGroupMove BlockGroup::prepare_move(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) {
    Impl& m = *impl_;
    m.usable();
    const std::uint64_t N = m.global_cells();
    if (words.size() != cells.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: " + std::to_string(cells.size()) + " cells, " + std::to_string(words.size()) + " words");
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::string at = "IO-6 (c): move_body, position " + std::to_string(i) + " (cell " + std::to_string(cells[i]) + "): ";
        if (cells[i] >= N) throw Error(ErrorKind::InvalidArgument, at + "the cell is outside the grid");
        if (i > 0 && cells[i] <= cells[i - 1]) throw Error(ErrorKind::InvalidArgument, at + "the cells are not strictly ascending");
    }
    if (cells.empty()) return PreparedGroupMove();

    const BuiltModel& bm = *m.built[0];
    const model::CelltypeLayout& layout = bm.registry.celltypes;
    std::string set;
    for (const model::FieldSpec& f : bm.registry.fields.fields())
        if (set.empty() && f.kind == model::FieldKind::ddf) set = f.name;
    if (set.empty()) throw Error(ErrorKind::Configuration, "IO-6 (c): move_body: the model has no population set");
    const turbolbm::Lattice* lat = nullptr;
    for (const model::Module* mod : bm.active.modules)
        for (const model::SetDecl& sd : mod->sets)
            if (sd.name == set) lat = &turbolbm::lattice(sd.lattice);
    const model::BitGroup* kind = layout.find("kind");
    if (lat == nullptr || kind == nullptr) throw Error(ErrorKind::Internal, "IO-6 (c): move_body: no lattice for set '" + set + "' or no cell-type group kind");
    std::string tset;
    for (const model::KernelInfo& k : bm.source.kernels)
        if (k.role == model::KernelRole::view && k.name.rfind("activation_scalar_", 0) == 0) tset = k.name.substr(18);
    const turbolbm::Lattice* tlat = nullptr;
    float T_ref = 0.0f;
    for (const model::Module* mod : bm.active.modules)
        for (const model::SetDecl& sd : mod->sets)
            if (!tset.empty() && sd.name == tset) {
                tlat = &turbolbm::lattice(sd.lattice);
                T_ref = static_cast<float>(model::resolved_reference(sd, *mod, bm.config));
            }
    if (!tset.empty() && tlat == nullptr) throw Error(ErrorKind::Internal, "IO-6 (c): move_body: no lattice for the scalar set '" + tset + "'");
    const bool has_eq = std::find(kind->values.begin(), kind->values.end(), "equilibrium") != kind->values.end();
    const std::uint32_t keq = has_eq ? kind->code("equilibrium") : 0u;
    const std::size_t width = model::elem_bytes(layout.elem());
    const std::uint32_t kf = kind->code("fluid"), kmask = kind->mask();
    const std::array<std::uint32_t, 3>& g = m.part->spec().global;
    const std::array<bool, 3>& periodic = m.part->spec().periodic;
    const std::span<const domain::Block> blocks = m.part->blocks();
    const auto coords = [&](std::uint64_t n) { return std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(n % g[0]), static_cast<std::uint32_t>((n / g[0]) % g[1]), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(g[0]) * g[1]))}; };
    const auto changed = [&](std::uint64_t n) -> std::optional<std::size_t> {
        const auto at = std::lower_bound(cells.begin(), cells.end(), n);
        if (at == cells.end() || *at != n) return std::nullopt;
        return static_cast<std::size_t>(at - cells.begin());
    };

    struct Local {
        std::vector<std::uint64_t> cells;
        std::vector<std::uint32_t> words;
        std::vector<std::size_t> global_index;
    };
    std::vector<Local> local(m.drivers.size());
    for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
        const std::array<std::uint32_t, 3> pad = blocks[b].pad(), padded = blocks[b].padded();
        std::array<std::map<std::uint32_t, std::vector<std::uint32_t>>, 3> holds;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::uint32_t l = 0; l < padded[a]; ++l) {
                std::int64_t v = static_cast<std::int64_t>(blocks[b].origin[a]) + static_cast<std::int64_t>(l) - static_cast<std::int64_t>(pad[a]);
                if (periodic[a]) v = ((v % static_cast<std::int64_t>(g[a])) + static_cast<std::int64_t>(g[a])) % static_cast<std::int64_t>(g[a]);
                else if (v < 0 || v >= static_cast<std::int64_t>(g[a])) continue;
                holds[a][static_cast<std::uint32_t>(v)].push_back(l);
            }
        std::vector<std::pair<std::uint64_t, std::size_t>> found;
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const std::array<std::uint32_t, 3> c = coords(cells[i]);
            const auto hx = holds[0].find(c[0]), hy = holds[1].find(c[1]), hz = holds[2].find(c[2]);
            if (hx == holds[0].end() || hy == holds[1].end() || hz == holds[2].end()) continue;
            for (const std::uint32_t z : hz->second)
                for (const std::uint32_t y : hy->second)
                    for (const std::uint32_t x : hx->second) found.emplace_back(static_cast<std::uint64_t>(x) + static_cast<std::uint64_t>(padded[0]) * (y + static_cast<std::uint64_t>(padded[1]) * z), i);
        }
        std::sort(found.begin(), found.end());
        for (const auto& [n, i] : found) {
            local[b].cells.push_back(n);
            local[b].words.push_back(words[i]);
            local[b].global_index.push_back(i);
        }
    }
    std::vector<PreparedMove> pms(m.drivers.size());
    for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
        try {
            if (!local[b].cells.empty()) pms[b] = m.drivers[b]->prepare_move(body, local[b].cells, local[b].words);
        } catch (const Error& e) {
            throw Error(e.kind(), "block " + std::to_string(b) + ": " + e.what());
        }
    }

    try {
        if (!m.ct_mirror_ok) {
            m.ct_mirror = read_field("celltype");
            m.ct_mirror_ok = true;
        }
        const auto word = [&](std::uint64_t n) {
            std::uint32_t w = 0;
            std::memcpy(&w, m.ct_mirror.data() + n * width, width);
            return w;
        };
        const std::function<bool(std::uint64_t)> fluid_before = [&](std::uint64_t n) { return (word(n) & kmask) == kf; };
        const std::function<bool(std::uint64_t)> fluid_after = [&](std::uint64_t n) {
            const std::optional<std::size_t> i = changed(n);
            return ((i ? words[*i] : word(n)) & kmask) == kf;
        };
        const std::function<bool(std::uint64_t)> eq_before = [&](std::uint64_t n) { return has_eq && (word(n) & kmask) == keq; };
        const std::function<bool(std::uint64_t)> eq_after = [&](std::uint64_t n) {
            const std::optional<std::size_t> i = changed(n);
            return has_eq && ((i ? words[*i] : word(n)) & kmask) == keq;
        };
        auto data = std::make_unique<PreparedGroupMove::Data>(tlat != nullptr ? ActivationGather(*lat, *tlat, g, periodic, cells, fluid_before, fluid_after, eq_before, eq_after)
                                                                               : ActivationGather(*lat, g, periodic, cells, fluid_before, fluid_after));
        data->tset = tset;
        data->T_ref = T_ref;
        data->body = body;
        data->generation = m.ct_gen;
        data->set = set;
        data->cells.assign(cells.begin(), cells.end());
        data->words.assign(words.begin(), words.end());
        data->width = width;
        data->pms = std::move(pms);
        for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
            data->local_cells.push_back(std::move(local[b].cells));
            data->local_words.push_back(std::move(local[b].words));
            data->global_index.push_back(std::move(local[b].global_index));
        }
        for (const std::uint64_t j : data->gather.needed()) {
            const std::array<std::uint32_t, 3> p = coords(j);
            const std::uint32_t owner = m.part->owner(p);
            const std::optional<std::uint64_t> loc = m.part->local_owned(owner, p);
            if (!loc) throw Error(ErrorKind::Internal, "IO-6 (b): the owner of a cell does not hold it");
            data->where[j] = {owner, *loc};
            data->need[owner].push_back(*loc);
        }
        for (auto& [owner, locals] : data->need) {
            std::sort(locals.begin(), locals.end());
            locals.erase(std::unique(locals.begin(), locals.end()), locals.end());
        }
        if (tlat != nullptr)
            for (const std::uint64_t j : data->gather.needed_T()) {
                const std::array<std::uint32_t, 3> p = coords(j);
                const std::uint32_t owner = m.part->owner(p);
                const std::optional<std::uint64_t> loc = m.part->local_owned(owner, p);
                if (!loc) throw Error(ErrorKind::Internal, "EXT-50: the owner of a cell does not hold it");
                data->where_T[j] = {owner, *loc};
                (data->gather.prescribed(j) ? data->need_Tin : data->need_T)[owner].push_back(*loc);
            }
        for (auto* needs : {&data->need_T, &data->need_Tin})
            for (auto& [owner, locals] : *needs) {
                std::sort(locals.begin(), locals.end());
                locals.erase(std::unique(locals.begin(), locals.end()), locals.end());
            }
        for (std::size_t i = 0; i < cells.size(); ++i) data->former.push_back(m.part->owner(coords(cells[i])));
        PreparedGroupMove out;
        out.d_ = std::move(data);
        return out;
    } catch (const std::exception& e) {
        m.ct_mirror_ok = false;
        ++m.ct_gen;
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::move_body(PreparedGroupMove&& prepared) {
    Impl& m = *impl_;
    m.usable();
    if (!prepared.d_) return;
    PreparedGroupMove::Data& d = *prepared.d_;
    if (d.generation != m.ct_gen || !m.ct_mirror_ok) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: the prepared group move is stale (another move, setup, or a write of cell types or lists happened since prepare_move)");
    for (std::uint32_t b = 0; b < m.drivers.size(); ++b)
        if (!d.pms[b].empty() && !m.drivers[b]->is_current(d.pms[b])) throw Error(ErrorKind::InvalidArgument, "IO-6 (c): move_body: the prepared move of block " + std::to_string(b) + " is stale");
    const bool ghost_one = m.cfg.driver.geometry_fault == GeometryFault::ghost_density_one;
    const bool ghost_ref = m.cfg.driver.geometry_fault == GeometryFault::ghost_temperature_ref;
    try {
        std::vector<float> T_a_all;
        const bool thermal = !d.tset.empty();
        if (thermal) {
            std::map<std::uint32_t, std::pair<std::vector<std::uint64_t>, std::vector<float>>> asked_T, asked_Tin;
            for (const auto& [owner, locals] : d.need_T) asked_T[owner] = {locals, m.drivers[owner]->body_temperatures(d.tset, locals)};
            for (const auto& [owner, locals] : d.need_Tin) asked_Tin[owner] = {locals, m.drivers[owner]->body_input_temperatures(d.tset, locals)};
            const auto value_of = [&](const std::map<std::uint32_t, std::pair<std::vector<std::uint64_t>, std::vector<float>>>& asked, std::uint32_t owner, std::uint64_t loc) {
                const auto& [ls, ds] = asked.at(owner);
                return ds[static_cast<std::size_t>(std::lower_bound(ls.begin(), ls.end(), loc) - ls.begin())];
            };
            T_a_all = d.gather.T_a(
                [&](std::uint64_t j, std::size_t i) {
                    const auto& [owner, loc] = d.where_T.at(j);
                    if (ghost_ref && owner != d.former[i]) return d.T_ref;
                    return value_of(asked_T, owner, loc);
                },
                [&](std::uint64_t j) {
                    const auto& [owner, loc] = d.where_T.at(j);
                    return value_of(asked_Tin, owner, loc);
                },
                d.T_ref);
        }
        std::map<std::uint32_t, std::pair<std::vector<std::uint64_t>, std::vector<float>>> asked;
        for (const auto& [owner, locals] : d.need) asked[owner] = {locals, m.drivers[owner]->body_densities(d.set, locals)};
        const std::vector<float> rho_a = d.gather.rho_a([&](std::uint64_t j, std::size_t i) {
            const auto& [owner, loc] = d.where.at(j);
            if (ghost_one && owner != d.former[i]) return 1.0f;
            const auto& [ls, ds] = asked.at(owner);
            return ds[static_cast<std::size_t>(std::lower_bound(ls.begin(), ls.end(), loc) - ls.begin())];
        });
        for (std::uint32_t b = 0; b < m.drivers.size(); ++b) {
            if (d.local_cells[b].empty()) {
                m.drivers[b]->invalidate_derived();
                continue;
            }
            std::vector<float> local_rho;
            for (std::size_t e = 0; e < d.local_cells[b].size(); ++e) {
                const std::size_t i = d.global_index[b][e];
                local_rho.push_back(d.gather.uncovered(i) && m.part->is_owned(b, d.local_cells[b][e]) ? rho_a[i] : 1.0f);
            }
            if (!thermal) {
                m.drivers[b]->move_body(std::move(d.pms[b]), local_rho);
                continue;
            }
            std::vector<float> local_T;
            for (std::size_t e = 0; e < d.local_cells[b].size(); ++e) {
                const std::size_t i = d.global_index[b][e];
                local_T.push_back(d.gather.uncovered(i) && m.part->is_owned(b, d.local_cells[b][e]) ? T_a_all[i] : d.T_ref);
            }
            m.drivers[b]->move_body(std::move(d.pms[b]), local_rho, local_T);
        }
        if (m.split) m.full_ddf_exchange();
        for (std::size_t i = 0; i < d.cells.size(); ++i) std::memcpy(m.ct_mirror.data() + d.cells[i] * d.width, &d.words[i], d.width);
        m.empty_activations += d.gather.empty_count();
        ++m.ct_gen;
    } catch (const std::exception& e) {
        m.ct_mirror_ok = false;
        ++m.ct_gen;
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::move_body(std::uint32_t body, std::span<const std::uint64_t> cells, std::span<const std::uint32_t> words) { move_body(prepare_move(body, cells, words)); }

}
