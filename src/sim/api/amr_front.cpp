#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/core/stability.hpp"

/* Adaptive refinement during a run: the sensor, the change of the tiles, and what the user reads. */

namespace turbolbm {

namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using turbolbm::Error;
using turbolbm::ErrorKind;
using Index3 = std::array<std::uint32_t, 3>;

namespace {

constexpr std::uint64_t kCompositeBytes = 2ull << 30;

[[noreturn]] void bad_arg(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

using Clock = std::chrono::steady_clock;
double seconds_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

std::vector<rf::ActiveTiles> tiles_of(const std::vector<rf::LevelPlan>& plan) {
    std::vector<rf::ActiveTiles> v;
    for (const rf::LevelPlan& p : plan) v.push_back(p.tiles);
    return v;
}

}

std::vector<std::vector<std::uint32_t>> Simulation::Impl::amr_ids(const std::vector<rf::ActiveTiles>& tiles) {
    std::vector<std::vector<std::uint32_t>> v(tiles.size());
    for (std::size_t i = 0; i < tiles.size(); ++i)
        for (const auto& t : tiles[i]) v[i].push_back(t.first);
    return v;
}

/* What the sensor finds in the blocks of the unrefined grid and of the tiles in use. */
std::vector<rf::Signals> Simulation::Impl::amr_signals(rf::MultiLevelEngine& ml, turbolbm::backend::Device& dev) {
    AmrState& s = *amr_state;
    ml.finish();
    const char* field = s.kind == rf::SensorKind::scalar ? "T" : "u";
    std::vector<rf::Signals> out(s.opt.levels);
    for (std::uint32_t l = 0; l < s.opt.levels; ++l) {
        const std::uint32_t tiles = l == 0 ? 1 : ml.tile_grid(l).active();
        if (tiles == 0) break;
        turbolbm::sim::Driver& drv = ml.driver(l);
        if (!s.sensors[l]) {
            const auto& reg = ml.built_model(l).registry;
            const md::FieldSpec* fs = reg.fields.find(field);
            const md::BitGroup* kind = reg.celltypes.find("kind");
            if (fs == nullptr || kind == nullptr) throw Error(ErrorKind::Internal, std::string("amr: the model has no field '") + field + "' or no cell kinds");
            rf::SensorSpec g;
            g.kind = s.kind;
            g.dim = dim;
            g.placed = l > 0 && ml.tile_grid(l).spec().whole;
            if (g.placed) g.brick = ml.tile_grid(l).brick();
            g.stored = l == 0 || g.placed ? reg.fields.block().padded() : ml.tile_grid(l).tile_shape();
            g.interior = l == 0 ? opt.shape : Index3{1, 1, 1};
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
                if (l == 0 || g.placed) g.periodic[a] = s.plan.periodic[a];
                if (l == 0) continue;
                g.interior[a] = 2 * s.opt.block;
                if (!g.placed) g.pad_lo[a] = rf::TileGrid::kGhost;
            }
            g.tiles = l == 0 ? 1 : ml.tile_grid(l).spec().capacity;
            g.block = s.opt.block;
            g.buffer = s.opt.buffer;
            g.ref = s.opt.u_ref;
            g.field_elem = fs->elem;
            g.celltype_elem = reg.celltypes.elem();
            g.kind_mask = kind->mask();
            g.kind_fluid = kind->code("fluid");
            s.sensors[l] = std::make_unique<rf::BlockSensor>(dev, g);
        }
        (void)drv.bring_current(field);
        const std::vector<rf::BlockSignal> v = s.sensors[l]->evaluate(drv.queue(), drv.buffer(field), drv.buffer("celltype"), tiles, static_cast<float>(s.opt.refine), static_cast<float>(*s.opt.coarsen), {},
                                                                       l == 0 ? std::vector<std::array<std::uint32_t, 4>>{} : ml.tile_grid(l).places());
        const rf::TileGrid& child = ml.tile_grid(l + 1);
        const std::uint32_t nb = s.sensors[l]->blocks_per_tile();
        out[l].reserve(v.size());
        for (std::uint32_t t = 0; t < tiles; ++t) {
            const Index3 at = l == 0 ? Index3{} : ml.tile_grid(l).index(ml.tile_grid(l).slots()[t]);
            for (std::uint32_t b = 0; b < nb; ++b) {
                const rf::BlockSignal& sig = v[static_cast<std::size_t>(t) * nb + b];
                if (sig.max == 0.0f && sig.reach_hi == 0 && sig.reach_lo == 0) continue;
                Index3 c{0, 0, 0};
                if (l > 0)
                    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) c[a] = 2 * at[a] + (b >> a & 1u);
                out[l].emplace_back(l == 0 ? b : child.id(c), sig);
            }
        }
        if (l > 0) std::sort(out[l].begin(), out[l].end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    }
    return out;
}

static const char* const kDroppedAdvice =
    "A feature that is refined in part only can give a larger error than no refinement at all. Raise max_tiles, use a larger `refine`, fewer levels, or a region. This is reported once; amr_info counts it (dropped)";

void Simulation::Impl::amr_count(const std::vector<rf::LevelPlan>& plan, std::uint64_t step) {
    AmrState& s = *amr_state;
    std::uint64_t dropped = 0;
    for (const rf::LevelPlan& p : plan) {
        dropped += p.dropped;
        s.count.blocked += p.blocked;
    }
    s.count.dropped += dropped;
    if (dropped == 0 || s.warned) return;
    s.warned = true;
    turbolbm::sim::Warning w;
    w.requirement = "AMR";
    w.subject = "amr capacity";
    w.text = "amr: at step " + std::to_string(step) + " there was no tile for " + std::to_string(dropped) + " wanted block(s). " + kDroppedAdvice;
    w.step = step;
    own_warnings.push_back(std::move(w));
}

double Simulation::Impl::amr_cost(const rf::MultiLevelEngine& ml) const {
    std::vector<rf::LevelLoad> load;
    for (std::uint32_t l = 1; l <= amr_state->opt.levels; ++l) load.push_back(ml.tile_load(l));
    load.back().alone = load.back().whole && amr_alone(ml);
    return rf::relative_cost(dim, amr_state->opt.block, std::uint64_t{opt.shape[0]} * opt.shape[1] * opt.shape[2], load);
}

void Simulation::Impl::amr_warn_cost(const rf::MultiLevelEngine& ml, const turbolbm::backend::Device& dev, std::uint64_t step, bool chosen) {
    AmrState& s = *amr_state;
    double fine = static_cast<double>(opt.shape[0]) * opt.shape[1] * opt.shape[2];
    for (std::uint32_t l = 0; l < s.opt.levels; ++l) fine *= dim == 3 ? 8.0 : 4.0;
    if (s.cost_warned || fine < 1e6 || dev.info().is_cpu) return;
    const double cost = amr_cost(ml);
    if (cost <= 1.1) return;
    s.cost_warned = true;
    const rf::TileGrid& g = ml.tile_grid(s.opt.levels);
    bool fill = !s.opt.fill && !chosen && s.possible == g.candidate_count() && amr_alone(ml);
    for (std::uint32_t l = 1; l <= s.opt.levels; ++l) fill = fill && s.specs[l - 1].whole && s.specs[l - 1].capacity == ml.tile_grid(l).candidate_count();
    char ratio[32];
    std::snprintf(ratio, sizeof ratio, "%.1f", cost);
    turbolbm::sim::Warning w;
    w.requirement = "AMR";
    w.subject = "amr cost";
    w.text = "amr: at step " + std::to_string(step) + " level " + std::to_string(s.opt.levels) + " has " + std::to_string(g.active()) + " of " + std::to_string(g.candidate_count()) +
             " blocks, and a step takes about " + ratio + " times as long as on a uniform grid of the finest cells. That grid is the better choice if it fits into the memory. Else refine less: a larger `refine`, a smaller `buffer` or a `region`";
    if (fill) w.text += ". Or leave `fill` on: blocks are then added where that saves time, up to the whole domain, which takes about the time of that grid";
    w.step = step;
    own_warnings.push_back(std::move(w));
}

/* What the interrupted run warned of, and a choice of tiles that can differ from the one that it would have made. */
void Simulation::Impl::amr_warn_restart(std::uint64_t step) {
    AmrState& s = *amr_state;
    amr_warn_buffer();
    const auto warn = [&](const char* subject, std::string text) {
        turbolbm::sim::Warning w;
        w.requirement = "AMR";
        w.subject = subject;
        w.text = std::move(text);
        w.step = step;
        own_warnings.push_back(std::move(w));
    };
    if (s.count.dropped > 0) {
        s.warned = true;
        warn("amr capacity", "amr: up to the restart at step " + std::to_string(step) + " there was no tile for " + std::to_string(s.count.dropped) + " wanted block(s), summed over the changes of the tiles. " + kDroppedAdvice);
    }
    const auto form = [](bool whole, std::uint32_t room) { return std::string(whole ? "whole" : "tile by tile") + ", room for " + std::to_string(room); };
    std::string other;
    for (std::size_t i = 0; i < s.specs.size(); ++i) {
        const auto& [whole, room] = s.stored[i];
        const rf::TileSpec& now = s.specs[i];
        if (room == now.capacity && (whole == now.whole || !s.opt.fill)) continue;   // without `fill` the form alone changes nothing
        other += (other.empty() ? "" : "; ") + std::string("level ") + std::to_string(i + 1) + " was stored " + form(whole, room) + " tiles, now " + form(now.whole, now.capacity);
    }
    if (!other.empty()) warn("amr restart", "amr: the restart stores the tiles in another way than the interrupted run: " + other + ". The tiles, and with them the results, can differ from those of a run without the interruption. The memory of the device decides this, or max_tiles");
}

void Simulation::Impl::amr_warn_buffer() {
    const Amr& o = amr_state->opt;
    if (o.buffer < 3) {
        turbolbm::sim::Warning w;
        w.requirement = "AMR";
        w.subject = "amr buffer width";
        w.text = "amr: buffer = " + std::to_string(o.buffer) + " is below 3 cells: an edge of the refined region that close to a layer about one cell thick disturbs it, and the disturbance can grow. Use buffer = 3 or more where the flow has thin layers";
        own_warnings.push_back(std::move(w));
    }
    if (amr_state->kind == rf::SensorKind::scalar) return;
    const double path = o.u_ref * static_cast<double>(*o.every) * static_cast<double>(1u << (o.levels - 1));
    if (path <= o.buffer * (1.0 + 1e-9)) return;
    turbolbm::sim::Warning w;
    w.requirement = "AMR";
    w.subject = "amr buffer";
    w.text = "amr: between two evaluations a feature with the velocity u_ref crosses " + turbolbm::sim::g6(path) + " cells of the finest parent level, more than buffer = " + std::to_string(o.buffer) +
             ": it can leave the tiles. Use a smaller `every` or a larger `buffer`";
    own_warnings.push_back(std::move(w));
}

/* The steps between two evaluations. With every possible block in use the sensor can only find that some are no longer worth it, so it looks less often. */
std::uint64_t Simulation::Impl::amr_interval() const {
    const AmrState& s = *amr_state;
    if (!s.opt.fill || s.tiles.back().empty()) return *s.opt.every;
    const std::uint64_t every = *s.opt.every;
    if (s.tiles.back().size() < s.possible || every > std::numeric_limits<std::uint64_t>::max() / 16) return every;
    return every * std::max<std::uint64_t>(16, (640 + every - 1) / every);
}

/* Whether nothing but the finest level is stepped once every block is in use. */
bool Simulation::Impl::amr_alone(const rf::MultiLevelEngine& ml) const {
    const AmrState& s = *amr_state;
    const auto& fields = ml.built_model(0).registry.fields;
    const bool walls = std::any_of(s.walls.begin(), s.walls.end(), [](const auto& w) { return !w.empty(); }), lagged = fields.find("wale_nu_t") != nullptr || fields.find("reg_s") != nullptr;
    return !(walls && s.kept_cells) && !(s.opt.levels > 1 && s.opt.block < 8 && lagged);
}

void Simulation::Impl::amr_fill(std::vector<rf::LevelPlan>& plan, const rf::MultiLevelEngine& ml) {
    AmrState& s = *amr_state;
    if (!s.opt.fill) return;
    std::vector<rf::FillCost> costs;
    const bool alone = amr_alone(ml);
    for (std::uint32_t l = 1; l <= s.opt.levels && s.specs[l - 1].whole; ++l) {
        costs.push_back(rf::fill_cost(dim, s.opt.block, l, *s.opt.every));
        if (!alone) costs.back().alone = 0.0;
    }
    rf::fill_plan(s.plan, plan, s.tiles, costs);
}

std::uint64_t Simulation::Impl::next_amr_step(std::uint64_t t) const {
    if (!amr_state || *amr_state->opt.every == 0) return std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t every = amr_interval();
    return (t / every + 1) * every;
}

void Simulation::Impl::amr_follow() {
    if (!amr_state || *amr_state->opt.every == 0) return;
    const std::uint64_t t = time();
    if (t % amr_interval() == 0 && t != amr_state->last_step) amr_regrid(std::nullopt);
}

void Simulation::Impl::require_amr(const char* call, std::optional<std::uint32_t> level) {
    finalize();
    if (!amr_state) bad_arg(std::string(call) + ": the run has no adaptive tiles (declare them with amr before the first run)");
    if (level && (*level < 1 || *level > amr_state->opt.levels)) bad_arg(std::string(call) + ": there is no level " + std::to_string(*level) + " of tiles, the levels are 1 to " + std::to_string(amr_state->opt.levels));
}

void Simulation::Impl::amr_regrid(const std::optional<AmrChoice>& choice) {
    require_amr("amr_regrid");
    AmrState& s = *amr_state;
    std::vector<std::set<std::uint32_t>> wanted(s.opt.levels);
    if (choice)
        for (const auto& [level, list] : *choice) {
            require_amr("amr_regrid", level);
            const Index3 n = s.plan.candidates(level);
            for (const Index3& c : list) {
                if (c[0] >= n[0] || c[1] >= n[1] || c[2] >= n[2]) bad_arg("amr_regrid: level " + std::to_string(level) + " has no block (" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")");
                wanted[level - 1].insert(ml_engine->tile_grid(level).id(c));
            }
        }
    ml_engine->finish();
    const std::uint64_t step = time();
    const Clock::time_point t0 = Clock::now();
    std::vector<rf::Signals> signals;
    if (!choice) signals = amr_signals(*ml_engine, *device);
    const Clock::time_point t1 = Clock::now();
    std::vector<rf::LevelPlan> plan = choice ? rf::plan_forced(s.plan, wanted) : rf::plan_regrid(s.plan, s.tiles, signals);
    if (!choice) amr_fill(plan, *ml_engine);
    std::vector<rf::ActiveTiles> next = tiles_of(plan);
    const Clock::time_point t2 = Clock::now();
    const std::vector<rf::TileChange> changes = ml_engine->set_tiles(amr_ids(next));
    const double change = seconds_between(t2, Clock::now());
    s.tiles = std::move(next);
    s.last_step = step;
    for (const rf::TileChange& c : changes) {
        s.count.added += c.added.size();
        s.count.removed += c.removed.size();
    }
    ++s.count.regrids;
    s.count.seconds_sensor += seconds_between(t0, t1);
    s.count.seconds_plan += seconds_between(t1, t2);
    s.count.seconds_change += change;
    s.count.seconds = s.count.seconds_sensor + s.count.seconds_plan + s.count.seconds_change;
    amr_count(plan, step);
    amr_warn_cost(*ml_engine, *device, step, choice.has_value());
}

std::vector<Index3> Simulation::Impl::amr_tiles(std::uint32_t level) {
    require_amr("amr_tiles", level);
    std::vector<Index3> v;
    for (const auto& t : amr_state->tiles[level - 1]) v.push_back(ml_engine->tile_grid(level).index(t.first));
    return v;
}

AmrInfo Simulation::Impl::amr_info() {
    require_amr("amr_info");
    AmrInfo info = amr_state->count;
    info.block = amr_state->opt.block;
    info.cost = amr_cost(*ml_engine);
    for (std::uint32_t l = 1; l <= amr_state->opt.levels; ++l) {
        const rf::TileGrid& g = ml_engine->tile_grid(l);
        std::uint64_t cells = g.active();
        for (int a = 0; a < dim; ++a) cells *= 2ull * info.block;
        info.levels.push_back({l, g.active(), g.spec().capacity, g.candidate_count(), cells, g.spec().whole});
    }
    return info;
}

AmrField Simulation::Impl::amr_field(const std::string& name, std::uint32_t level) {
    require_amr("amr_field", level);
    rf::TileArray a = ml_engine->read_tiles(level, name);
    AmrField f;
    f.tiles = amr_tiles(level);
    f.element = std::string(elem_name(a.elem));
    f.shape = a.shape;
    f.components = a.components;
    f.bytes = std::move(a.bytes);

    /* a wall cell has the values that the unrefined grid shows in one */
    const bool moment = name == "rho" || name == "u" || name == "T" || name == "nu_t" || name == "wale_nu_t";
    if (!moment || a.elem != md::Elem::f32) return f;
    const float rest = name == "rho" ? 1.0f : name == "T" ? static_cast<float>(opt.thermal->T0) : 0.0f;
    const rf::TileGrid& grid = ml_engine->tile_grid(level);
    const md::CelltypeLayout& layout = ml_engine->built_model(level).registry.celltypes;
    const md::BitGroup* kind = layout.find("kind");
    const std::size_t w = md::elem_bytes(layout.elem()), tile = static_cast<std::size_t>(f.shape[0]) * f.shape[1] * f.shape[2];
    const std::uint32_t gz = dim == 3 ? rf::TileGrid::kGhost : 0;
    const Index3 T = grid.tile_shape();
    const auto& walls = amr_state->walls[level - 1];
    for (std::size_t t = 0; t < f.tiles.size(); ++t) {
        const auto words = walls.find(grid.id(f.tiles[t]));
        if (words == walls.end()) continue;
        for (std::size_t n = 0; n < tile; ++n) {
            const std::size_t x = n % f.shape[0] + rf::TileGrid::kGhost, y = n / f.shape[0] % f.shape[1] + rf::TileGrid::kGhost, z = n / f.shape[0] / f.shape[1] + gz;
            std::uint32_t v = 0;
            std::memcpy(&v, words->second.data() + (x + T[0] * (y + T[1] * z)) * w, w);
            if ((v & kind->mask()) != kind->code("wall")) continue;
            for (std::uint32_t c = 0; c < f.components; ++c) std::memcpy(f.bytes.data() + ((c * f.tiles.size() + t) * tile + n) * sizeof(float), &rest, sizeof(float));
        }
    }
    return f;
}

FieldArray Simulation::Impl::amr_composite(const std::string& name, std::optional<std::uint32_t> level) {
    require_amr("amr_composite", level);
    const std::uint32_t target = level.value_or(amr_state->opt.levels);
    const bool viscosity = name == "nu_t" || name == "wale_nu_t";
    if (!viscosity && name != "rho" && name != "u" && name != "T") bad_arg("amr_composite: '" + name + "' has no conversion between the units of the levels; read it per level with field and amr_field");
    const FieldArray root = field_host_patch(name, 0);
    const std::size_t eb = md::elem_bytes(elem_parse(root.element));
    FieldArray out;
    out.field = root.field;
    out.element = root.element;
    out.components = root.components;
    out.valid_time = root.valid_time;
    std::uint64_t cells = 1;
    double bytes = static_cast<double>(eb) * root.components;
    for (std::size_t a = 0; a < 3; ++a) {
        out.shape[a] = a < static_cast<std::size_t>(dim) ? opt.shape[a] << target : opt.shape[a];
        cells *= out.shape[a];
        bytes *= out.shape[a];
    }
    if (bytes > static_cast<double>(kCompositeBytes))
        bad_arg("amr_composite: '" + name + "' on level " + std::to_string(target) + " needs " + turbolbm::sim::g6(bytes / (1u << 30)) + " GiB, the limit is 2 GiB; ask for a coarser level, or read the tiles with amr_field");
    out.bytes.resize(static_cast<std::size_t>(bytes));

    const auto paint = [&](const std::byte* from, const Index3& shape, const Index3& at, std::uint32_t l, std::uint32_t c) {
        const std::uint32_t r = 1u << (target - l), rz = dim == 3 ? r : 1;
        std::vector<std::byte> row(static_cast<std::size_t>(shape[0]) * r * eb);
        for (std::uint32_t z = 0; z < shape[2]; ++z)
            for (std::uint32_t y = 0; y < shape[1]; ++y) {
                std::byte* to = row.data();
                for (std::uint32_t x = 0; x < shape[0]; ++x, from += eb)
                    for (std::uint32_t k = 0; k < r; ++k, to += eb) std::memcpy(to, from, eb);
                for (std::uint32_t kz = 0; kz < rz; ++kz)
                    for (std::uint32_t ky = 0; ky < r; ++ky) {
                        const std::size_t n = static_cast<std::size_t>(at[0]) * r + static_cast<std::size_t>(out.shape[0]) * ((static_cast<std::size_t>(at[1]) + y) * r + ky + static_cast<std::size_t>(out.shape[1]) * ((static_cast<std::size_t>(at[2]) + z) * rz + kz));
                        std::memcpy(out.bytes.data() + (c * cells + n) * eb, row.data(), row.size());
                    }
            }
    };
    const std::size_t root_cells = static_cast<std::size_t>(opt.shape[0]) * opt.shape[1] * opt.shape[2];
    for (std::uint32_t c = 0; c < root.components; ++c) paint(root.bytes.data() + c * root_cells * eb, opt.shape, {0, 0, 0}, 0, c);
    for (std::uint32_t l = 1; l <= target; ++l) {
        AmrField f = amr_field(name, l);
        if (viscosity) {
            if (f.element != "f32") throw Error(ErrorKind::Internal, "amr_composite: '" + name + "' is not stored as f32");
            const float scale = 1.0f / static_cast<float>(1u << l);
            for (std::size_t b = 0; b < f.bytes.size(); b += sizeof(float)) {
                float v = 0.0f;
                std::memcpy(&v, f.bytes.data() + b, sizeof v);
                v *= scale;
                std::memcpy(f.bytes.data() + b, &v, sizeof v);
            }
        }
        const std::size_t tile = static_cast<std::size_t>(f.shape[0]) * f.shape[1] * f.shape[2] * eb;
        for (std::uint32_t c = 0; c < f.components; ++c)
            for (std::size_t t = 0; t < f.tiles.size(); ++t) {
                Index3 at{0, 0, 0};
                for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) at[a] = f.tiles[t][a] * f.shape[a];
                paint(f.bytes.data() + (c * f.tiles.size() + t) * tile, f.shape, at, l, c);
            }
    }
    return out;
}

std::string Simulation::Impl::amr_describe() const {
    if (!amr_state) return {};
    const Amr& o = amr_state->opt;
    const AmrInfo& c = amr_state->count;
    std::string use;
    for (std::uint32_t l = 1; ml_engine && l <= o.levels; ++l) {
        const rf::TileGrid& g = ml_engine->tile_grid(l);
        use += "amr: level " + std::to_string(l) + ": " + std::to_string(g.active()) + " tiles in use, room for " + std::to_string(g.spec().capacity) + " of " + std::to_string(g.candidate_count()) + " candidates";
        use += g.spec().whole ? ", stored as one grid" : ", stored tile by tile";
        use += "\n";
    }
    return use + "amr: sensor " + o.sensor + ", refine " + turbolbm::sim::g6(o.refine) + ", coarsen " + turbolbm::sim::g6(*o.coarsen) + ", u_ref " + turbolbm::sim::g6(o.u_ref) + ", every " + std::to_string(*o.every) + ", buffer " +
           std::to_string(o.buffer) + ", dwell " + std::to_string(o.dwell) + "\namr: " + std::to_string(c.regrids) + " regrid(s), " + turbolbm::sim::g6(c.seconds) + " s (sensor " + turbolbm::sim::g6(c.seconds_sensor) + ", plan " +
           turbolbm::sim::g6(c.seconds_plan) + ", change of the tiles " + turbolbm::sim::g6(c.seconds_change) + ")\n";
}

}
