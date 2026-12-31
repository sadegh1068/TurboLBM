#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/parallel.hpp"
#include "base/util.hpp"
#include "sim/api/box_cells.hpp"
#include "sim/api/impl.hpp"
#include "sim/geometry/expr/expr.hpp"

/* Adaptive refinement: the declaration, what it refuses, the memory of the levels, the blocks that can be refined, and the start of a run. */

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

using Index3 = std::array<std::uint32_t, 3>;

[[noreturn]] void refuse(const std::string& msg) { throw Error(ErrorKind::Configuration, "amr: " + msg); }

/* Cells of an axis of a box: the cells [at, at + n) of the box, the first of them centred at `origin` in cells of the unrefined grid. */
struct Span {
    std::uint32_t at = 0, n = 0;
    double origin = 0.0;
};
using Spans = std::array<std::vector<Span>, 3>;

/* The cells [first, first + count) of an axis with `extent` cells of size dx; cut at a periodic end. */
std::vector<Span> axis_spans(std::int64_t first, std::int64_t count, std::int64_t extent, bool periodic, double dx) {
    std::vector<Span> v;
    for (std::int64_t at = 0; at < count;) {
        std::int64_t c = first + at, n = count - at;
        if (periodic) {
            c = ((c % extent) + extent) % extent;
            n = std::min(n, extent - c);
        }
        v.push_back({static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(n), -0.5 + (static_cast<double>(c) + 0.5) * dx});
        at += n;
    }
    return v;
}

/* Candidate v of an axis. grow = 0: the stored cells of its tile; else the parent cells that it covers and `grow` more on each side. */
std::vector<Span> tile_axis(const rf::TileSpec& s, std::size_t a, std::uint32_t v, std::uint32_t grow) {
    if (a >= static_cast<std::size_t>(s.dim)) return {{0, 1, 0.0}};
    const std::int64_t B = s.block, i = v, g = grow, G = rf::TileGrid::kGhost;
    if (grow == 0) return axis_spans(2 * B * i - G, 2 * B + 2 * G, static_cast<std::int64_t>(s.root[a]) << s.level, s.periodic[a], 1.0 / static_cast<double>(1u << s.level));
    return axis_spans(B * i - g, B + 2 * g, static_cast<std::int64_t>(s.root[a]) << (s.level - 1), s.periodic[a], 2.0 / static_cast<double>(1u << s.level));
}

std::array<double, 3> cell_step(const rf::TileSpec& s, bool parent) {
    const double dx = (parent ? 2.0 : 1.0) / static_cast<double>(1u << s.level);
    return {dx, dx, s.dim == 2 ? 1.0 : dx};
}

template <class F>
void for_parts(const Spans& s, F&& f) {
    for (const Span& z : s[2])
        for (const Span& y : s[1])
            for (const Span& x : s[0]) f(Index3{x.at, y.at, z.at}, Index3{x.n, y.n, z.n}, std::array<double, 3>{x.origin, y.origin, z.origin});
}

/* Parent cells between a block and the cells that the exchange must not come near: 3 for a moving wall, a pressure or an equilibrium cell, 4 for an open face or a fixed temperature. */
constexpr std::uint32_t kRuleClear = 3;
constexpr std::uint32_t kStrictClear = 4;
constexpr std::uint32_t kStencilGrow = 2;   /* the parent cells that the ghost cells of a tile are filled from reach so far beyond its block */

/* The same boxes as tile_axis() gives. They may reach beyond the domain. */
rf::PatchGeometry tile_box(const rf::TileSpec& s, const Index3& c, std::uint32_t grow) {
    rf::PatchGeometry g;
    g.level = s.level;
    g.dx = cell_step(s, grow != 0)[0];
    for (std::size_t a = 0; a < 3; ++a) {
        g.shape[a] = g.interior[a] = 1;
        if (a >= static_cast<std::size_t>(s.dim)) continue;
        const std::int64_t B = s.block, i = c[a];
        const std::int64_t first = grow == 0 ? 2 * B * i - rf::TileGrid::kGhost : B * i - static_cast<std::int64_t>(grow);
        g.shape[a] = g.interior[a] = grow == 0 ? 2 * s.block + 2 * rf::TileGrid::kGhost : s.block + 2 * grow;
        g.cell_lo_0[a] = -0.5 + static_cast<double>(first) * g.dx;
    }
    return g;
}

/* Whether the walls of a tile and those of its parent cells go together: every ghost cell of fluid finds a parent cell of fluid among those that it is interpolated from, and no wall of the parent has fluid cells only.
   T, solid: the stored cells of the tile. P, parent: the parent cells of the block and kStencilGrow around it. */
bool fits_parent(const Index3& T, const std::vector<std::uint8_t>& solid, const Index3& P, const std::vector<std::uint8_t>& parent, int dim) {
    const std::int64_t G = rf::TileGrid::kGhost;
    const auto at = [&](std::int64_t x, std::int64_t y, std::int64_t z) { return static_cast<std::size_t>(x + P[0] * (y + static_cast<std::int64_t>(P[1]) * z)); };
    std::vector<std::uint8_t> state(parent.size(), 0);   /* 1: has children, 2: one of them is a wall */
    for (std::uint32_t n = 0; n < solid.size(); ++n) {
        const std::array<std::int64_t, 3> c{n % T[0], n / T[0] % T[1], n / T[0] / T[1]};
        std::array<std::int64_t, 3> p{}, r{};
        bool ghost = false;
        for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
            ghost = ghost || c[a] < G || c[a] >= static_cast<std::int64_t>(T[a]) - G;
            p[a] = (c[a] - G + 2 * static_cast<std::int64_t>(kStencilGrow)) / 2;
            r[a] = 1;
        }
        state[at(p[0], p[1], p[2])] |= solid[n] != 0 ? 3 : 1;
        if (!ghost || solid[n] != 0) continue;
        bool found = false;
        for (std::int64_t z = p[2] - r[2]; z <= p[2] + r[2]; ++z)
            for (std::int64_t y = p[1] - r[1]; y <= p[1] + r[1]; ++y)
                for (std::int64_t x = p[0] - r[0]; x <= p[0] + r[0]; ++x) found = found || parent[at(x, y, z)] == 0;
        if (!found) return false;
    }
    for (std::size_t n = 0; n < parent.size(); ++n)
        if (parent[n] != 0 && state[n] == 1) return false;
    return true;
}

/* Whether a parent cell of fluid under the block has wall cells only: its state then comes from no tile, and the parent level is stepped with every block in use too. */
bool keeps_parent(const Index3& T, const std::vector<std::uint8_t>& solid, const Index3& P, const std::vector<std::uint8_t>& parent, int dim) {
    const std::uint32_t G = rf::TileGrid::kGhost, flat = dim == 2 ? 1 : 0, B = P[0] - 2 * kStencilGrow;
    for (std::uint32_t n = 0; n < B * B * (flat != 0 ? 1 : B); ++n) {
        const Index3 c{n % B, n / B % B, n / (B * B)};
        if (parent[c[0] + kStencilGrow + P[0] * (c[1] + kStencilGrow + static_cast<std::size_t>(P[1]) * (flat != 0 ? 0 : c[2] + kStencilGrow))] != 0) continue;
        bool alone = true;
        for (std::uint32_t i = 0; i < (flat != 0 ? 4u : 8u) && alone; ++i)
            alone = solid[G + 2 * c[0] + (i & 1) + T[0] * (G + 2 * c[1] + (i >> 1 & 1) + static_cast<std::size_t>(T[1]) * (flat != 0 ? 0 : G + 2 * c[2] + (i >> 2)))] != 0;
        if (alone) return true;
    }
    return false;
}

/* The steps in which a feature with twice the velocity u_ref crosses the buffer. */
std::uint64_t default_interval(const Amr& o) {
    const double steps = 0.5 * o.buffer / (o.u_ref * static_cast<double>(1u << (o.levels - 1)));
    return static_cast<std::uint64_t>(std::clamp(std::floor(steps * (1.0 + 1e-9)), 1.0, 80.0));
}

}

void Simulation::Impl::amr_declare(const Amr& given) {
    require_open("amr");
    if (amr_state) refuse("the settings were given already");
    if (!refinements.empty()) refuse("adaptive tiles and add_refinement cannot be used in the same run");
    Amr o = given;
    const auto positive = [](double v, const char* name) {
        if (!(std::isfinite(v) && v > 0.0)) refuse(std::string(name) + " must be finite and above 0");
    };
    if (o.levels < 1 || o.levels > 16) refuse("levels must be 1 to 16");
    if (o.block < 4 || o.block % 2 != 0) refuse("block must be even and at least 4, not " + std::to_string(o.block));
    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
        if (opt.shape[a] % o.block != 0) refuse("the shape must be a multiple of block = " + std::to_string(o.block) + " on every axis, axis " + std::to_string(a) + " has " + std::to_string(opt.shape[a]) + " cells");
    positive(o.u_ref, "u_ref");
    positive(o.refine, "refine");
    if (!o.coarsen) o.coarsen = 0.5 * o.refine;
    positive(*o.coarsen, "coarsen");
    if (!(*o.coarsen < o.refine)) refuse("coarsen must be below refine");
    if (o.buffer < 1 || o.buffer >= o.block) refuse("buffer must be at least 1 and below block");
    if (o.dwell < 1) refuse("dwell must be at least 1");
    if (o.max_tiles.size() > 1 && o.max_tiles.size() != o.levels) refuse("max_tiles has " + std::to_string(o.max_tiles.size()) + " entries for " + std::to_string(o.levels) + " level(s)");
    if (std::find(o.max_tiles.begin(), o.max_tiles.end(), 0u) != o.max_tiles.end()) refuse("max_tiles must be at least 1");
    if (o.region) {
        auto& [lo, hi] = *o.region;
        if (dim == 2) {
            lo[2] = 0;
            hi[2] = 1;
        }
        for (std::size_t a = 0; a < 3; ++a)
            if (lo[a] >= hi[a] || hi[a] > opt.shape[a]) refuse("the region is empty or leaves the grid on axis " + std::to_string(a) + (a == 2 && hi[a] == 0 ? " (a 3D run needs 3 coordinates)" : ""));
        for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
            if ((static_cast<std::uint64_t>(lo[a]) + o.block - 1) / o.block * o.block + o.block > hi[a]) refuse("the region holds no whole block of " + std::to_string(o.block) + " cells on axis " + std::to_string(a) + ", so nothing would be refined");
    }
    AmrState s;
    if (o.sensor == "vorticity") s.kind = rf::SensorKind::vorticity;
    else if (o.sensor == "gradient") s.kind = rf::SensorKind::gradient;
    else if (o.sensor == "scalar") s.kind = rf::SensorKind::scalar;
    else refuse("the sensor is 'vorticity', 'gradient' or 'scalar', not '" + o.sensor + "'");
    s.slots_only = turbolbm::env_value("TURBOLBM_AMR_TILES") == "slots";   // for tests
    if (!o.every) o.every = s.kind == rf::SensorKind::scalar ? 16 : default_interval(o);
    s.opt = std::move(o);
    amr_state = std::move(s);
}

/* What the declared run cannot have together with adaptive tiles. All of it before a device is opened. */
void Simulation::Impl::amr_check() const {
    const Needs need = needs();
    const auto no = [](const std::string& what) { refuse(what + " cannot be used with adaptive tiles yet"); };
    if (opt.policy == "strict") refuse("the sensor reads derived fields between their outputs, which policy='strict' forbids");
    if (opt.wall_mode != "one_step") refuse("wall_mode='implicit' keeps reflected populations in the memory of the wall cells, which a change of the tiles does not carry; use 'one_step'");
    if (opt.storage.size() > 3 && opt.storage.ends_with("_sr"))
        refuse("storage='" + opt.storage + "' rounds with random numbers that depend on the place of a cell in memory, so the result would depend on where a tile is stored; use the storage without '_sr'");
    if (need.wall_function) no("a wall function");
    if (stg_force) refuse("synthetic turbulence as a volume force cannot be used with adaptive tiles; make it at an inlet of the unrefined grid, with mode='velocity'");
    if (amr_state->kind == rf::SensorKind::scalar && !thermal_on()) refuse("the sensor 'scalar' is the gradient of T, and the run has no Thermal");
}

void Simulation::Impl::amr_plan_spec() {
    AmrState& s = *amr_state;
    rf::PlanSpec p;
    p.dim = dim;
    p.block = s.opt.block;
    p.root = opt.shape;
    p.periodic = periodic_axes();
    p.levels = s.opt.levels;
    p.dwell = s.opt.dwell;
    s.specs.clear();
    for (std::uint32_t l = 1; l <= p.levels; ++l) {
        rf::TileSpec t;
        t.dim = dim;
        t.level = l;
        t.block = p.block;
        t.root = p.root;
        t.periodic = p.periodic;
        s.specs.push_back(t);
    }
    s.plan = std::move(p);
    s.tiles.assign(s.opt.levels, {});
    s.walls.assign(s.opt.levels, {});
    s.sensors.clear();
    s.sensors.resize(s.opt.levels);
    s.count = {};
    s.last_step = 0;
    s.warned = s.cost_warned = false;
}

/* How the levels are stored and how many tiles they have room for. */
void Simulation::Impl::amr_capacity(const turbolbm::backend::Device& dev, const md::ModuleRegistry& mreg, const md::ModelConfig& root_cfg) {
    AmrState& s = *amr_state;
    std::vector<rf::MultiLevelEngine::PatchSetup> one;
    amr_setups(root_cfg, {0.0, 0.0, 0.0}, one);   // with one tile per level
    std::vector<rf::TileDemand> need;
    double all = 0.0;
    for (std::size_t i = 0; i < one.size(); ++i) {
        const md::ModelRegistry reg = md::build_registry(md::resolve(mreg, one[i].model_cfg), one[i].model_cfg);
        const rf::TileGrid grid(s.specs[i]);
        rf::TileDemand d{grid.candidate_count(), grid.tile_cells(), reg.fields.footprint_bytes(), 0, 1};
        for (int a = 0; a < dim; ++a) d.inside *= 2ull * s.opt.block;
        for (const md::FieldSpec& f : reg.fields.fields())
            if (f.kind != md::FieldKind::sparse) d.largest = std::max(d.largest, reg.fields.buffer_bytes(f.name) * f.copies);
        all += static_cast<double>(d.candidates) * static_cast<double>(d.bytes);
        need.push_back(d);
    }
    const rf::TileMemory memory{md::build_registry(md::resolve(mreg, root_cfg), root_cfg).fields.footprint_bytes(), s.device_bytes.value_or(dev.info().mem_bytes), dev.info().max_alloc, dev.info().is_cpu};
    const std::vector<std::uint32_t>& m = s.opt.max_tiles;
    const std::vector<std::uint32_t> wanted = m.size() == 1 ? std::vector<std::uint32_t>(need.size(), m[0]) : m;
    const rf::TileStorage storage = rf::tile_storage(need, memory, wanted, s.slots_only);
    s.plan.capacity.clear();
    std::string cut;
    for (std::size_t i = 0; i < need.size(); ++i) {
        const std::uint64_t candidates = need[i].candidates;
        s.specs[i].capacity = static_cast<std::uint32_t>(std::min<std::uint64_t>(m.empty() ? storage.capacity[i] : wanted[i], candidates));
        s.specs[i].whole = storage.whole[i];
        s.plan.capacity.push_back(s.specs[i].capacity);
        if (m.empty() && s.specs[i].capacity < candidates) cut += (cut.empty() ? "" : ", ") + std::string("level ") + std::to_string(i + 1) + ": " + std::to_string(s.specs[i].capacity) + " of " + std::to_string(candidates);
    }
    if (cut.empty()) return;
    own_warnings.push_back(turbolbm::sim::Warning{"AMR", "amr memory",
                                                  "amr: max_tiles is chosen by the memory of the device: " + cut + " tiles. All of them would need " + turbolbm::sim::g6(all / 1073741824.0) + " GiB, " +
                                                      turbolbm::sim::g6(static_cast<double>(rf::tile_budget(memory)) / 1073741824.0) + " GiB are given to the levels stored tile by tile; a level stored whole can take more"});
}

/* Which blocks can be refined, and the cell types of those with a wall. A block stays coarse outside the region, near a cell with a rule that only the unrefined grid has, and where its walls do not fit those of its parent. */
void Simulation::Impl::amr_eligibility(const rf::MultiLevelEngine& ml) {
    AmrState& s = *amr_state;
    std::array<const FaceDecl*, 6> face{};
    for (const FaceDecl& f : faces) {
        const auto i = static_cast<std::size_t>(f.spec.face);
        if (face[i] == nullptr || f.spec.order >= face[i]->spec.order) face[i] = &f;
    }
    const std::array<bool, 3> per = periodic_axes();
    bool all = geoms.empty() && !s.opt.region;
    for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) all = all && per[a];
    std::vector<std::vector<std::uint8_t>>& out = s.plan.eligible;
    out.assign(s.opt.levels, {});
    s.walls.assign(s.opt.levels, {});
    s.kept_cells = false;
    if (all) return;

    for (const rf::TileSpec& t : s.specs) {
        const rf::TileGrid grid(t);
        const Index3 n = grid.candidates();
        std::vector<std::uint8_t>& ok = out[t.level - 1];
        ok.assign(grid.candidate_count(), 1);
        std::vector<std::uint8_t> wall(ok.size(), 0);   // a wall may lie in the tile

        std::array<std::vector<std::uint8_t>, 3> axis_ok, axis_wall;
        for (std::size_t a = 0; a < 3; ++a) {
            axis_ok[a].assign(n[a], 1);
            axis_wall[a].assign(n[a], 0);
            if (a >= static_cast<std::size_t>(dim)) continue;
            for (std::uint32_t v = 0; v < n[a]; ++v) {
                bool good = true;
                for (std::size_t hi = 0; hi < 2 && !per[a]; ++hi) {
                    const auto reaches = [&](std::uint32_t grow) {   // the outermost layer of root cells
                        const Span b = tile_axis(t, a, v, grow).front();
                        const double last = b.origin + static_cast<double>(b.n - 1) * cell_step(t, grow != 0)[a];
                        return hi == 1 ? last > static_cast<double>(opt.shape[a]) - 1.5 : b.origin < 0.5;
                    };
                    const FaceDecl* f = face[2 * a + hi] != nullptr ? face[2 * a + hi] : face[2 * a + 1 - hi];   // beyond an end without a condition lie the cells of the other end
                    const geo::Condition c = f != nullptr ? f->spec.cond : geo::Condition::wall;
                    if (c == geo::Condition::wall && !(thermal_on() && f != nullptr && f->cond.temperature)) {
                        if (reaches(0)) axis_wall[a][v] = 1;
                    } else {
                        const bool rule = !thermal_on() && (c == geo::Condition::moving_wall || c == geo::Condition::pressure || c == geo::Condition::equilibrium);
                        good = good && !reaches(0) && !reaches(rule ? kRuleClear : kStrictClear);
                    }
                }
                if (s.opt.region) {
                    const std::uint64_t at = static_cast<std::uint64_t>(t.block) * v, k = t.level - 1;
                    good = good && at >= static_cast<std::uint64_t>((*s.opt.region)[0][a]) << k && at + t.block <= static_cast<std::uint64_t>((*s.opt.region)[1][a]) << k;
                }
                axis_ok[a][v] = good ? 1 : 0;
            }
        }
        for (std::uint32_t id = 0; id < ok.size(); ++id) {
            const Index3 c = grid.index(id);
            ok[id] = axis_ok[0][c[0]] & axis_ok[1][c[1]] & axis_ok[2][c[2]];
            wall[id] = axis_wall[0][c[0]] | axis_wall[1][c[1]] | axis_wall[2][c[2]];
        }

        for (const GeomDecl& g : geoms) {
            const std::optional<double> m = g.shape.si ? std::optional<double>(units->m()) : std::nullopt;
            const bool thermal_rule = thermal_on() && (g.temperature || g.kind != "wall");
            const bool root_only = g.force_user != 0 || (g.kind == "wall" && g.shape.interpolated);   // only the unrefined grid has distances to a curved wall and measures forces
            const bool plain = !thermal_rule && !root_only && g.kind == "wall";
            const std::uint32_t clear = thermal_rule || root_only ? kStrictClear : plain ? 1 : kRuleClear;
            std::array<geo::Bounds, 2> box;   // in the cells of this level and in those of the parent level: an open mesh can go on beyond its vertices, not on both in the same way
            for (std::size_t k = 0; k < 2; ++k) {
                const std::array<double, 3> step = cell_step(t, k != 0);
                std::array<double, 3> origin{0.0, 0.0, 0.0};
                for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) origin[a] = -0.5 + 0.5 * step[a];
                const std::optional<geo::Frame::Whole> whole = whole_level(origin, step);
                box[k] = geo::for_grid(g.built, geo::Frame{whole->dims, origin, step, m, whole, {}})->bounds();
            }
            std::array<std::vector<std::uint8_t>, 3> near;
            for (std::size_t a = 0; a < 3; ++a) {
                near[a].assign(n[a], a < static_cast<std::size_t>(dim) ? 0 : 1);
                if (a >= static_cast<std::size_t>(dim)) continue;
                for (std::uint32_t v = 0; v < n[a]; ++v)
                    for (const std::uint32_t grow : {0u, clear})
                        for (const Span& p : tile_axis(t, a, v, grow)) {
                            const double unit = m.value_or(1.0), last = p.origin + static_cast<double>(p.n - 1) * cell_step(t, grow != 0)[a], margin = 1e-3;
                            const geo::Bounds& b = box[grow != 0 ? 1 : 0];
                            if ((last + margin) * unit >= b.lo[a] && (p.origin - margin) * unit <= b.hi[a]) near[a][v] = 1;
                        }
            }
            std::vector<std::uint32_t> test;
            for (std::uint32_t id = 0; id < ok.size(); ++id) {
                const Index3 c = grid.index(id);
                if (ok[id] != 0 && (near[0][c[0]] & near[1][c[1]] & near[2][c[2]]) != 0) test.push_back(id);
            }
            if (plain) {
                for (const std::uint32_t id : test) wall[id] = 1;
                continue;
            }
            turbolbm::parallel_for(test.size(), [&](std::size_t x) {
                const Index3 c = grid.index(test[x]);
                bool hit = false;
                for (const std::uint32_t grow : {0u, clear})
                    for_parts({tile_axis(t, 0, c[0], grow), tile_axis(t, 1, c[1], grow), tile_axis(t, 2, c[2], grow)}, [&](const Index3&, const Index3& shape, const std::array<double, 3>& origin) {
                        if (hit) return;
                        const std::array<double, 3> step = cell_step(t, grow != 0);
                        const std::vector<std::uint8_t> mask = geo::rasterise_mapped(*g.built, shape, origin, step, m, 1, nullptr, {}, whole_level(origin, step));
                        hit = std::any_of(mask.begin(), mask.end(), [](std::uint8_t b) { return b != 0; });
                    });
                if (hit) ok[test[x]] = 0;
            });
        }

        std::vector<std::uint32_t> test;
        for (std::uint32_t id = 0; id < ok.size(); ++id)
            if (ok[id] != 0 && wall[id] != 0) test.push_back(id);
        const turbolbm::sim::BuiltModel& built = ml.built_model(t.level);
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
        const Index3 T = grid.tile_shape();
        md::ModelConfig one = built.config;
        one.block = md::BlockGeometry{T, {false, false, false}, 0};
        one.tile_edge = 0;
        const md::ModelRegistry of_tile = md::build_registry(built.active, one);
        std::mutex lock;
        std::map<std::string, bool> leaky;   // meshes with an odd number of crossings along a ray, and whether they are repaired
        turbolbm::parallel_for(test.size(), [&](std::size_t x) {
            const Index3 c = grid.index(test[x]);
            std::vector<geo::MeshNote> notes;
            std::vector<std::byte> words = box_celltypes(tile_box(t, c, 0), built, of_tile, &notes);
            std::vector<std::uint8_t> solid(words.size() / w);
            for (std::size_t i = 0; i < solid.size(); ++i) {
                std::uint32_t v = 0;
                std::memcpy(&v, words.data() + i * w, w);
                solid[i] = (v & kind->mask()) != kind->code("fluid") ? 1 : 0;
            }
            const rf::PatchGeometry pg = tile_box(t, c, kStencilGrow);
            const std::vector<std::uint8_t> parent = box_grid(pg).kind;
            const bool fits = fits_parent(T, solid, pg.shape, parent, dim), some = std::any_of(solid.begin(), solid.end(), [](std::uint8_t b) { return b != 0; });
            const bool keeps = fits && some && keeps_parent(T, solid, pg.shape, parent, dim);
            const std::lock_guard<std::mutex> hold(lock);
            for (const geo::MeshNote& note : notes)
                if (note.columns != 0) leaky.emplace(note.mesh, note.repair);
            if (!fits) ok[test[x]] = 0;
            else if (some) s.walls[t.level - 1].emplace(test[x], std::move(words));
            s.kept_cells = s.kept_cells || keeps;
        });
        for (const auto& [mesh, repair] : leaky)
            own_warnings.push_back(turbolbm::sim::Warning{"IO-5", "mesh", "IO-5: mesh '" + mesh + "' is not watertight: rays through the cells of level " + std::to_string(t.level) + " cross it an odd number of times" +
                                                                                 (repair ? "; resolved by the majority vote of the two other axes (repair)" : "; repair=True resolves them by the majority vote of the two other axes")});
        if (std::all_of(ok.begin(), ok.end(), [](std::uint8_t b) { return b != 0; })) ok.clear();   // empty: every block
    }
}

void Simulation::Impl::amr_setups(const md::ModelConfig& root_cfg, const std::array<double, 3>& f0, std::vector<rf::MultiLevelEngine::PatchSetup>& out) const {
    const double tau0 = 3.0 * opt.collision.viscosity + 0.5;
    std::string kind = opt.collision.kind;
    for (char& c : kind) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    for (const rf::TileSpec& t : amr_state->specs) {
        const double scale = static_cast<double>(1u << t.level);
        rf::MultiLevelEngine::PatchSetup ps;
        ps.geom = rf::tile_level_geometry(t);
        ps.model_cfg = rf::scale_model_config(root_cfg, *lat, ps.geom, false, opt.collision.viscosity, kind, opt.collision.magic, opt.collision.preset, opt.collision.bulk_viscosity);
        std::erase_if(ps.model_cfg.modules, [](const std::string& m) { return m == "boundary.pressure" || m == "thermal.outlet" || m == "boundary.interpolated" || m == "observe.force" || m == "observe.force_wall" || m == "boundary.stg"; });   // no tile comes near such a cell
        std::erase_if(ps.model_cfg.params, [](const auto& p) { return p.first.starts_with("stg_bc_"); });
        ps.driver_opt = driver_options();
        ps.tau = 0.5 + scale * (tau0 - 0.5);
        ps.body_force = {f0[0] / scale, f0[1] / scale, f0[2] / scale};
        ps.tiles = t;
        out.push_back(std::move(ps));
    }
}

/* The declared initial state at the cells of the tiles in use. */
void Simulation::Impl::amr_upload_tiles(rf::MultiLevelEngine& ml, std::uint32_t level) const {
    const rf::TileGrid& grid = ml.tile_grid(level);
    const rf::TileSpec& t = grid.spec();
    const std::size_t cells = grid.tile_cells(), N = cells * grid.active(), D = static_cast<std::size_t>(dim);
    const Index3 T = grid.tile_shape();
    if (N == 0) return;
    std::vector<float> rho(N, 1.0f), u(D * N, 0.0f), temp(thermal_on() ? N : 0, thermal_on() ? static_cast<float>(opt.thermal->T0) : 0.0f);
    for (const Op& op : ops) {
        if (op.geometry || op.fill) continue;
        const InitDecl& d = inits[op.index];
        const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(d.expression, d.constants, true);
        std::vector<float>& field = d.field == "rho" ? rho : thermal_on() && d.field == "T" ? temp : u;
        const std::size_t comps = field.size() / N;
        std::optional<std::array<double, 3>> si;
        if (d.si) si = std::array<double, 3>{units->m(), units->s(), units->factor(d.field == "rho" ? turbolbm::sim::kDensity : turbolbm::sim::kVelocity)};
        turbolbm::parallel_for(grid.active(), [&](std::size_t slot) {
            const Index3 v = grid.index(grid.slots()[slot]);
            for_parts({tile_axis(t, 0, v[0], 0), tile_axis(t, 1, v[1], 0), tile_axis(t, 2, v[2], 0)}, [&](const Index3& at, const Index3& shape, const std::array<double, 3>& origin) {
                const std::size_t part = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2];
                std::vector<float> values(comps * part);
                turbolbm::sim::expr::fill_mapped(c, shape, origin, cell_step(t, false), opt.shape, 0.0, values, si, 1);
                const float* from = values.data();
                for (std::size_t k = 0; k < comps; ++k)
                    for (std::uint32_t z = 0; z < shape[2]; ++z)
                        for (std::uint32_t y = 0; y < shape[1]; ++y, from += shape[0])
                            std::memcpy(field.data() + k * N + slot * cells + at[0] + T[0] * (at[1] + y + static_cast<std::size_t>(T[1]) * (at[2] + z)), from, shape[0] * sizeof(float));
            });
        });
    }
    const md::CelltypeLayout& layout = ml.built_model(level).registry.celltypes;
    std::uint32_t word = layout.find("kind")->code("fluid");
    if (thermal_on()) word |= layout.find("thermal_kind")->code("adiabatic");
    const std::size_t w = md::elem_bytes(layout.elem());
    std::vector<std::byte> words(N * w);
    for (std::size_t n = 0; n < N; ++n) std::memcpy(words.data() + n * w, &word, w);
    const auto& walls = amr_state->walls[level - 1];
    for (std::size_t slot = 0; slot < grid.active(); ++slot)
        if (const auto it = walls.find(grid.slots()[slot]); it != walls.end()) std::memcpy(words.data() + slot * cells * w, it->second.data(), it->second.size());
    ml.upload_tiles(level, "celltype", words);
    ml.upload_tiles(level, "rho", std::as_bytes(std::span<const float>(rho)));
    ml.upload_tiles(level, "u", std::as_bytes(std::span<const float>(u)));
    if (thermal_on()) ml.upload_tiles(level, "T", std::as_bytes(std::span<const float>(temp)));
}

void Simulation::Impl::amr_give_walls(rf::MultiLevelEngine& ml) const {
    ml.set_tile_cell_types(
        [this](std::uint32_t level, std::uint32_t id, std::span<std::byte> words) {
            const auto& walls = amr_state->walls[level - 1];
            if (const auto it = walls.find(id); it != walls.end()) std::memcpy(words.data(), it->second.data(), words.size());
        },
        [this](std::uint32_t level) {
            std::vector<std::uint32_t> ids;
            for (const auto& [id, words] : amr_state->walls[level - 1]) ids.push_back(id);
            return ids;
        });
}

/* In place of setup(): the sensor chooses the first tiles from the initial state, level after level. */
void Simulation::Impl::amr_start(rf::MultiLevelEngine& ml, turbolbm::backend::Device& dev, const std::function<void()>& upload_root) {
    AmrState& s = *amr_state;
    amr_eligibility(ml);
    s.possible = rf::possible_tiles(s.plan, s.opt.levels);
    amr_give_walls(ml);
    const auto initialise = [&] {
        ml.assign_tiles(amr_ids(s.tiles));
        upload_root();
        for (std::uint32_t l = 1; l <= s.opt.levels; ++l) amr_upload_tiles(ml, l);
        ml.setup();
    };
    initialise();
    std::vector<rf::LevelPlan> plan;
    for (std::uint32_t i = 0; i <= s.opt.levels; ++i) {   // a new level shows the sensor finer features, which can ask for the next one
        plan = rf::plan_regrid(s.plan, s.tiles, amr_signals(ml, dev));
        amr_fill(plan, ml);
        std::vector<rf::ActiveTiles> next;
        for (const rf::LevelPlan& p : plan) next.push_back(p.tiles);
        const bool same = amr_ids(next) == amr_ids(s.tiles);
        s.tiles = std::move(next);
        if (same) break;
        initialise();
    }
    for (rf::ActiveTiles& level : s.tiles)
        for (auto& tile : level) tile.second = tile.second == rf::kFilled ? rf::kFilled : 0;
    amr_count(plan, 0);
    amr_warn_cost(ml, dev, 0, false);
}

}
