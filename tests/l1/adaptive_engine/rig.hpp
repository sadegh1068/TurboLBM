#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../l1_device.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/bricks.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"
#include "sim/refine/multilevel.hpp"
#include "sim/scheduler/graph.hpp"

namespace adaptive_rig {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace rf = turbolbm::sim::refine;

using U3 = std::array<std::uint32_t, 3>;
using Sets = std::vector<std::vector<std::uint32_t>>;

/* TURBOLBM_TEST_TILES=whole: the levels are stored whole, else tile by tile. CTest runs the tests with both. */
inline bool whole_storage() {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv("TURBOLBM_TEST_TILES");
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    return v != nullptr && std::string(v) == "whole";
}

struct Flow {
    std::string lattice = "d2q9", collision = "srt", subgrid;
    bool scalar = false, force = false, health = false;
    bool buoyancy = false;   // with `scalar`
    md::Elem storage = md::Elem::f32;
    double nu = 0.01;
    std::uint32_t health_interval = 1;
    double health_velocity = 0.0;
    bool limit_root = true;
    md::LaunchShape shape = md::LaunchShape::linear;
    U3 root{16, 16, 1};
    std::uint32_t block = 4;
    bool whole = whole_storage();
    bool spoil = true;   // covered cells that run() leaves with old values become NaN; false where launches are counted
    std::uint32_t slots_from = 0;
    int dim() const { return lattice[1] - '0'; }
};

inline const md::ModuleRegistry& modules() {
    static const md::ModuleRegistry r = [] {
        md::ModuleRegistry m;
        m.load_tree(turbolbm_m08::modules_root());
        return m;
    }();
    return r;
}

inline md::ModelConfig root_config(const Flow& f) {
    md::ModelConfig c;
    c.modules = {"lattice." + f.lattice, "streaming.inplace", "boundary.wall", "collision." + f.collision};
    if (f.force) c.modules.push_back("force.uniform");
    if (f.scalar) c.modules.push_back(f.dim() == 2 ? "thermal.d2q5" : "thermal.d3q7");
    if (f.health) c.modules.push_back("observe.health");
    if (!f.subgrid.empty()) c.modules.push_back("subgrid." + f.subgrid);
    c.modules.push_back("output.fields");
    c.storage["f"] = f.storage;
    c.wall = md::WallMode::one_step;
    c.shape = f.shape;
    c.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    c.derived_outputs = {"rho", "u"};
    c.block = md::BlockGeometry{f.root, {false, false, false}, 0};
    const auto set = [&](const char* name, std::vector<double> v) { c.params[name] = md::ParamValue{std::move(v), false}; };
    set("omega", {1.0 / (3.0 * f.nu + 0.5)});
    if (f.collision == "hrr") set("reg_sigma", {0.9});
    if (f.collision == "cumulant") set("cum_omega_bulk", {1.0});
    if (f.force) set("body_force", {2e-5, -1e-5, 0.0});
    if (f.subgrid == "smagorinsky") set("les_cs", {0.17});
    if (f.subgrid == "wale") set("wale_cw", {0.5});
    if (f.scalar) {
        c.derived_outputs.push_back("T");
        c.storage["g"] = f.storage;
        set("tau_T", {0.53});
        set("beta", {f.buoyancy ? 0.8 : 0.0});
        set("gravity", f.buoyancy ? std::vector<double>{4e-4, -1e-3, f.dim() == 3 ? 6e-4 : 0.0} : std::vector<double>{0.0, 0.0, 0.0});
        set("T0", {1.0});
        set("T_ref", {1.0});
    }
    return c;
}

inline md::ModelConfig level_config(const Flow& f, const rf::PatchGeometry& g) {
    return rf::scale_model_config(root_config(f), turbolbm::lattice(f.lattice), g, false, f.nu, f.collision, std::nullopt, "default", std::nullopt);
}

inline rf::MultiLevelEngine::PatchSetup level_setup(const Flow& f, const rf::PatchGeometry& g, const sm::DriverOptions& opt) {
    rf::MultiLevelEngine::PatchSetup s;
    const double scale = static_cast<double>(1u << g.level);
    s.geom = g;
    s.model_cfg = level_config(f, g);
    s.driver_opt = opt;
    s.tau = 0.5 + scale * 3.0 * f.nu;
    if (f.force) s.body_force = {2e-5 / scale, -1e-5 / scale, 0.0};
    return s;
}

inline sm::DriverOptions options(const Flow& f) {
    sm::DriverOptions o;
    o.periodic = std::array<bool, 3>{true, true, true};
    if (f.health) o.health_interval = f.health_interval;
    if (f.health_velocity > 0.0) o.health_velocity = f.health_velocity;
    return o;
}

inline rf::PatchGeometry uniform_geometry(const Flow& f, std::uint32_t level) {
    rf::PatchGeometry g;
    g.level = level;
    for (std::size_t a = 0; a < 3; ++a) g.shape[a] = a < static_cast<std::size_t>(f.dim()) ? f.root[a] << level : 1;
    return g;
}

struct Cell {
    float rho = 1.0f, u[3] = {0.0f, 0.0f, 0.0f}, T = 1.0f;
};
using Initial = std::function<Cell(std::uint32_t level, U3 c)>;

inline float noise(std::uint32_t level, U3 c, std::uint32_t k) {
    std::uint32_t h = 2166136261u;
    for (const std::uint32_t v : {level, c[0], c[1], c[2], k}) h = (h ^ (v * 2654435761u + 17u)) * 16777619u, h ^= h >> 15;
    return static_cast<float>(h & 0xffffu) / 65536.0f - 0.5f;
}

inline Initial waves(const Flow& f, U3 shift = {0, 0, 0}, float rough = 1e-3f) {
    return [f, shift, rough](std::uint32_t level, U3 c) {
        double x[3] = {0, 0, 0};
        for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) {
            const std::uint32_t n = f.root[a] << level;
            c[a] = (c[a] + n - (shift[a] << level) % n) % n;
            x[a] = 2.0 * std::numbers::pi * (c[a] + 0.5) / n;
        }
        Cell v;
        v.rho = static_cast<float>(1.0 + 0.004 * std::cos(x[0]) * std::sin(x[1] + x[2])) + rough * noise(level, c, 0);
        v.u[0] = static_cast<float>(0.05 * std::sin(x[1]) * std::cos(x[2]) + 0.01) + rough * noise(level, c, 1);
        v.u[1] = static_cast<float>(-0.04 * std::sin(x[0] + 0.3) * std::cos(2 * x[2])) + rough * noise(level, c, 2);
        if (f.dim() == 3) v.u[2] = static_cast<float>(0.03 * std::cos(x[0] - x[1])) + rough * noise(level, c, 3);
        v.T = static_cast<float>(1.0 + 0.2 * std::sin(x[0]) * std::cos(x[1])) + rough * noise(level, c, 4);
        return v;
    };
}

struct Fields {
    std::vector<float> rho, u, T;
};
inline Fields sample(const Flow& f, const Initial& init, std::uint32_t level, const std::vector<U3>& cells) {
    Fields v;
    const std::size_t n = cells.size(), d = static_cast<std::size_t>(f.dim());
    v.rho.resize(n);
    v.T.resize(n);
    v.u.resize(d * n);
    for (std::size_t i = 0; i < n; ++i) {
        const Cell c = init(level, cells[i]);
        v.rho[i] = c.rho;
        v.T[i] = c.T;
        for (std::size_t a = 0; a < d; ++a) v.u[a * n + i] = c.u[a];
    }
    return v;
}
inline std::span<const std::byte> raw(const std::vector<float>& v) { return std::as_bytes(std::span<const float>(v)); }

inline std::vector<U3> box_cells(U3 shape) {
    std::vector<U3> v;
    for (std::uint32_t z = 0; z < shape[2]; ++z)
        for (std::uint32_t y = 0; y < shape[1]; ++y)
            for (std::uint32_t x = 0; x < shape[0]; ++x) v.push_back({x, y, z});
    return v;
}

using Solid = std::function<bool(std::uint32_t level, U3 c)>;
inline std::vector<std::byte> solid_words(const sm::BuiltModel& built, const Flow& f, std::uint32_t level, const std::vector<U3>& cells, const Solid& solid) {
    const auto& ct = built.registry.celltypes;
    const std::uint32_t wall = ct.find("kind")->code("wall");
    const std::uint32_t beside = ct.find("wall_adjacent")->code("set"), fluid = ct.find("kind")->code("fluid");
    const turbolbm::Lattice& lat = turbolbm::lattice(f.lattice);
    const std::size_t w = md::elem_bytes(ct.elem()), d = static_cast<std::size_t>(f.dim());
    std::vector<std::byte> out(cells.size() * w);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        std::uint32_t v = fluid;
        if (solid(level, cells[i])) v = wall;
        else
            for (int q = 1; q < lat.q && v == fluid; ++q) {
                U3 o = cells[i];
                for (std::size_t a = 0; a < d; ++a) {
                    const std::uint32_t n = f.root[a] << level;
                    o[a] = static_cast<std::uint32_t>(static_cast<int>(o[a] + n) + lat.c[static_cast<std::size_t>(q)][a]) % n;
                }
                if (solid(level, o)) v |= beside;
            }
        std::memcpy(out.data() + i * w, &v, w);
    }
    return out;
}

inline std::vector<U3> tile_cells(const rf::TileGrid& g) {
    std::vector<U3> v;
    const U3 T = g.tile_shape(), n = g.cells();
    for (const std::uint32_t id : g.slots()) {
        const U3 at = g.index(id);
        for (const U3& l : box_cells(T)) {
            U3 c{0, 0, 0};
            for (std::size_t a = 0; a < static_cast<std::size_t>(g.spec().dim); ++a) c[a] = (at[a] * 2 * g.spec().block + l[a] + n[a] - 2) % n[a];
            v.push_back(c);
        }
    }
    return v;
}

struct Uniform {
    std::unique_ptr<sm::BuiltModel> built;
    std::unique_ptr<sm::Driver> drv;
    U3 shape{};
};
inline Uniform uniform(const Flow& f, std::uint32_t level, const Initial& init, const Solid& solid = {}) {
    Uniform r;
    const rf::PatchGeometry g = uniform_geometry(f, level);
    r.shape = g.shape;
    r.built = std::make_unique<sm::BuiltModel>(sm::build_model(be::test_device(), modules(), level_config(f, g)));
    sm::Schedule s = sm::make_schedule(sm::program_graph(modules(), r.built->config), sm::ScheduleOptions{});
    sm::bind_kernels(s, r.built->source);
    r.drv = std::make_unique<sm::Driver>(be::test_device(), *r.built, std::move(s), options(f));
    const Fields v = sample(f, init, level, box_cells(g.shape));
    r.drv->write_field("rho", raw(v.rho));
    r.drv->write_field("u", raw(v.u));
    if (f.scalar) r.drv->write_field("T", raw(v.T));
    if (solid) r.drv->write_field("celltype", solid_words(*r.built, f, level, box_cells(g.shape), solid));
    r.drv->setup();
    return r;
}

inline rf::TileSpec tile_spec(const Flow& f, std::uint32_t level, std::uint32_t capacity) {
    rf::TileSpec t;
    t.dim = f.dim();
    t.level = level;
    t.block = f.block;
    t.root = f.root;
    t.periodic = {true, true, true};
    t.capacity = capacity;
    t.whole = f.whole && (f.slots_from == 0 || level < f.slots_from);
    return t;
}

inline std::unique_ptr<rf::MultiLevelEngine> tile_engine(const Flow& f, const std::vector<std::uint32_t>& capacity) {
    std::vector<rf::MultiLevelEngine::PatchSetup> s;
    Flow root = f;
    if (!f.limit_root) root.health_velocity = 0.0;
    s.push_back(level_setup(f, uniform_geometry(f, 0), options(root)));
    for (std::uint32_t l = 1; l <= capacity.size(); ++l) {
        const rf::TileSpec t = tile_spec(f, l, capacity[l - 1]);
        s.push_back(level_setup(f, rf::tile_level_geometry(t), options(f)));
        s.back().tiles = t;
    }
    auto ml = std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(s));
    ml->set_spoil_due(f.spoil);
    return ml;
}

inline void give_walls(rf::MultiLevelEngine& ml, const Flow& f, const Solid& solid, bool of_box = false) {
    const auto with_wall = [f, solid](std::uint32_t level) {
        rf::TileGrid one(tile_spec(f, level, 1));
        std::vector<std::uint32_t> ids;
        for (std::uint32_t id = one.candidate_count(); id-- > 0;) {
            one.assign(std::vector<std::uint32_t>{id});
            const std::vector<U3> cells = tile_cells(one);
            if (std::any_of(cells.begin(), cells.end(), [&](U3 c) { return solid(level, c); })) ids.push_back(id);
        }
        return ids;
    };
    const auto words_of_tile = [&ml, f, solid, of_box](std::uint32_t level, std::uint32_t id, std::span<std::byte> words) {
        rf::TileGrid one(tile_spec(f, level, 1));
        one.assign(std::vector<std::uint32_t>{id});
        const std::vector<U3> cells = tile_cells(one);
        if (of_box) CHECK(std::any_of(cells.begin(), cells.end(), [&](U3 c) { return solid(level, c); }));
        std::vector<std::byte> v = solid_words(ml.built_model(level), f, level, cells, solid);
        if (of_box) {
            Flow box = f;
            const U3 T = one.tile_shape();
            box.root = T;
            v = solid_words(ml.built_model(level), box, 0, box_cells(T), [&](std::uint32_t, U3 c) { return solid(level, cells[c[0] + T[0] * (c[1] + static_cast<std::size_t>(T[1]) * c[2])]); });
        }
        std::memcpy(words.data(), v.data(), words.size());
    };
    if (of_box) ml.set_tile_cell_types(words_of_tile, with_wall);
    else ml.set_tile_cell_types(words_of_tile);
}

inline void start(rf::MultiLevelEngine& ml, const Flow& f, const Sets& sets, const Initial& init, const Solid& solid = {}, bool of_box = false) {
    if (solid) {
        ml.upload_initial(0, "celltype", solid_words(ml.built_model(0), f, 0, box_cells(f.root), solid));
        give_walls(ml, f, solid, of_box);
    }
    if (whole_storage()) ml.set_plain_worth(1);
    ml.assign_tiles(sets);
    const Fields r = sample(f, init, 0, box_cells(f.root));
    ml.upload_initial(0, "rho", raw(r.rho));
    ml.upload_initial(0, "u", raw(r.u));
    if (f.scalar) ml.upload_initial(0, "T", raw(r.T));
    for (std::uint32_t l = 1; l <= sets.size(); ++l) {
        const Fields v = sample(f, init, l, tile_cells(ml.tile_grid(l)));
        ml.upload_tiles(l, "rho", raw(v.rho));
        ml.upload_tiles(l, "u", raw(v.u));
        if (f.scalar) ml.upload_tiles(l, "T", raw(v.T));
        if (solid) ml.upload_tiles(l, "celltype", solid_words(ml.built_model(l), f, l, tile_cells(ml.tile_grid(l)), solid));
    }
    ml.setup();
}

inline std::unique_ptr<rf::MultiLevelEngine> static_engine(const Flow& f, const std::vector<rf::PatchDecl>& decls, const Initial& init) {
    const std::vector<rf::PatchGeometry> geoms = rf::build_patch_hierarchy(f.root, f.dim(), {true, true, true}, decls);
    std::vector<rf::MultiLevelEngine::PatchSetup> s;
    for (const rf::PatchGeometry& g : geoms) s.push_back(level_setup(f, g, options(f)));
    auto ml = std::make_unique<rf::MultiLevelEngine>(be::test_device(), modules(), std::move(s));
    for (const rf::PatchGeometry& g : geoms) {
        std::vector<U3> cells = box_cells(g.shape);
        for (U3& c : cells)
            for (std::size_t a = 0; a < static_cast<std::size_t>(f.dim()); ++a) {
                const std::int64_t n = f.root[a] << g.level;
                const std::int64_t first = std::llround((g.cell_lo_0[a] + 0.5) / g.dx) - g.pad_lo[a];
                c[a] = static_cast<std::uint32_t>(((c[a] + first) % n + n) % n);
            }
        const Fields v = sample(f, init, g.level, cells);
        ml->upload_initial(g.index, "rho", raw(v.rho));
        ml->upload_initial(g.index, "u", raw(v.u));
        if (f.scalar) ml->upload_initial(g.index, "T", raw(v.T));
    }
    ml->setup();
    return ml;
}

struct Diff {
    std::size_t cells = 0, differ = 0;
    double max = 0.0;
};
inline void compare(Diff& d, const std::vector<float>& a, std::size_t na, std::size_t ia, const std::vector<float>& b, std::size_t nb, std::size_t ib) {
    ++d.cells;
    for (std::size_t k = 0; k < a.size() / na; ++k) {
        const float x = a[k * na + ia], y = b[k * nb + ib];
        if (std::memcmp(&x, &y, 4) != 0) ++d.differ;
        const double e = std::abs(static_cast<double>(x) - y);
        if (!(e <= d.max)) d.max = e;
    }
}
inline std::vector<std::string> sets_of(const Flow& f) { return f.scalar ? std::vector<std::string>{"f", "g"} : std::vector<std::string>{"f"}; }

inline Diff tiles_against_uniform(rf::MultiLevelEngine& ml, std::uint32_t l, sm::Driver& u, const Flow& f) {
    Diff d;
    const rf::TileGrid& g = ml.tile_grid(l);
    const U3 n = g.cells();
    for (const std::string& s : sets_of(f)) {
        const std::vector<float> a = ml.driver(l).incoming(s), b = u.incoming(s);
        for (const U3& c : box_cells(n)) {
            const std::uint32_t i = g.locate(c);
            if (i != rf::kNoTile) compare(d, a, static_cast<std::size_t>(g.stored_cells()), i, b, static_cast<std::size_t>(n[0]) * n[1] * n[2], c[0] + n[0] * (c[1] + static_cast<std::size_t>(n[1]) * c[2]));
        }
    }
    return d;
}

inline std::vector<std::uint32_t> box_tiles(const rf::TileGrid& g, U3 lo, U3 hi) {
    std::vector<std::uint32_t> v;
    const U3 n = g.candidates();
    for (std::uint32_t z = lo[2]; z < hi[2]; ++z)
        for (std::uint32_t y = lo[1]; y < hi[1]; ++y)
            for (std::uint32_t x = lo[0]; x < hi[0]; ++x) v.push_back(g.id({x % n[0], y % n[1], z % n[2]}));
    for (std::size_t i = 0; i + 1 < v.size(); i += 3) std::swap(v[i], v[v.size() - 1 - i / 2]);
    return v;
}
inline std::vector<std::uint32_t> all_tiles(const rf::TileGrid& g) { return box_tiles(g, {0, 0, 0}, g.candidates()); }

}
