#include "sim/refine/multilevel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <sstream>

#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "sim/scheduler/graph.hpp"
#include "sim/stg/stg.hpp"

namespace turbolbm::sim::refine {

namespace {

[[noreturn]] void bad_cfg(const std::string& msg) {
    throw Error(ErrorKind::Configuration, "refinement: " + msg);
}

[[noreturn]] void bad_arg(const std::string& msg) {
    throw Error(ErrorKind::InvalidArgument, "refinement: " + msg);
}

bool boxes_overlap(const std::array<std::uint32_t, 3>& a_lo, const std::array<std::uint32_t, 3>& a_hi,
                   const std::array<std::uint32_t, 3>& b_lo, const std::array<std::uint32_t, 3>& b_hi, int dim) {
    for (int ax = 0; ax < dim; ++ax) {
        const auto s = static_cast<std::size_t>(ax);
        if (a_hi[s] <= b_lo[s] || b_hi[s] <= a_lo[s]) return false;
    }
    return true;
}

/* Not all components are 0. */
bool acts(const std::vector<double>& v) { return std::any_of(v.begin(), v.end(), [](double x) { return x != 0.0; }); }
bool acts(const model::ModelConfig& c, const char* name) {
    const auto it = c.params.find(name);
    return it != c.params.end() && acts(it->second.v);
}

void mrt_neq_matrices(const Lattice& lat, const std::vector<double>& q_c, const std::vector<double>& q_f, std::vector<double>& c2f, std::vector<double>& f2c) {
    const std::span<const std::int8_t> m = model::mrt_matrix(lat);
    const std::span<const model::MrtMoment> kinds = model::mrt_moments(lat);
    const std::size_t q = static_cast<std::size_t>(lat.q);
    if (q_c.size() != q * q || q_f.size() != q * q) bad_cfg("mrt_q is not a q * q matrix");
    std::vector<double> a(q, 0.0), n(q, 0.0);
    bool one_ratio = true;
    for (std::size_t j = 0; j < q; ++j) {
        if (kinds[j] == model::MrtMoment::conserved) continue;
        double sc = 0.0, sf = 0.0;
        for (std::size_t k = 0; k < q; ++k) {
            n[j] += static_cast<double>(m[j * q + k]) * m[j * q + k];
            for (std::size_t l = 0; l < q; ++l) {
                sc += m[j * q + k] * q_c[k * q + l] * m[j * q + l];
                sf += m[j * q + k] * q_f[k * q + l] * m[j * q + l];
            }
        }
        a[j] = sc / (2.0 * sf);
        for (std::size_t i = 0; i < j; ++i) {
            if (kinds[i] != model::MrtMoment::conserved && std::fabs(a[i] - a[j]) > 1e-12 * a[j]) one_ratio = false;
        }
    }
    if (one_ratio) return;
    c2f.assign(q * q, 0.0);
    f2c.assign(q * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
        if (kinds[j] == model::MrtMoment::conserved) continue;
        for (std::size_t k = 0; k < q; ++k) {
            for (std::size_t l = 0; l < q; ++l) {
                const double mm = static_cast<double>(m[j * q + k]) * m[j * q + l] / n[j];
                c2f[k * q + l] += mm * a[j];
                f2c[k * q + l] += mm / a[j];
            }
        }
    }
}

}

std::vector<PatchGeometry> build_patch_hierarchy(
    std::array<std::uint32_t, 3> root_shape,
    int dim,
    std::array<bool, 3> periodic,
    std::span<const PatchDecl> decls) {
    if (dim != 2 && dim != 3) bad_arg("dimension must be 2 or 3");
    for (int a = 0; a < 3; ++a) {
        if (root_shape[static_cast<std::size_t>(a)] == 0) bad_arg("root shape must be positive");
    }
    if (dim == 2 && root_shape[2] != 1) bad_arg("2D root shape must have Nz = 1");

    std::vector<PatchGeometry> out;
    out.reserve(1 + decls.size());

    PatchGeometry root;
    root.index = 0;
    root.parent = 0;
    root.level = 0;
    root.lo = {0, 0, 0};
    root.hi = root_shape;
    root.lo_padded = {0, 0, 0};
    root.hi_padded = root_shape;
    root.interior = root_shape;
    root.pad_lo = {0, 0, 0};
    root.pad_hi = {0, 0, 0};
    root.shape = root_shape;
    root.periodic = periodic;
    for (int a = 0; a < dim; ++a) {
        const auto sa = static_cast<std::size_t>(a);
        root.touches_outer[2 * sa] = !periodic[sa];
        root.touches_outer[2 * sa + 1] = !periodic[sa];
    }
    root.cell_lo_0 = {-0.5, -0.5, dim == 2 ? -0.5 : -0.5};
    root.dx = 1.0;
    out.push_back(root);

    std::vector<std::vector<std::size_t>> children_of(1 + decls.size());

    for (std::size_t di = 0; di < decls.size(); ++di) {
        const PatchDecl& d = decls[di];
        if (d.parent >= out.size()) {
            bad_cfg("patch " + std::to_string(di + 1) + ": parent index " + std::to_string(d.parent) + " does not exist yet");
        }
        const PatchGeometry& par = out[d.parent];
        PatchGeometry g;
        g.index = static_cast<std::uint32_t>(out.size());
        g.parent = d.parent;
        g.level = par.level + 1;
        g.periodic = periodic;
        g.dx = par.dx * 0.5;
        g.lo = d.lo;
        g.hi = d.hi;
        if (dim == 2) {
            g.lo[2] = 0;
            g.hi[2] = 1;
        }

        for (int a = 0; a < dim; ++a) {
            const auto sa = static_cast<std::size_t>(a);
            if (g.lo[sa] >= g.hi[sa]) {
                bad_cfg("patch " + std::to_string(g.index) + ": lo >= hi on axis " + std::to_string(a));
            }
            if (g.hi[sa] > par.interior[sa]) {
                bad_cfg("patch " + std::to_string(g.index) + ": hi exceeds parent interior on axis " + std::to_string(a));
            }
            if (par.pad_lo[sa] > 0 && g.lo[sa] < 2u) {
                bad_cfg("patch " + std::to_string(g.index) + ": must stay at least 2 parent cells inside parent's low interface on axis " + std::to_string(a));
            }
            if (par.pad_hi[sa] > 0 && g.hi[sa] + 2u > par.interior[sa]) {
                bad_cfg("patch " + std::to_string(g.index) + ": must stay at least 2 parent cells inside parent's high interface on axis " + std::to_string(a));
            }

            const bool touches_par_lo = (g.lo[sa] == 0);
            const bool touches_par_hi = (g.hi[sa] == par.interior[sa]);
            const bool full_periodic_span = (par.level == 0 || (par.pad_lo[sa] == 0 && par.pad_hi[sa] == 0)) &&
                                            periodic[sa] && touches_par_lo && touches_par_hi;

            g.touches_outer[2 * sa] = touches_par_lo && par.touches_outer[2 * sa];
            g.touches_outer[2 * sa + 1] = touches_par_hi && par.touches_outer[2 * sa + 1];

            const bool iface_lo = !full_periodic_span && !g.touches_outer[2 * sa];
            const bool iface_hi = !full_periodic_span && !g.touches_outer[2 * sa + 1];

            g.pad_lo[sa] = iface_lo ? 2u : 0u;
            g.pad_hi[sa] = iface_hi ? 2u : 0u;
            g.interior[sa] = 2u * (g.hi[sa] - g.lo[sa]);
            g.shape[sa] = g.pad_lo[sa] + g.interior[sa] + g.pad_hi[sa];
            g.lo_padded[sa] = par.pad_lo[sa] + g.lo[sa];
            g.hi_padded[sa] = par.pad_lo[sa] + g.hi[sa];
            g.cell_lo_0[sa] = par.cell_lo_0[sa] + static_cast<double>(g.lo[sa]) * par.dx;
        }
        if (dim == 2) {
            g.pad_lo[2] = 0;
            g.pad_hi[2] = 0;
            g.interior[2] = 1;
            g.shape[2] = 1;
            g.lo_padded[2] = 0;
            g.hi_padded[2] = 1;
            g.cell_lo_0[2] = -0.5;
        }

        for (std::size_t sib : children_of[d.parent]) {
            if (boxes_overlap(g.lo, g.hi, out[sib].lo, out[sib].hi, dim)) {
                bad_cfg("patch " + std::to_string(g.index) + " overlaps sibling patch " + std::to_string(sib));
            }
        }
        children_of[d.parent].push_back(out.size());
        out.push_back(g);
    }

    return out;
}

double level_bulk_rate(double root_omega_2, std::uint32_t level) {
    if (level == 0) return root_omega_2;
    return 1.0 / (0.5 + static_cast<double>(1ull << level) * (1.0 / root_omega_2 - 0.5));
}

model::ModelConfig scale_model_config(
    const model::ModelConfig& root_cfg,
    const Lattice& lat,
    const PatchGeometry& geom,
    bool keep_open,
    double root_viscosity,
    const std::string& collision_kind,
    std::optional<double> mrt_magic,
    const std::string& mrt_preset,
    std::optional<double> mrt_bulk_visc) {
    model::ModelConfig cfg = root_cfg;
    cfg.block = model::BlockGeometry{geom.shape, {false, false, false}, 0};
    if (geom.level == 0) return cfg;

    const double scale = static_cast<double>(1ull << geom.level);

    if (!keep_open) {
        cfg.modules.erase(
            std::remove(cfg.modules.begin(), cfg.modules.end(), "boundary.open"),
            cfg.modules.end());
        for (auto it = cfg.params.begin(); it != cfg.params.end();) {
            if (it->first.rfind("open_", 0) == 0) it = cfg.params.erase(it);
            else ++it;
        }
    }

    const double taul = 0.5 + 3.0 * root_viscosity * scale;
    const double omegal = 1.0 / taul;
    if (collision_kind == "mrt") {
        model::MrtRates rates;
        rates.omega = omegal;
        if (mrt_magic) rates.lambda = *mrt_magic;
        rates.preset = model::mrt_preset(mrt_preset);
        if (mrt_bulk_visc) rates.nu_bulk = *mrt_bulk_visc * scale;
        cfg.params["mrt_q"] = model::ParamValue{model::mrt_collision_matrix(lat, rates), true};
    } else if (const auto it = cfg.params.find("omega"); it != cfg.params.end() && !it->second.v.empty()) {
        it->second.v[0] = omegal;
    }

    if (const auto it = cfg.params.find("tau_T"); it != cfg.params.end() && !it->second.v.empty()) {
        it->second.v[0] = 0.5 + scale * (it->second.v[0] - 0.5);
    }

    if (const auto it = cfg.params.find("cum_omega_bulk"); it != cfg.params.end() && !it->second.v.empty()) {
        it->second.v[0] = level_bulk_rate(it->second.v[0], geom.level);
    }

    if (const auto it = cfg.params.find("body_force"); it != cfg.params.end()) {
        for (double& f : it->second.v) f /= scale;
    }
    if (acts(cfg, "beta") && acts(cfg, "gravity")) {   // the buoyant force -beta (T - T0) g; T, beta and T0 are the same on every level
        for (double& g : cfg.params.at("gravity").v) g /= scale;
    }

    if (const auto it = cfg.params.find("stg_meta"); it != cfg.params.end()) {
        it->second.v = stg::scale_stg_meta(it->second.v, geom, lat.dim, true);
    }
    if (const auto it = cfg.params.find("stg_bc_meta"); it != cfg.params.end()) {
        it->second.v = stg::scale_stg_meta(it->second.v, geom, lat.dim, false);
    }

    return cfg;
}

CouplerSpec MultiLevelEngine::coupler_spec(const PatchNode& par, const PatchNode& node) {
    const model::ModelRegistry& reg_c = par.built->registry;
    const model::ModelRegistry& reg_f = node.built->registry;
    const model::FieldSpec* pop_c = reg_c.fields.find("f");
    const model::FieldSpec* pop_f = reg_f.fields.find("f");
    if (pop_c == nullptr || pop_f == nullptr) bad_cfg("missing hydrodynamic population set 'f'");

    const Lattice* lat = nullptr;
    for (const model::Module* m : par.built->active.modules) {
        for (const model::SetDecl& sd : m->sets) {
            if (sd.name == "f") lat = &turbolbm::lattice(sd.lattice);
        }
    }
    if (lat == nullptr) bad_cfg("could not resolve hydrodynamic lattice");

    const model::BitGroup* kg_c = reg_c.celltypes.find("kind");
    const model::BitGroup* kg_f = reg_f.celltypes.find("kind");
    if (kg_c == nullptr || kg_f == nullptr) bad_cfg("missing celltype 'kind' group");

    LesMode les_mode = LesMode::none;
    double les_cs = 0.0;
    for (const std::string& m : par.built->config.modules) {
        if (m == "subgrid.smagorinsky") {
            les_mode = LesMode::smagorinsky;
            if (const auto it = par.built->config.params.find("les_cs"); it != par.built->config.params.end() && !it->second.v.empty()) {
                les_cs = it->second.v[0];
            }
        } else if (m == "subgrid.wale") {
            les_mode = LesMode::wale;
        }
    }

    CouplerSpec cs;
    cs.lat = lat;
    cs.storage_c = pop_c->elem;
    cs.storage_f = pop_f->elem;
    cs.celltype_elem_c = reg_c.celltypes.elem();
    cs.celltype_elem_f = reg_f.celltypes.elem();
    cs.kind_mask_c = kg_c->mask();
    cs.kind_fluid_c = kg_c->code("fluid");
    cs.kind_mask_f = kg_f->mask();
    cs.kind_fluid_f = kg_f->code("fluid");
    cs.f16s_variant = par.built->config.f16s;
    cs.stochastic_rounding = par.built->config.stochastic_rounding;
    cs.les_mode = les_mode;
    cs.les_cs = les_cs;
    cs.strain = reg_c.fields.find("reg_s") != nullptr && reg_f.fields.find("reg_s") != nullptr;
    cs.shape_c = par.geom.shape;
    cs.shape_f = node.geom.shape;
    cs.lo = node.geom.lo_padded;
    cs.hi = node.geom.hi_padded;
    cs.pad_lo = node.geom.pad_lo;
    cs.pad_hi = node.geom.pad_hi;
    if (node.tiles) {
        cs.tiles = node.tiles->grid.spec().block;
        cs.whole = node.tiles->whole();
        cs.parent_tiles = par.tiles && !par.tiles->whole();
        cs.brick_f = node.tiles->grid.brick();
        if (par.tiles) cs.brick_c = par.tiles->grid.brick();
        cs.pad_lo = cs.pad_hi = {TileGrid::kGhost, TileGrid::kGhost, lat->dim == 3 ? TileGrid::kGhost : 0u};
    }
    for (int a = 0; a < 3; ++a) {
        const auto sa = static_cast<std::size_t>(a);
        cs.periodic_c[sa] = par.geom.periodic[sa] && par.geom.pad_lo[sa] == 0 && par.geom.pad_hi[sa] == 0;
    }
    cs.tau_c = par.tau;
    cs.tau_f = node.tau;
    for (const model::Module* m : par.built->active.modules) {
        if (m->name != "collision.trt" && m->name != "collision.trt_projected") continue;
        cs.trt = true;
        for (const model::ParamDecl& pd : m->params) {
            if (pd.name == "trt_lambda" && !pd.def.empty()) cs.trt_lambda = pd.def[0];
        }
        if (const auto it = par.built->config.params.find("trt_lambda"); it != par.built->config.params.end() && !it->second.v.empty()) {
            cs.trt_lambda = it->second.v[0];
        }
    }
    const auto q_c = par.built->config.params.find("mrt_q");
    const auto q_f = node.built->config.params.find("mrt_q");
    if (q_c != par.built->config.params.end() && q_f != node.built->config.params.end()) {
        mrt_neq_matrices(*lat, q_c->second.v, q_f->second.v, cs.mrt_neq_c2f, cs.mrt_neq_f2c);
    }
    const std::vector<std::string>& cum_faults = par.built->config.test_faults;
    cs.trace_shear_ratio = std::find(cum_faults.begin(), cum_faults.end(), "refine_trace_shear_ratio") != cum_faults.end();
    if (par.tau2 > 0.0 && node.tau2 > 0.0) {
        cs.cumulant = true;
        cs.tau2_c = par.tau2;
        cs.tau2_f = node.tau2;
    } else if (cs.trace_shear_ratio) {
        bad_cfg("test fault 'refine_trace_shear_ratio' needs the cumulant collision in the refined model, so that the control never runs without its fault (ARCH-4)");
    }
    cs.force_c = par.body_force;
    cs.force_f = node.body_force;

    const std::vector<std::string>& pmods = par.built->config.modules;
    if (std::find(pmods.begin(), pmods.end(), "boundary.moving_wall") != pmods.end()) {
        const model::BitGroup* adj = reg_c.celltypes.find("moving_adjacent");
        const model::FieldSpec* u_c = reg_c.fields.find("u");
        if (adj == nullptr || u_c == nullptr) bad_cfg("the moving-wall model of patch " + std::to_string(par.geom.index) + " has no cell-type bit `moving_adjacent` or no field u");
        cs.moving_wall = true;
        cs.u_elem_c = u_c->elem;
        cs.kind_moving_wall_c = kg_c->code("moving_wall");
        cs.moving_adj_mask_c = adj->mask();
        cs.moving_adj_set_c = adj->code("set");
    }

    const model::FieldSpec* g_c = reg_c.fields.find("g");
    const model::FieldSpec* g_f = reg_f.fields.find("g");
    if (g_c != nullptr && g_f != nullptr) {
        for (const model::Module* m : par.built->active.modules) {
            for (const model::SetDecl& sd : m->sets) {
                if (sd.name == "g") cs.lat_g = &turbolbm::lattice(sd.lattice);
            }
        }
        if (cs.lat_g == nullptr) bad_cfg("could not resolve the scalar lattice");
        cs.storage_g_c = g_c->elem;
        cs.storage_g_f = g_f->elem;
        cs.tauT_c = par.tau_T;
        cs.tauT_f = node.tau_T;
        if (const auto it = par.built->config.params.find("T_ref"); it != par.built->config.params.end() && !it->second.v.empty()) cs.T_ref = it->second.v[0];
        if (const auto &of_c = par.built->config, &of_f = node.built->config; acts(of_c, "beta") && acts(of_c, "gravity")) {
            cs.buoyancy = true;
            cs.beta = of_c.params.at("beta").v.at(0);
            if (const auto it = of_c.params.find("T0"); it != of_c.params.end() && !it->second.v.empty()) cs.T0 = it->second.v[0];
            for (std::size_t a = 0; a < 3; ++a) {
                cs.gravity_c[a] = of_c.params.at("gravity").v.at(a);
                cs.gravity_f[a] = of_f.params.at("gravity").v.at(a);
            }
        }
        const std::vector<std::string>& faults = par.built->config.test_faults;
        cs.g_neq_unscaled = std::find(faults.begin(), faults.end(), "refine_g_neq_unscaled") != faults.end();
    } else {
        const std::vector<std::string>& faults = par.built->config.test_faults;
        if (std::find(faults.begin(), faults.end(), "refine_g_neq_unscaled") != faults.end()) {
            bad_cfg("test fault 'refine_g_neq_unscaled' needs a scalar set (thermal) in the refined model, so that the control never runs without its fault (ARCH-4)");
        }
    }
    return cs;
}

void MultiLevelEngine::check_memory(backend::Device& dev) const {
    std::uint64_t total_vram = 0;
    for (const PatchNode& node : patches_) {
        total_vram += node.built->registry.fields.footprint_bytes();
        if (node.coupler) total_vram += node.coupler->device_bytes();
    }
    const std::uint64_t avail = dev.info().mem_bytes;
    if (avail > 0 && total_vram > avail) {
        bad_cfg("[MEM-18] refined model needs " + std::to_string(total_vram) +
                " bytes across all patches and couplers, exceeding device VRAM of " +
                std::to_string(avail) + " bytes");
    }
}

MultiLevelEngine::MultiLevelEngine(
    backend::Device& dev,
    const model::ModuleRegistry& modules,
    std::vector<PatchSetup> setups) {
    if (setups.empty()) bad_arg("MultiLevelEngine requires at least one root patch");
    beta_acts_ = acts(setups[0].model_cfg, "beta");
    gravity_acts_ = acts(setups[0].model_cfg, "gravity");
    buoyant_ = beta_acts_ && gravity_acts_;
    if (std::any_of(setups.begin(), setups.end(), [](const PatchSetup& p) { return p.tiles.has_value(); })) prepare_tiles(dev, modules, setups);
    patches_.resize(setups.size());

    for (std::size_t i = 0; i < setups.size(); ++i) {
        PatchSetup& ps = setups[i];
        PatchNode& node = patches_[i];
        node.geom = ps.geom;
        node.tau = ps.tau;
        node.body_force = ps.body_force;
        if (const auto it = ps.model_cfg.params.find("tau_T"); it != ps.model_cfg.params.end() && !it->second.v.empty()) node.tau_T = it->second.v[0];
        if (const auto it = ps.model_cfg.params.find("cum_omega_bulk"); it != ps.model_cfg.params.end() && !it->second.v.empty()) node.tau2 = 1.0 / it->second.v[0];

        ps.driver_opt.refined_root = i == 0 && setups.size() > 1;
        ps.driver_opt.level = ps.geom.level;
        node.built = std::make_unique<BuiltModel>(build_model(dev, modules, std::move(ps.model_cfg)));
        Schedule sched = make_schedule(program_graph(modules, node.built->config), ScheduleOptions{});
        bind_kernels(sched, node.built->source);
        node.drv = std::make_unique<Driver>(dev, *node.built, std::move(sched), ps.driver_opt);
        node.access = std::make_unique<FieldAccess>(*node.drv, *node.built);

        if (i > 0) {
            const std::size_t pidx = node.geom.parent;
            if (pidx >= i) bad_cfg("patch parent must precede child in setup list");
            patches_[pidx].children.push_back(i);
            if (ps.tiles) init_tiles(dev, node, *ps.tiles, ps.driver_opt.work_group);

            CouplerSpec cs = coupler_spec(patches_[pidx], node);
            node.has_g = cs.lat_g != nullptr;
            node.coupler = std::make_unique<RefinementCoupler>(dev, std::move(cs));
            if (node.tiles) {   // no tile is in use until assign_tiles()
                node.coupler->set_links(patches_[pidx].drv->tile_links(), node.drv->tile_links());
                install_tiles(node, install_for(node, node.tiles->grid, nullptr));
            }
        }
    }

    check_memory(dev);
}

MultiLevelEngine::~MultiLevelEngine() {
    try {
        finish();
    } catch (...) {
    }
}

const PatchGeometry& MultiLevelEngine::geometry(std::size_t patch) const {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    return patches_[patch].geom;
}

Driver& MultiLevelEngine::driver(std::size_t patch) {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    check_state();
    settle(patch);
    return *patches_[patch].drv;
}

const BuiltModel& MultiLevelEngine::built_model(std::size_t patch) const {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    return *patches_[patch].built;
}

void MultiLevelEngine::upload_initial(std::size_t patch, std::string_view field, std::span<const std::byte> data) {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    if (patches_[patch].tiles) bad_arg("a level of tiles takes its fields from upload_tiles()");
    make_valid();
    std::optional<Inside> inside;
    if (old_cells_) inside.emplace(*this);   // a new state may be written
    patches_[patch].drv->write_field(field, data);
    if (field == "celltype") walls_changed_ = true;   // kept_of() reads them
}

/* Starts every grid, the unrefined one last: its warning about TRT next to patches needs the velocities of the patches. */
void MultiLevelEngine::patches_first(const std::function<void(PatchNode&, std::size_t)>& start) {
    double u = 0.0;
    for (std::size_t i = patches_.size(); i-- > 0;) {
        PatchNode& p = patches_[i];
        if (i == 0) p.drv->set_patch_speed(u);
        start(p, i);
        p.last_f2c = {};
        u = std::max(u, p.drv->setup_speed());
    }
}

void MultiLevelEngine::setup() {
    if (tile_levels() != 0) return setup_tiles();
    patches_first([](PatchNode& p, std::size_t) { p.drv->setup(); });
    for (PatchNode& p : patches_) mark_edges(p);
    finish();
    started_ = true;
}

std::vector<RawState> MultiLevelEngine::raw_states() {
    check_state();
    check_in_step();
    if (!started_ && tile_levels() != 0) bad_arg("raw_states before setup()");
    finish();
    for (std::size_t i = 0; i < patches_.size(); ++i) settle(i);
    std::vector<RawState> v;
    for (PatchNode& p : patches_) {
        if (!p.tiles) {
            v.push_back(p.drv->raw_state());
            continue;
        }
        v.push_back(p.drv->raw_state([&](const model::FieldSpec& f, std::vector<std::byte>& bytes) { pack(p, f, bytes); }));
        v.back().brick = {};
    }
    return v;
}

void MultiLevelEngine::restore(std::span<const RawState> states) {
    if (states.size() != patches_.size()) bad_arg("IO-31: " + std::to_string(states.size()) + " patch states for " + std::to_string(patches_.size()) + " patches");
    if (tile_levels() != 0) return restore_tiles(states);
    patches_first([&](PatchNode& p, std::size_t i) { p.drv->restore(states[i]); });
    for (PatchNode& p : patches_) mark_edges(p);
    finish();
    started_ = true;
}

void MultiLevelEngine::collect_child_f2c_events(std::size_t idx, std::vector<backend::Event>& out) const {
    for (std::size_t c : patches_[idx].children) {
        out.push_back(patches_[c].last_f2c);
    }
}

void MultiLevelEngine::mark_edges(PatchNode& par) {
    for (const std::size_t c : par.children) {
        RefinementCoupler& coupler = *patches_[c].coupler;
        if (coupler.spec().strain) (void)coupler.mark_edge(par.drv->queue(), par.drv->buffer("celltype"), par.drv->buffer("reg_s"));
    }
}

std::vector<backend::Event> MultiLevelEngine::snapshot(PatchNode& par, int slot, backend::Deps deps) {
    const model::FieldRegistry& fields = par.built->registry.fields;
    const bool has_g = fields.find("g") != nullptr;
    backend::Buffer* nut = fields.find("wale_nu_t") != nullptr ? &par.drv->buffer("wale_nu_t") : nullptr;
    std::vector<backend::Event> out;
    for (const std::size_t c : par.children) {
        RefinementCoupler& coupler = *patches_[c].coupler;
        out.push_back(coupler.snap_coarse(
            par.drv->queue(), slot, par.drv->buffer("f"), par.drv->buffer("celltype"), par.drv->next_parity("f"), deps, nut,
            has_g ? &par.drv->buffer("g") : nullptr, has_g ? par.drv->next_parity("g") : 0u,
            coupler.spec().moving_wall ? &par.drv->buffer("u") : nullptr));
    }
    return out;
}

void MultiLevelEngine::fill_ghosts(PatchNode& ch, float alpha, backend::Deps deps) {
    const CouplerSpec& spec = ch.coupler->spec();
    (void)ch.coupler->coarse_to_fine(
        ch.drv->queue(), alpha, ch.drv->buffer("f"), ch.drv->buffer("celltype"), ch.drv->next_parity("f"), deps,
        ch.has_g ? &ch.drv->buffer("g") : nullptr, ch.has_g ? ch.drv->next_parity("g") : 0u,
        spec.les_mode == LesMode::wale ? &ch.drv->buffer("wale_nu_t") : nullptr, spec.strain ? &ch.drv->buffer("reg_s") : nullptr);
}

void MultiLevelEngine::restrict_child(PatchNode& par, PatchNode& ch, backend::Deps deps) {
    backend::Buffer* nut = ch.built->registry.fields.find("wale_nu_t") != nullptr ? &ch.drv->buffer("wale_nu_t") : nullptr;
    ch.last_f2c = ch.coupler->fine_to_coarse(
        ch.drv->queue(),
        par.drv->buffer("f"), par.drv->buffer("celltype"), par.drv->next_parity("f"),
        ch.drv->buffer("f"), ch.drv->buffer("celltype"), ch.drv->next_parity("f"),
        deps, nut,
        ch.has_g ? &par.drv->buffer("g") : nullptr, ch.has_g ? par.drv->next_parity("g") : 0u,
        ch.has_g ? &ch.drv->buffer("g") : nullptr, ch.has_g ? ch.drv->next_parity("g") : 0u);
    ch.drv->queue().flush();
}

void MultiLevelEngine::advance_one(std::size_t idx) {
    PatchNode& par = patches_[idx];

    if (par.children.empty()) {
        par.drv->run(1);
        return;
    }

    std::vector<backend::Event> restricted;
    collect_child_f2c_events(idx, restricted);
    const std::vector<backend::Event> before = snapshot(par, 0, restricted);
    par.drv->run(1);
    mark_edges(par);
    const std::vector<backend::Event> after = snapshot(par, 1, {});
    par.drv->queue().flush();

    for (std::size_t k = 0; k < par.children.size(); ++k) {
        const backend::Event deps[1] = {before[k]};
        fill_ghosts(patches_[par.children[k]], 0.0f, deps);
        advance_one(par.children[k]);
    }
    for (std::size_t k = 0; k < par.children.size(); ++k) {
        const backend::Event deps[2] = {before[k], after[k]};
        fill_ghosts(patches_[par.children[k]], 0.5f, deps);
        advance_one(par.children[k]);
    }
    for (const std::size_t c : par.children) {
        std::vector<backend::Event> deps = after;
        collect_child_f2c_events(c, deps);
        restrict_child(par, patches_[c], deps);
    }

    par.drv->invalidate_derived();
}

void MultiLevelEngine::run(std::uint64_t coarse_steps, std::uint64_t more, std::uint64_t until_read) {
    if (tile_levels() != 0) return run_tiles(coarse_steps, more, until_read);
    try {
        for (std::uint64_t s = 0; s < coarse_steps; ++s) advance_one(0);
        finish();
    } catch (...) {
        for (PatchNode& p : patches_) p.drv->settle();
        throw;
    }
}

void MultiLevelEngine::finish() {
    for (std::size_t i = patches_.size(); i-- > 0;) {
        if (patches_[i].drv) (void)patches_[i].drv->finish();
        patches_[i].last_f2c = {};
    }
}

void MultiLevelEngine::require_healthy() {
    check_state();
    for (std::size_t i = 0; i < patches_.size(); ++i) {
        settle(i);
        if (!idle(patches_[i])) patches_[i].drv->require_healthy();
    }
}

std::uint64_t MultiLevelEngine::step() const {
    return patches_.empty() ? 0 : patches_[0].drv->step();
}

std::uint64_t MultiLevelEngine::known_step() const {
    bool failed = false;
    for (const PatchNode& p : patches_) failed = failed || p.drv->failed();
    std::uint64_t t = patches_.empty() ? 0 : patches_[0].drv->known_step(failed);
    for (const PatchNode& p : patches_) t = std::min(t, p.drv->known_step(failed) >> p.geom.level);
    return t;
}

void MultiLevelEngine::check_usable() const {
    for (const PatchNode& p : patches_) (void)p.drv->step();
}

std::uint64_t MultiLevelEngine::patch_step(std::size_t patch) const {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    return patches_[patch].drv->step();
}

bool MultiLevelEngine::started() const { return started_; }

HostArray MultiLevelEngine::read_field(std::size_t patch, std::string_view field, bool include_ghost) {
    if (patch >= patches_.size()) bad_arg("patch index out of range");
    check_state();
    finish();
    settle(patch);
    PatchNode& node = patches_[patch];
    HostArray full = node.access->host(field);
    if (include_ghost) return full;

    const PatchGeometry& g = node.geom;
    if (g.pad_lo == std::array<std::uint32_t, 3>{0, 0, 0} && g.pad_hi == std::array<std::uint32_t, 3>{0, 0, 0}) {
        return full;
    }

    const std::size_t eb = model::elem_bytes(full.elem);
    const std::uint32_t nx_f = g.shape[0], ny_f = g.shape[1], nz_f = g.shape[2];
    const std::uint32_t nx_i = g.interior[0], ny_i = g.interior[1], nz_i = g.interior[2];
    const std::size_t n_full = static_cast<std::size_t>(nx_f) * ny_f * nz_f;
    const std::size_t n_int = static_cast<std::size_t>(nx_i) * ny_i * nz_i;

    HostArray cropped;
    cropped.field = full.field;
    cropped.elem = full.elem;
    cropped.shape = g.interior;
    cropped.components = full.components;
    cropped.valid_time = full.valid_time;
    cropped.bytes.resize(full.components * n_int * eb);

    for (std::uint32_t c = 0; c < full.components; ++c) {
        const std::byte* src_c = full.bytes.data() + static_cast<std::size_t>(c) * n_full * eb;
        std::byte* dst_c = cropped.bytes.data() + static_cast<std::size_t>(c) * n_int * eb;
        for (std::uint32_t z = 0; z < nz_i; ++z) {
            const std::uint32_t sz = z + g.pad_lo[2];
            for (std::uint32_t y = 0; y < ny_i; ++y) {
                const std::uint32_t sy = y + g.pad_lo[1];
                const std::size_t src_off = (static_cast<std::size_t>(g.pad_lo[0]) + nx_f * (sy + static_cast<std::size_t>(ny_f) * sz)) * eb;
                const std::size_t dst_off = (static_cast<std::size_t>(nx_i) * (y + static_cast<std::size_t>(ny_i) * z)) * eb;
                std::memcpy(dst_c + dst_off, src_c + src_off, static_cast<std::size_t>(nx_i) * eb);
            }
        }
    }
    return cropped;
}

void MultiLevelEngine::set_parameter(std::string_view name, std::vector<double> value) {
    finish();
    make_valid();   // with the parameters of the steps that are done
    if (name == "mrt_q" || name == "stg_meta" || name == "stg_bc_meta") {
        bad_cfg("runtime set_parameter('" + std::string(name) + "') is not supported with mesh refinement");
    }
    if (!buoyant_ && acts(value) && ((name == "beta" && gravity_acts_) || (name == "gravity" && beta_acts_))) {
        bad_cfg("buoyancy (beta != 0 and a non-zero gravity) cannot be switched on in a refined run that was set up without it; declare both with a value other than 0, which set_parameter() can then change, also to 0");
    }
    if (name == "omega" || name == "tau_T") {
        const bool omega = name == "omega";
        if (omega && (value.size() != 1 || !std::isfinite(value[0]) || value[0] <= 0.0 || value[0] >= 2.0)) {
            bad_arg("set_parameter('omega'): value must be a single finite number in (0, 2)");
        }
        if (!omega && (value.size() != 1 || !std::isfinite(value[0]) || !(value[0] > 0.5))) {
            bad_arg("set_parameter('tau_T'): value must be a single finite number above 1/2");
        }
        const double tau0 = omega ? 1.0 / value[0] : value[0];
        for (std::size_t i = 0; i < patches_.size(); ++i) {
            PatchNode& p = patches_[i];
            const double s = static_cast<double>(1ull << p.geom.level);
            const double taul = 0.5 + s * (tau0 - 0.5);
            p.drv->set_parameter(name, {omega ? 1.0 / taul : taul});
            (omega ? p.tau : p.tau_T) = taul;
        }
        for (std::size_t i = 1; i < patches_.size(); ++i) {
            PatchNode& ch = patches_[i];
            const PatchNode& par = patches_[ch.geom.parent];
            if (omega) ch.coupler->set_taus(par.tau, ch.tau);
            else if (ch.has_g) ch.coupler->set_taus_T(par.tau_T, ch.tau_T);
        }
        return;
    }
    if (name == "cum_omega_bulk") {
        if (value.size() != 1 || !std::isfinite(value[0]) || value[0] <= 0.0 || value[0] >= 2.0) {
            bad_arg("set_parameter('cum_omega_bulk'): value must be a single finite number in (0, 2)");
        }
        if (!(patches_[0].tau2 > 0.0)) bad_arg("set_parameter('cum_omega_bulk'): the collision of this run is not the cumulant collision");
        for (PatchNode& p : patches_) {
            const double w = level_bulk_rate(value[0], p.geom.level);
            p.drv->set_parameter(name, {w});
            p.tau2 = 1.0 / w;
        }
        for (std::size_t i = 1; i < patches_.size(); ++i) patches_[i].coupler->set_taus_bulk(patches_[patches_[i].geom.parent].tau2, patches_[i].tau2);
        return;
    }
    for (std::size_t i = 0; i < patches_.size(); ++i) {
        PatchNode& p = patches_[i];
        if (p.tiles && name.starts_with("stg_bc_")) continue;   // only the unrefined grid makes turbulence
        std::vector<double> scaled = value;
        if ((name == "body_force" || (name == "gravity" && buoyant_)) && p.geom.level > 0) {
            const double s = static_cast<double>(1ull << p.geom.level);
            for (double& v : scaled) v /= s;
        }
        p.drv->set_parameter(name, scaled);
        if (name == "body_force" && scaled.size() >= 3) {
            p.body_force = {scaled[0], scaled[1], scaled[2]};
        }
    }
    if (name == "body_force") {
        for (std::size_t i = 1; i < patches_.size(); ++i) {
            PatchNode& ch = patches_[i];
            const PatchNode& par = patches_[ch.geom.parent];
            ch.coupler->set_forces(par.body_force, ch.body_force);
        }
    }
    if (name == "trt_lambda" && value.size() == 1) {
        for (std::size_t i = 1; i < patches_.size(); ++i) patches_[i].coupler->set_trt_lambda(value[0]);
    }
    if (name == "les_cs" && value.size() == 1) {
        for (std::size_t i = 1; i < patches_.size(); ++i) patches_[i].coupler->set_les_cs(value[0]);
    }
    if (buoyant_ && (name == "beta" || name == "T0" || name == "gravity")) {
        for (std::size_t i = 1; i < patches_.size(); ++i) {
            const CouplerSpec& s = patches_[i].coupler->spec();
            const double beta = name == "beta" ? value[0] : s.beta, T0 = name == "T0" ? value[0] : s.T0;
            std::array<double, 3> gravity_c = s.gravity_c, gravity_f = s.gravity_f;
            for (std::size_t a = 0; a < 3 && name == "gravity"; ++a) {
                gravity_c[a] = value.at(a) / static_cast<double>(1ull << patches_[patches_[i].geom.parent].geom.level);
                gravity_f[a] = value.at(a) / static_cast<double>(1ull << patches_[i].geom.level);
            }
            patches_[i].coupler->set_buoyancy(beta, T0, gravity_c, gravity_f);
        }
    }
    if (name == "beta") beta_acts_ = acts(value);   // only a value that every grid took
    if (name == "gravity") gravity_acts_ = acts(value);
}

std::vector<Warning> MultiLevelEngine::warnings() const {
    std::vector<Warning> out;
    for (const PatchNode& p : patches_) {
        const std::vector<Warning> pw = p.drv->warning_records();
        out.insert(out.end(), pw.begin(), pw.end());
    }
    return out;
}

std::string MultiLevelEngine::describe() const {
    std::ostringstream o;
    o << "refinement: " << patches_.size() << " patch(es)\n";
    for (const PatchNode& p : patches_) {
        const PatchGeometry& g = p.geom;
        o << "  patch " << g.index << ": level " << g.level;
        if (g.index > 0) {
            o << " (parent " << g.parent << ", parent_box [" << g.lo[0] << "," << g.lo[1] << "," << g.lo[2]
              << ")..[" << g.hi[0] << "," << g.hi[1] << "," << g.hi[2] << "))";
        }
        o << ", interior " << g.interior[0] << "x" << g.interior[1] << "x" << g.interior[2]
          << ", padded " << g.shape[0] << "x" << g.shape[1] << "x" << g.shape[2]
          << ", dx " << g.dx << ", tau " << p.tau;
        if (p.tau_T > 0.0) o << ", tau_T " << p.tau_T;
        if (p.tau2 > 0.0) o << ", omega_2 " << 1.0 / p.tau2;
        if (p.tiles) o << ", tiles " << p.tiles->grid.active() << " of " << p.tiles->grid.candidate_count() << " in " << p.tiles->grid.spec().capacity << " slots, block " << p.tiles->grid.spec().block;
        if (p.coupler) {
            o << ", ghosts " << p.coupler->ghost_cell_count() << ", snap " << p.coupler->snap_cell_count();
        }
        o << "\n";
    }
    o << patches_[0].drv->describe();
    return o.str();
}

}
