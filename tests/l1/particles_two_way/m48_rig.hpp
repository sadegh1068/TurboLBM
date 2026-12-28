#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common/m46_particles.hpp"
#include "../../common/m48_oracle.hpp"
#include "../../common/npz.hpp"
#include "../particles_motion/m47_rig.hpp"
#include "../modules_core/modules_root.hpp"
#include "../sim_core/m12b_rig.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::test::m48 {

using turbolbm::sim::lagrangian::GatherOptions;
using turbolbm::sim::lagrangian::ParticlePass;
using turbolbm::sim::lagrangian::ParticleSet;
using turbolbm::sim::lagrangian::PassDomain;
using turbolbm::sim::lagrangian::SpreadGather;
using turbolbm::sim::lagrangian::particles_of;

inline turbolbm::backend::Device& device_for(const char* cache_name) { return turbolbm::test::m47::device(cache_name); }

inline PassDomain pass_domain(const CellField& f) {
    return PassDomain{{static_cast<std::uint32_t>(f.dom.L[0]), static_cast<std::uint32_t>(f.dom.L[1]), static_cast<std::uint32_t>(f.dom.L[2])}, {f.dom.periodic[0], f.dom.periodic[1], f.dom.periodic[2]}};
}

inline std::vector<ParticleRecord> records_of(const std::vector<HP>& ps) {
    std::vector<ParticleRecord> v;
    v.reserve(ps.size());
    for (const HP& p : ps) v.push_back(make_record(p));
    return v;
}

inline std::vector<turbolbm::sim::lagrangian::GhostRecord> ghost_of(const std::vector<HP>& ps) {
    std::vector<turbolbm::sim::lagrangian::GhostRecord> v;
    for (const HP& p : ps) v.push_back({p.id, {p.i[0], p.i[1], p.i[2]}, p.s, p.F});
    return v;
}

struct GRig {
    ParticleSet set;
    SpreadGather gather;
    CellField field;
    GRig(turbolbm::backend::Device& d, const CellField& f, InterpKernel k, std::uint32_t capacity, GatherOptions opt = {}) : set(d, capacity), gather(d, set, pass_domain(f), k, opt), field(f) { gather.set_classes(f.cls); }
    std::vector<float> run() {
        gather.step();
        return gather.read_force_spread();
    }
};

inline void store_history(ParticleSet& set, const std::vector<HP>& ps, int route, bool ghosts) {
    if (route == 0) {
        set.add(records_of(ps));
        return;
    }
    std::mt19937_64 g(100 + static_cast<std::uint64_t>(route));
    std::vector<HP> added, arrived, ghost;
    for (const HP& p : ps) {
        const unsigned r = static_cast<unsigned>(g() % 10);
        if (ghosts && p.active && p.force_carrying && r < 3) ghost.push_back(p);
        else if (r < 6) added.push_back(p);
        else arrived.push_back(p);
    }
    std::size_t pos = 0;
    while (pos < added.size()) {
        const std::size_t len = std::min<std::size_t>(added.size() - pos, 1 + g() % 400);
        set.add(records_of(std::vector<HP>(added.begin() + pos, added.begin() + pos + len)));
        pos += len;
    }
    const int calls = 1 + static_cast<int>(g() % 3);
    for (int c = 0; c < calls; ++c) {
        std::vector<HP> part;
        for (std::size_t i = 0; i < arrived.size(); ++i)
            if (static_cast<int>(i % static_cast<std::size_t>(calls)) == c) part.push_back(arrived[i]);
        set.merge_arrivals(records_of(part), c == calls - 1 ? ghost_of(ghost) : std::vector<turbolbm::sim::lagrangian::GhostRecord>{});
    }
}

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

struct TwoWayOptions {
    int kernel = 0, integrator = 0;
    std::uint32_t capacity = 4096;
    double tau = 0.8;
    std::array<std::uint32_t, 3> box{16, 16, 16};
    bool walls_z = false;
    float u_amp = 0.0f;
    std::uint64_t u_seed = 0;
    std::optional<std::array<float, 3>> u_uniform;
    bool health = false;
    std::optional<std::array<bool, 3>> periodic;
    bool eq_x = false;
    bool split_x = false;
    int thermal = 0;
    float beta = 0.0f, T0 = 1.0f;
    std::array<float, 3> gravity{0.0f, 0.0f, 0.0f};
    std::array<float, 3> body_force{0.0f, 0.0f, 0.0f};
    std::vector<float> T_init;
    std::vector<float> force_spread_init;
};

inline md::ModelConfig two_way_config(const TwoWayOptions& o) {
    md::ModelConfig cfg = turbolbm_m09b::core_config(o.box, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);
    cfg.modules.push_back("observe.sums");
    if (o.health) cfg.modules.push_back("observe.health");
    if (o.eq_x) cfg.modules.push_back("boundary.equilibrium");
    if (o.split_x) cfg.block = md::BlockGeometry{{o.box[0] / 2, o.box[1], o.box[2]}, {true, false, false}, 2};
    if (o.thermal == 2) cfg.modules.push_back("thermal.d3q7");
    cfg.modules.push_back("particles");
    cfg.modules.push_back("particles.two_way");
    if (o.thermal == 1) cfg.modules.push_back("thermal.d3q7");
    if (o.thermal != 0) {
        cfg.derived_outputs = {"rho", "u", "T"};
        cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
        cfg.params["beta"] = md::ParamValue{{static_cast<double>(o.beta)}, false};
        cfg.params["gravity"] = md::ParamValue{{static_cast<double>(o.gravity[0]), static_cast<double>(o.gravity[1]), static_cast<double>(o.gravity[2])}, false};
        cfg.params["T0"] = md::ParamValue{{static_cast<double>(o.T0)}, false};
        cfg.params["T_ref"] = md::ParamValue{{static_cast<double>(o.T0)}, false};
    }
    cfg.params["omega"] = md::ParamValue{{1.0 / o.tau}, false};
    cfg.params["body_force"] = md::ParamValue{{static_cast<double>(o.body_force[0]), static_cast<double>(o.body_force[1]), static_cast<double>(o.body_force[2])}, false};
    cfg.params["capacity"] = md::ParamValue{{static_cast<double>(o.capacity)}, false};
    cfg.params["kernel"] = md::ParamValue{{static_cast<double>(o.kernel)}, false};
    cfg.params["integrator"] = md::ParamValue{{static_cast<double>(o.integrator)}, false};
    return cfg;
}

struct TwoWay {
    md::ModuleRegistry reg;
    sm::BuiltModel built;
    sm::Driver drv;
    std::size_t cells;
    turbolbm_m09b::State state0{0};
    static md::ModuleRegistry make_registry() {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }
    static sm::DriverOptions options(const TwoWayOptions& o = {}) {
        sm::DriverOptions op = turbolbm_m12b::Rig::options(sm::ReadPolicy::automatic);
        op.allow_lagrangian = true;
        if (o.health) op.health_interval = 1;
        op.periodic = o.periodic;
        return op;
    }
    explicit TwoWay(const TwoWayOptions& o)
        : reg(make_registry()),
          built(sm::build_model(be::test_device(), reg, two_way_config(o))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), options(o)),
          cells(static_cast<std::size_t>(o.box[0]) * o.box[1] * o.box[2]) {
        turbolbm_m09b::State s(cells);
        if (o.u_amp > 0.0f) {
            std::mt19937_64 g(o.u_seed);
            std::uniform_real_distribution<float> uf(-o.u_amp, o.u_amp);
            for (float& v : s.u) v = uf(g);
        }
        if (o.u_uniform) {
            for (std::size_t c = 0; c < 3; ++c)
                for (std::size_t n = 0; n < cells; ++n) s.u[c * cells + n] = (*o.u_uniform)[c];
        }
        if (o.eq_x) {
            const std::uint32_t eq = built.registry.celltypes.find("kind")->code("equilibrium");
            for (std::size_t n = 0; n < cells; ++n) {
                const std::size_t x = n % o.box[0];
                if (x == 0 || x == o.box[0] - 1) s.celltype[n] = eq;
            }
        }
        if (o.walls_z) {
            const std::uint32_t wall = turbolbm_m09b::wall_code(built);
            for (std::size_t n = 0; n < cells; ++n) {
                const std::size_t z = n / (static_cast<std::size_t>(o.box[0]) * o.box[1]);
                if (z == 0 || z == o.box[2] - 1) {
                    s.celltype[n] = wall;
                    for (std::size_t c = 0; c < 3; ++c) s.u[c * cells + n] = 0.0f;
                }
            }
        }
        state0 = s;
        turbolbm_m09b::load_state(drv, built, s);
        if (!o.T_init.empty()) drv.write_field("T", turbolbm_m09b::bytes_of(o.T_init));
        if (!o.force_spread_init.empty()) drv.write_field("force_spread", turbolbm_m09b::bytes_of(o.force_spread_init));
        drv.setup();
    }
    void reload() { turbolbm_m09b::load_state(drv, built, state0); }
    std::vector<float> velocity() { return turbolbm_m09b::floats_of(drv.read_field("u")); }
    std::vector<float> force_spread() { return turbolbm_m09b::floats_of(drv.read_field("force_spread")); }
    std::array<double, 3> momentum() {
        const sm::IncomingSums s = drv.sum_incoming("f");
        return {s.momentum_raw[0].to_double(s.s), s.momentum_raw[1].to_double(s.s), s.momentum_raw[2].to_double(s.s)};
    }
};

inline bool state_same(const turbolbm::sim::lagrangian::ParticleState& a, const turbolbm::sim::lagrangian::ParticleState& b) {
    return a.next_id == b.next_id && a.lost_count == b.lost_count && a.lost_force == b.lost_force;
}

inline const Npz& m48_samples() {
    static const Npz z(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m48_samples.npz");
    return z;
}

template <class T>
inline std::vector<T> sample_array(const Npz& z, const char* name, std::size_t n) {
    std::vector<T> a = z.at(name).as<T>();
    if (a.size() != n) throw std::runtime_error(std::string("sample array ") + name + ": " + std::to_string(a.size()) + " values, expected " + std::to_string(n));
    return a;
}

inline std::vector<HP> sample_particles(const std::vector<std::int32_t>& i, const std::vector<float>& s) {
    std::vector<HP> v(i.size() / 3);
    for (std::size_t q = 0; q < v.size(); ++q) {
        v[q].id = q;
        v[q].i = {i[3 * q], i[3 * q + 1], i[3 * q + 2]};
        v[q].s = {s[3 * q], s[3 * q + 1], s[3 * q + 2]};
    }
    return v;
}

inline std::vector<HP> p4_sample() {
    const Npz& z = m48_samples();
    std::vector<HP> v = sample_particles(sample_array<std::int32_t>(z, "p4_i", 72), sample_array<float>(z, "p4_s", 72));
    const std::vector<float> F = sample_array<float>(z, "p4_F", 72);
    for (std::size_t q = 0; q < v.size(); ++q) v[q].F = {F[3 * q], F[3 * q + 1], F[3 * q + 2]};
    return v;
}

inline std::vector<HP> p6_sample(InterpKernel k) {
    std::vector<HP> v = p6_set(k, 0);
    const std::vector<float> F = sample_array<float>(m48_samples(), k == InterpKernel::phi2 ? "p6_forces_phi2" : k == InterpKernel::phi3 ? "p6_forces_phi3" : k == InterpKernel::phi4 ? "p6_forces_phi4" : "p6_forces_phi4p", 3 * v.size());
    for (std::size_t q = 0; q < v.size(); ++q) v[q].F = {F[3 * q], F[3 * q + 1], F[3 * q + 2]};
    return v;
}

}
