#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m41 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m09b::bits_of;
using turbolbm_m09b::floats_of;
using turbolbm_m12b::differing;

struct Setup {
    bool d3 = true;
    std::array<std::uint32_t, 3> box{8, 8, 8};
    double omega = 1.6, tau_T = 0.8, beta = 0.0, T0 = 1.0, T_ref = 1.0;
    std::array<double, 3> gravity{0.0, 0.0, 0.0}, body_force{0.0, 0.0, 0.0};
    const char* streaming = "streaming.inplace";
    md::Elem g_storage = md::Elem::f32;
    bool force_module = true;
};

inline const turbolbm::Lattice& hydro_lattice(const Setup& s) { return turbolbm::lattice(s.d3 ? "d3q19" : "d2q9"); }
inline const turbolbm::Lattice& scalar_lattice(const Setup& s) { return turbolbm::lattice(s.d3 ? "d3q7" : "d2q5"); }
inline std::size_t cells_of(const Setup& s) { return static_cast<std::size_t>(s.box[0]) * s.box[1] * s.box[2]; }
inline std::size_t index_of(const Setup& s, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + static_cast<std::size_t>(s.box[0]) * (y + static_cast<std::size_t>(s.box[1]) * z); }

inline const md::ModuleRegistry& modules() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() { reg.load_tree(turbolbm_m08::modules_root()); }
    };
    static Holder h;
    return h.reg;
}

inline md::ModelConfig config_of(const Setup& s) {
    md::ModelConfig cfg;
    cfg.modules = {s.d3 ? "lattice.d3q19" : "lattice.d2q9", s.streaming, "boundary.wall", "collision.srt"};
    if (s.force_module) cfg.modules.push_back("force.uniform");
    cfg.modules.push_back(s.d3 ? "thermal.d3q7" : "thermal.d2q5");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = md::Elem::f32;
    cfg.storage["g"] = s.g_storage;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{s.box, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["omega"] = md::ParamValue{{s.omega}, false};
    if (s.force_module) cfg.params["body_force"] = md::ParamValue{{s.body_force[0], s.body_force[1], s.body_force[2]}, false};
    cfg.params["tau_T"] = md::ParamValue{{s.tau_T}, false};
    cfg.params["beta"] = md::ParamValue{{s.beta}, false};
    cfg.params["gravity"] = md::ParamValue{{s.gravity[0], s.gravity[1], s.gravity[2]}, false};
    cfg.params["T0"] = md::ParamValue{{s.T0}, false};
    cfg.params["T_ref"] = md::ParamValue{{s.T_ref}, false};
    return cfg;
}

struct State {
    std::vector<std::uint8_t> wall;
    std::vector<float> rho, u, T;
    int dim = 3;
    explicit State(const Setup& s, float T_value = 1.0f) : wall(cells_of(s), 0), rho(cells_of(s), 1.0f), u(static_cast<std::size_t>(s.d3 ? 3 : 2) * cells_of(s), 0.0f), T(cells_of(s), T_value), dim(s.d3 ? 3 : 2) {}
    std::size_t cells() const { return wall.size(); }
};

inline State random_state(const Setup& s, std::uint32_t seed, double wall_fraction) {
    State st(s, static_cast<float>(s.T_ref));
    std::mt19937 g(seed);
    const std::size_t n_cells = st.cells();
    for (std::size_t n = 0; n < n_cells; ++n) {
        const bool wall = turbolbm_m09b::uniform(g) < wall_fraction;
        const double rho = 1.0 + 0.02 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.03 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        const double T = s.T_ref + 0.4 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        st.wall[n] = wall ? 1 : 0;
        if (wall) continue;
        st.rho[n] = static_cast<float>(rho);
        st.T[n] = static_cast<float>(T);
        for (int a = 0; a < st.dim; ++a) st.u[static_cast<std::size_t>(a) * n_cells + n] = static_cast<float>(u[a]);
    }
    return st;
}

struct Sim {
    sm::BuiltModel built;
    sm::Driver drv;
    Setup setup_;
    explicit Sim(const Setup& s, sm::DriverOptions options = {})
        : built(sm::build_model(be::test_device(), modules(), config_of(s))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(modules(), built), options),
          setup_(s) {}

    void load(const State& st) {
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
        std::vector<std::byte> ct(st.cells() * w);
        for (std::size_t n = 0; n < st.cells(); ++n) {
            const std::uint32_t word = st.wall[n] ? kind->code("wall") : 0u;
            std::memcpy(&ct[n * w], &word, w);
        }
        drv.write_field("celltype", ct);
        drv.write_field("rho", turbolbm_m09b::bytes_of(st.rho));
        drv.write_field("u", turbolbm_m09b::bytes_of(st.u));
        drv.write_field("T", turbolbm_m09b::bytes_of(st.T));
    }
    std::vector<float> read_floats(const char* field) { return floats_of(drv.read(field)); }
};

inline double geq_sh(const turbolbm::Lattice& L, int k, double T, double T_ref, const std::array<double, 3>& u) {
    const auto& c = L.c[static_cast<std::size_t>(k)];
    const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
    const double w = L.w[static_cast<std::size_t>(k)];
    return w * (T - T_ref) + w * T * cu / L.cs2;
}

inline std::size_t shifted(const Setup& s, std::size_t n, const std::array<int, 3>& c, int sign) {
    const std::uint32_t nx = s.box[0], ny = s.box[1], nz = s.box[2];
    const std::int64_t x = static_cast<std::int64_t>(n % nx), y = static_cast<std::int64_t>((n / nx) % ny), z = static_cast<std::int64_t>(n / (static_cast<std::size_t>(nx) * ny));
    const auto wrap = [](std::int64_t v, std::int64_t m) { return ((v % m) + m) % m; };
    return static_cast<std::size_t>(wrap(x + sign * c[0], nx) + nx * (wrap(y + sign * c[1], ny) + static_cast<std::int64_t>(ny) * wrap(z + sign * c[2], nz)));
}

inline std::size_t nonzero_count(const std::vector<float>& v) {
    std::size_t n = 0;
    for (const float x : v) n += bits_of(x) != 0u ? 1u : 0u;
    return n;
}

}
