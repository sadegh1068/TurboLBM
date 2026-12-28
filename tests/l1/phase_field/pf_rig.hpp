#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "backend/backend.hpp"
#include "base/exact_sum.hpp"
#include "l1_device.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "modules_core/m08_output.hpp"
#include "modules_core/modules_root.hpp"
#include "sim/core/driver.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m91 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

struct Setup {
    bool d3 = false;
    std::array<std::uint32_t, 3> box{4, 66, 1};
    double rho_light = 1.0, rho_heavy = 1.0, nu_light = 0.1, nu_heavy = 0.1, sigma = 1e-3, xi = 4.0, mobility = 0.02;
    std::array<double, 3> gravity{0.0, 0.0, 0.0};
    std::vector<std::string> faults;
};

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
    cfg.modules = {s.d3 ? "phasefield.d3q19" : "phasefield.d2q9", "streaming.inplace", "boundary.wall", "output.fields"};
    cfg.storage["h"] = md::Elem::f32;
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{s.box, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["rho_light"] = md::ParamValue{{s.rho_light}, false};
    cfg.params["rho_heavy"] = md::ParamValue{{s.rho_heavy}, false};
    cfg.params["nu_light"] = md::ParamValue{{s.nu_light}, false};
    cfg.params["nu_heavy"] = md::ParamValue{{s.nu_heavy}, false};
    cfg.params["sigma"] = md::ParamValue{{s.sigma}, false};
    cfg.params["xi"] = md::ParamValue{{s.xi}, false};
    cfg.params["mobility"] = md::ParamValue{{s.mobility}, false};
    cfg.params["gravity"] = md::ParamValue{{s.gravity[0], s.gravity[1], s.gravity[2]}, false};
    cfg.test_faults = s.faults;
    return cfg;
}

struct State {
    std::vector<float> phi;
    std::vector<std::uint8_t> wall;
    explicit State(const Setup& s) : phi(cells_of(s), 0.0f), wall(cells_of(s), 0) {}
};

struct Sim {
    Setup setup;
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Sim(const Setup& s)
        : setup(s), built(sm::build_model(be::test_device(), modules(), config_of(s))), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(modules(), built), {}) {}

    void load(const State& st) {
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
        const std::size_t n_cells = st.phi.size();
        std::vector<std::byte> ct(n_cells * w);
        for (std::size_t n = 0; n < n_cells; ++n) {
            const std::uint32_t word = st.wall[n] ? kind->code("wall") : 0u;
            std::memcpy(&ct[n * w], &word, w);
        }
        drv.write_field("celltype", ct);
        drv.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(n_cells, 1.0f)));
        drv.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(static_cast<std::size_t>(setup.d3 ? 3 : 2) * n_cells, 0.0f)));
        drv.write_field("phi", turbolbm_m09b::bytes_of(st.phi));
        drv.setup();
    }
    std::vector<float> read(const char* field) { return turbolbm_m09b::floats_of(drv.read(field)); }
};

inline double exact_phi_sum(const std::vector<float>& phi, const State& st) {
    const int scale = turbolbm::exact_scale(1.0e3);
    turbolbm::Fixed128 acc;
    for (std::size_t n = 0; n < phi.size(); ++n) {
        if (st.wall[n]) continue;
        const auto v = turbolbm::to_fixed(static_cast<double>(phi[n]), scale);
        if (!v) return std::nan("");
        acc.add(*v);
    }
    return acc.to_double(scale);
}

inline double tanh_phi(double d, double xi) { return 0.5 * (1.0 - std::tanh(d / (0.5 * xi))); }

inline std::filesystem::path out_dir() { return turbolbm_m08::output_dir("m9_1"); }

}
