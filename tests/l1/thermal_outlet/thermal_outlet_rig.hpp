#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "thermal_rig.hpp"

namespace turbolbm_m43 {

namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;
using turbolbm_m41::Setup;

struct Extras {
    bool moving = false;
    bool outlet = true;
    std::vector<std::string> faults;
};

template <class Cfg>
bool add_test_fault(Cfg& cfg, const std::string& name) {
    if constexpr (requires { cfg.test_faults.push_back(name); }) {
        cfg.test_faults.push_back(name);
        return true;
    } else {
        (void)cfg;
        (void)name;
        return false;
    }
}

inline md::ModelConfig config_of(const Setup& s, const Extras& x) {
    md::ModelConfig cfg = turbolbm_m41::config_of(s);
    const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields");
    std::vector<std::string> add{"boundary.pressure", "boundary.equilibrium"};
    if (x.moving) add.push_back("boundary.moving_wall");
    if (x.outlet) add.push_back("thermal.outlet");
    cfg.modules.insert(at, add.begin(), add.end());
    for (const std::string& f : x.faults) REQUIRE_MESSAGE(add_test_fault(cfg, f), "ModelConfig::test_faults is missing (needed for the negative control '" << f << "')");
    return cfg;
}

struct World {
    Setup s;
    int dim;
    std::vector<std::string> kind;
    std::vector<float> rho, u, T;
    explicit World(const Setup& setup, float T_value = 1.0f)
        : s(setup), dim(setup.d3 ? 3 : 2), kind(turbolbm_m41::cells_of(setup), "fluid"), rho(turbolbm_m41::cells_of(setup), 1.0f),
          u(static_cast<std::size_t>(setup.d3 ? 3 : 2) * turbolbm_m41::cells_of(setup), 0.0f), T(turbolbm_m41::cells_of(setup), T_value) {}
    std::size_t cells() const { return kind.size(); }
    void set_u(std::size_t n, const std::array<double, 3>& v) {
        for (int a = 0; a < dim; ++a) u[static_cast<std::size_t>(a) * cells() + n] = static_cast<float>(v[static_cast<std::size_t>(a)]);
    }
};

struct Sim {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Sim(const Setup& s, const Extras& x = {}, sm::DriverOptions options = {})
        : built(sm::build_model(be::test_device(), turbolbm_m41::modules(), config_of(s, x))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m41::modules(), built), options) {}

    void load(const World& w) {
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t width = md::elem_bytes(built.registry.celltypes.elem());
        std::vector<std::byte> ct(w.cells() * width);
        for (std::size_t n = 0; n < w.cells(); ++n) {
            const std::uint32_t word = kind->code(w.kind[n]);
            std::memcpy(&ct[n * width], &word, width);
        }
        drv.write_field("celltype", ct);
        drv.write_field("rho", turbolbm_m09b::bytes_of(w.rho));
        drv.write_field("u", turbolbm_m09b::bytes_of(w.u));
        drv.write_field("T", turbolbm_m09b::bytes_of(w.T));
    }
    std::vector<float> read_floats(const char* field) { return turbolbm_m09b::floats_of(drv.read(field)); }
    std::vector<float> payload(const char* sparse_field) { return turbolbm_m09b::floats_of(drv.read_field(sparse_field)); }
};

template <class F>
std::string error_text(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

inline std::vector<std::size_t> outlet_list(const World& w, const turbolbm::Lattice& L) {
    std::vector<std::size_t> list;
    for (std::size_t n = 0; n < w.cells(); ++n) {
        if (w.kind[n] != "fluid") continue;
        for (int k = 0; k < L.q; ++k) {
            const auto& c = L.c[static_cast<std::size_t>(k)];
            if (c[0] == 0 && c[1] == 0 && c[2] == 0) continue;
            if (w.kind[turbolbm_m41::shifted(w.s, n, c, +1)] == "pressure") {
                list.push_back(n);
                break;
            }
        }
    }
    return list;
}

inline World channel_world(std::uint32_t L, double U, double T_in, bool with_outlet_cells = true, bool d3 = true) {
    Setup s;
    s.d3 = d3;
    s.box = {L + 2, 4, d3 ? 4u : 1u};
    s.omega = 1.0 / 0.8;
    s.tau_T = 1.0;
    s.T0 = s.T_ref = 1.0;
    World w(s, 1.0f);
    for (std::uint32_t z = 0; z < s.box[2]; ++z)
        for (std::uint32_t y = 0; y < 4; ++y)
            for (std::uint32_t x = 0; x < L + 2; ++x) {
                const std::size_t n = turbolbm_m41::index_of(s, x, y, z);
                w.set_u(n, {U, 0.0, 0.0});
                if (x == 0) {
                    w.kind[n] = "equilibrium";
                    w.T[n] = static_cast<float>(T_in);
                } else if (x == L + 1 && with_outlet_cells) {
                    w.kind[n] = "pressure";
                }
            }
    return w;
}

}
