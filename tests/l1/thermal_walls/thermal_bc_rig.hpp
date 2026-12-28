#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "thermal_rig.hpp"

namespace turbolbm_m42 {

namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;
using turbolbm_m41::Setup;

struct Extras {
    bool moving = false, equilibrium = false, health = false;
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
    std::vector<std::string> add;
    if (x.moving) add.push_back("boundary.moving_wall");
    if (x.equilibrium) add.push_back("boundary.equilibrium");
    if (x.health) add.push_back("observe.health");
    cfg.modules.insert(at, add.begin(), add.end());
    for (const std::string& f : x.faults) REQUIRE_MESSAGE(add_test_fault(cfg, f), "ModelConfig::test_faults is missing (needed for the negative control '" << f << "')");
    return cfg;
}

struct World {
    Setup s;
    int dim;
    std::vector<std::string> kind, tkind;
    std::vector<float> rho, u, T;
    explicit World(const Setup& setup, float T_value = 1.0f)
        : s(setup), dim(setup.d3 ? 3 : 2), kind(turbolbm_m41::cells_of(setup), "fluid"), tkind(turbolbm_m41::cells_of(setup), "adiabatic"), rho(turbolbm_m41::cells_of(setup), 1.0f),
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
        const md::BitGroup* tk = built.registry.celltypes.find("thermal_kind");
        REQUIRE(kind != nullptr);
        REQUIRE(tk != nullptr);
        const std::size_t width = md::elem_bytes(built.registry.celltypes.elem());
        std::vector<std::byte> ct(w.cells() * width);
        for (std::size_t n = 0; n < w.cells(); ++n) {
            const std::uint32_t word = kind->code(w.kind[n]) | tk->code(w.tkind[n]);
            std::memcpy(&ct[n * width], &word, width);
        }
        drv.write_field("celltype", ct);
        drv.write_field("rho", turbolbm_m09b::bytes_of(w.rho));
        drv.write_field("u", turbolbm_m09b::bytes_of(w.u));
        drv.write_field("T", turbolbm_m09b::bytes_of(w.T));
    }
    std::vector<float> read_floats(const char* field) { return turbolbm_m09b::floats_of(drv.read(field)); }

    std::vector<std::uint32_t> group_words(const char* group) {
        const md::BitGroup* g = built.registry.celltypes.find(group);
        REQUIRE(g != nullptr);
        const std::vector<std::byte> raw = drv.read_field("celltype");
        const std::size_t width = md::elem_bytes(built.registry.celltypes.elem());
        const std::uint32_t mask = ((1u << g->width) - 1u) << g->offset;
        std::vector<std::uint32_t> out(raw.size() / width);
        for (std::size_t n = 0; n < out.size(); ++n) {
            std::uint32_t word = 0;
            std::memcpy(&word, &raw[n * width], width);
            out[n] = word & mask;
        }
        return out;
    }
    std::uint32_t code(const char* group, const char* value) const {
        const md::BitGroup* g = built.registry.celltypes.find(group);
        REQUIRE(g != nullptr);
        return g->code(value);
    }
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
inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

inline double max_rel_dev(const World& w, const std::vector<float>& T, double exact) {
    double m = 0.0;
    for (std::size_t n = 0; n < w.cells(); ++n)
        if (w.kind[n] == "fluid") m = std::max(m, std::fabs(static_cast<double>(T[n]) - exact) / exact);
    return m;
}

inline bool in_band(std::uint32_t x, std::uint32_t y) {
    const long long v = (static_cast<long long>(x) - 2LL * static_cast<long long>(y)) % 32LL;
    return ((v + 32LL) % 32LL) < 4LL;
}

inline World band_world(bool d3, const char* band_kind, double T_w = 1.3, double U = 0.05) {
    Setup s;
    s.d3 = d3;
    s.box = {32, 32, 1};
    s.omega = 1.0 / 0.8;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    World w(s, static_cast<float>(T_w));
    const double k = U / std::sqrt(5.0);
    const std::array<double, 3> uw{2.0 * k, 1.0 * k, 0.0};
    for (std::uint32_t y = 0; y < 32; ++y)
        for (std::uint32_t x = 0; x < 32; ++x) {
            const std::size_t n = turbolbm_m41::index_of(s, x, y, 0);
            w.set_u(n, uw);
            if (in_band(x, y)) {
                w.kind[n] = "moving_wall";
                w.tkind[n] = band_kind;
            }
        }
    return w;
}

}
