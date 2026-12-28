#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../free_surface_mass_exchange/m55_rig.hpp"

namespace turbolbm_m57 {

using namespace turbolbm_m55;

enum class Store : std::uint8_t { f32, f16s, f16c, f16s_hw };
inline const char* store_name(Store s) { return s == Store::f32 ? "f32" : (s == Store::f16s ? "f16s" : (s == Store::f16c ? "f16c" : "f16s_hw")); }
inline md::Elem elem_of(Store s) { return s == Store::f32 ? md::Elem::f32 : (s == Store::f16c ? md::Elem::f16c : md::Elem::f16s); }

inline md::ModelConfig config57(const Dims& d, const Par& p, Store st) {
    md::ModelConfig cfg = config_of_par(d, p);
    if (std::find(cfg.flavours.begin(), cfg.flavours.end(), md::Flavour::moments_only) == cfg.flavours.end()) cfg.flavours.push_back(md::Flavour::moments_only);
    cfg.storage["f"] = elem_of(st);
    cfg.f16s = st == Store::f16s_hw ? md::F16sVariant::hardware : md::F16sVariant::software;
    return cfg;
}

inline turbolbm_m54::Single& rig57(const Dims& d, const Par& p, Store st) {
    static std::map<std::string, std::unique_ptr<turbolbm_m54::Single>> cache;
    const std::string k = p.key(d) + " " + store_name(st);
    auto it = cache.find(k);
    if (it == cache.end()) it = cache.emplace(k, std::make_unique<turbolbm_m54::Single>(config57(d, p, st))).first;
    return *it->second;
}

inline sm::ParamTable force_table(const std::array<double, 3>& f0, const std::array<double, 3>& f8) {
    return sm::ParamTable{{0.0, 8.0}, {{f0[0], f0[1], f0[2]}, {f8[0], f8[1], f8[2]}}};
}
inline sm::ParamTable default_table() { return force_table({1e-3, -2e-3, 3e-3}, {5e-3, 1e-3, -2e-3}); }

inline bool hardware_obtained(turbolbm_m54::Single& s, Store st) { return st != Store::f16s_hw || s.built.config.f16s == md::F16sVariant::hardware; }

using Post = std::function<void(turbolbm_m54::Single&)>;

using Bytes = std::vector<std::byte>;

struct Moments {
    Bytes rho, u;
};

struct Bring {
    Moments m;
    sm::RawState before, after;
    std::uint64_t moments_passes = 0;
    std::optional<std::uint64_t> valid_rho, valid_u;
    std::uint64_t step = 0;
};

inline void prepare(turbolbm_m54::Single& s, const Oracle& o, const sm::ParamTable& tab, const std::vector<float>* force_static = nullptr, const Post& post = nullptr) {
    if (force_static != nullptr) s.drv.write_field("force_static", turbolbm_m54::bytes_of_f32(*force_static));
    s.drv.set_parameter("body_force", tab);
    start_from(s, o, false);
    if (post) post(s);
}

inline Bring bringup_at(turbolbm_m54::Single& s, const Oracle& o, const sm::ParamTable& tab, std::uint64_t t, const std::vector<float>* force_static = nullptr, const Post& post = nullptr) {
    prepare(s, o, tab, force_static, post);
    if (t > 0) s.drv.run(t, "writing");
    s.drv.finish();
    s.drv.invalidate_derived();
    Bring b;
    b.before = s.drv.raw_state();
    s.drv.finish();
    b.m.rho = s.drv.read("rho");
    b.m.u = s.drv.read("u");
    b.moments_passes = s.drv.finish().moments_passes;
    b.valid_rho = s.drv.valid_time("rho");
    b.valid_u = s.drv.valid_time("u");
    b.step = s.drv.step();
    b.after = s.drv.raw_state();
    return b;
}

inline Moments written_at(turbolbm_m54::Single& s, const Oracle& o, const sm::ParamTable& tab, std::uint64_t t, const std::vector<float>* force_static = nullptr, std::optional<std::uint64_t>* valid = nullptr, const Post& post = nullptr) {
    prepare(s, o, tab, force_static, post);
    if (t > 0) s.drv.run(t, "writing");
    step_p0_fused(s.drv);
    Moments m;
    m.rho = s.drv.read_field("rho");
    m.u = s.drv.read_field("u");
    if (valid != nullptr) *valid = s.drv.valid_time("rho");
    return m;
}

inline std::size_t cells_differing(const Bytes& a, const Bytes& b, std::size_t ncomp) {
    REQUIRE(a.size() == b.size());
    REQUIRE(a.size() % (4 * ncomp) == 0);
    const std::size_t N = a.size() / (4 * ncomp);
    std::size_t c = 0;
    for (std::size_t n = 0; n < N; ++n) {
        bool d = false;
        for (std::size_t k = 0; k < ncomp; ++k) d = d || std::memcmp(&a[4 * (k * N + n)], &b[4 * (k * N + n)], 4) != 0;
        c += d ? 1u : 0u;
    }
    return c;
}

inline float float_at(const Bytes& a, std::size_t i) {
    float v = 0.0f;
    std::memcpy(&v, &a[4 * i], 4);
    return v;
}

inline std::vector<std::string> raw_differences(const sm::RawState& a, const sm::RawState& b) {
    std::vector<std::string> d;
    REQUIRE(a.fields.size() == b.fields.size());
    if (a.step != b.step) d.push_back("step");
    if (a.parity != b.parity) d.push_back("parity");
    for (std::size_t i = 0; i < a.fields.size(); ++i) {
        REQUIRE(a.fields[i].first == b.fields[i].first);
        const std::string& nm = a.fields[i].first;
        if (nm == "rho" || nm == "u") continue;
        if (a.fields[i].second != b.fields[i].second) d.push_back(nm);
    }
    for (std::size_t i = 0; i < a.valid.size() && i < b.valid.size(); ++i)
        if (a.valid[i].first != "rho" && a.valid[i].first != "u" && a.valid[i] != b.valid[i]) d.push_back("valid_time of " + a.valid[i].first);
    return d;
}

inline bool has_field(const sm::RawState& s, const char* name) {
    for (const auto& f : s.fields)
        if (f.first == name) return true;
    return false;
}

inline std::vector<std::size_t> gas_link_cells(const Oracle& o) {
    std::vector<std::size_t> v;
    for (std::size_t n = 0; n < o.N(); ++n) {
        if (o.phase[n] != PI) continue;
        for (int k = 1; k < 19; ++k)
            if (o.phase[nb(o.d, n, k)] == PG) {
                v.push_back(n);
                break;
            }
    }
    return v;
}

inline Par par_of_drop(const Oracle& o) {
    Par p;
    p.sigma = o.par.sigma;
    p.force = {o.par.force[0], o.par.force[1], o.par.force[2]};
    return p;
}

inline std::filesystem::path out_dir() { return turbolbm_m08::output_dir("m5_7"); }

}
