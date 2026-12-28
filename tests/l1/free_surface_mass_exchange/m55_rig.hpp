#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/npz.hpp"
#include "../modules_core/m08_output.hpp"
#include "../free_surface_init/fs_setup_rig.hpp"

namespace turbolbm_m55 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm::test::m54::Dims;
using turbolbm::test::m54::FsKind;
using turbolbm::test::m54::cells_of;
using turbolbm::test::m54::coords_of;
using turbolbm::test::m54::index_of;

constexpr std::uint8_t PW = 0, PF = 1, PI = 2, PG = 3;

constexpr double kBoundUnifOracle = 2.0e-9, kBoundClampOracle = 9.0e-9, kBoundDropHost = 1.5e-7, kBoundDropOracle = 1.8e-7, kBoundGarbageOracle = 2.0e-9, kBoundStatic = 2.0e-8, kBoundWallG = 1.0e-7, kBoundWallOthers = 1.2e-7;
constexpr double kHostUlps = 8.0;
constexpr double kMassUlps = 7.0;
constexpr double kEps32 = 1.1920928955078125e-07;

struct Par {
    double sigma = 0.0;
    std::array<double, 3> force{0.0, 0.0, 0.0};
    double clamp = 0.57735027;
    double eps = 0.0;
    bool equilibrium = false;
    bool static_force = false;
    std::string key(const Dims& d) const {
        return std::to_string(d[0]) + "x" + std::to_string(d[1]) + "x" + std::to_string(d[2]) + " s" + std::to_string(sigma) + " F" + std::to_string(force[0]) + "," + std::to_string(force[1]) + "," + std::to_string(force[2]) +
               " c" + std::to_string(clamp) + " e" + std::to_string(eps) + (equilibrium ? " eq" : "") + (static_force ? " st" : "");
    }
};

inline md::ModelConfig config_of_par(const Dims& d, const Par& p) {
    md::ModelConfig cfg = turbolbm_m54::fs_config(d);
    if (p.equilibrium) cfg.modules.insert(cfg.modules.end() - 1, "boundary.equilibrium");
    if (p.static_force) cfg.modules.insert(cfg.modules.end() - 1, "force.static");
    cfg.params["sigma"] = md::ParamValue{{p.sigma}, false};
    cfg.params["velocity_clamp"] = md::ParamValue{{p.clamp}, false};
    cfg.params["mark_epsilon"] = md::ParamValue{{p.eps}, false};
    cfg.params["body_force"] = md::ParamValue{{p.force[0], p.force[1], p.force[2]}, false};
    return cfg;
}

inline turbolbm_m54::Single& rig(const Dims& d, const Par& p) {
    static std::map<std::string, std::unique_ptr<turbolbm_m54::Single>> cache;
    const std::string k = p.key(d);
    auto it = cache.find(k);
    if (it == cache.end()) it = cache.emplace(k, std::make_unique<turbolbm_m54::Single>(config_of_par(d, p))).first;
    return *it->second;
}

template <class Dr>
void run_pass_impl(Dr& d, std::string_view pass) {
    if constexpr (requires { d.run_pass_for_test(pass); }) d.run_pass_for_test(pass);
    else FAIL("Driver::run_pass_for_test(std::string_view) does not exist: the test-only runner of one pass of");
}
inline void run_pass(sm::Driver& d, std::string_view pass) {
    if (pass == "p0") run_pass_impl(d, "kappa");
    run_pass_impl(d, pass);
}

inline void run_fused(sm::Driver& d) { run_pass_impl(d, "main"); }
inline void step_p0_fused(sm::Driver& d) {
    run_pass(d, "p0");
    run_fused(d);
}

inline std::string oracle_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m5_5_p0.npz"; }

struct Oracle {
    std::string name;
    Dims d{};
    std::vector<std::uint8_t> phase;
    std::vector<float> phi, mass, mex, rho, u, v_pre, v_post, v_post_noclamp, kappa;
    std::vector<double> m_post;
    Par par;
    std::size_t N() const { return cells_of(d); }
};

inline Oracle load_oracle(const std::string& name) {
    static const turbolbm::test::Npz z(oracle_path());
    const auto get = [&](const char* s) -> const turbolbm::test::NpyArray& { return z.at(name + "_" + s); };
    Oracle o;
    o.name = name;
    const auto dims = get("dims").as<std::int32_t>();
    o.d = {static_cast<std::uint32_t>(dims[0]), static_cast<std::uint32_t>(dims[1]), static_cast<std::uint32_t>(dims[2])};
    o.phase = get("phase").as<std::uint8_t>();
    o.phi = get("phi").as<float>();
    o.mass = get("mass").as<float>();
    o.mex = get("mex").as<float>();
    o.rho = get("rho").as<float>();
    o.u = get("u").as<float>();
    o.v_pre = get("v_pre").as<float>();
    o.v_post = get("v_post").as<float>();
    o.kappa = get("kappa").as<float>();
    for (const std::int64_t b : get("m_post_bits").as<std::int64_t>()) o.m_post.push_back(std::bit_cast<double>(b));
    if (z.has(name + "_v_post_noclamp")) o.v_post_noclamp = get("v_post_noclamp").as<float>();
    const auto par = get("par").as<float>();
    o.par.sigma = par[0];
    o.par.force = {par[1], par[2], par[3]};
    o.par.clamp = par[4];
    REQUIRE(o.phase.size() == o.N());
    REQUIRE(o.v_pre.size() == 19 * o.N());
    return o;
}

inline turbolbm_m54::Case case_of(const Oracle& o) {
    turbolbm_m54::Case c;
    c.dims = o.d;
    c.kind.assign(o.N(), FsKind::managed);
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PW) c.kind[n] = FsKind::wall;
    c.phi_in = o.phi;
    c.rho = o.rho;
    c.u = o.u;
    return c;
}

struct Words {
    const md::ModelRegistry& reg;
    std::size_t w;
    explicit Words(const md::ModelRegistry& r) : reg(r), w(md::elem_bytes(r.celltypes.elem())) {}
    const md::BitGroup& grp(const char* g) const {
        const md::BitGroup* b = reg.celltypes.find(g);
        REQUIRE(b != nullptr);
        return *b;
    }
    std::uint32_t get(const std::vector<std::byte>& words, std::size_t n) const { return turbolbm_m54::word_at(words, w, n); }
    void set(std::vector<std::byte>& words, std::size_t n, std::uint32_t v) const { std::memcpy(&words[n * w], &v, w); }
    std::uint32_t value(const std::vector<std::byte>& words, std::size_t n, const char* g) const {
        const md::BitGroup& b = grp(g);
        return (get(words, n) & b.mask()) >> b.offset;
    }
    void put(std::vector<std::byte>& words, std::size_t n, const char* g, const char* name) const {
        const md::BitGroup& b = grp(g);
        set(words, n, (get(words, n) & ~b.mask()) | b.code(name));
    }
};

inline void start_from(turbolbm_m54::Single& s, const Oracle& o, bool inject_view = true) {
    s.load(case_of(o));
    s.drv.setup();
    const Words W(s.built.registry);
    const std::vector<std::byte> words = s.drv.read_field("celltype");
    std::size_t bad = 0;
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] != PW && W.value(words, n, "phase") != o.phase[n]) ++bad;
    REQUIRE_MESSAGE(bad == 0, bad << " cells have another phase after setup() than the oracle state (the oracle states are valid states of the module: no repair, no snapping)");
    s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(o.phi));
    s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(o.mass));
    s.drv.write_field("excess_mass", turbolbm_m54::bytes_of_f32(o.mex));
    if (inject_view) {
        s.drv.write_incoming("f", o.v_pre);
        const std::vector<float> back = s.drv.incoming("f");
        REQUIRE(back.size() == 19 * o.N());
        std::size_t diff = 0;
        for (std::size_t n = 0; n < o.N(); ++n)
            if (o.phase[n] == PF || o.phase[n] == PI)
                for (std::size_t k = 0; k < 19; ++k) diff += std::memcmp(&back[k * o.N() + n], &o.v_pre[k * o.N() + n], 4) != 0 ? 1u : 0u;
        REQUIRE_MESSAGE(diff == 0, diff << " incoming values differ from the injected view (rig precondition: write_incoming then incoming round trip at the updated cells)");
    }
}

inline std::size_t nb(const Dims& d, std::size_t n, int k) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const auto c = coords_of(d, n);
    return index_of(d, static_cast<std::uint32_t>(static_cast<int>(c[0]) + lat.c[static_cast<std::size_t>(k)][0]), static_cast<std::uint32_t>(static_cast<int>(c[1]) + lat.c[static_cast<std::size_t>(k)][1]),
                    static_cast<std::uint32_t>(static_cast<int>(c[2]) + lat.c[static_cast<std::size_t>(k)][2]));
}

inline bool updated(const std::vector<std::uint8_t>& phase, std::size_t n) { return phase[n] == PF || phase[n] == PI; }

inline float rho_of_in(const std::vector<float>& in, std::size_t N, std::size_t n) {
    float s = in[n];
    for (std::size_t k = 1; k < 19; ++k) s = s + in[k * N + n];
    return s + 1.0f;
}
inline double full_mass_after_p0(std::uint8_t phase, float m_device, const std::vector<float>& in, std::size_t N, std::size_t n) {
    return phase == PF ? static_cast<double>(m_device) + static_cast<double>(rho_of_in(in, N, n)) : static_cast<double>(m_device);
}

class ExactSum {
public:
    void add(double x) {
        std::size_t i = 0;
        const std::size_t n = p_.size();
        for (std::size_t j = 0; j < n; ++j) {
            double y = p_[j];
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            const double hi = x + y;
            const double lo = y - (hi - x);
            if (lo != 0.0) p_[i++] = lo;
            x = hi;
        }
        p_.resize(i);
        p_.push_back(x);
    }
    bool is_zero() const {
        for (const double v : p_)
            if (v != 0.0) return false;
        return true;
    }
    double value() const {
        double s = 0.0;
        for (const double v : p_) s += v;
        return s;
    }

private:
    std::vector<double> p_;
};

struct Views {
    std::vector<float> in, out;
};

inline Views read_views(sm::Driver& drv) { return {drv.incoming("f"), drv.outgoing("f")}; }

inline float weight(const Oracle& o, std::size_t x, std::size_t y, bool one_sided = false) {
    if (o.phase[y] == PW || o.phase[y] == PG) return 0.0f;
    if (o.phase[x] == PF || o.phase[y] == PF) return 1.0f;
    return one_sided ? o.phi[x] : 0.5f * (o.phi[x] + o.phi[y]);
}

inline float link_term(const Oracle& o, const Views& v, std::size_t x, int k, bool one_sided = false) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t y = nb(o.d, x, k), N = o.N();
    const float a = weight(o, x, y, one_sided);
    if (a == 0.0f) return 0.0f;
    return a * (v.in[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * N + x] - v.out[static_cast<std::size_t>(k) * N + x]);
}

inline double tol_ulps(double n, double scale) { return n * kEps32 * std::max(scale, 1e-30); }

inline double host_recon(const Oracle& o, const Views& v, std::size_t x, int k, double sigma, const std::array<double, 3>& F, double clamp, double kappa) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = o.N();
    double rho = 1.0;
    std::array<double, 3> mom{0, 0, 0};
    for (int j = 0; j < lat.q; ++j) {
        const double f = v.out[static_cast<std::size_t>(j) * N + x];
        rho += f;
        for (std::size_t a = 0; a < 3; ++a) mom[a] += f * lat.c[static_cast<std::size_t>(j)][a];
    }
    std::array<double, 3> u{};
    for (std::size_t a = 0; a < 3; ++a) u[a] = std::clamp(mom[a] / rho + F[a] / (2.0 * rho), -clamp, clamp);
    const double rg = 1.0 - 6.0 * sigma * kappa;
    const auto eq = [&](int j) {
        const auto& c = lat.c[static_cast<std::size_t>(j)];
        const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
        const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        return lat.w[static_cast<std::size_t>(j)] * (rg * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - 1.0);
    };
    return eq(k) + eq(lat.opp[static_cast<std::size_t>(k)]) - static_cast<double>(v.out[static_cast<std::size_t>(k) * N + x]);
}

inline double host_feq_sh(int j, double rho, const std::array<double, 3>& u) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const auto& c = lat.c[static_cast<std::size_t>(j)];
    const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    return lat.w[static_cast<std::size_t>(j)] * (rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - 1.0);
}

inline std::array<double, 19> host_loaded(const Oracle& o, const Views& v, std::size_t x, double sigma, const std::array<double, 3>& F, double clamp, double kappa) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = o.N();
    std::array<double, 19> f{};
    for (std::size_t j = 0; j < 19; ++j) f[j] = static_cast<double>(v.in[j * N + x]);
    if (o.phase[x] == PI)
        for (int k = 1; k < 19; ++k)
            if (o.phase[nb(o.d, x, k)] == PG) f[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)])] = host_recon(o, v, x, k, sigma, F, clamp, kappa);
    return f;
}

struct HostMoments {
    double rho = 1.0;
    std::array<double, 3> u{0.0, 0.0, 0.0};
};
inline HostMoments host_moments(const std::array<double, 19>& f, const std::array<double, 3>& F, double clamp) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    HostMoments m;
    std::array<double, 3> mom{0.0, 0.0, 0.0};
    for (std::size_t j = 0; j < 19; ++j) {
        m.rho += f[j];
        for (std::size_t a = 0; a < 3; ++a) mom[a] += f[j] * lat.c[j][a];
    }
    for (std::size_t a = 0; a < 3; ++a) m.u[a] = std::clamp(mom[a] / m.rho + F[a] / (2.0 * m.rho), -clamp, clamp);
    return m;
}

inline std::filesystem::path results_dir() { return turbolbm_m08::output_dir("m5_5"); }

inline void record_measure(const char* id, const char* kind, double value) {
    const std::filesystem::path p = results_dir() / "m5_5_pop_bounds.csv";
    const bool fresh = !std::filesystem::exists(p);
    std::ofstream out(p, std::ios::app);
    if (fresh) out << "case,kind,value\n";
    out << id << ',' << kind << ',' << value << '\n';
}

}
