#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "api_cases.hpp"
#include "api_rig.hpp"
#include "model/free_surface/plic.hpp"

namespace turbolbm_m59 {

namespace ol = turbolbm;
using turbolbm_api::bits;
using turbolbm_api::bytes;
using turbolbm_api::catch_error;
using turbolbm_api::floats;
using turbolbm_api::has;
using turbolbm_api::lin;
using turbolbm_api::out_dir;
using Shape = std::array<std::uint32_t, 3>;
namespace fs = std::filesystem;

struct Mass {
    std::uint64_t n_f = 0, n_i = 0, n_g = 0, n_inv5 = 0;
    double mass = 0.0, fluid_mass = 0.0;
};
struct Curv {
    double abs_dev = 0.0, sum = 0.0;
    std::uint64_t count = 0;
};

template <class O>
void set_free_surface(O& o, double sigma, bool curvature) {
    if constexpr (requires { o.free_surface.emplace(); o.free_surface->sigma = sigma; o.free_surface->curvature = curvature; o.free_surface->mark_epsilon; o.free_surface->velocity_clamp; }) {
        auto& f = o.free_surface.emplace();
        f.sigma = sigma;
        f.curvature = curvature;
    } else FAIL("assumed interface (I1) missing: turbolbm::Options::free_surface (std::optional<turbolbm::FreeSurface> with sigma, mark_epsilon, velocity_clamp, curvature)");
}
template <class S>
void fill_shape(S& s, const ol::ShapeSpec& sh) {
    if constexpr (requires { s.fill(sh); }) s.fill(sh);
    else FAIL("assumed interface (I2) missing: turbolbm::Simulation::fill(const ShapeSpec&)");
}
template <class S>
Mass mass_of(S& s) {
    Mass m;
    if constexpr (requires { s.mass_total().mass; s.mass_total().fluid_mass; s.mass_total().n_f; s.mass_total().n_i; s.mass_total().n_g; s.mass_total().n_inv5; }) {
        const auto r = s.mass_total();
        m.n_f = r.n_f, m.n_i = r.n_i, m.n_g = r.n_g, m.n_inv5 = r.n_inv5, m.mass = r.mass, m.fluid_mass = r.fluid_mass;
    } else FAIL("assumed interface (I3) missing: turbolbm::Simulation::mass_total() returning {n_f, n_i, n_g, n_inv5, mass, fluid_mass}");
    return m;
}
template <class S>
Curv curv_of(S& s, double kappa_t) {
    Curv c;
    if constexpr (requires { s.curvature_sums(kappa_t).abs_dev; s.curvature_sums(kappa_t).sum; s.curvature_sums(kappa_t).count; }) {
        const auto r = s.curvature_sums(kappa_t);
        c.abs_dev = r.abs_dev, c.sum = r.sum, c.count = r.count;
    } else FAIL("assumed interface (I4) missing: turbolbm::Simulation::curvature_sums(double) returning {abs_dev, sum, count}");
    return c;
}

struct World {
    Shape shape{16, 12, 12};
    Shape blocks{1, 1, 1};
    bool gravity = true;
    std::array<double, 3> force{0.0, 0.0, -1.0e-4};
    double sigma = 0.01;
    bool curvature = false;
    std::array<double, 3> centre{7.5, 5.5, 5.0};
    double radius = 3.5;
    std::string lattice = "D3Q19";
    std::string storage = "f32";
    bool declare_fill = true;
    bool declare_faces = true;
    bool all_periodic = false;
};

inline ol::ShapeSpec sphere(const std::array<double, 3>& c, double r) { return turbolbm_api::sphere(c, r); }

inline ol::Options options_of(const World& w) {
    ol::Options o = turbolbm_api::opts(w.shape, w.lattice, 0.1);
    o.storage = w.storage;
    o.blocks = w.blocks;
    set_free_surface(o, w.sigma, w.curvature);
    return o;
}

inline void declare(ol::Simulation& s, const World& w) {
    if (w.declare_faces) {
        for (const char* f : {"x-", "x+", "y-", "y+"}) s.boundary(f, turbolbm_api::fc_periodic());
        for (const char* f : {"z-", "z+"}) s.boundary(f, w.all_periodic ? turbolbm_api::fc_periodic() : turbolbm_api::fc_wall());
    }
    if (w.gravity) s.add_body_force(w.force);
    if (w.declare_fill) fill_shape(s, sphere(w.centre, w.radius));
}

inline ol::Simulation make(const World& w) {
    ol::Simulation s(options_of(w));
    declare(s, w);
    return s;
}

inline double sphere_phi(const std::array<double, 3>& c, double R, double x, double y, double z) {
    const double dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (r < 1e-12) return 1.0;
    const std::array<double, 3> n{dx / r, dy / r, dz / r};
    const double d0 = R - r;
    if (d0 >= 1.5) return 1.0;
    if (d0 <= -1.5) return 0.0;
    return turbolbm::model::fs::plic_volume(d0, n);
}

struct Snap {
    std::vector<std::byte> fill, mass, excess, phase;
    std::uint64_t t = 0;
};
inline Snap snap(ol::Simulation& s) {
    Snap k;
    k.t = s.time();
    k.fill = s.field_host("fill_level").bytes;
    k.mass = s.field_host("mass").bytes;
    k.excess = s.field_host("excess_mass").bytes;
    return k;
}
inline std::vector<std::uint8_t> phase_of(ol::Simulation& s) {
    ol::FieldArray a;
    try {
        a = s.field_host("phase");
    } catch (const std::exception& e) {
        FAIL("assumed interface (I6) missing: field_host(\"phase\") (" << e.what() << ")");
    }
    std::vector<std::uint8_t> p(a.bytes.size());
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = static_cast<std::uint8_t>(a.bytes[i]);
    return p;
}
inline bool same(const Snap& a, const Snap& b) { return turbolbm_api::same_bytes(a.fill, b.fill) && turbolbm_api::same_bytes(a.mass, b.mass) && turbolbm_api::same_bytes(a.excess, b.excess); }
inline double max_abs(const std::vector<std::byte>& b) {
    double m = 0.0;
    for (float v : floats(b)) m = std::fmax(m, std::fabs(v));
    return m;
}
inline std::uint64_t popcount_cells(const std::vector<std::uint8_t>& p, std::uint8_t code) {
    std::uint64_t n = 0;
    for (auto v : p) n += v == code;
    return n;
}

inline bool inv1_holds(const std::vector<std::uint8_t>& phase, const Shape& s, std::string* first_bad = nullptr) {
    const int F = 1, G = 3;
    for (int k = 0; k < static_cast<int>(s[2]); ++k)
        for (int j = 0; j < static_cast<int>(s[1]); ++j)
            for (int i = 0; i < static_cast<int>(s[0]); ++i) {
                if (phase[lin(s, i, j, k)] != F) continue;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int a = std::abs(dx) + std::abs(dy) + std::abs(dz);
                            if (a == 0 || a == 3) continue;
                            const int kk = k + dz;
                            if (kk < 0 || kk >= static_cast<int>(s[2])) continue;
                            const int ii = (i + dx + static_cast<int>(s[0])) % static_cast<int>(s[0]), jj = (j + dy + static_cast<int>(s[1])) % static_cast<int>(s[1]);
                            if (phase[lin(s, ii, jj, kk)] == G) {
                                if (first_bad) *first_bad = "(" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")";
                                return false;
                            }
                        }
            }
    return true;
}

}
