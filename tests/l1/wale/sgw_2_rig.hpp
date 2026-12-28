#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "model/subgrid_wale/wale_ref.hpp"
#include "../../common/test_devices.hpp"
#include "obc_2_rig.hpp"

namespace turbolbm_sgw2 {

namespace ol = turbolbm;
namespace md = turbolbm::model;
namespace wl = turbolbm::model::wale;
namespace fs = std::filesystem;
using turbolbm_obc2::bits;
using turbolbm_obc2::Csv;
using turbolbm_obc2::Field;
using turbolbm_obc2::NpzArray;
using turbolbm_obc2::out_dir;
using turbolbm_obc2::Raw;
using turbolbm_obc2::read_field;
using turbolbm_obc2::read_raw;
using turbolbm_obc2::write_npz;

using Faces = std::vector<std::pair<std::string, ol::FaceCondition>>;

inline ol::FaceCondition cond(const char* kind, std::array<double, 3> velocity = {0, 0, 0}, double density = 1.0) { return turbolbm_obc2::cond(kind, velocity, density); }

struct Setup {
    std::array<std::uint32_t, 3> shape{16, 12, 4};
    std::string lattice = "D3Q19";
    std::string storage = "f32";
    std::string collision = "SRT";
    double magic = 3.0 / 16.0;
    double tau0 = 0.6;
    std::optional<double> wale = 0.5;
    double smag = 0.0;
    Faces faces;
    std::string rho, u;
    std::map<std::string, double> constants;
    std::optional<std::array<double, 3>> body_force;
    std::string streaming;
    std::function<void(ol::Simulation&)> extra;
};

inline ol::Options options_of(const Setup& s) {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = s.shape;
    o.lattice = s.lattice;
    o.collision.kind = s.collision;
    if (s.collision == "TRT") o.collision.magic = s.magic;
    o.collision.viscosity = (s.tau0 - 0.5) / 3.0;
    o.storage = s.storage;
    o.devices = turbolbm_test::test_devices();
    o.streaming = s.streaming;
    return o;
}

inline void declare(ol::Simulation& sim, const Setup& s) {
    if (s.body_force) sim.add_body_force(*s.body_force);
    if (s.wale) sim.add_subgrid("wale", *s.wale);
    if (s.smag > 0.0) sim.add_subgrid("smagorinsky", s.smag);
    for (const auto& f : s.faces) sim.boundary(f.first, f.second);
    if (s.extra) s.extra(sim);
    if (!s.rho.empty()) sim.init("rho", s.rho, s.constants);
    if (!s.u.empty()) sim.init("u", s.u, s.constants);
}

inline ol::Simulation make(const Setup& s) {
    ol::Simulation sim(options_of(s));
    declare(sim, s);
    return sim;
}

inline std::vector<float> read_nu(ol::Simulation& sim) { return read_field(sim, "wale_nu_t").v; }

inline std::vector<std::byte> field_bytes(ol::Simulation& sim, const std::string& name) { return sim.field_host(name).bytes; }

inline std::size_t differing_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
inline std::size_t differing_floats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += bits(a[i]) != bits(b[i]) ? 1u : 0u;
    return d;
}

enum class K : std::uint8_t { fluid, wall, moving_wall, equilibrium, pressure, other };

struct Cells {
    std::array<std::uint32_t, 3> shape{};
    std::vector<K> kind;
    std::size_t index(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return i + static_cast<std::size_t>(shape[0]) * (j + static_cast<std::size_t>(shape[1]) * k); }
    std::size_t count(K c) const { return static_cast<std::size_t>(std::count(kind.begin(), kind.end(), c)); }
};

inline Cells read_cells(ol::Simulation& sim) {
    Cells c;
    const ol::FieldArray ct = sim.field_host("celltype");
    c.shape = ct.shape;
    const turbolbm::model::CelltypeLayout& lay = ol::SimulationTestAccess::impl(sim).engine->celltypes();
    std::size_t eb = 4;
    if (lay.elem() == turbolbm::model::Elem::u8) eb = 1;
    else if (lay.elem() == turbolbm::model::Elem::u16) eb = 2;
    const std::size_t n = static_cast<std::size_t>(ct.shape[0]) * ct.shape[1] * ct.shape[2];
    REQUIRE(ct.bytes.size() == n * eb);
    const turbolbm::model::BitGroup* g = lay.find("kind");
    REQUIRE(g != nullptr);
    const std::uint32_t mask = g->mask();
    const std::uint32_t code[5] = {g->code("fluid"), g->code("wall"), g->code("moving_wall"), g->code("equilibrium"), g->code("pressure")};
    c.kind.assign(n, K::other);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t w = 0;
        std::memcpy(&w, ct.bytes.data() + i * eb, eb);
        const std::uint32_t k = w & mask;
        for (int q = 0; q < 5; ++q)
            if (k == code[q]) c.kind[i] = static_cast<K>(q);
    }
    return c;
}

enum class Variant : std::uint8_t {
    standard,
    wall_at_one,
    trace_2d,
};

inline bool is_node(K k) { return k == K::fluid || k == K::equilibrium; }

struct Gradient {
    const Field& u;
    const Cells& ct;
    std::array<bool, 3> periodic;
    int dim;
    Variant variant = Variant::standard;

    wl::Side side(std::array<int, 3> c, int a, int s, int comp) const {
        wl::Side r;
        const auto position = [&](int steps, std::array<int, 3>& p) -> bool {
            p = c;
            p[static_cast<std::size_t>(a)] += steps;
            const int n = static_cast<int>(ct.shape[static_cast<std::size_t>(a)]);
            if (p[static_cast<std::size_t>(a)] < 0 || p[static_cast<std::size_t>(a)] >= n) {
                if (!periodic[static_cast<std::size_t>(a)]) return false;
                p[static_cast<std::size_t>(a)] = ((p[static_cast<std::size_t>(a)] % n) + n) % n;
            }
            return true;
        };
        const auto value = [&](const std::array<int, 3>& p) { return static_cast<double>(u(static_cast<std::uint32_t>(comp), static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2]))); };
        std::array<int, 3> p;
        if (!position(s, p)) {
            r.kind = wl::Nb::absent;
            return r;
        }
        const K k = ct.kind[ct.index(static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2]))];
        if (is_node(k)) {
            r.kind = wl::Nb::node;
            r.v1 = value(p);
            std::array<int, 3> p2;
            if (position(2 * s, p2) && is_node(ct.kind[ct.index(static_cast<std::uint32_t>(p2[0]), static_cast<std::uint32_t>(p2[1]), static_cast<std::uint32_t>(p2[2]))])) {
                r.far_node = true;
                r.v2 = value(p2);
            }
        } else if (k == K::wall || k == K::moving_wall) {
            const double w = k == K::wall ? 0.0 : value(p);
            if (variant == Variant::wall_at_one) {
                r.kind = wl::Nb::node;
                r.v1 = w;
            } else {
                r.kind = wl::Nb::wall;
                r.v1 = w;
            }
        } else {
            r.kind = wl::Nb::absent;
        }
        return r;
    }

    void at(std::uint32_t i, std::uint32_t j, std::uint32_t k, double g[3][3]) const {
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q) g[r][q] = 0.0;
        const std::array<int, 3> c{static_cast<int>(i), static_cast<int>(j), static_cast<int>(k)};
        for (int a = 0; a < dim; ++a)
            for (int comp = 0; comp < dim; ++comp) {
                const double q0 = static_cast<double>(u(static_cast<std::uint32_t>(comp), i, j, k));
                g[comp][a] = wl::ddx(side(c, a, -1, comp), q0, side(c, a, +1, comp));
            }
    }
};

inline double op_trace_2d(const double g[3][3]) {
    double g2[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) g2[i][j] += g[i][k] * g[k][j];
    const double t = g2[0][0] + g2[1][1];
    double a = 0.0, b = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double s = 0.5 * (g[i][j] + g[j][i]);
            double sd = 0.5 * (g2[i][j] + g2[j][i]);
            if (i == j && i < 2) sd -= 0.5 * t;
            a += s * s;
            b += sd * sd;
        }
    if (a == 0.0 && b == 0.0) return 0.0;
    return std::pow(b, 1.5) / (std::pow(a, 2.5) + std::pow(b, 1.25));
}

inline std::vector<double> host_nu(const Field& u, const Cells& ct, std::array<bool, 3> periodic, int dim, double cw, Variant variant = Variant::standard) {
    Gradient grad{u, ct, periodic, dim, variant};
    std::vector<double> nu(ct.kind.size(), 0.0);
    for (std::uint32_t k = 0; k < ct.shape[2]; ++k)
        for (std::uint32_t j = 0; j < ct.shape[1]; ++j)
            for (std::uint32_t i = 0; i < ct.shape[0]; ++i) {
                if (ct.kind[ct.index(i, j, k)] != K::fluid) continue;
                double g[3][3];
                grad.at(i, j, k, g);
                if (variant == Variant::trace_2d) {
                    nu[ct.index(i, j, k)] = cw * cw * op_trace_2d(g);
                } else {
                    float gf[3][3];
                    for (int r = 0; r < 3; ++r)
                        for (int q = 0; q < 3; ++q) gf[r][q] = static_cast<float>(g[r][q]);
                    nu[ct.index(i, j, k)] = cw * cw * static_cast<double>(wl::op_device(gf));
                }
            }
    return nu;
}

inline std::array<bool, 3> periodic_of(const Faces& faces) {
    std::array<bool, 3> p{true, true, true};
    for (const auto& f : faces) {
        if (f.second.kind == "Periodic") continue;
        for (int a = 0; a < 3; ++a)
            if (f.first == turbolbm_obc2::kFaceName[2 * a] || f.first == turbolbm_obc2::kFaceName[2 * a + 1]) p[static_cast<std::size_t>(a)] = false;
    }
    return p;
}

struct Compare {
    double max_host = 0.0, max_abs_diff = 0.0;
    std::size_t cells = 0, outside = 0;
    double worst_layer_diff = 0.0;
};

inline Compare compare_nu(const std::vector<float>& dev, const std::vector<double>& host, const Cells& ct, double rel_tol = 1e-5, double abs_tol = 1e-12) {
    Compare c;
    for (std::size_t n = 0; n < host.size(); ++n)
        if (ct.kind[n] == K::fluid) c.max_host = std::max(c.max_host, host[n]);
    for (std::size_t n = 0; n < host.size(); ++n) {
        if (ct.kind[n] != K::fluid) continue;
        ++c.cells;
        const double d = std::fabs(static_cast<double>(dev[n]) - host[n]);
        c.max_abs_diff = std::max(c.max_abs_diff, d);
        if (!(d <= rel_tol * c.max_host + abs_tol)) ++c.outside;
    }
    return c;
}

inline std::vector<std::string> lines_of(const std::string& d) {
    std::vector<std::string> v;
    std::string cur;
    for (const char ch : d) {
        if (ch == '\n') {
            v.push_back(cur);
            cur.clear();
        } else if (ch != '\r') {
            cur += ch;
        }
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
inline bool txt_has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

inline std::vector<std::string> section(const std::vector<std::string>& lines, const std::string& header) {
    std::vector<std::string> out;
    bool in = false;
    for (const std::string& l : lines) {
        const bool indented = !l.empty() && l[0] == ' ';
        if (!indented) in = l.rfind(header, 0) == 0;
        else if (in) out.push_back(l);
    }
    return out;
}

inline std::string sequence_text(const std::string& describe_text) {
    const std::size_t a = describe_text.find("finalisation:");
    const std::size_t b = describe_text.find("consumers:");
    if (a == std::string::npos || b == std::string::npos || b < a) return {};
    return describe_text.substr(a, b - a);
}

inline std::uint64_t fnv1a64(const std::string& s) { return turbolbm_m17b::fnv1a64(s); }

inline std::string program_text(ol::Simulation& sim) {
    static const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    const md::ModelConfig cfg = ol::SimulationTestAccess::impl(sim).build_config();
    return md::assemble(reg, cfg).text;
}

inline std::string pass_line(const std::string& describe_text, const std::string& pass) {
    for (const std::string& l : lines_of(describe_text))
        if (txt_has(l, "pass " + pass + ":")) return l;
    return "";
}

inline const char* const kBoxU =
    "0.02*(sin(2*pi*x/32)*cos(2*pi*y/24) + 0.3*cos(2*pi*z/16)), -0.02*cos(2*pi*x/32)*sin(2*pi*y/24), 0.01*sin(2*pi*x/32)*sin(2*pi*z/16)";
inline const char* const kBox2dU = "0.02*sin(2*pi*x/32)*cos(2*pi*y/24), -0.02*cos(2*pi*x/32)*sin(2*pi*y/24)";

inline Setup box_of_test_2(const char* storage = "f32") {
    Setup s;
    s.shape = {32, 24, 16};
    s.storage = storage;
    s.tau0 = 0.6;
    s.faces = {{"y-", cond("Wall")}, {"y+", cond("MovingWall", {0.02, 0.0, 0.0})}, {"z-", cond("EquilibriumBoundary", {0.01, 0.0, 0.0}, 1.0)}, {"z+", cond("PressureOutlet")}};
    s.rho = "1";
    s.u = kBoxU;
    return s;
}

inline std::string fmt(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

}
