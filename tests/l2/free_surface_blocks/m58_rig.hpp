#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "base/exact_sum.hpp"
#include "free_surface_conversion/m56_rig.hpp"
#include "free_surface_moments/m57_rig.hpp"

namespace turbolbm_m58 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
using Per = std::array<bool, 3>;
using turbolbm_m54::Case;
using turbolbm_m54::Cuts;
using turbolbm_m54::Single;
using turbolbm_m55::Dims;
using turbolbm_m55::Par;
using turbolbm_m55::Words;
using turbolbm_m57::Store;
using turbolbm_m55::PF;
using turbolbm_m55::PG;
using turbolbm_m55::PI;
using turbolbm_m55::PW;

constexpr std::uint8_t kPhaseF = 1, kPhaseI = 2, kPhaseG = 3;

struct Part {
    std::string name;
    Cuts cuts;
    std::size_t blocks() const { return (cuts.x.size() + 1) * (cuts.y.size() + 1) * (cuts.z.size() + 1); }
};
inline Part part_one() { return {"1 block", Cuts{{}, {}, {}}}; }
inline Part part_two() { return {"2 blocks (x)", Cuts{{8}, {}, {}}}; }
inline Part part_four() { return {"2 x 2 blocks (x, y)", Cuts{{8}, {6}, {}}}; }
inline Part part_eight() { return {"2 x 2 x 2 blocks", Cuts{{8}, {6}, {5}}}; }
inline std::vector<Part> split_parts() { return {part_two(), part_four(), part_eight()}; }

struct CaseTune {
    int pool_top = 3;
    double drop_r = 2.0;
    std::array<double, 3> drop_c{8.5, 6.5, 7.0};
    double u_amp = 0.03;
    std::vector<std::array<double, 3>> extra_drops;
    Per periodic{false, false, false};
};

inline Case dynamic_case(const CaseTune& t = {}) {
    Case c;
    c.dims = {14, 12, 10};
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind = turbolbm::test::m54::closed_box_kind(d);
    const Per& per = t.periodic;
    const std::array<std::uint32_t, 3> lo{per[0] ? 0u : 1u, per[1] ? 0u : 1u, per[2] ? 0u : 1u}, hi{per[0] ? d[0] : d[0] - 1, per[1] ? d[1] : d[1] - 1, per[2] ? d[2] : d[2] - 1};
    for (std::size_t n = 0; n < N; ++n) {
        const auto p = turbolbm_m54::coords_of(d, n);
        bool wall_face = false;
        for (std::size_t a = 0; a < 3; ++a) wall_face = wall_face || (!per[a] && (p[a] == 0 || p[a] + 1 == d[a]));
        if (!wall_face) c.kind[n] = turbolbm::test::m54::FsKind::managed;
    }
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = lo[2]; z < hi[2]; ++z)
        for (std::uint32_t y = lo[1]; y < hi[1]; ++y)
            for (std::uint32_t x = lo[0]; x < hi[0]; ++x) {
                const std::size_t n = turbolbm_m54::index_of(d, x, y, z);
                float v = 0.0f;
                if (static_cast<int>(z) <= t.pool_top) v = 1.0f;
                if (static_cast<int>(z) == t.pool_top + 1) v = 0.5f;
                const double bx = x - 4.0, by = y - 6.0, bz = z - 2.0;
                if (bx * bx + by * by + bz * bz < 1.5 * 1.5) v = 0.0f;
                const auto wrap = [&](double dx, std::size_t a) {
                    if (per[a]) {
                        const double e = static_cast<double>(d[a]);
                        if (dx > 0.5 * e) dx -= e;
                        if (dx < -0.5 * e) dx += e;
                    }
                    return dx;
                };
                double drop = 0.0;
                for (std::size_t k = 0; k < 1 + t.extra_drops.size(); ++k) {
                    const std::array<double, 3>& cc = k == 0 ? t.drop_c : t.extra_drops[k - 1];
                    const double ddx = wrap(x - cc[0], 0), ddy = wrap(y - cc[1], 1), ddz = wrap(z - cc[2], 2);
                    const double r = std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
                    drop = std::fmax(drop, std::fmin(std::fmax(0.5 - (r - t.drop_r), 0.0), 1.0));
                }
                if (drop > 0.0 && v == 0.0f) v = static_cast<float>(drop);
                c.phi_in[n] = v;
                c.rho[n] = static_cast<float>(1.0 + 0.01 * std::sin(0.7 * x + 0.3 * y + 0.5 * z));
                c.u[0 * N + n] = static_cast<float>(t.u_amp * std::sin(0.4 * x + 0.9 * y));
                c.u[1 * N + n] = static_cast<float>(0.7 * t.u_amp * std::cos(0.5 * y + 0.7 * z));
                c.u[2 * N + n] = static_cast<float>(0.8 * t.u_amp * std::sin(0.3 * x + 0.6 * z + 1.0));
            }
    for (std::uint32_t z = 1; z <= static_cast<std::uint32_t>(t.pool_top + 2); ++z)
        for (std::uint32_t y = 4; y <= 7; ++y)
            for (std::uint32_t x = 7; x <= 8; ++x) {
                const std::size_t n = turbolbm_m54::index_of(d, x, y, z);
                c.kind[n] = turbolbm::test::m54::FsKind::wall;
                c.phi_in[n] = 0.0f;
            }
    return c;
}

inline Par dynamic_par() {
    Par p;
    p.sigma = 0.05;
    p.force = {3e-4, -2e-4, -1.5e-3};
    return p;
}

inline Case gas_block_case() {
    Case c;
    c.dims = {16, 12, 10};
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind = turbolbm::test::m54::closed_box_kind(d);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 1; z + 1 < d[2]; ++z)
        for (std::uint32_t y = 1; y + 1 < d[1]; ++y)
            for (std::uint32_t x = 1; x + 1 < d[0]; ++x) {
                const std::size_t n = turbolbm_m54::index_of(d, x, y, z);
                float v = 0.0f;
                if (x >= 8 && z <= 4) v = 1.0f;
                if (x >= 8 && z == 5) v = 0.5f;
                if (x == 8 && z <= 4) v = 0.5f;
                c.phi_in[n] = v;
                c.rho[n] = static_cast<float>(1.0 + 0.01 * std::sin(0.5 * x + 0.3 * y + 0.4 * z));
                c.u[0 * N + n] = static_cast<float>(0.02 * std::sin(0.4 * y + 0.5 * z));
                c.u[2 * N + n] = static_cast<float>(0.015 * std::cos(0.6 * x + 0.3 * y));
            }
    return c;
}

struct World {
    std::string name;
    Case c;
    Par par;
    Per per{false, false, false};
    std::uint64_t steps = 60, stride = 1;
    std::vector<Part> parts;
    std::string key() const { return name; }
};

inline Case drop_case(const Dims& dims, const std::array<double, 3>& centre, double radius, const std::array<double, 3>& vel, bool wall_z) {
    Case c;
    c.dims = dims;
    const std::size_t N = c.N();
    c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < dims[2]; ++z)
        for (std::uint32_t y = 0; y < dims[1]; ++y)
            for (std::uint32_t x = 0; x < dims[0]; ++x) {
                const std::size_t n = turbolbm_m54::index_of(dims, x, y, z);
                if (wall_z && (z == 0 || z + 1 == dims[2])) {
                    c.kind[n] = turbolbm::test::m54::FsKind::wall;
                    continue;
                }
                const double r = std::sqrt((x - centre[0]) * (x - centre[0]) + (y - centre[1]) * (y - centre[1]) + (z - centre[2]) * (z - centre[2]));
                const double v = std::fmin(std::fmax(0.5 - (r - radius), 0.0), 1.0);
                c.phi_in[n] = static_cast<float>(v);
                if (v > 0.0) {
                    c.u[0 * N + n] = static_cast<float>(vel[0]);
                    c.u[1 * N + n] = static_cast<float>(vel[1]);
                    c.u[2 * N + n] = static_cast<float>(vel[2]);
                }
            }
    return c;
}

inline World world_px() {
    CaseTune t;
    t.periodic = {true, false, false};
    t.drop_c = {13.5, 6.5, 7.0};
    t.extra_drops = {{8.5, 6.5, 7.0}};
    return {"px 14x12x10", dynamic_case(t), dynamic_par(), {true, false, false}, 60, 1, split_parts()};
}
inline World world_pxy() {
    CaseTune t;
    t.periodic = {true, true, false};
    t.drop_c = {13.5, 11.5, 7.0};
    t.extra_drops = {{8.5, 6.5, 7.0}};
    return {"pxy 14x12x10", dynamic_case(t), dynamic_par(), {true, true, false}, 60, 1, split_parts()};
}
inline World world_a() {
    Par p;
    p.sigma = 0.01;
    return {"11.9 (a) 32^3 periodic", drop_case({32, 32, 32}, {15.5, 15.5, 15.5}, 10.0, {0.05, 0.03, 0.02}, false), p, {true, true, true}, 200, 10,
            {{"2 blocks (x 13 + 19)", Cuts{{13}, {}, {}}}, {"2 x 2 blocks (y, z)", Cuts{{}, {16}, {16}}}, {"2 x 2 x 2 blocks", Cuts{{13}, {16}, {16}}}}};
}
inline World world_b() {
    Par p;
    p.sigma = 0.01;
    p.force = {0.0, 0.0, -1e-4};
    return {"11.9 (b) 24^3 drop on a wall", drop_case({24, 24, 24}, {13.5, 11.5, 6.5}, 6.0, {0.03, 0.02, 0.0}, true), p, {true, true, false}, 200, 10,
            {{"2 blocks (x 10 + 14)", Cuts{{10}, {}, {}}}, {"2 x 2 blocks (x, y)", Cuts{{10}, {12}, {}}}, {"2 x 2 x 2 blocks", Cuts{{10}, {12}, {12}}}}};
}

inline md::ModelConfig config58(const Dims& d, const Par& p, Store st = Store::f32) { return turbolbm_m57::config57(d, p, st); }

inline std::string cuts_key(const Cuts& c) {
    std::string s = "x";
    for (const auto v : c.x) s += "," + std::to_string(v);
    s += " y";
    for (const auto v : c.y) s += "," + std::to_string(v);
    s += " z";
    for (const auto v : c.z) s += "," + std::to_string(v);
    return s;
}

inline std::unique_ptr<sm::BlockGroup> build_group(const Dims& dims, const Cuts& cuts, const Par& par, Store st, const std::vector<std::string>& drop = {}, const Per& per = Per{false, false, false}) {
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = config58(dims, par, st);
    bc.partition.global = dims;
    bc.partition.cuts = {cuts.x, cuts.y, cuts.z};
    bc.partition.periodic = {per[0], per[1], per[2]};
    bc.partition.halo = 1;
    bc.partition.devices = 1;
    bc.schedule.test_drop = drop;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
}

inline sm::BlockGroup& group(const Dims& dims, const Cuts& cuts, const Par& par, Store st = Store::f32, const std::vector<std::string>& drop = {}, const std::string& instance = "", const Per& per = Per{false, false, false}) {
    static std::map<std::string, std::unique_ptr<sm::BlockGroup>> cache;
    std::string key = instance + (per[0] ? "|px" : "|") + (per[1] ? "py" : "") + (per[2] ? "pz" : "") + "|" + par.key(dims) + " " + turbolbm_m57::store_name(st) + " " + cuts_key(cuts) + " drop";
    for (const std::string& s : drop) key += " " + s;
    auto it = cache.find(key);
    if (it == cache.end()) it = cache.emplace(key, build_group(dims, cuts, par, st, drop, per)).first;
    return *it->second;
}

inline Single& single(const Dims& dims, const Par& par, Store st = Store::f32) { return turbolbm_m57::rig57(dims, par, st); }

inline void load_group(sm::BlockGroup& g, const Case& c) {
    const md::ModelRegistry& reg = g.model(0).registry;
    g.write_field("celltype", turbolbm_m54::kind_words(reg, c.kind));
    g.write_field("rho", turbolbm_m54::bytes_of_f32(c.rho));
    g.write_field("u", turbolbm_m54::bytes_of_f32(c.u));
    g.write_field("fill_level", turbolbm_m54::bytes_of_f32(c.phi_in));
    g.setup();
}
inline void load_single(Single& s, const Case& c) {
    s.load(c);
    s.drv.setup();
}

struct Snap {
    std::uint64_t step = 0;
    std::vector<std::byte> words, phi, mass, mex, rho, u;
    std::vector<float> in, out;
};

template <class T>
Snap take(T& t) {
    Snap s;
    s.step = t.step();
    s.words = t.read_field("celltype");
    s.phi = t.read_field("fill_level");
    s.mass = t.read_field("mass");
    s.mex = t.read_field("excess_mass");
    s.rho = t.read_field("rho");
    s.u = t.read_field("u");
    s.in = t.incoming("f");
    s.out = t.outgoing("f");
    return s;
}

inline std::vector<std::uint8_t> phases_of(const md::ModelRegistry& reg, const Snap& s) { return turbolbm_m54::group_codes(reg, s.words, "phase"); }
inline std::vector<std::uint8_t> marks_of(const md::ModelRegistry& reg, const Snap& s) { return turbolbm_m54::group_codes(reg, s.words, "mark"); }

inline std::size_t bytes_differing(const std::vector<std::byte>& a, const std::vector<std::byte>& b) { return turbolbm_m54::byte_diff(a, b); }

inline std::size_t floats_differing(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0 ? 1u : 0u;
    return d;
}

inline long nb_at(const Dims& d, std::size_t n, const std::array<int, 3>& c, const Per& per = Per{false, false, false}) {
    const auto p = turbolbm_m54::coords_of(d, n);
    std::array<long, 3> q{static_cast<long>(p[0]) + c[0], static_cast<long>(p[1]) + c[1], static_cast<long>(p[2]) + c[2]};
    for (std::size_t a = 0; a < 3; ++a) {
        const long e = static_cast<long>(d[a]);
        if (q[a] < 0 || q[a] >= e) {
            if (!per[a]) return -1;
            q[a] = (q[a] + e) % e;
        }
    }
    return static_cast<long>(turbolbm_m54::index_of(d, static_cast<std::uint32_t>(q[0]), static_cast<std::uint32_t>(q[1]), static_cast<std::uint32_t>(q[2])));
}

struct Diff {
    std::size_t words = 0, phi = 0, mass = 0, mex = 0, rho = 0, u = 0, in_live = 0, out = 0;
    std::size_t in_dead = 0;
    std::size_t total() const { return words + phi + mass + mex + rho + u + in_live + out; }
    std::size_t fields() const { return words + phi + mass + mex + rho + u; }
};

inline Diff compare(const md::ModelRegistry& reg, const Dims& dims, const Snap& ref, const Snap& x, const Per& per = Per{false, false, false}) {
    Diff d;
    d.words = bytes_differing(ref.words, x.words);
    d.phi = bytes_differing(ref.phi, x.phi);
    d.mass = bytes_differing(ref.mass, x.mass);
    d.mex = bytes_differing(ref.mex, x.mex);
    d.rho = bytes_differing(ref.rho, x.rho);
    d.u = bytes_differing(ref.u, x.u);
    const std::vector<std::uint8_t> ph = phases_of(reg, ref);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = ph.size();
    if (ref.in.size() != x.in.size() || ref.out.size() != x.out.size() || ref.in.size() != 19 * N) {
        d.in_live = ref.in.size() + x.in.size() + 1;
        return d;
    }
    for (std::size_t n = 0; n < N; ++n) {
        const bool updated = ph[n] == kPhaseF || ph[n] == kPhaseI;
        for (std::size_t k = 0; k < 19; ++k) {
            const bool dif_in = std::memcmp(&ref.in[k * N + n], &x.in[k * N + n], 4) != 0;
            const bool dif_out = std::memcmp(&ref.out[k * N + n], &x.out[k * N + n], 4) != 0;
            d.out += dif_out ? 1u : 0u;
            if (!dif_in) continue;
            bool live = updated;
            if (live) {
                const std::array<int, 3> c{-lat.c[k][0], -lat.c[k][1], -lat.c[k][2]};
                const long y = nb_at(dims, n, c, per);
                if (y >= 0 && ph[static_cast<std::size_t>(y)] == kPhaseG) live = false;
            }
            if (live) ++d.in_live;
            else ++d.in_dead;
        }
    }
    return d;
}

inline std::string describe_diff(const Diff& d) {
    std::ostringstream o;
    o << "words " << d.words << ", fill_level " << d.phi << ", mass " << d.mass << ", excess_mass " << d.mex << ", rho " << d.rho << ", u " << d.u << ", incoming (live) " << d.in_live << ", outgoing " << d.out
      << " (incoming slots excluded by the rule that differ: " << d.in_dead << ")";
    return o.str();
}

struct Conv {
    std::uint64_t gi = 0, i_f = 0, ig = 0, fi = 0;
    std::uint64_t all() const { return gi + i_f + ig + fi; }
    Conv& operator+=(const Conv& o) {
        gi += o.gi;
        i_f += o.i_f;
        ig += o.ig;
        fi += o.fi;
        return *this;
    }
    bool every_kind() const { return gi > 0 && i_f > 0 && ig > 0 && fi > 0; }
    std::string str() const { return "G->I " + std::to_string(gi) + ", I->F " + std::to_string(i_f) + ", I->G " + std::to_string(ig) + ", F->I " + std::to_string(fi); }
};

inline bool in_cut_layer(const Dims& d, std::size_t n, const Cuts& cuts) {
    const auto p = turbolbm_m54::coords_of(d, n);
    for (const std::uint32_t c : cuts.x)
        if (p[0] + 1 == c || p[0] == c) return true;
    for (const std::uint32_t c : cuts.y)
        if (p[1] + 1 == c || p[1] == c) return true;
    for (const std::uint32_t c : cuts.z)
        if (p[2] + 1 == c || p[2] == c) return true;
    return false;
}

inline Conv conversions(const std::vector<std::uint8_t>& before, const std::vector<std::uint8_t>& after, const Dims& d, const Cuts& cuts, bool only_cut_layers = true, const std::vector<bool>* only_cells = nullptr) {
    Conv c;
    for (std::size_t n = 0; n < before.size(); ++n) {
        if (before[n] == after[n]) continue;
        if (only_cut_layers && !in_cut_layer(d, n, cuts)) continue;
        if (only_cells != nullptr && !(*only_cells)[n]) continue;
        if (before[n] == kPhaseG && after[n] == kPhaseI) ++c.gi;
        else if (before[n] == kPhaseI && after[n] == kPhaseF) ++c.i_f;
        else if (before[n] == kPhaseI && after[n] == kPhaseG) ++c.ig;
        else if (before[n] == kPhaseF && after[n] == kPhaseI) ++c.fi;
    }
    return c;
}

struct Trace {
    std::vector<Snap> snaps;
    std::vector<std::vector<std::uint8_t>> phase;
};

inline Trace run_trace(Single& s, const Case& c, std::uint64_t steps, bool full = true, std::uint64_t stride = 1) {
    load_single(s, c);
    Trace tr;
    const auto push = [&]() {
        const std::uint64_t t = s.drv.step();
        const bool snap = full && (t % stride == 0 || t == steps);
        Snap sn = snap ? take(s.drv) : Snap{};
        if (!snap) {
            sn.step = s.drv.step();
            sn.words = s.drv.read_field("celltype");
        }
        tr.phase.push_back(phases_of(s.built.registry, sn));
        tr.snaps.push_back(std::move(sn));
    };
    push();
    for (std::uint64_t t = 0; t < steps; ++t) {
        s.drv.run(1, "writing");
        push();
    }
    return tr;
}

inline Conv conversions_over(const Trace& tr, const Dims& d, const Cuts& cuts, bool only_cut_layers = true, const std::vector<bool>* only_cells = nullptr) {
    Conv total;
    for (std::size_t t = 1; t < tr.phase.size(); ++t) total += conversions(tr.phase[t - 1], tr.phase[t], d, cuts, only_cut_layers, only_cells);
    return total;
}

inline std::vector<bool> wall_adjacent_cells(const Case& c) {
    std::vector<bool> m(c.N(), false);
    for (std::size_t n = 0; n < c.N(); ++n) {
        if (c.kind[n] == turbolbm::test::m54::FsKind::wall) continue;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const long y = nb_at(c.dims, n, {dx, dy, dz});
                    if (y >= 0 && c.kind[static_cast<std::size_t>(y)] == turbolbm::test::m54::FsKind::wall) m[n] = true;
                }
    }
    return m;
}

inline bool in_seam_layer(const Dims& d, std::size_t n, const Per& per) {
    const auto p = turbolbm_m54::coords_of(d, n);
    for (std::size_t a = 0; a < 3; ++a)
        if (per[a] && (p[a] == 0 || p[a] + 1 == d[a])) return true;
    return false;
}

inline Conv seam_conversions(const Trace& tr, const Dims& d, const Per& per) {
    Conv total;
    for (std::size_t t = 1; t < tr.phase.size(); ++t)
        for (std::size_t n = 0; n < tr.phase[t].size(); ++n) {
            const std::uint8_t a = tr.phase[t - 1][n], b = tr.phase[t][n];
            if (a == b || !in_seam_layer(d, n, per)) continue;
            if (a == kPhaseG && b == kPhaseI) ++total.gi;
            else if (a == kPhaseI && b == kPhaseF) ++total.i_f;
            else if (a == kPhaseI && b == kPhaseG) ++total.ig;
            else if (a == kPhaseF && b == kPhaseI) ++total.fi;
        }
    return total;
}

inline std::string locate_first(const md::ModelRegistry& reg, const Dims& dims, const Snap& ref, const Snap& x, const Cuts& cuts, const Per& per) {
    const std::size_t N = ref.words.size() / md::elem_bytes(reg.celltypes.elem());
    const auto where = [&](const char* field, std::size_t n, int comp) {
        const auto p = turbolbm_m54::coords_of(dims, n);
        std::ostringstream o;
        o << field;
        if (comp >= 0) o << "[" << comp << "]";
        o << " at cell (" << p[0] << "," << p[1] << "," << p[2] << "), " << (in_cut_layer(dims, n, cuts) ? "in a cut layer" : "not in a cut layer") << ", " << (in_seam_layer(dims, n, per) ? "in a seam layer" : "not in a seam layer");
        return o.str();
    };
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    for (std::size_t n = 0; n < N; ++n)
        if (std::memcmp(&ref.words[n * w], &x.words[n * w], w) != 0) return where("celltype", n, -1);
    const struct { const char* name; const std::vector<std::byte>* a; const std::vector<std::byte>* b; int comps; } fl[] = {
        {"fill_level", &ref.phi, &x.phi, 1}, {"mass", &ref.mass, &x.mass, 1}, {"excess_mass", &ref.mex, &x.mex, 1}, {"rho", &ref.rho, &x.rho, 1}, {"u", &ref.u, &x.u, 3}};
    for (const auto& f : fl)
        for (int k = 0; k < f.comps; ++k)
            for (std::size_t n = 0; n < N; ++n)
                if (std::memcmp(&(*f.a)[4 * (k * N + n)], &(*f.b)[4 * (k * N + n)], 4) != 0) return where(f.name, n, f.comps > 1 ? k : -1);
    const std::vector<std::uint8_t> ph = phases_of(reg, ref);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (std::size_t n = 0; n < N; ++n)
        for (std::size_t k = 0; k < 19; ++k) {
            if (std::memcmp(&ref.out[k * N + n], &x.out[k * N + n], 4) != 0) return where("outgoing", n, static_cast<int>(k));
            if (std::memcmp(&ref.in[k * N + n], &x.in[k * N + n], 4) == 0) continue;
            bool live = ph[n] == kPhaseF || ph[n] == kPhaseI;
            if (live) {
                const long y = nb_at(dims, n, {-lat.c[k][0], -lat.c[k][1], -lat.c[k][2]}, per);
                if (y >= 0 && ph[static_cast<std::size_t>(y)] == kPhaseG) live = false;
            }
            if (live) return where("incoming", n, static_cast<int>(k));
        }
    return "no difference found";
}

struct Run {
    std::optional<std::uint64_t> first_diff;
    Diff at_first;
    std::string where;
    std::size_t total = 0;
    std::size_t compared = 0;
    std::string error;
    bool ok() const { return error.empty() && total == 0; }
};

inline Run run_against(sm::BlockGroup& g, const Case& c, const Trace& ref, const md::ModelRegistry& reg, std::uint64_t steps, bool every_step = true, const Per& per = Per{false, false, false}, const Cuts& cuts = Cuts{{}, {}, {}}) {
    (void)every_step;
    Run r;
    try {
        load_group(g, c);
        for (std::uint64_t t = 0; t <= steps; ++t) {
            if (t > 0) g.run(1, "writing");
            if (ref.snaps[t].in.empty()) continue;
            const Snap s = take(g);
            ++r.compared;
            const Diff d = compare(reg, c.dims, ref.snaps[t], s, per);
            if (d.total() > 0) {
                if (!r.first_diff) {
                    r.first_diff = t;
                    r.at_first = d;
                    r.where = locate_first(reg, c.dims, ref.snaps[t], s, cuts, per);
                }
                r.total += d.total();
            }
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

struct HostMass {
    turbolbm::Fixed128 raw;
    std::uint64_t n_f = 0, n_i = 0, n_g = 0;
};

inline HostMass host_mass_total(const md::ModelRegistry& reg, const Dims& dims, const Snap& s, int scale = 40, const Per& per = Per{false, false, false}) {
    HostMass h;
    const std::vector<std::uint8_t> ph = phases_of(reg, s);
    const std::vector<float> m = turbolbm_m54::f32_of_bytes(s.mass), e = turbolbm_m54::f32_of_bytes(s.mex);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (std::size_t n = 0; n < ph.size(); ++n) {
        if (ph[n] == kPhaseF) ++h.n_f;
        if (ph[n] == kPhaseI) ++h.n_i;
        if (ph[n] == kPhaseG) ++h.n_g;
        const std::optional<std::int64_t> cm = turbolbm::to_fixed(static_cast<double>(m[n]), scale);
        const std::optional<std::int64_t> ce = turbolbm::to_fixed(static_cast<double>(e[n]), scale);
        REQUIRE_MESSAGE((cm.has_value() && ce.has_value()), "m or m_ex not finite or beyond the bound at cell " << n);
        h.raw.add(*cm);
        if (ph[n] == 0) continue;
        std::uint8_t k = 0;
        for (std::size_t q = 1; q < 19; ++q) {
            const long y = nb_at(dims, n, lat.c[q], per);
            if (y >= 0 && (ph[static_cast<std::size_t>(y)] == kPhaseF || ph[static_cast<std::size_t>(y)] == kPhaseI)) ++k;
        }
        for (std::uint8_t i = 0; i < k; ++i) h.raw.add(*ce);
    }
    return h;
}

struct MassView {
    turbolbm::Fixed128 raw, fluid_raw;
    std::uint64_t n_f = 0, n_i = 0, n_g = 0, n_inv5 = 0;
    int s = 0;
    double mass = 0.0;
    bool available = true;
};

template <class T>
MassView mass_view(T& t) {
    MassView v;
    if constexpr (requires { t.fs_mass_total(); }) {
        const auto x = t.fs_mass_total();
        v.raw = x.mass_raw;
        v.fluid_raw = x.fluid_mass_raw;
        v.n_f = x.n_f;
        v.n_i = x.n_i;
        v.n_g = x.n_g;
        v.n_inv5 = x.n_inv5;
        v.s = x.s;
        v.mass = x.mass;
    } else {
        v.available = false;
        v.available = false;
        throw std::runtime_error("fs_mass_total() does not exist on this object: BlockGroup::fs_mass_total is the interface the test author assumes (the same FsMassSums as Driver::fs_mass_total; owned cells once, mass_raw added over the blocks in Fixed128)");
    }
    return v;
}

inline std::filesystem::path results_dir() { return turbolbm_m08::output_dir("m5_8"); }

inline std::size_t count_marks(const md::ModelRegistry& reg, const Snap& s) {
    std::size_t n = 0;
    for (const std::uint8_t m : marks_of(reg, s)) n += m != 0 ? 1u : 0u;
    return n;
}

}
