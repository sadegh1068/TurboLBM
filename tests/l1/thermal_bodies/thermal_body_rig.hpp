#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "bodies/bodies_rig.hpp"
#include "thermal_bc_rig.hpp"

namespace turbolbm_m45 {

namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace be = turbolbm::backend;
namespace m24 = turbolbm_m24;
namespace bd = turbolbm_m311a;
using turbolbm_m41::Setup;
using turbolbm_m42::World;
using U3 = std::array<std::uint32_t, 3>;

constexpr std::uint32_t kBody = 1;

struct BodyDecl {
    std::string thermal_kind = "adiabatic";
    double T_w = 1.3;
    std::array<double, 3> U{}, Omega{}, R{};
};

inline md::ModelConfig config_of(const Setup& s, const BodyDecl& b, bool equilibrium = false, const std::vector<std::string>& faults = {}, bool outlet = false) {
    turbolbm_m42::Extras x;
    x.moving = true;
    x.equilibrium = equilibrium;
    x.faults = faults;
    md::ModelConfig cfg = turbolbm_m42::config_of(s, x);
    const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "boundary.moving_wall");
    REQUIRE(at != cfg.modules.end());
    cfg.modules.insert(at + 1, "body.moving");
    if (outlet) {
        const auto out_at = std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields");
        const std::vector<std::string> add{"boundary.pressure", "boundary.equilibrium", "thermal.outlet"};
        std::vector<std::string> extra;
        for (const std::string& m : add)
            if (std::find(cfg.modules.begin(), cfg.modules.end(), m) == cfg.modules.end()) extra.push_back(m);
        cfg.modules.insert(out_at, extra.begin(), extra.end());
    }
    bd::set_vec3(cfg, "body1_U", b.U);
    bd::set_vec3(cfg, "body1_Omega", b.Omega);
    bd::set_vec3(cfg, "body1_R", b.R);
    if (b.thermal_kind == "fixed") cfg.params["body1_T_w"] = md::ParamValue{{b.T_w}, false};
    return cfg;
}

struct Hand {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Hand(const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), turbolbm_m41::modules(), cfg)), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m41::modules(), built), opts()) {}
    static sm::DriverOptions opts() {
        sm::DriverOptions o;
        o.periodic = std::array<bool, 3>{true, true, true};
        return o;
    }
};

template <class D>
void move_thermal(D& d, const std::vector<std::uint64_t>& cells, const std::vector<std::uint32_t>& words, const std::vector<float>& rho_a, const std::vector<float>& T_a) {
    if constexpr (requires { d.move_body(kBody, std::span<const std::uint64_t>(cells), std::span<const std::uint32_t>(words), std::span<const float>(rho_a), std::span<const float>(T_a)); }) {
        d.move_body(kBody, std::span<const std::uint64_t>(cells), std::span<const std::uint32_t>(words), std::span<const float>(rho_a), std::span<const float>(T_a));
    } else {
        FAIL("Driver::move_body(body, cells, words, rho_a, T_a) with the activation temperature is missing (interface N1 of tests/l1/thermal_bodies/thermal_body_rig.hpp)");
    }
}
template <class D>
std::vector<float> body_temperatures_of(D& d, const std::vector<std::uint64_t>& cells) {
    if constexpr (requires { d.body_temperatures("g", std::span<const std::uint64_t>(cells)); }) {
        return d.body_temperatures("g", std::span<const std::uint64_t>(cells));
    } else {
        FAIL("Driver::body_temperatures(set, cells) is missing (interface N2 of tests/l1/thermal_bodies/thermal_body_rig.hpp)");
        return {};
    }
}
template <class D>
std::vector<float> body_input_temperatures_of(D& d, const std::vector<std::uint64_t>& cells) {
    if constexpr (requires { d.body_input_temperatures("g", std::span<const std::uint64_t>(cells)); }) {
        return d.body_input_temperatures("g", std::span<const std::uint64_t>(cells));
    } else {
        FAIL("Driver::body_input_temperatures(set, cells) is missing (interface N8 of tests/l1/thermal_bodies/thermal_body_rig.hpp)");
        return {};
    }
}
template <class F>
bool set_fault_ghost_T(F& out) {
    if constexpr (requires { F::ghost_temperature_ref; }) {
        out = F::ghost_temperature_ref;
        return true;
    } else {
        (void)out;
        return false;
    }
}
template <class F>
bool set_fault_t_w_owned_only(F& out) {
    if constexpr (requires { F::t_w_owned_only; }) {
        out = F::t_w_owned_only;
        return true;
    } else {
        (void)out;
        return false;
    }
}
inline sm::GeometryFault fault_t_w_owned_only() {
    sm::GeometryFault f = sm::GeometryFault::none;
    REQUIRE_MESSAGE(set_fault_t_w_owned_only(f), "GeometryFault::t_w_owned_only is missing (interface N9 of tests/l1/thermal_bodies/thermal_body_rig.hpp, needed for the negative control)");
    return f;
}
inline sm::GeometryFault fault_ghost_T() {
    sm::GeometryFault f = sm::GeometryFault::none;
    REQUIRE_MESSAGE(set_fault_ghost_T(f), "GeometryFault::ghost_temperature_ref is missing (interface N6 of tests/l1/thermal_bodies/thermal_body_rig.hpp, needed for the negative control)");
    return f;
}

struct Slab {
    U3 box{128, 1, 1};
    std::uint32_t W = 20;
    std::array<std::uint32_t, 2> ylo_hi{0, 0}, zlo_hi{0, 0};
    double X0 = 10.5, U = 0.05;

    std::vector<std::uint8_t> mask(double t) const {
        std::vector<std::uint8_t> m(static_cast<std::size_t>(box[0]) * box[1] * box[2], 0);
        const double Nx = static_cast<double>(box[0]), X = X0 + U * t;
        for (std::uint32_t z = 0; z < box[2]; ++z)
            for (std::uint32_t y = 0; y < box[1]; ++y)
                for (std::uint32_t x = 0; x < box[0]; ++x) {
                    double d = static_cast<double>(x) - X;
                    d -= Nx * std::floor(d / Nx);
                    const bool ys = ylo_hi[1] == 0 || (y >= ylo_hi[0] && y < ylo_hi[1]);
                    const bool zs = zlo_hi[1] == 0 || (z >= zlo_hi[0] && z < zlo_hi[1]);
                    if (d < static_cast<double>(W) && ys && zs) m[x + static_cast<std::size_t>(box[0]) * (y + static_cast<std::size_t>(box[1]) * z)] = 1;
                }
        return m;
    }
};

inline World random_world(const Setup& s, std::uint32_t seed, float T_mid, float dT) {
    World w(s, T_mid);
    std::mt19937 g(seed);
    const std::size_t Nn = w.cells();
    for (std::size_t n = 0; n < Nn; ++n) {
        const double r[5] = {2.0 * m24::unif(g) - 1.0, 2.0 * m24::unif(g) - 1.0, 2.0 * m24::unif(g) - 1.0, 2.0 * m24::unif(g) - 1.0, 2.0 * m24::unif(g) - 1.0};
        w.rho[n] = static_cast<float>(1.0 + 0.01 * r[0]);
        for (int a = 0; a < w.dim; ++a) w.u[static_cast<std::size_t>(a) * Nn + n] = static_cast<float>(0.02 * r[1 + a]);
        w.T[n] = static_cast<float>(T_mid + dT * r[4]);
    }
    return w;
}

inline std::uint32_t group_code(const md::CelltypeLayout& layout, const std::vector<std::byte>& raw, const char* group, std::size_t n) {
    const md::BitGroup* g = layout.find(group);
    REQUIRE(g != nullptr);
    const std::size_t width = md::elem_bytes(layout.elem());
    std::uint32_t word = 0;
    std::memcpy(&word, &raw[n * width], width);
    return word & (((1u << g->width) - 1u) << g->offset);
}

inline std::vector<float> temperatures_of(const std::vector<float>& view, std::size_t N, int q, float T_ref) {
    std::vector<float> T(N);
    for (std::size_t n = 0; n < N; ++n) {
        float s = view[n];
        for (int k = 1; k < q; ++k) s += view[static_cast<std::size_t>(k) * N + n];
        T[n] = s + T_ref;
    }
    return T;
}

struct Conv {
    bd::Conversion cv;
    std::vector<std::vector<std::uint64_t>> qt;
    std::size_t empty_qt = 0, empty_both = 0;
    std::vector<std::uint64_t> need_T;
};

struct Stats {
    std::size_t moves = 0, covered = 0, uncovered = 0, empty_qt = 0, empty_both = 0;
};

enum class Rule { production, draft4 };

class Mover {
public:
    Setup s;
    BodyDecl body;
    m24::Case c;
    const turbolbm::Lattice* hl;
    const turbolbm::Lattice* tl;
    const md::BitGroup *kind_g = nullptr, *tk_g = nullptr;
    std::uint32_t word_fluid = 0, word_moving = 0;
    std::size_t width = 1;
    std::vector<std::uint8_t> sclass;
    std::vector<std::uint8_t> mask;
    std::vector<float> Tfield;
    Stats stats;
    int eq_mode = 0;

    Mover(const World& w, const md::CelltypeLayout& layout, const BodyDecl& b) : s(w.s), body(b), hl(&turbolbm_m41::hydro_lattice(w.s)), tl(&turbolbm_m41::scalar_lattice(w.s)) {
        c.lattice = w.s.d3 ? "d3q19" : "d2q9";
        c.global = w.s.box;
        c.periodic = {true, true, true};
        kind_g = layout.find("kind");
        tk_g = layout.find("thermal_kind");
        REQUIRE(kind_g != nullptr);
        REQUIRE(tk_g != nullptr);
        width = md::elem_bytes(layout.elem());
        word_fluid = kind_g->code("fluid") | tk_g->code("adiabatic");
        word_moving = kind_g->code("moving_wall") | tk_g->code(b.thermal_kind);
        sclass.assign(w.cells(), 0);
        for (std::size_t n = 0; n < w.cells(); ++n) sclass[n] = w.kind[n] == "wall" ? 1 : (w.kind[n] == "equilibrium" ? 2 : (w.kind[n] == "pressure" ? 3 : 0));
        mask.assign(w.cells(), 0);
        Tfield = w.T;
    }

    std::size_t N() const { return sclass.size(); }

    void stamp(World& w, const std::vector<std::uint8_t>& m) {
        for (std::size_t n = 0; n < N(); ++n) {
            if (m[n] == 0) continue;
            REQUIRE(sclass[n] == 0);
            w.kind[n] = "moving_wall";
            w.tkind[n] = body.thermal_kind;
            if (body.thermal_kind == "fixed") w.T[n] = static_cast<float>(body.T_w);
        }
        mask = m;
        Tfield = w.T;
    }

    std::vector<std::uint64_t> body_cells(const std::vector<std::uint8_t>& m) const {
        std::vector<std::uint64_t> list;
        for (std::size_t n = 0; n < N(); ++n) {
            if (m[n] == 0) continue;
            for (int k = 1; k < hl->q; ++k) {
                const std::size_t j = bd::neighbour_of(c, *hl, n, k);
                if (m[j] == 0 && sclass[j] == 0) {
                    list.push_back(n);
                    break;
                }
            }
        }
        return list;
    }

    std::uint32_t word_of(const World& w, std::size_t n) const { return kind_g->code(w.kind[n]) | tk_g->code(w.tkind[n]); }

    std::vector<std::uint64_t> outlet_list(const std::vector<std::uint8_t>& m, const turbolbm::Lattice& L) const {
        std::vector<std::uint64_t> list;
        for (std::size_t n = 0; n < N(); ++n) {
            if (sclass[n] != 0 || m[n] != 0) continue;
            for (int k = 1; k < L.q; ++k)
                if (sclass[bd::neighbour_of(c, L, n, k)] == 3) {
                    list.push_back(n);
                    break;
                }
        }
        return list;
    }

    template <class D>
    void load(D& d, const World& w) const {
        std::vector<std::byte> ct(w.cells() * width);
        for (std::size_t n = 0; n < w.cells(); ++n) {
            const std::uint32_t word = word_of(w, n);
            std::memcpy(&ct[n * width], &word, width);
        }
        d.write_field("celltype", ct);
        d.write_field("rho", turbolbm_m09b::bytes_of(w.rho));
        d.write_field("u", turbolbm_m09b::bytes_of(w.u));
        d.write_field("T", turbolbm_m09b::bytes_of(w.T));
        const std::vector<std::uint64_t> list = body_cells(mask);
        d.set_sparse_list("body_cells", list, bd::u32_bytes(std::vector<std::uint32_t>(list.size(), kBody)));
    }

    Conv convert(const std::vector<std::uint8_t>& next) const {
        Conv r;
        const auto fluid_hs = [&](std::size_t n, const std::vector<std::uint8_t>& m) { return sclass[n] == 0 && m[n] == 0; };
        const auto fluid_or_eq = [&](std::size_t n, const std::vector<std::uint8_t>& m) { return (sclass[n] == 0 || sclass[n] == 2) && m[n] == 0; };
        for (std::size_t n = 0; n < N(); ++n) {
            if (mask[n] == next[n]) continue;
            r.cv.cells.push_back(n);
            r.cv.words.push_back(next[n] != 0 ? word_moving : word_fluid);
            if (next[n] != 0) {
                ++r.cv.covered;
                continue;
            }
            r.cv.unc.push_back(r.cv.cells.size() - 1);
            std::vector<std::uint64_t> q, qt;
            for (int k = 1; k < hl->q; ++k) {
                const std::size_t m = bd::neighbour_of(c, *hl, n, k);
                if (fluid_hs(m, mask) && fluid_hs(m, next)) q.push_back(m);
            }
            for (int k = 1; k < tl->q; ++k) {
                const std::size_t m = bd::neighbour_of(c, *tl, n, k);
                if (fluid_or_eq(m, mask) && fluid_or_eq(m, next)) qt.push_back(m);
            }
            if (q.empty()) ++r.cv.empty_q;
            if (qt.empty()) ++r.empty_qt;
            if (qt.empty() && q.empty()) ++r.empty_both;
            r.need_T.insert(r.need_T.end(), qt.begin(), qt.end());
            if (qt.empty()) r.need_T.insert(r.need_T.end(), q.begin(), q.end());
            r.cv.q.push_back(std::move(q));
            r.qt.push_back(std::move(qt));
        }
        std::sort(r.need_T.begin(), r.need_T.end());
        r.need_T.erase(std::unique(r.need_T.begin(), r.need_T.end()), r.need_T.end());
        return r;
    }

    std::vector<float> T_a(const Conv& r, const std::vector<float>& Tout) const {
        std::vector<float> out(r.cv.cells.size(), 0.0f);
        for (std::size_t j = 0; j < r.cv.unc.size(); ++j) {
            std::vector<std::uint64_t> qt;
            for (const std::uint64_t n : r.qt[j])
                if (!(eq_mode == 1 && sclass[n] == 2)) qt.push_back(n);
            const std::vector<std::uint64_t>& q = r.cv.q[j];
            float acc = 0.0f;
            if (!qt.empty()) {
                for (const std::uint64_t n : qt) acc += sclass[n] == 2 ? Tfield[n] : Tout[n];
                out[r.cv.unc[j]] = acc / static_cast<float>(qt.size());
            } else if (!q.empty()) {
                for (const std::uint64_t n : q) acc += Tout[n];
                out[r.cv.unc[j]] = acc / static_cast<float>(q.size());
            } else {
                out[r.cv.unc[j]] = static_cast<float>(s.T_ref);
            }
        }
        return out;
    }

    float next_T(std::size_t m, const std::vector<float>& gout) const {
        const std::size_t Nn = N();
        const int q = tl->q;
        std::vector<float> gi(static_cast<std::size_t>(q), 0.0f), ak(static_cast<std::size_t>(q), 0.0f);
        float corr = 0.0f;
        for (int k = 0; k < q; ++k) {
            const std::size_t src = bd::neighbour_of(c, *tl, m, tl->opp[static_cast<std::size_t>(k)]);
            const bool body_src = mask[src] != 0, wall_src = sclass[src] == 1 || body_src;
            if (!wall_src) {
                gi[static_cast<std::size_t>(k)] = gout[static_cast<std::size_t>(k) * Nn + src];
                continue;
            }
            gi[static_cast<std::size_t>(k)] = gout[static_cast<std::size_t>(tl->opp[static_cast<std::size_t>(k)]) * Nn + m];
            if (body_src && k > 0) {
                const auto& ck = tl->c[static_cast<std::size_t>(k)];
                float cu = 0.0f;
                for (int a = 0; a < 3; ++a)
                    if (ck[static_cast<std::size_t>(a)] != 0) cu = cu + static_cast<float>(ck[static_cast<std::size_t>(a)]) * static_cast<float>(body.U[static_cast<std::size_t>(a)]);
                ak[static_cast<std::size_t>(k)] = 2.0f * static_cast<float>(tl->w[static_cast<std::size_t>(k)]) * cu / static_cast<float>(tl->cs2);
                corr = corr + ak[static_cast<std::size_t>(k)];
            }
        }
        float S = 0.0f;
        for (int k = 0; k < q; ++k) S = S + gi[static_cast<std::size_t>(k)];
        const float Tref = static_cast<float>(s.T_ref);
        if (corr != 0.0f) {
            const float Tstar = (S + Tref) / (1.0f - corr);
            S = 0.0f;
            for (int k = 0; k < q; ++k) S = S + (ak[static_cast<std::size_t>(k)] != 0.0f ? gi[static_cast<std::size_t>(k)] + ak[static_cast<std::size_t>(k)] * Tstar : gi[static_cast<std::size_t>(k)]);
        }
        return S + Tref;
    }

    std::vector<float> T_a_draft4(const Conv& r, const std::vector<float>& gout) const {
        std::vector<float> out(r.cv.cells.size(), 0.0f);
        for (std::size_t j = 0; j < r.cv.unc.size(); ++j) {
            const std::uint64_t n = r.cv.cells[r.cv.unc[j]];
            float acc = 0.0f;
            int cnt = 0;
            for (int k = 1; k < tl->q; ++k) {
                const std::size_t m = bd::neighbour_of(c, *tl, n, k);
                if (sclass[m] == 1 || mask[m] != 0) continue;
                acc += next_T(m, gout);
                ++cnt;
            }
            out[r.cv.unc[j]] = acc / static_cast<float>(cnt > 0 ? cnt : 1);
        }
        return out;
    }

    template <class D>
    bool move(D& d, const std::vector<std::uint8_t>& next, Rule rule = Rule::production) {
        const Conv r = convert(next);
        if (r.cv.cells.empty()) return false;
        const std::vector<std::uint64_t> need = bd::density_cells(r.cv);
        const std::vector<float> rho = need.empty() ? std::vector<float>{} : d.body_densities("f", need);
        const std::vector<float> rho_a = bd::mean_densities(r.cv, need, rho);
        std::vector<float> Ta;
        if (rule == Rule::production) {
            Ta = T_a(r, temperatures_of(d.outgoing("g"), N(), tl->q, static_cast<float>(s.T_ref)));
        } else {
            Ta = T_a_draft4(r, d.outgoing("g"));
        }
        move_thermal(d, r.cv.cells, r.cv.words, rho_a, Ta);
        mask = next;
        ++stats.moves;
        stats.covered += r.cv.covered;
        stats.uncovered += r.cv.unc.size();
        stats.empty_qt += r.empty_qt;
        stats.empty_both += r.empty_both;
        return true;
    }
};

class FeqSet {
public:
    FeqSet(const sm::BuiltModel& built, const std::string& set, int q) : q_(q) {
        be::Device& dev = be::test_device();
        const std::string qs = std::to_string(q);
        const std::string text = built.source.text + "\n__kernel void t45_feq(__global const float* t_inp, __global float* t_out, const uint t_n) {\n"
                                                     "    const uint t_g = (uint)get_global_id(0);\n"
                                                     "    if (t_g >= t_n) return;\n"
                                                     "    float t_u[3];\n"
                                                     "    t_u[0] = t_inp[4 * t_g + 1]; t_u[1] = t_inp[4 * t_g + 2]; t_u[2] = t_inp[4 * t_g + 3];\n"
                                                     "    float t_feq[" + qs + "];\n"
                                                     "    " + set + "_feq_from_moments(t_inp[4 * t_g], t_u, t_feq);\n"
                                                     "    for (int t_k = 0; t_k < " + qs + "; ++t_k) t_out[t_g * " + qs + " + (uint)t_k] = t_feq[t_k];\n"
                                                     "}\n";
        be::KernelSignature sig;
        sig.name = "t45_feq";
        sig.args = {{"t_inp", turbolbm::ArgType::buffer_const}, {"t_out", turbolbm::ArgType::buffer}, {"t_n", turbolbm::ArgType::u32}};
        be::BuildOptions opt;
        opt.deterministic = built.config.deterministic;
        opt.f16s_variant = built.config.f16s == md::F16sVariant::hardware ? "hardware" : "software";
        program_ = dev.build(text, std::span<const be::KernelSignature>(&sig, 1), opt, nullptr);
    }
    std::vector<float> operator()(const std::vector<float>& in) {
        be::Device& dev = be::test_device();
        const std::size_t n = in.size() / 4;
        std::vector<float> out(n * static_cast<std::size_t>(q_), 0.0f);
        if (n == 0) return out;
        std::unique_ptr<be::Buffer> bi = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
        std::unique_ptr<be::Buffer> bo = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
        std::unique_ptr<be::Queue> qu = dev.queue();
        qu->write(*bi, 0, in.size() * sizeof(float), in.data());
        be::Kernel& k = program_->kernel("t45_feq");
        k.set("t_inp", *bi);
        k.set("t_out", *bo);
        k.set("t_n", static_cast<std::uint32_t>(n));
        be::Launch l;
        l.dims = 1;
        l.global = {n, 1, 1};
        l.local = {1, 1, 1};
        const be::Event ev = qu->launch(k, l);
        (void)ev;
        qu->read(*bo, 0, out.size() * sizeof(float), out.data()).wait();
        qu->finish();
        return out;
    }

private:
    int q_;
    std::unique_ptr<be::Program> program_;
};

}
