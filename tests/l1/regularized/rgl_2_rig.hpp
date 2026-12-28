#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "model/collision_reg/reg_ref.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/subgrid_wale/wale_ref.hpp"
#include "regularized/rgl_1_rig.hpp"
#include "sgw_2_rig.hpp"

namespace turbolbm_rgl2 {

using namespace turbolbm_sgw2;
namespace rg = turbolbm::model::reg;

inline Setup reg_box(const char* storage = "f32") {
    Setup s = box_of_test_2(storage);
    s.wale = std::nullopt;
    return s;
}

inline ol::Options reg_options(const Setup& s, const std::string& kind, std::optional<double> sigma) {
    ol::Options o = options_of(s);
    o.collision.kind = kind;
    if (sigma && !turbolbm_rgl1::set_sigma(o.collision, sigma)) FAIL("interface missing: turbolbm::Collision::sigma (include/turbolbm/turbolbm.hpp, REG-11)");
    return o;
}

inline ol::Simulation make_reg(const Setup& s, const std::string& kind, std::optional<double> sigma = std::nullopt) {
    ol::Simulation sim(reg_options(s, kind, sigma));
    declare(sim, s);
    return sim;
}

inline const char* const kRegSNames[6] = {"reg_s_xx", "reg_s_yy", "reg_s_zz", "reg_s_xy", "reg_s_xz", "reg_s_yz"};

inline Field read_reg_s(ol::Simulation& sim) {
    try {
        Field f = read_field(sim, "reg_s");
        if (f.comps == 6u) return f;
    } catch (const std::exception&) {
    }
    Field out;
    for (std::uint32_t c = 0; c < 6; ++c) {
        const Field a = read_field(sim, kRegSNames[c]);
        if (c == 0) {
            out.shape = a.shape;
            out.comps = 6;
            out.v.assign(6 * a.cells(), 0.0f);
        }
        std::copy(a.v.begin(), a.v.end(), out.v.begin() + static_cast<std::ptrdiff_t>(c * a.cells()));
    }
    return out;
}

inline void upload_zero_reg_s(ol::Simulation& sim) {
    const auto zero = [&](const std::string& name) {
        const ol::FieldArray base = sim.field_host(name);
        ol::FieldArray edited = base;
        std::fill(edited.bytes.begin(), edited.bytes.end(), std::byte{0});
        sim.field_upload(name, base, edited);
    };
    try {
        (void)sim.field_host("reg_s");
        zero("reg_s");
    } catch (const std::exception&) {
        for (const char* n : kRegSNames) zero(n);
    }
}

inline std::size_t nonzero_bits(const Field& f) {
    std::size_t n = 0;
    for (const float x : f.v) n += bits(x) != 0u ? 1u : 0u;
    return n;
}

inline bool wall_like(K k) { return !(k == K::fluid || k == K::equilibrium); }

inline std::vector<float> outgoing_view(const Raw& r, const Cells& ct) {
    const int q = r.lat->q;
    REQUIRE(r.N == ct.kind.size());
    std::vector<float> out(static_cast<std::size_t>(q) * r.N, 0.0f);
    for (std::uint64_t n = 0; n < r.N; ++n) {
        if (!(ct.kind[n] == K::fluid || ct.kind[n] == K::equilibrium)) continue;
        for (int k = 0; k < q; ++k) {
            const bool target_wall = k > 0 && wall_like(ct.kind[md::neighbour_index(r.g, *r.lat, n, k)]);
            const std::uint64_t a = md::outgoing_address(r.g, *r.lat, md::WallMode::one_step, n, k, r.parity, target_wall);
            REQUIRE(a * r.elem_bytes + r.elem_bytes <= r.f.size());
            out[static_cast<std::size_t>(k) * r.N + n] = r.elem(a);
        }
    }
    return out;
}

inline bool has_neighbour_of_kind(const Raw& r, const Cells& ct, std::uint64_t n, K kind) {
    for (int k = 1; k < r.lat->q; ++k)
        if (ct.kind[md::neighbour_index(r.g, *r.lat, n, k)] == kind) return true;
    return false;
}

inline double f16s_spacing(float x) {
    const std::uint16_t h = md::f16s_soft_encode(std::bit_cast<std::uint32_t>(x));
    const auto dec = [](std::uint16_t v) { return static_cast<double>(std::bit_cast<float>(md::f16s_soft_decode(v))); };
    return std::max(std::fabs(dec(static_cast<std::uint16_t>(h + 1)) - dec(h)), std::fabs(dec(h) - dec(static_cast<std::uint16_t>(h - 1))));
}

inline float round_f16s(float x) { return std::bit_cast<float>(md::f16s_soft_decode(md::f16s_soft_encode(std::bit_cast<std::uint32_t>(x)))); }

struct StepResult {
    Cells ct;
    std::uint64_t N = 0;
    int q = 0;
    std::array<std::uint32_t, 3> shape{};
    std::vector<float> dev, ref;
    std::vector<char> compared;
    std::size_t cells = 0, excluded = 0, outside = 0, flips = 0;
    std::string storage;
    double max_f = 0.0, max_diff = 0.0, max_fneq = 0.0;
    double sensitivity = 0.0;
    std::size_t s_cells = 0, s_outside = 0;
    double s_max = 0.0, s_diff = 0.0;
    double nonzero_s_before = 0.0;
};

inline StepResult step_check(const Setup& s, const std::string& kind, std::optional<double> sigma, int dim, bool with_sensitivity = true, int steps_before = 5, bool moving_correction = true) {
    StepResult R;
    ol::Simulation sim = make_reg(s, kind, sigma);
    sim.run(static_cast<std::uint64_t>(steps_before));
    const bool hrr = kind == "HRR";
    const Raw r0 = read_raw(sim, s.storage);
    R.ct = read_cells(sim);
    const Field u0 = read_field(sim, "u");
    const Field s0 = hrr ? read_reg_s(sim) : Field{};
    const std::vector<float> nu0 = s.wale ? read_nu(sim) : std::vector<float>{};
    const auto cfg = ol::SimulationTestAccess::impl(sim).build_config();
    const float omega0 = static_cast<float>(cfg.params.at("omega").v[0]);
    const double sg = hrr ? (cfg.params.count("reg_sigma") ? cfg.params.at("reg_sigma").v[0] : 0.9) : 1.0;
    sim.run(1);
    const Raw r1 = read_raw(sim, s.storage);
    const Field s1 = hrr ? read_reg_s(sim) : Field{};
    REQUIRE(r1.step == r0.step + 1u);

    const turbolbm::Lattice& lat = *r0.lat;
    R.N = r0.N;
    R.storage = s.storage;
    R.q = lat.q;
    R.shape = R.ct.shape;
    R.dev = outgoing_view(r1, R.ct);
    R.ref.assign(R.dev.size(), 0.0f);
    R.compared.assign(R.N, 0);
    const bool forced = s.body_force.has_value();
    const std::array<double, 3> F = forced ? *s.body_force : std::array<double, 3>{0, 0, 0};
    const auto cell_xyz = [&](std::uint64_t n) {
        const std::uint32_t nx = R.shape[0], ny = R.shape[1];
        return std::array<std::uint32_t, 3>{static_cast<std::uint32_t>(n % nx), static_cast<std::uint32_t>((n / nx) % ny), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(nx) * ny))};
    };
    for (std::uint64_t n = 0; n < R.N; ++n) {
        if (R.ct.kind[n] != K::fluid) continue;
        if (has_neighbour_of_kind(r0, R.ct, n, K::pressure)) {
            ++R.excluded;
            continue;
        }
        std::vector<float> pop(static_cast<std::size_t>(R.q));
        for (int k = 0; k < R.q; ++k) pop[static_cast<std::size_t>(k)] = r0.in(k, n);
        for (int k = 1; k < R.q; ++k) {
            const std::uint64_t y = md::neighbour_index(r0.g, lat, n, lat.opp[static_cast<std::size_t>(k)]);
            if (!moving_correction || R.ct.kind[y] != K::moving_wall) continue;
            const auto cy = cell_xyz(y);
            const int ko = lat.opp[static_cast<std::size_t>(k)];
            const float cu = static_cast<float>(lat.c[static_cast<std::size_t>(ko)][0]) * u0(0, cy[0], cy[1], cy[2]) + static_cast<float>(lat.c[static_cast<std::size_t>(ko)][1]) * u0(1, cy[0], cy[1], cy[2]) +
                             (lat.dim == 3 ? static_cast<float>(lat.c[static_cast<std::size_t>(ko)][2]) * u0(2, cy[0], cy[1], cy[2]) : 0.0f);
            pop[static_cast<std::size_t>(k)] = pop[static_cast<std::size_t>(k)] - 6.0f * static_cast<float>(lat.w[static_cast<std::size_t>(k)]) * cu;
        }
        std::vector<double> popd(pop.begin(), pop.end());
        rg::State st;
        st.forcing = forced;
        {
            float sum = pop[0];
            for (int k = 1; k < R.q; ++k) sum = sum + pop[static_cast<std::size_t>(k)];
            const float rho = sum + 1.0f;
            st.rho = static_cast<double>(rho);
            for (int a = 0; a < 3; ++a) {
                st.force[static_cast<std::size_t>(a)] = F[static_cast<std::size_t>(a)];
                float j = 0.0f;
                bool first = true;
                if (a < lat.dim)
                    for (int i = 1; i < R.q; i += 2) {
                        const int ci = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
                        if (ci == 0) continue;
                        const int pp = ci > 0 ? i : lat.opp[static_cast<std::size_t>(i)];
                        const int mm = lat.opp[static_cast<std::size_t>(pp)];
                        j = first ? pop[static_cast<std::size_t>(pp)] - pop[static_cast<std::size_t>(mm)] : (j + pop[static_cast<std::size_t>(pp)]) - pop[static_cast<std::size_t>(mm)];
                        first = false;
                    }
                float u = j / rho;
                if (forced) u = u + static_cast<float>(F[static_cast<std::size_t>(a)]) / (2.0f * rho);
                st.u[static_cast<std::size_t>(a)] = a < lat.dim ? static_cast<double>(u) : 0.0;
            }
        }
        float omega = omega0;
        if (s.wale) omega = wl::omega(omega0, nu0[n]);
        if (s.smag > 0.0) {
            const std::vector<double> feq = turbolbm_rgl1::feq_sh(lat, st.rho, st.u);
            double pi[6] = {0, 0, 0, 0, 0, 0};
            for (int k = 0; k < R.q; ++k) {
                const double d = popd[static_cast<std::size_t>(k)] - feq[static_cast<std::size_t>(k)];
                for (int c = 0; c < 6; ++c) pi[c] += turbolbm_rgl1::cc(lat, k, turbolbm_rgl1::kPa[c]) * turbolbm_rgl1::cc(lat, k, turbolbm_rgl1::kPb[c]) * d;
            }
            for (int c = 0; c < 6; ++c) pi[c] += forced ? 0.5 * (F[static_cast<std::size_t>(turbolbm_rgl1::kPa[c])] * st.u[static_cast<std::size_t>(turbolbm_rgl1::kPb[c])] + st.u[static_cast<std::size_t>(turbolbm_rgl1::kPa[c])] * F[static_cast<std::size_t>(turbolbm_rgl1::kPb[c])]) : 0.0;
            const double n2 = pi[0] * pi[0] + pi[1] * pi[1] + pi[2] * pi[2] + 2.0 * (pi[3] * pi[3] + pi[4] * pi[4] + pi[5] * pi[5]);
            const double tau0 = 1.0 / omega0;
            const double tau = 0.5 * (tau0 + std::sqrt(tau0 * tau0 + 25.4558449 * s.smag * s.smag * std::sqrt(n2) / st.rho));
            omega = static_cast<float>(omega0 * (tau0 / tau));
        }
        float sfd[6] = {0, 0, 0, 0, 0, 0};
        const auto c3 = cell_xyz(n);
        if (hrr)
            for (std::uint32_t c = 0; c < 6; ++c) sfd[c] = s0(c, c3[0], c3[1], c3[2]);
        const float sigf = static_cast<float>(sg);
        const std::vector<float> out = kind == "SRT" ? turbolbm_rgl1::to_float(turbolbm_rgl1::srt_guo(lat, popd, st, static_cast<double>(omega))) : rg::collide_device(lat, pop, st, omega, hrr ? sfd : nullptr, hrr ? sigf : 1.0f);
        for (int k = 0; k < R.q; ++k) R.ref[static_cast<std::size_t>(k) * R.N + n] = s.storage == "f16s" ? round_f16s(out[static_cast<std::size_t>(k)]) : out[static_cast<std::size_t>(k)];
        R.compared[n] = 1;
        ++R.cells;
        for (std::size_t c = 0; c < 6; ++c) R.nonzero_s_before += sfd[c] != 0.0f ? 1.0 : 0.0;
        {
            const std::vector<double> feq = turbolbm_rgl1::feq_sh(lat, st.rho, st.u);
            for (int k = 0; k < R.q; ++k) R.max_fneq = std::max(R.max_fneq, std::fabs(popd[static_cast<std::size_t>(k)] - feq[static_cast<std::size_t>(k)]));
        }
        if (hrr && with_sensitivity) {
            const float zeros[6] = {0, 0, 0, 0, 0, 0};
            const std::vector<float> o0 = rg::collide_device(lat, pop, st, omega, zeros, sigf);
            for (int k = 0; k < R.q; ++k) R.sensitivity = std::max(R.sensitivity, static_cast<double>(std::fabs(o0[static_cast<std::size_t>(k)] - out[static_cast<std::size_t>(k)])));
        }
    }
    for (std::uint64_t n = 0; n < R.N; ++n)
        if (R.compared[n])
            for (int k = 0; k < R.q; ++k) R.max_f = std::max(R.max_f, static_cast<double>(std::fabs(R.ref[static_cast<std::size_t>(k) * R.N + n])));
    for (std::uint64_t n = 0; n < R.N; ++n)
        if (R.compared[n])
            for (int k = 0; k < R.q; ++k) {
                const double d = std::fabs(static_cast<double>(R.dev[static_cast<std::size_t>(k) * R.N + n]) - static_cast<double>(R.ref[static_cast<std::size_t>(k) * R.N + n]));
                R.max_diff = std::max(R.max_diff, d);
                if (!(d <= 4e-7 * R.max_f + 1e-9)) {
                    if (s.storage == "f16s" && d <= 1.5 * f16s_spacing(R.ref[static_cast<std::size_t>(k) * R.N + n])) ++R.flips;
                    else ++R.outside;
                }
            }
    if (hrr) {
        Gradient grad{u0, R.ct, periodic_of(s.faces), dim};
        std::vector<std::array<double, 6>> want(R.N);
        for (std::uint64_t n = 0; n < R.N; ++n) {
            if (R.ct.kind[n] != K::fluid) continue;
            const auto c = cell_xyz(n);
            double g[3][3];
            grad.at(c[0], c[1], c[2], g);
            want[n] = rg::strain(g);
            for (double v : want[n]) R.s_max = std::max(R.s_max, std::fabs(v));
        }
        for (std::uint64_t n = 0; n < R.N; ++n) {
            if (R.ct.kind[n] != K::fluid) continue;
            const auto c = cell_xyz(n);
            ++R.s_cells;
            bool bad = false;
            for (std::uint32_t k = 0; k < 6; ++k) {
                const double d = std::fabs(static_cast<double>(s1(k, c[0], c[1], c[2])) - want[n][k]);
                R.s_diff = std::max(R.s_diff, d);
                bad = bad || !(d <= 1e-5 * R.s_max + 1e-12);
            }
            R.s_outside += bad ? 1u : 0u;
        }
    }
    return R;
}

inline void write_step_planes(const std::string& test, const std::string& label, const StepResult& r, std::vector<std::uint32_t> planes) {
    planes.erase(std::remove_if(planes.begin(), planes.end(), [&](std::uint32_t k) { return k >= r.shape[2]; }), planes.end());
    const std::uint32_t nx = r.shape[0], ny = r.shape[1];
    NpzArray dev, ref, diff, mask, pl;
    dev.name = "f1_dev";
    ref.name = "f1_ref";
    diff.name = "max_abs_diff";
    mask.name = "compared";
    pl.name = "planes";
    for (NpzArray* a : {&dev, &ref, &diff, &mask}) a->shape = {planes.size(), ny, nx};
    pl.shape = {planes.size()};
    for (const std::uint32_t k : planes) {
        pl.f32.push_back(static_cast<float>(k));
        for (std::uint32_t j = 0; j < ny; ++j)
            for (std::uint32_t i = 0; i < nx; ++i) {
                const std::size_t n = r.ct.index(i, j, k);
                float d = 0.0f;
                if (r.compared[n])
                    for (int q = 0; q < r.q; ++q) d = std::max(d, std::fabs(r.dev[static_cast<std::size_t>(q) * r.N + n] - r.ref[static_cast<std::size_t>(q) * r.N + n]));
                dev.f32.push_back(r.compared[n] ? r.dev[r.N + n] : 0.0f);
                ref.f32.push_back(r.compared[n] ? r.ref[r.N + n] : 0.0f);
                diff.f32.push_back(d);
                mask.u8.push_back(r.compared[n] ? 1 : 0);
            }
    }
    write_npz(out_dir(test) / (label + ".npz"), {dev, ref, diff, mask, pl});
}

struct State {
    std::vector<std::byte> f;
    Field rho, u, reg_s;
    std::uint64_t step = 0;
};

inline State capture(ol::Simulation& sim, const std::string& storage, bool hrr) {
    State s;
    const Raw raw = read_raw(sim, storage);
    s.f = raw.f;
    s.step = raw.step;
    s.rho = read_field(sim, "rho");
    s.u = read_field(sim, "u");
    if (hrr) s.reg_s = read_reg_s(sim);
    return s;
}

struct Diff {
    std::size_t slots = 0, rho = 0, u = 0, reg_s = 0;
    std::size_t total() const { return slots + rho + u + reg_s; }
};
inline Diff diff(const State& a, const State& b) { return {differing_bytes(a.f, b.f), differing_floats(a.rho.v, b.rho.v), differing_floats(a.u.v, b.u.v), differing_floats(a.reg_s.v, b.reg_s.v)}; }

}
