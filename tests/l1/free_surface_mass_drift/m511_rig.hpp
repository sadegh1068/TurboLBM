#pragma once

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <array>
#include <string>
#include <vector>

#include "../free_surface_mass_exchange/m55_rig.hpp"
#include "../free_surface_conversion/m56_dseries.hpp"

namespace turbolbm_m511 {

namespace md = turbolbm::model;
using turbolbm_m55::PF;
using turbolbm_m55::PG;
using turbolbm_m55::PI;
using turbolbm_m55::PW;
using turbolbm::test::m54::Dims;
using turbolbm::test::m54::FsKind;
using turbolbm::test::m54::index_of;

inline bool is_16bit(md::Elem e) { return e != md::Elem::f32; }

inline std::filesystem::path results_dir() { return turbolbm_m08::output_dir("m5_11"); }

inline md::ModelConfig config_combo(const std::string& lattice, md::Elem elem, const Dims& d, const turbolbm_m55::Par& p, bool deterministic = true, bool with_free_surface = true) {
    const turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{lattice.c_str(), d}, turbolbm_m13b::Coll::srt, elem, md::WallMode::one_step};
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    if (with_free_surface) cfg.modules.push_back("free_surface");
    cfg.storage["f"] = elem;
    cfg.deterministic = deterministic;
    if (!with_free_surface) return cfg;
    cfg.params["sigma"] = md::ParamValue{{p.sigma}, false};
    cfg.params["velocity_clamp"] = md::ParamValue{{p.clamp}, false};
    cfg.params["mark_epsilon"] = md::ParamValue{{p.eps}, false};
    cfg.params["body_force"] = md::ParamValue{{p.force[0], p.force[1], p.force[2]}, false};
    return cfg;
}

inline turbolbm_m54::Single& rig_a1(const std::string& lattice, md::Elem elem, bool deterministic) {
    static std::map<std::string, std::unique_ptr<turbolbm_m54::Single>> cache;
    const std::string k = lattice + " " + elem_name(elem) + (deterministic ? " det" : " perm");
    auto it = cache.find(k);
    if (it == cache.end()) it = cache.emplace(k, std::make_unique<turbolbm_m54::Single>(config_combo(lattice, elem, {12, 12, 12}, turbolbm_m55::Par{}, deterministic))).first;
    return *it->second;
}

inline float mul_nofuse(float a, float b) {
    volatile float p = a * b;
    return p;
}

struct P0Counts {
    std::size_t updated = 0, fluid = 0, interface = 0;
    std::size_t dev_vs_replica = 0;
    std::size_t others_changed = 0;
    std::size_t rho_bad = 0;
    std::size_t f_a_vs_d = 0, f_ord_vs_d = 0, i_old_vs_new = 0;
    std::size_t rho_one_first_vs_dev = 0;
    std::size_t rho_rev_vs_dev = 0;
    std::size_t mism_fluid = 0, mism_iface = 0;
    std::size_t mism_expl_fma = 0, mism_expl_rev = 0;
    std::size_t rho_pre_vs_dev = 0;
};

inline P0Counts run_p0_check(turbolbm_m54::Single& s, const std::string& lname) {
    constexpr std::uint32_t kL = 12;
    const turbolbm::Lattice& lat = turbolbm::lattice(lname);
    const std::size_t Q = static_cast<std::size_t>(lat.q);
    const Dims d{kL, kL, kL};
    const std::size_t N = static_cast<std::size_t>(kL) * kL * kL;
    std::uint64_t st = 0x9E3779B97F4A7C15ull;
    const auto uni = [&]() {
        std::uint64_t z = (st += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    };
    turbolbm_m54::Case c;
    c.dims = d;
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < kL; ++z)
        for (std::uint32_t y = 0; y < kL; ++y)
            for (std::uint32_t x = 0; x < kL; ++x) {
                const std::size_t n = index_of(d, x, y, z);
                if (x == 0 || x == kL - 1) {
                    c.kind[n] = FsKind::wall;
                    continue;
                }
                if (z == 0 || z == 7) c.phi_in[n] = 0.2f + 0.6f * uni();
                else if (z >= 1 && z <= 6) c.phi_in[n] = 1.0f;
            }
    s.load(c);
    s.drv.setup();
    const turbolbm_m55::Words W(s.built.registry);
    const std::vector<std::byte> words = s.drv.read_field("celltype");
    std::vector<std::uint8_t> phase(N);
    std::size_t nf = 0, ni = 0;
    for (std::size_t n = 0; n < N; ++n) {
        phase[n] = static_cast<std::uint8_t>(W.value(words, n, "phase"));
        nf += phase[n] == PF ? 1u : 0u;
        ni += phase[n] == PI ? 1u : 0u;
    }
    REQUIRE_MESSAGE((nf == 720 && ni == 240), "the rig state has " << nf << " fluid and " << ni << " interface cells (expected 720 and 240)");
    const std::vector<float> phi = turbolbm_m54::f32_of_bytes(s.drv.read_field("fill_level"));

    std::vector<float> mass(N, 0.0f), mex(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        if (phase[n] == PF) mass[n] = 2.0f + 1.999f * uni();
        else if (phase[n] == PI) mass[n] = 0.1f + 0.8f * uni();
        mex[n] = static_cast<float>(static_cast<int>(101.0f * uni())) * 1.1920928955078125e-07f / static_cast<float>(Q - 1);
    }
    std::vector<float> v(Q * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const float pick = uni();
        const float amp = pick < 0.5f ? 1e-3f : (pick < 0.75f ? 5e-2f : 1.0f);
        for (std::size_t k = 0; k < Q; ++k) {
            const float a_k = (amp == 1.0f && (k & 1u) != 0u) ? 1e-5f : amp;
            v[k * N + n] = (uni() - 0.5f) * 2.0f * a_k;
        }
    }
    s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(mass));
    s.drv.write_field("excess_mass", turbolbm_m54::bytes_of_f32(mex));
    s.drv.write_incoming("f", v);
    const turbolbm_m55::Views vw = turbolbm_m55::read_views(s.drv);
    REQUIRE(vw.in.size() == Q * N);
    REQUIRE(vw.out.size() == Q * N);
    turbolbm_m55::run_pass(s.drv, "p0");
    const std::vector<float> after = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    REQUIRE(after.size() == N);

    const auto nbr = [&](std::size_t n, std::size_t k) {
        const std::uint32_t x = static_cast<std::uint32_t>(n % kL), y = static_cast<std::uint32_t>((n / kL) % kL), z = static_cast<std::uint32_t>(n / (kL * kL));
        const auto w = [&](std::uint32_t q, int dq) { return static_cast<std::uint32_t>((static_cast<int>(q) + dq + static_cast<int>(kL)) % static_cast<int>(kL)); };
        return index_of(d, w(x, lat.c[k][0]), w(y, lat.c[k][1]), w(z, lat.c[k][2]));
    };
    const auto rho_of = [&](const std::vector<float>& in, std::size_t n) {
        float sum = in[n];
        for (std::size_t k = 1; k < Q; ++k) sum = sum + in[k * N + n];
        return sum + 1.0f;
    };
    const auto rho_rev_of = [&](const std::vector<float>& in, std::size_t n) {
        float sum = in[(Q - 1) * N + n];
        for (std::size_t k = Q - 1; k-- > 0;) sum = sum + in[k * N + n];
        return sum + 1.0f;
    };
    const auto rho_one_first_of = [&](const std::vector<float>& in, std::size_t n) {
        float sum = 1.0f;
        for (std::size_t k = 0; k < Q; ++k) sum = sum + in[k * N + n];
        return sum;
    };
    P0Counts r;
    std::vector<float> rho_t_of(N, 0.0f), rho_pre_of(N, 0.0f), rho_rev_of_v(N, 0.0f), m_fma_of(N, 0.0f), m_rev_of(N, 0.0f), m_strict_of(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        if (phase[n] != PF && phase[n] != PI) {
            r.others_changed += std::memcmp(&after[n], &mass[n], 4) != 0 ? 1u : 0u;
            continue;
        }
        ++r.updated;
        float smex = 0.0f, sex = 0.0f, sex_fma = 0.0f;
        for (std::size_t k = 1; k < Q; ++k) {
            const std::size_t y = nbr(n, k);
            smex += mex[y];
            float a = 0.0f;
            if (phase[y] == PW) a = 0.0f;
            else if (phase[y] == PF || phase[n] == PF) a = 1.0f;
            else if (phase[y] == PI) a = 0.5f * (phi[n] + phi[y]);
            const float dl = vw.in[static_cast<std::size_t>(lat.opp[k]) * N + n] - vw.out[k * N + n];
            sex += (a != 0.0f) ? mul_nofuse(a, dl) : 0.0f;
            sex_fma = (a != 0.0f) ? std::fma(a, dl, sex_fma) : sex_fma;
        }
        const float rho_t = rho_of(vw.in, n);
        rho_t_of[n] = rho_t;
        rho_pre_of[n] = rho_of(v, n);
        rho_rev_of_v[n] = rho_rev_of(vw.in, n);
        const float m_A = mass[n] + (smex + sex);
        const float m_old = (mass[n] + smex) + sex;
        if (phase[n] == PF) {
            ++r.fluid;
            const float m_D = (mass[n] - rho_t) + (smex + sex);
            const float m_ord = ((mass[n] - rho_t) + smex) + sex;
            r.dev_vs_replica += std::memcmp(&after[n], &m_D, 4) != 0 ? 1u : 0u;
            m_strict_of[n] = m_D;
            m_fma_of[n] = (mass[n] - rho_t) + (smex + sex_fma);
            m_rev_of[n] = (mass[n] - rho_rev_of_v[n]) + (smex + sex);
            r.f_a_vs_d += std::memcmp(&m_A, &m_D, 4) != 0 ? 1u : 0u;
            r.f_ord_vs_d += std::memcmp(&m_ord, &m_D, 4) != 0 ? 1u : 0u;
        } else {
            ++r.interface;
            r.dev_vs_replica += std::memcmp(&after[n], &m_A, 4) != 0 ? 1u : 0u;
            m_strict_of[n] = m_A;
            m_fma_of[n] = mass[n] + (smex + sex_fma);
            m_rev_of[n] = m_A;
            r.i_old_vs_new += std::memcmp(&m_old, &m_A, 4) != 0 ? 1u : 0u;
        }
    }
    turbolbm_m55::run_fused(s.drv);
    const std::vector<float> rho_field = turbolbm_m54::f32_of_bytes(s.drv.read_field("rho"));
    REQUIRE(rho_field.size() == N);
    for (std::size_t n = 0; n < N; ++n)
        if (phase[n] == PF) {
            r.rho_bad += std::memcmp(&rho_field[n], &rho_t_of[n], 4) != 0 ? 1u : 0u;
            r.rho_pre_vs_dev += std::memcmp(&rho_field[n], &rho_pre_of[n], 4) != 0 ? 1u : 0u;
            r.rho_rev_vs_dev += std::memcmp(&rho_field[n], &rho_rev_of_v[n], 4) != 0 ? 1u : 0u;
            const float one_first = rho_one_first_of(vw.in, n);
            r.rho_one_first_vs_dev += std::memcmp(&rho_field[n], &one_first, 4) != 0 ? 1u : 0u;
        }
    for (std::size_t n = 0; n < N; ++n) {
        if (phase[n] != PF && phase[n] != PI) continue;
        if (std::memcmp(&after[n], &m_strict_of[n], 4) == 0) continue;
        (phase[n] == PF ? r.mism_fluid : r.mism_iface) += 1;
        r.mism_expl_fma += std::memcmp(&after[n], &m_fma_of[n], 4) == 0 ? 1u : 0u;
        r.mism_expl_rev += std::memcmp(&after[n], &m_rev_of[n], 4) == 0 ? 1u : 0u;
    }
    return r;
}

inline constexpr std::array<double, 3> kMovingU0{0.05, 0.03, 0.02};

struct DropResult {
    double max_D = 0.0, late = 0.0;
    std::array<double, 3> u_mean{0.0, 0.0, 0.0};
    std::size_t n_fluid_end = 0;
    std::vector<double> drift;
    int every = 10;
    std::size_t pops_checked = 0, pops_not_exact = 0;
};
inline DropResult run_drop_series(const std::string& lattice, md::Elem elem, bool deterministic, int steps, double eps, const std::filesystem::path& csv, const std::array<double, 3>& u0 = {0.0, 0.0, 0.0}, int every = 10) {
    constexpr std::uint32_t L = 32;
    turbolbm_m55::Par par;
    par.eps = eps;
    md::ModelConfig cfg = config_combo(lattice, elem, {L, L, L}, par, deterministic);
    cfg.params["omega"] = md::ParamValue{{1.0 / 0.56}, false};
    turbolbm_m54::Single s(cfg);
    turbolbm_m54::Case c;
    c.dims = {L, L, L};
    const std::size_t N = static_cast<std::size_t>(L) * L * L;
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t n = 0; n < N; ++n) c.u[a * N + n] = static_cast<float>(u0[a]);
    for (std::uint32_t z = 0; z < L; ++z)
        for (std::uint32_t y = 0; y < L; ++y)
            for (std::uint32_t x = 0; x < L; ++x) {
                constexpr int S = 8;
                int inside = 0;
                for (int k = 0; k < S; ++k)
                    for (int j = 0; j < S; ++j)
                        for (int ii = 0; ii < S; ++ii) {
                            const double px = x - 0.5 + (ii + 0.5) / S - 15.5, py = y - 0.5 + (j + 0.5) / S - 15.5, pz = z - 0.5 + (k + 0.5) / S - 15.5;
                            inside += px * px + py * py + pz * pz < 100.0 ? 1 : 0;
                        }
                c.phi_in[index_of(c.dims, x, y, z)] = static_cast<float>(inside) / static_cast<float>(S * S * S);
            }
    s.load(c);
    s.drv.setup();
    DropResult r;
    if (u0[0] != 0.0 || u0[1] != 0.0 || u0[2] != 0.0) {
        const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
        const std::vector<float> in = s.drv.incoming("f");
        REQUIRE(in.size() == static_cast<std::size_t>(lat.q) * N);
        for (std::size_t k = 0; k < static_cast<std::size_t>(lat.q); ++k) {
            const float ref = static_cast<float>(turbolbm_m54::feq_shifted(lat, static_cast<int>(k), 1.0, u0));
            for (std::size_t n = 0; n < N; ++n)
                if (c.phi_in[n] == 1.0f) {
                    ++r.pops_checked;
                    r.pops_not_exact += std::memcmp(&in[k * N + n], &ref, 4) != 0 ? 1u : 0u;
                }
        }
    }
    const turbolbm_m56::DSeries ds = turbolbm_m56::run_d_series(s.drv, steps, every, csv);
    r.max_D = ds.max_D;
    r.every = every;
    r.drift = ds.drift;
    const std::size_t i_end = static_cast<std::size_t>(steps / every) - 1;
    r.late = steps >= 1000 ? ds.drift[i_end] - ds.drift[static_cast<std::size_t>(1000 / every) - 1] : 0.0;
    if (u0[0] != 0.0 || u0[1] != 0.0 || u0[2] != 0.0) {
        const turbolbm_m55::Words W(s.built.registry);
        const std::vector<std::byte> words = s.drv.read_field("celltype");
        const std::vector<float> u = turbolbm_m54::f32_of_bytes(s.drv.read_field("u"));
        REQUIRE(u.size() == 3 * N);
        for (std::size_t n = 0; n < N; ++n)
            if (W.value(words, n, "phase") == PF) {
                ++r.n_fluid_end;
                for (std::size_t a = 0; a < 3; ++a) r.u_mean[a] += u[a * N + n];
            }
        for (std::size_t a = 0; a < 3; ++a) r.u_mean[a] /= static_cast<double>(std::max<std::size_t>(r.n_fluid_end, 1));
    }
    return r;
}

inline std::ofstream open_run_csv(const std::filesystem::path& p, const char* header) {
    static std::set<std::string> started;
    const bool first = started.insert(p.string()).second;
    std::ofstream out(p, first ? std::ios::trunc : std::ios::app);
    if (first) out << header << '\n';
    return out;
}

}
