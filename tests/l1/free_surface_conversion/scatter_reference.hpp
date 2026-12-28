#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "model/lattice/lattice.hpp"

namespace turbolbm_m56 {

enum class Fl : std::uint8_t { F, I, G, IF, IG, GI };
constexpr std::uint8_t PH_NONE = 0, PH_F = 1, PH_I = 2, PH_G = 3;
constexpr std::uint8_t MK_NONE = 0, MK_UP = 1, MK_DOWN = 2, MK_NEW = 3;

inline std::uint8_t phase_of(Fl f) {
    switch (f) {
        case Fl::F: return PH_F;
        case Fl::I: case Fl::IF: case Fl::IG: return PH_I;
        default: return PH_G;
    }
}
inline std::uint8_t mark_of(Fl f) {
    switch (f) {
        case Fl::IF: return MK_UP;
        case Fl::IG: return MK_DOWN;
        case Fl::GI: return MK_NEW;
        default: return MK_NONE;
    }
}
inline Fl fl_of(std::uint8_t phase, std::uint8_t mark) {
    if (phase == PH_F && mark == MK_NONE) return Fl::F;
    if (phase == PH_I && mark == MK_NONE) return Fl::I;
    if (phase == PH_G && mark == MK_NONE) return Fl::G;
    if (phase == PH_I && mark == MK_UP) return Fl::IF;
    if (phase == PH_I && mark == MK_DOWN) return Fl::IG;
    if (phase == PH_G && mark == MK_NEW) return Fl::GI;
    throw std::logic_error("invalid combination of phase and mark");
}
inline Fl final_of(Fl f) {
    switch (f) {
        case Fl::IF: return Fl::F;
        case Fl::IG: return Fl::G;
        case Fl::GI: return Fl::I;
        default: return f;
    }
}

class Rng {
public:
    explicit Rng(std::uint64_t seed) : s_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    std::uint64_t next() {
        std::uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
    float range(float a, float b) { return a + (b - a) * uniform(); }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }

private:
    std::uint64_t s_;
};

struct Box {
    int L = 0;
    std::size_t N = 0;
    std::vector<std::array<std::uint32_t, 18>> nb;
    std::array<int, 18> opp{};
    std::vector<Fl> flag;
    std::vector<float> m, phi, mex, rho, u;
    std::vector<std::uint32_t> cnt;
    std::vector<std::uint8_t> was_fi;
    std::vector<std::uint8_t> was_f;
    float eps = 0.0f;

    std::size_t at(int x, int y, int z) const {
        const auto w = [&](int v) { return static_cast<std::size_t>(((v % L) + L) % L); };
        return w(x) + static_cast<std::size_t>(L) * (w(y) + static_cast<std::size_t>(L) * w(z));
    }
};

inline void build_topology(Box& b, int L) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    b.L = L;
    b.N = static_cast<std::size_t>(L) * L * L;
    b.nb.assign(b.N, {});
    for (int k = 1; k < 19; ++k) b.opp[static_cast<std::size_t>(k - 1)] = lat.opp[static_cast<std::size_t>(k)] - 1;
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const std::size_t n = b.at(x, y, z);
                for (int k = 1; k < 19; ++k) {
                    const auto& c = lat.c[static_cast<std::size_t>(k)];
                    b.nb[n][static_cast<std::size_t>(k - 1)] = static_cast<std::uint32_t>(b.at(x + c[0], y + c[1], z + c[2]));
                }
            }
}

inline Box make_box(int L, std::uint64_t seed) {
    Box b;
    build_topology(b, L);
    Rng r(seed);
    const std::size_t N = b.N;
    std::vector<float> s(N, 1.0f);
    for (int sph = 0; sph < 4; ++sph) {
        const float cx = r.range(0.0f, static_cast<float>(L)), cy = r.range(0.0f, static_cast<float>(L)), cz = r.range(0.0f, static_cast<float>(L));
        const float rad = r.range(1.0f, static_cast<float>(L) / 3.0f);
        for (int z = 0; z < L; ++z)
            for (int y = 0; y < L; ++y)
                for (int x = 0; x < L; ++x) {
                    const auto d = [&](int v, float c) { const float a = std::fabs(static_cast<float>(v) - c); return std::min(a, static_cast<float>(L) - a); };
                    const float dx = d(x, cx), dy = d(y, cy), dz = d(z, cz);
                    const std::size_t n = b.at(x, y, z);
                    s[n] = std::min(s[n], std::sqrt(dx * dx + dy * dy + dz * dz) - rad);
                }
    }
    b.flag.assign(N, Fl::G);
    for (std::size_t n = 0; n < N; ++n) {
        s[n] += r.range(-0.6f, 0.6f);
        b.flag[n] = (s[n] < 0.0f && !(s[n] > 2.5f)) ? Fl::F : Fl::G;
    }
    const std::vector<Fl> f0 = b.flag;
    for (std::size_t n = 0; n < N; ++n)
        if (f0[n] == Fl::G)
            for (std::size_t q = 0; q < 18; ++q)
                if (f0[b.nb[n][q]] == Fl::F) {
                    b.flag[n] = Fl::I;
                    break;
                }
    b.m.assign(N, 0.0f);
    b.phi.assign(N, 0.0f);
    b.mex.assign(N, 0.0f);
    b.rho.assign(N, 0.0f);
    b.u.assign(3 * N, 0.0f);
    b.cnt.assign(N, 0u);
    for (std::size_t n = 0; n < N; ++n) {
        if (b.flag[n] == Fl::G) continue;
        b.rho[n] = r.range(0.95f, 1.05f);
        b.phi[n] = b.flag[n] == Fl::F ? 1.0f : r.range(0.1f, 0.9f);
        b.m[n] = b.phi[n] * b.rho[n];
        for (std::size_t a = 0; a < 3; ++a) b.u[a * N + n] = r.range(-0.05f, 0.05f);
    }
    return b;
}

inline std::array<std::size_t, 3> census(const Box& b) {
    std::array<std::size_t, 3> c{0, 0, 0};
    for (const Fl f : b.flag) {
        if (f == Fl::F) ++c[0];
        else if (f == Fl::I) ++c[1];
        else if (f == Fl::G) ++c[2];
        else throw std::logic_error("a transitional type between steps");
    }
    return c;
}

inline std::size_t inv1_violations(const Box& b) {
    std::size_t v = 0;
    for (std::size_t n = 0; n < b.N; ++n)
        if (b.flag[n] == Fl::F)
            for (std::size_t q = 0; q < 18; ++q)
                if (b.flag[b.nb[n][q]] == Fl::G) {
                    ++v;
                    break;
                }
    return v;
}

inline double m_tot(const Box& b) {
    double s = 0.0;
    for (std::size_t n = 0; n < b.N; ++n) s += static_cast<double>(b.m[n]) + static_cast<double>(b.cnt[n]) * static_cast<double>(b.mex[n]);
    return s;
}

struct StepData {
    std::vector<float> fout, rho_new, u_new;
};
inline StepData make_step_data(const Box& b, std::uint64_t seed, int step) {
    Rng r(seed * 1000003ull + static_cast<std::uint64_t>(step) * 7919ull + 17ull);
    StepData d;
    d.fout.resize(b.N * 18);
    for (float& v : d.fout) v = r.range(0.0f, 0.1f);
    d.rho_new.resize(b.N);
    for (float& v : d.rho_new) v = r.range(0.95f, 1.05f);
    d.u_new.resize(3 * b.N);
    for (float& v : d.u_new) v = r.range(-0.05f, 0.05f);
    return d;
}

inline void p1(Box& b, const StepData& d) {
    std::vector<Fl> mark = b.flag;
    std::vector<float> mm = b.m;
    std::vector<std::uint8_t> was_f(b.N, 0u);
    for (std::size_t n = 0; n < b.N; ++n) {
        const Fl t = b.flag[n];
        if (t != Fl::F && t != Fl::I) continue;
        float smex = 0.0f, sex = 0.0f;
        for (std::size_t q = 0; q < 18; ++q) smex += b.mex[b.nb[n][q]];
        bool has_g = false, has_f = false;
        for (std::size_t q = 0; q < 18; ++q) {
            const std::size_t y = b.nb[n][q];
            const Fl ty = b.flag[y];
            has_g = has_g || ty == Fl::G;
            has_f = has_f || ty == Fl::F;
            if (ty == Fl::G && t == Fl::I) continue;
            if (ty == Fl::G && t == Fl::F) throw std::logic_error("INV-1 violated: fluid cell next to gas");
            float a;
            if (t == Fl::F || ty == Fl::F) a = 1.0f;
            else a = 0.5f * (b.phi[n] + b.phi[y]);
            sex += a * (d.fout[y * 18 + static_cast<std::size_t>(b.opp[q])] - d.fout[n * 18 + q]);
        }
        const float rho = d.rho_new[n];
        const float acc = t == Fl::F ? (b.m[n] - rho) + (smex + sex) : b.m[n] + (smex + sex);
        mm[n] = acc;
        was_f[n] = t == Fl::F ? 1u : 0u;
        if (t == Fl::I) {
            if (acc > (1.0f + b.eps) * rho || !has_g) mark[n] = Fl::IF;
            else if (acc < -b.eps * rho || !has_f) mark[n] = Fl::IG;
        }
    }
    for (std::size_t n = 0; n < b.N; ++n) {
        if (b.flag[n] == Fl::F || b.flag[n] == Fl::I) {
            b.m[n] = mm[n];
            b.rho[n] = d.rho_new[n];
            for (std::size_t a = 0; a < 3; ++a) b.u[a * b.N + n] = d.u_new[a * b.N + n];
        }
    }
    b.flag = mark;
    b.was_f = was_f;
}

inline void p2(Box& b) {
    for (std::size_t n = 0; n < b.N; ++n)
        if (b.flag[n] == Fl::IF)
            for (std::size_t q = 0; q < 18; ++q) {
                Fl& y = b.flag[b.nb[n][q]];
                if (y == Fl::IG) y = Fl::I;
                else if (y == Fl::G) y = Fl::GI;
            }
}

inline bool gi_mean(const Box& b, std::size_t n, const std::vector<Fl>& flag, float& rho, std::array<float, 3>& u) {
    float sr = 0.0f;
    std::array<float, 3> su{0.0f, 0.0f, 0.0f};
    std::uint32_t c = 0;
    for (std::size_t q = 0; q < 18; ++q) {
        const std::size_t y = b.nb[n][q];
        const Fl t = flag[y];
        if (t == Fl::F || t == Fl::I || t == Fl::IF) {
            sr += b.rho[y];
            for (std::size_t a = 0; a < 3; ++a) su[a] += b.u[a * b.N + y];
            ++c;
        }
    }
    if (c == 0) return false;
    const float fc = static_cast<float>(c);
    rho = sr / fc;
    for (std::size_t a = 0; a < 3; ++a) u[a] = su[a] / fc;
    return true;
}

inline void p3(Box& b) {
    std::vector<float> rho_new(b.N, 0.0f);
    std::vector<std::array<float, 3>> u_new(b.N);
    std::vector<std::uint8_t> done(b.N, 0);
    for (std::size_t n = 0; n < b.N; ++n)
        if (b.flag[n] == Fl::GI) {
            if (!gi_mean(b, n, b.flag, rho_new[n], u_new[n])) throw std::logic_error("GI cell without qualifying neighbour");
            done[n] = 1;
        }
    for (std::size_t n = 0; n < b.N; ++n)
        if (done[n]) {
            b.rho[n] = rho_new[n];
            for (std::size_t a = 0; a < 3; ++a) b.u[a * b.N + n] = u_new[n][a];
        }
    for (std::size_t n = 0; n < b.N; ++n)
        if (b.flag[n] == Fl::IG)
            for (std::size_t q = 0; q < 18; ++q) {
                Fl& y = b.flag[b.nb[n][q]];
                if (y == Fl::F || y == Fl::IF) y = Fl::I;
            }
}

inline void mass_rules(Fl t, float m, float r, float& m_new, float& ph, float& ex, float eps = 0.0f) {
    if (t == Fl::F) {
        ex = m - r;
        m_new = r;
        ph = 1.0f;
    } else if (t == Fl::G) {
        ex = m;
        m_new = 0.0f;
        ph = 0.0f;
    } else {
        const float lo = eps > 0.0f ? -eps * r : 0.0f;
        const float hi = (1.0f + eps) * r;
        m_new = std::min(std::max(m, lo), hi);
        ex = m - m_new;
        ph = std::min(std::max(0.0f, m_new / r), 1.0f);
    }
}

inline void step_rows(bool was_f, Fl t, float m, float r, float& m_new, float& ph, float& ex, float eps) {
    if (was_f && t == Fl::F) {
        ex = m;
        m_new = r;
        ph = 1.0f;
    } else if (was_f && t == Fl::I) {
        mass_rules(t, r + m, r, m_new, ph, ex, eps);
    } else {
        mass_rules(t, m, r, m_new, ph, ex, eps);
    }
}

inline void p4(Box& b, bool gi_receivers = true) {
    const std::vector<Fl> f0 = b.flag;
    for (std::size_t n = 0; n < b.N; ++n) {
        const Fl t = final_of(f0[n]);
        float mn, ph, ex;
        step_rows(b.was_f.size() > n && b.was_f[n] != 0u, t, b.m[n], b.rho[n], mn, ph, ex, b.eps);
        std::uint32_t c = 0;
        for (std::size_t q = 0; q < 18; ++q) {
            const Fl y = f0[b.nb[n][q]];
            if (y == Fl::F || y == Fl::I || y == Fl::IF || (gi_receivers && y == Fl::GI)) ++c;
        }
        float mex;
        if (c == 0) {
            mn += ex;
            mex = 0.0f;
        } else {
            mex = ex / static_cast<float>(c);
        }
        b.m[n] = mn;
        b.phi[n] = ph;
        b.mex[n] = mex;
        b.cnt[n] = c;
        if (t == Fl::G)
            for (std::size_t a = 0; a < 3; ++a) b.u[a * b.N + n] = 0.0f;
        b.flag[n] = t;
    }
}

struct Live {
    std::vector<std::uint8_t> ph, mk;
};
inline Live live_of(const Box& b) {
    Live l;
    l.ph.resize(b.N);
    l.mk.resize(b.N);
    for (std::size_t n = 0; n < b.N; ++n) {
        l.ph[n] = phase_of(b.flag[n]);
        l.mk[n] = mark_of(b.flag[n]);
    }
    return l;
}
inline std::uint8_t ft_of(std::uint8_t ph, std::uint8_t mk) {
    if (mk == MK_UP) return PH_F;
    if (mk == MK_DOWN) return PH_G;
    if (mk == MK_NEW) return PH_I;
    return ph;
}

inline void live_p2(Live& l, const Box& b, std::size_t n) {
    const bool cand = (l.ph[n] == PH_I && l.mk[n] == MK_DOWN) || (l.ph[n] == PH_G && l.mk[n] == MK_NONE);
    if (!cand) return;
    bool up = false;
    for (std::size_t q = 0; q < 18; ++q) up = up || l.mk[b.nb[n][q]] == MK_UP;
    if (up) l.mk[n] = l.ph[n] == PH_I ? MK_NONE : MK_NEW;
}

inline void live_p3(Live& l, Box& b, std::size_t n) {
    if (!(l.ph[n] == PH_G && l.mk[n] == MK_NEW)) return;
    float sr = 0.0f;
    std::array<float, 3> su{0.0f, 0.0f, 0.0f};
    std::uint32_t c = 0;
    for (std::size_t q = 0; q < 18; ++q) {
        const std::size_t y = b.nb[n][q];
        if ((l.ph[y] == PH_F || l.ph[y] == PH_I) && (l.mk[y] == MK_NONE || l.mk[y] == MK_UP)) {
            sr += b.rho[y];
            for (std::size_t a = 0; a < 3; ++a) su[a] += b.u[a * b.N + y];
            ++c;
        }
    }
    if (c == 0) throw std::logic_error("GI cell without qualifying neighbour");
    const float fc = static_cast<float>(c);
    b.rho[n] = sr / fc;
    for (std::size_t a = 0; a < 3; ++a) b.u[a * b.N + n] = su[a] / fc;
}

inline void live_p4(Live& l, Box& b, std::size_t n) {
    Fl t = final_of(fl_of(l.ph[n] == PH_NONE ? PH_G : l.ph[n], l.mk[n]));
    if (t == Fl::F)
        for (std::size_t q = 0; q < 18; ++q) {
            const std::size_t y = b.nb[n][q];
            if (ft_of(l.ph[y], l.mk[y]) == PH_G) {
                t = Fl::I;
                break;
            }
        }
    float mn, ph, ex;
    step_rows(l.ph[n] == PH_F && l.mk[n] == MK_NONE, t, b.m[n], b.rho[n], mn, ph, ex, b.eps);
    std::uint32_t c = 0;
    for (std::size_t q = 0; q < 18; ++q) {
        const std::uint8_t f = ft_of(l.ph[b.nb[n][q]], l.mk[b.nb[n][q]]);
        if (f == PH_F || f == PH_I) ++c;
    }
    float mex;
    if (c == 0) {
        mn += ex;
        mex = 0.0f;
    } else {
        mex = ex / static_cast<float>(c);
    }
    b.m[n] = mn;
    b.phi[n] = ph;
    b.mex[n] = mex;
    b.cnt[n] = c;
    if (t == Fl::G)
        for (std::size_t a = 0; a < 3; ++a) b.u[a * b.N + n] = 0.0f;
    l.ph[n] = phase_of(t);
    l.mk[n] = MK_NONE;
}

inline bool same_state(const Box& a, const Box& b, std::size_t* signed_zero = nullptr) {
    if (a.N != b.N || a.flag != b.flag) return false;
    bool ok = true;
    const auto cmp = [&](const std::vector<float>& x, const std::vector<float>& y) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (std::memcmp(&x[i], &y[i], 4) == 0) continue;
            if (x[i] == y[i] && signed_zero != nullptr) ++*signed_zero;
            else if (x[i] != y[i]) ok = false;
        }
    };
    cmp(a.m, b.m);
    cmp(a.mex, b.mex);
    cmp(a.phi, b.phi);
    cmp(a.rho, b.rho);
    cmp(a.u, b.u);
    return ok;
}

}
