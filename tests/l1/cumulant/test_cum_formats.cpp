#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "cum_2_rig.hpp"

using namespace turbolbm_cum2;

namespace {

std::string rnd(int salt) {
    const std::string a = "sin(x*12.9898 + y*78.233 + z*37.719 + " + std::to_string(salt) + ")*43758.5453";
    return "(" + a + " - floor(" + a + "))";
}

ol::Simulation make_kind(const Setup& s, const std::string& kind) {
    if (kind == "CUMULANT") return make_cum(s);
    ol::Options o = options_of(s);
    o.collision.kind = kind == "CUMULANT_D3Q19" ? "CUMULANT" : kind;
    if (kind == "CUMULANT_D3Q19") o.lattice = "D3Q19";
    ol::Simulation sim(o);
    declare(sim, s);
    return sim;
}

Setup box(const char* storage, bool walls) {
    Setup s;
    s.lattice = "D3Q27";
    s.shape = {16, 16, 16};
    s.storage = storage;
    s.tau0 = 0.6;
    s.wale = std::nullopt;
    if (walls) {
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}, {"z-", cond("Wall")}, {"z+", cond("Wall")}};
        s.extra = [](ol::Simulation& sim) {
            for (int b = 0; b < 2; ++b) {
                ol::ShapeSpec sh;
                sh.type = "Box";
                sh.args = {{"lo", {4.0 + 6.0 * b, 4.0 + 5.0 * b, 4.0}}, {"hi", {7.0 + 6.0 * b, 7.0 + 5.0 * b, 8.0}}};
                sim.geometry_add(sh, "wall");
            }
        };
    }
    return s;
}

double mass_drift(const std::string& kind, const char* storage, int seed) {
    Setup s = box(storage, true);
    s.rho = "1 + 0.01*(2*" + rnd(seed) + " - 1)";
    s.u = "0.03*(2*" + rnd(seed + 1) + " - 1), 0.03*(2*" + rnd(seed + 2) + " - 1), 0.03*(2*" + rnd(seed + 3) + " - 1)";
    ol::Simulation sim = make_kind(s, kind);
    const Cells ct = read_cells(sim);
    const auto mass = [&] {
        const Raw r = read_raw(sim, elem_of(storage));
        double m = 0.0;
        for (std::uint64_t n = 0; n < r.N; ++n) {
            if (ct.kind[n] != K::fluid) continue;
            m += 1.0;
            for (int k = 0; k < r.lat->q; ++k) m += static_cast<double>(r.in(k, n));
        }
        return m;
    };
    const double m0 = mass();
    double worst = 0.0;
    for (int t = 0; t < 4; ++t) {
        sim.run(250);
        const double m = mass();
        if (!std::isfinite(m)) return 1e30;
        worst = std::max(worst, std::fabs(m - m0) / m0);
    }
    return worst;
}

double momentum_drift(const std::string& kind, const char* storage, int seed) {
    Setup s = box(storage, false);
    s.rho = "1";
    s.u = "0.03 + 0.02*(2*" + rnd(seed) + " - 1), 0.02 + 0.02*(2*" + rnd(seed + 1) + " - 1), 0.01 + 0.02*(2*" + rnd(seed + 2) + " - 1)";
    ol::Simulation sim = make_kind(s, kind);
    const auto momentum = [&](double& mass) {
        const Raw r = read_raw(sim, elem_of(storage));
        std::array<double, 3> p{0, 0, 0};
        mass = static_cast<double>(r.N);
        for (std::uint64_t n = 0; n < r.N; ++n)
            for (int k = 0; k < r.lat->q; ++k) {
                const double g = static_cast<double>(r.in(k, n));
                mass += g;
                for (int a = 0; a < 3; ++a) p[static_cast<std::size_t>(a)] += static_cast<double>(r.lat->c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]) * g;
            }
        return p;
    };
    double m0 = 0.0, m = 0.0;
    const std::array<double, 3> p0 = momentum(m0);
    double worst = 0.0;
    for (int t = 0; t < 4; ++t) {
        sim.run(250);
        const std::array<double, 3> p = momentum(m);
        double d = 0.0;
        for (std::size_t a = 0; a < 3; ++a) d += (p[a] - p0[a]) * (p[a] - p0[a]);
        if (!std::isfinite(d)) return 1e30;
        worst = std::max(worst, std::sqrt(d) / (m0 * 0.05));
    }
    return worst;
}

struct Symmetry {
    double u100 = 0, u1000 = 0, r100 = 0, r1000 = 0, rms1000 = 0;
};

Symmetry symmetry(const std::string& kind) {
    const int N = 16;
    const auto field = [&](bool mirrored) {
        const std::string zz = mirrored ? "(" + std::to_string(N - 1) + " - z)" : "z";
        const std::string pi2 = "2*pi/16";
        const std::string ux = "0.02*sin(" + pi2 + "*x)*cos(" + pi2 + "*y)*cos(2*" + pi2 + "*" + zz + ") + 0.01*cos(3*" + pi2 + "*x)";
        const std::string uy = "0.02*cos(2*" + pi2 + "*x)*sin(" + pi2 + "*y)";
        const std::string uz = "0.02*sin(" + pi2 + "*x)*sin(" + pi2 + "*" + zz + ")";
        return ux + ", " + uy + ", " + (mirrored ? "-(" + uz + ")" : uz);
    };
    const auto run = [&](bool mirrored) {
        Setup s = box("f32", false);
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}, {"z-", cond("Wall")}, {"z+", cond("Wall")}};
        s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        s.rho = "1";
        s.u = field(mirrored);
        ol::Simulation sim = make_kind(s, kind);
        const Cells ct = read_cells(sim);
        std::array<std::pair<Field, Field>, 2> out;
        sim.run(100);
        out[0] = {read_field(sim, "u"), read_field(sim, "rho")};
        sim.run(900);
        out[1] = {read_field(sim, "u"), read_field(sim, "rho")};
        return std::make_pair(out, ct);
    };
    const auto a = run(false), b = run(true);
    Symmetry r;
    for (int t = 0; t < 2; ++t) {
        double nu = 0, du = 0, nr = 0, dr = 0;
        const Field& ua = a.first[static_cast<std::size_t>(t)].first;
        const Field& ub = b.first[static_cast<std::size_t>(t)].first;
        const Field& ra = a.first[static_cast<std::size_t>(t)].second;
        const Field& rb = b.first[static_cast<std::size_t>(t)].second;
        const std::uint32_t nz = ua.shape[2], ny = ua.shape[1];
        for (std::uint32_t k = 0; k < nz; ++k)
            for (std::uint32_t j = 0; j < ny; ++j)
                for (std::uint32_t i = 0; i < ua.shape[0]; ++i) {
                    if (a.second.kind[a.second.index(i, j, k)] != K::fluid) continue;
                    const std::uint32_t km = nz - 1 - k;
                    for (std::uint32_t c = 0; c < ua.comps; ++c) {
                        const double va = static_cast<double>(ua(c, i, j, k)), vb = (c == 2 ? -1.0 : 1.0) * static_cast<double>(ub(c, i, j, km));
                        nu += va * va;
                        du += (va - vb) * (va - vb);
                    }
                    const double qa = static_cast<double>(ra(0, i, j, k)) - 1.0, qb = static_cast<double>(rb(0, i, j, km)) - 1.0;
                    nr += qa * qa;
                    dr += (qa - qb) * (qa - qb);
                }
        (t == 0 ? r.u100 : r.u1000) = std::sqrt(du / nu);
        (t == 0 ? r.r100 : r.r1000) = nr > 0.0 ? std::sqrt(dr / nr) : 0.0;
        if (t == 1) r.rms1000 = std::sqrt(nr / static_cast<double>(ua.shape[0] * ny * nz));
    }
    return r;
}

}

TEST_CASE("mass and momentum of the cumulant collision (reduced form, D3Q27; D3Q19): f32 within the bounds 2.0e-6 and 9.0e-4; SRT control; f16s_sr reported") {
    for (const char* kind : {"SRT", "CUMULANT", "CUMULANT_D3Q19"})
        for (const char* storage : {"f32", "f16s_sr"}) {
            if (std::string(kind) == "SRT" && std::string(storage) != "f32") continue;
            INFO(std::string(kind) << " " << std::string(storage));
            double mass = 0.0, mom = 0.0;
            for (const int seed : {11, 29}) {
                mass = std::max(mass, mass_drift(kind, storage, seed));
                mom = std::max(mom, momentum_drift(kind, storage, seed));
            }
            MESSAGE("[VAL-7 reduced] " << std::string(kind) << " " << std::string(storage) << ": mass drift " << mass << ", momentum drift " << mom);
            CHECK((std::isfinite(mass) && mass < 1e29 && std::isfinite(mom) && mom < 1e29));
            if (std::string(storage) == "f32") {
                CHECK_MESSAGE(mass <= 2.0e-6, "mass drift " << mass);
                CHECK_MESSAGE(mom <= 9.0e-4, "momentum drift " << mom);
            }
        }
}

TEST_CASE("symmetry of the cumulant collision (z mirror image of the forced smooth box, D3Q27 and D3Q19, f32, reduced form): within the bounds (u at 100 and 1000 steps, rho - 1 at 100); SRT control") {
    for (const char* kind : {"SRT", "CUMULANT", "CUMULANT_D3Q19"}) {
        INFO(std::string(kind));
        const Symmetry r = symmetry(kind);
        MESSAGE("[VAL-8 reduced] " << std::string(kind) << ": u " << r.u100 << " / " << r.u1000 << ", rho-1 " << r.r100 << " / " << r.r1000 << " (rms of rho - 1 at step 1000: " << r.rms1000 << ")");
        CHECK(std::isfinite(r.u1000));
        CHECK(r.u100 <= 5.1e-5);
        CHECK(r.u1000 <= 1.5e-4);
        CHECK(r.r100 <= 1.6e-4);
        CHECK(r.rms1000 < 1e-5);
    }
}
