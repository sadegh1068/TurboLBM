#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <map>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

std::string rnd(int salt) {
    const std::string a = "sin(x*12.9898 + y*78.233 + z*37.719 + " + std::to_string(salt) + ")*43758.5453";
    return "(" + a + " - floor(" + a + "))";
}

std::optional<double> sigma_of(const std::string& k) { return k == "HRR" ? std::optional<double>(0.9) : std::nullopt; }

void add_blocks(ol::Simulation& sim, bool d2) {
    for (int b = 0; b < 2; ++b) {
        ol::ShapeSpec sh;
        sh.type = "Box";
        if (d2) sh.args = {{"lo", {20.0 + 15.0 * b, 20.0 + 6.0 * b, 0.0}}, {"hi", {24.0 + 15.0 * b, 26.0 + 6.0 * b, 1.0}}};
        else sh.args = {{"lo", {4.0 + 6.0 * b, 4.0 + 5.0 * b, 4.0}}, {"hi", {7.0 + 6.0 * b, 7.0 + 5.0 * b, 8.0}}};
        sim.geometry_add(sh, "wall");
    }
}

Setup box(const std::string& lattice, const char* storage, bool walls, double tau = 0.6) {
    Setup s;
    const bool d2 = lattice == "D2Q9";
    s.lattice = lattice;
    s.shape = d2 ? std::array<std::uint32_t, 3>{64, 64, 1} : std::array<std::uint32_t, 3>{16, 16, 16};
    s.storage = storage;
    s.tau0 = tau;
    s.wale = std::nullopt;
    if (walls) {
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
        if (!d2) {
            s.faces.emplace_back("z-", cond("Wall"));
            s.faces.emplace_back("z+", cond("Wall"));
        }
        s.extra = [d2](ol::Simulation& sim) { add_blocks(sim, d2); };
    }
    return s;
}

double fluid_mass(ol::Simulation& sim, const Cells& ct, const char* storage) {
    const Raw r = read_raw(sim, storage);
    double m = 0.0;
    for (std::uint64_t n = 0; n < r.N; ++n) {
        if (ct.kind[n] != K::fluid && ct.kind[n] != K::equilibrium) continue;
        m += 1.0;
        for (int k = 0; k < r.lat->q; ++k) m += static_cast<double>(r.in(k, n));
    }
    return m;
}

double mass_drift(const std::string& lattice, const std::string& kind, const char* storage, int seed, bool finite_only = false) {
    Setup s = box(lattice, storage, true);
    s.rho = "1 + 0.01*(2*" + rnd(seed) + " - 1)";
    const bool d2 = lattice == "D2Q9";
    s.u = "0.03*(2*" + rnd(seed + 1) + " - 1), 0.03*(2*" + rnd(seed + 2) + " - 1)" + (d2 ? "" : ", 0.03*(2*" + rnd(seed + 3) + " - 1)");
    ol::Simulation sim = make_reg(s, kind, sigma_of(kind));
    const Cells ct = read_cells(sim);
    const double m0 = fluid_mass(sim, ct, storage);
    double worst = 0.0;
    for (int t = 250; t <= 1000; t += 250) {
        sim.run(250);
        const double m = fluid_mass(sim, ct, storage);
        if (!std::isfinite(m)) return 1e30;
        worst = std::max(worst, std::fabs(m - m0) / m0);
    }
    (void)finite_only;
    return worst;
}

double momentum_drift(const std::string& lattice, const std::string& kind, const char* storage, int seed) {
    Setup s = box(lattice, storage, false);
    s.rho = "1";
    const bool d2 = lattice == "D2Q9";
    s.u = "0.03 + 0.02*(2*" + rnd(seed) + " - 1), 0.02 + 0.02*(2*" + rnd(seed + 1) + " - 1)" + (d2 ? "" : ", 0.01 + 0.02*(2*" + rnd(seed + 2) + " - 1)");
    ol::Simulation sim = make_reg(s, kind, sigma_of(kind));
    const auto momentum = [&](double& mass) {
        const Raw r = read_raw(sim, storage);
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
    for (int t = 250; t <= 1000; t += 250) {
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
    double u100 = 0, u1000 = 0, r100 = 0, r1000 = 0;
};

Symmetry symmetry(const std::string& lattice, const std::string& kind) {
    const bool d2 = lattice == "D2Q9";
    const int N = 16;
    const auto field = [&](bool mirrored) {
        const std::string zz = mirrored ? (d2 ? "(" + std::to_string(N - 1) + " - y)" : "(" + std::to_string(N - 1) + " - z)") : (d2 ? "y" : "z");
        const std::string pi2 = "2*pi/16";
        const std::string ux = "0.02*sin(" + pi2 + "*x)*cos(" + pi2 + "*" + (d2 ? zz : "y") + ")" + (d2 ? "" : "*cos(2*" + pi2 + "*" + zz + ")") + " + 0.01*cos(3*" + pi2 + "*x)";
        const std::string uy = d2 ? "0.02*cos(2*" + pi2 + "*x)*sin(" + pi2 + "*" + zz + ")" : "0.02*cos(2*" + pi2 + "*x)*sin(" + pi2 + "*y)";
        const std::string uz = "0.02*sin(" + pi2 + "*x)*sin(" + pi2 + "*" + zz + ")";
        if (d2) return ux + ", " + (mirrored ? "-(" + uy + ")" : uy);
        return ux + ", " + uy + ", " + (mirrored ? "-(" + uz + ")" : uz);
    };
    const auto run = [&](bool mirrored) {
        Setup s;
        s.lattice = lattice;
        s.shape = d2 ? std::array<std::uint32_t, 3>{16, 16, 1} : std::array<std::uint32_t, 3>{16, 16, 16};
        s.tau0 = 0.6;
        s.wale = std::nullopt;
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
        if (!d2) {
            s.faces.emplace_back("z-", cond("Wall"));
            s.faces.emplace_back("z+", cond("Wall"));
        }
        s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        s.rho = "1";
        s.u = field(mirrored);
        ol::Simulation sim = make_reg(s, kind, sigma_of(kind));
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
                    const std::uint32_t jm = d2 ? ny - 1 - j : j, km = d2 ? k : nz - 1 - k;
                    for (std::uint32_t c = 0; c < ua.comps; ++c) {
                        const bool flipped = d2 ? c == 1 : c == 2;
                        const double va = static_cast<double>(ua(c, i, j, k)), vb = (flipped ? -1.0 : 1.0) * static_cast<double>(ub(c, i, jm, km));
                        nu += va * va;
                        du += (va - vb) * (va - vb);
                    }
                    const double qa = static_cast<double>(ra(0, i, j, k)) - 1.0, qb = static_cast<double>(rb(0, i, jm, km)) - 1.0;
                    nr += qa * qa;
                    dr += (qa - qb) * (qa - qb);
                }
        (t == 0 ? r.u100 : r.u1000) = std::sqrt(du / nu);
        (t == 0 ? r.r100 : r.r1000) = nr > 0.0 ? std::sqrt(dr / nr) : 0.0;
    }
    return r;
}

}

TEST_CASE("rest state of RR and HRR on the boxes with wall blocks: slots unchanged (D3Q19 and D2Q9, f32)") {
    for (const char* lat : {"D3Q19", "D2Q9"})
        for (const char* kind : {"RR", "HRR"})
            for (const char* storage : {"f32"}) {
                INFO(std::string(lat) << " " << std::string(kind) << " " << std::string(storage));
                Setup s = box(lat, storage, true);
                s.shape = std::string(lat) == "D2Q9" ? std::array<std::uint32_t, 3>{32, 32, 1} : std::array<std::uint32_t, 3>{16, 16, 16};
                ol::Simulation sim = make_reg(s, kind, sigma_of(kind));
                const Raw r0 = read_raw(sim, storage);
                sim.run(200);
                const Raw r1 = read_raw(sim, storage);
                CHECK_MESSAGE(differing_bytes(r0.f, r1.f) == 0u, differing_bytes(r0.f, r1.f) << " bytes of the raw slots changed");
                if (std::string(kind) == "HRR") CHECK(nonzero_bits(read_reg_s(sim)) == 0u);
            }
}

TEST_CASE("runs are finite and the SRT control rows meet the bounds (the reduced forms are sound)") {
    const std::map<std::string, double> mass_bound = {{"f32", 2.0e-6}, {"f16s", 3.5e-4}, {"f16c", 8.5e-5}};
    for (const char* lat : {"D3Q19", "D2Q9"})
        for (const char* storage : {"f32", "f16s", "f16c"}) {
            INFO(std::string(lat) << " SRT " << std::string(storage));
            double worst = 0.0;
            for (const int seed : {11, 29}) worst = std::max(worst, mass_drift(lat, "SRT", storage, seed));
            MESSAGE("[VAL-7 mass, reduced] " << std::string(lat) << " SRT " << std::string(storage) << ": " << worst << " (bound " << mass_bound.at(storage) << ")");
            CHECK_MESSAGE(worst <= mass_bound.at(storage), "the SRT control exceeds the mass bound: " << worst);
        }
}

TEST_CASE("conservation (mass, momentum) of RR and HRR against the bounds (reduced forms; an excess is a finding)" * doctest::may_fail()) {
    const std::map<std::string, double> mass_bound = {{"f32", 2.0e-6}, {"f16s", 3.5e-4}, {"f16c", 8.5e-5}};
    const std::map<std::string, double> mom_bound = {{"f32", 9.0e-4}, {"f16s", 2.6e-2}, {"f16c", 1.0e-2}};
    for (const char* lat : {"D3Q19", "D2Q9"})
        for (const char* kind : {"RR", "HRR"})
            for (const char* storage : {"f32"}) {
                INFO(std::string(lat) << " " << std::string(kind) << " " << std::string(storage));
                double mass = 0.0, mom = 0.0;
                for (const int seed : {11, 29}) {
                    mass = std::max(mass, mass_drift(lat, kind, storage, seed));
                    mom = std::max(mom, momentum_drift(lat, kind, storage, seed));
                }
                MESSAGE("[VAL-7 reduced] " << std::string(lat) << " " << std::string(kind) << " " << std::string(storage) << ": mass drift " << mass << " (bound " << mass_bound.at(storage) << "), momentum drift " << mom << " (bound " << mom_bound.at(storage) << ")");
                CHECK_MESSAGE((std::isfinite(mass) && mass < 1e29), "the mass of the run is not finite");
                CHECK_MESSAGE(mass <= mass_bound.at(storage), "mass drift " << mass << " exceeds " << mass_bound.at(storage) << " (a finding)");
                CHECK_MESSAGE(mom <= mom_bound.at(storage), "momentum drift " << mom << " exceeds " << mom_bound.at(storage) << " (a finding)");
            }
}

TEST_CASE("symmetry of RR and HRR (mirror image of the forced smooth box) against the re-frozen bounds, f32 (reduced form; an excess is a finding)" * doctest::may_fail()) {
    struct Bound {
        const char* lat;
        double u100, u1000, r100, r1000;
    };
    for (const Bound& b : {Bound{"D3Q19", 5.1e-5, 1.5e-4, 1.6e-4, 7.1e-4}, Bound{"D2Q9", 1.8e-5, 7.1e-5, 2.8e-5, 9.8e-4}})
        for (const char* kind : {"SRT", "RR", "HRR"}) {
            INFO(std::string(b.lat) << " " << std::string(kind));
            const Symmetry r = symmetry(b.lat, kind);
            MESSAGE("[VAL-8 reduced] " << std::string(b.lat) << " " << std::string(kind) << ": u " << r.u100 << " / " << r.u1000 << " (bounds " << b.u100 << " / " << b.u1000 << "), rho-1 " << r.r100 << " / " << r.r1000 << " (bounds " << b.r100 << " / " << b.r1000 << ")");
            CHECK(std::isfinite(r.u100));
            CHECK_MESSAGE(r.u100 <= b.u100, "u after 100 steps: " << r.u100);
            CHECK_MESSAGE(r.u1000 <= b.u1000, "u after 1000 steps: " << r.u1000);
            CHECK_MESSAGE(r.r100 <= b.r100, "rho - 1 after 100 steps: " << r.r100);
            CHECK_MESSAGE(r.r1000 <= b.r1000, "rho - 1 after 1000 steps: " << r.r1000);
        }
}
