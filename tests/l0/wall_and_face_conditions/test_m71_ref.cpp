#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "model/boundary15/wf_ref.hpp"
#include "sim/geometry/interpolated.hpp"
#include "sim/geometry/shapes.hpp"

namespace bn = turbolbm::model::bnd15;
namespace geo = turbolbm::sim::geo;

namespace {

struct Mom {
    double rho = 1, j[3] = {0, 0, 0}, pi[6] = {0, 0, 0, 0, 0, 0};
};
const int kPa[6] = {0, 1, 2, 0, 0, 1}, kPb[6] = {0, 1, 2, 1, 2, 2};

Mom moments(const turbolbm::Lattice& lat, const std::vector<double>& f) {
    Mom m;
    double s = 0;
    for (int k = 0; k < lat.q; ++k) {
        s += f[static_cast<std::size_t>(k)];
        for (int a = 0; a < 3; ++a) m.j[a] += bn::comp(lat, k, a) * f[static_cast<std::size_t>(k)];
        for (int p = 0; p < 6; ++p) m.pi[p] += bn::comp(lat, k, kPa[p]) * bn::comp(lat, k, kPb[p]) * f[static_cast<std::size_t>(k)];
    }
    m.rho = 1 + s;
    return m;
}

std::vector<double> random_state(const turbolbm::Lattice& lat, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> d(-1, 1);
    const double rho = 1 + 0.02 * d(rng), u[3] = {0.05 * d(rng), 0.05 * d(rng), lat.dim == 3 ? 0.05 * d(rng) : 0.0};
    std::vector<double> f(static_cast<std::size_t>(lat.q));
    for (int k = 0; k < lat.q; ++k) f[static_cast<std::size_t>(k)] = bn::feq_shifted<double>(lat, k, rho, u[0], u[1], u[2]) + 1e-3 * lat.w[static_cast<std::size_t>(k)] * d(rng);
    return f;
}

}

TEST_CASE("item 1: wet faces, all orientations, random states") {
    std::mt19937_64 rng(15);
    for (const char* name : {"d2q9", "d3q19"}) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        for (int g = 0; g < 2 * lat.dim; ++g)
            for (int kind : {bn::wf_velocity, bn::wf_pressure})
                for (int trial = 0; trial < 20; ++trial) {
                    const std::vector<double> f0 = random_state(lat, rng);
                    std::vector<double> f = f0;
                    std::uniform_real_distribution<double> d(-1, 1);
                    const double ub[3] = {0.04 * d(rng), 0.04 * d(rng), lat.dim == 3 ? 0.04 * d(rng) : 0.0}, rho_b = 1 + 0.01 * d(rng);
                    const bn::WfResult<double> r = bn::wf_rebuild<double>(lat, f.data(), kind, -1, g, ub[0], ub[1], ub[2], rho_b);
                    const Mom m = moments(lat, f);
                    const int ag = g / 2, sg = g % 2 == 0 ? -1 : 1;
                    double rp = 0, r0 = 0;
                    for (int k = 0; k < lat.q; ++k) {
                        const int cn = bn::comp(lat, k, ag) * sg;
                        if (cn > 0) rp += f0[static_cast<std::size_t>(k)] + lat.w[static_cast<std::size_t>(k)];
                        else if (cn == 0) r0 += f0[static_cast<std::size_t>(k)] + lat.w[static_cast<std::size_t>(k)];
                    }
                    if (kind == bn::wf_velocity) {
                        const double un = ub[ag] * sg;
                        CHECK(std::abs(m.rho - (2 * rp + r0) / (1 + un)) < 1e-13);
                        for (int a = 0; a < 3; ++a) CHECK(std::abs(m.j[a] - m.rho * ub[a]) < 1e-13);
                    } else {
                        CHECK(std::abs(m.rho - rho_b) < 1e-13);
                        const double un = (2 * rp + r0) / rho_b - 1;
                        for (int a = 0; a < 3; ++a) CHECK(std::abs(m.j[a] - (a == ag ? rho_b * un * sg : 0.0)) < 1e-13);
                    }
                    std::vector<double> eq(static_cast<std::size_t>(lat.q)), la(static_cast<std::size_t>(lat.q));
                    for (int k = 0; k < lat.q; ++k) eq[static_cast<std::size_t>(k)] = bn::feq_shifted<double>(lat, k, r.rho, r.u[0], r.u[1], r.u[2]);
                    for (int k = 0; k < lat.q; ++k) {
                        const int cn = bn::comp(lat, k, ag) * sg;
                        const int o = lat.opp[static_cast<std::size_t>(k)];
                        la[static_cast<std::size_t>(k)] = cn < 0 ? eq[static_cast<std::size_t>(k)] + f0[static_cast<std::size_t>(o)] - eq[static_cast<std::size_t>(o)] : f0[static_cast<std::size_t>(k)];
                    }
                    const Mom me = moments(lat, eq), ml = moments(lat, la);
                    for (int p = 0; p < 6; ++p) {
                        CHECK(std::abs((m.pi[p] - me.pi[p]) - r.pi[static_cast<std::size_t>(p)]) < 1e-13);
                        CHECK(std::abs((ml.pi[p] - me.pi[p]) - r.pi[static_cast<std::size_t>(p)]) < 1e-13);
                    }
                }
    }
}

TEST_CASE("item 1: free-slip mirror and the rest state of the float twin") {
    std::mt19937_64 rng(16);
    for (const char* name : {"d2q9", "d3q19"}) {
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        for (int s = 0; s < 2 * lat.dim; ++s) {
            std::vector<double> f = random_state(lat, rng);
            bn::wf_rebuild<double>(lat, f.data(), bn::wf_slip, s, -1, 0, 0, 0, 1);
            const Mom m = moments(lat, f);
            const int as = s / 2;
            CHECK(std::abs(m.j[as]) < 1e-15);
            for (int p = 3; p < 6; ++p)
                if (kPa[p] == as || kPb[p] == as) CHECK(std::abs(m.pi[p]) < 1e-15);
            for (int g = 0; g < 2 * lat.dim; ++g) {
                if (g / 2 == as) continue;
                std::vector<double> h = random_state(lat, rng);
                const bn::WfResult<double> r = bn::wf_rebuild<double>(lat, h.data(), bn::wf_velocity, s, g, 0.03, 0.02, lat.dim == 3 ? 0.01 : 0.0, 1);
                CHECK(r.u[static_cast<std::size_t>(as)] == 0.0);
            }
        }
        for (int g = 0; g < 2 * lat.dim; ++g)
            for (int kind : {bn::wf_velocity, bn::wf_pressure, bn::wf_slip}) {
                std::vector<float> z(static_cast<std::size_t>(lat.q), 0.0f);
                const int s = kind == bn::wf_slip ? g : -1, gg = kind == bn::wf_slip ? -1 : g;
                bn::wf_rebuild<float>(lat, z.data(), kind, s, gg, 0.0f, 0.0f, 0.0f, 1.0f);
                for (float v : z) CHECK(std::bit_cast<std::uint32_t>(v) == 0u);
            }
    }
}

TEST_CASE("item 2: sponge closed form, mass change, fixed point, profile") {
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<double> d(-1, 1);
    const turbolbm::Lattice& lat = turbolbm::lattice("d2q9");
    for (int trial = 0; trial < 50; ++trial) {
        const double chi = 1.5 * (d(rng) + 1), rho_f = 1 + 0.01 * d(rng), omega = 1.0 + 0.9 * (d(rng) + 1) / 2;
        const std::array<double, 3> uf{0.05 * d(rng), 0.05 * d(rng), 0};
        double rho = 1 + 0.02 * d(rng);
        std::array<double, 3> j{0.03 * d(rng), 0.03 * d(rng), 0};
        const double rho0 = rho;
        const std::array<double, 3> j0 = j;
        bn::sponge_star<double>(chi, rho_f, uf, rho, j);
        CHECK(std::abs(rho - (rho0 + 0.5 * chi * (rho_f - rho))) < 1e-14);
        for (int a = 0; a < 2; ++a) CHECK(std::abs(j[static_cast<std::size_t>(a)] - (j0[static_cast<std::size_t>(a)] + 0.5 * chi * (rho_f * uf[static_cast<std::size_t>(a)] - j[static_cast<std::size_t>(a)]))) < 1e-14);
        CHECK(std::abs((omega * (rho - rho0) + chi * (rho_f - rho)) - (1 + omega / 2) * chi * (rho_f - rho)) < 1e-14);
        double r2 = rho_f;
        std::array<double, 3> j2{rho_f * uf[0], rho_f * uf[1], 0};
        bn::sponge_star<double>(chi, rho_f, uf, r2, j2);
        CHECK(std::abs(r2 - rho_f) < 1e-15);
        for (int a = 0; a < 2; ++a) CHECK(std::abs(j2[static_cast<std::size_t>(a)] - rho_f * uf[static_cast<std::size_t>(a)]) < 1e-15);
    }
    (void)lat;
    CHECK(bn::sponge_sigma<double>(0.0) == 0.0);
    CHECK(bn::sponge_sigma<double>(1.0) == 0.0);
    CHECK(std::abs(bn::sponge_sigma<double>(0.8) - 1.0) < 1e-15);
    for (double xi = 0.01; xi < 1.0; xi += 0.01) CHECK(bn::sponge_sigma<double>(xi) <= 1.0 + 1e-15);
}

TEST_CASE("item 3: interpolated bounce-back at q = 1/2, continuity, distances of a circle and a sphere") {
    for (float a : {0.1f, -0.03f, 0.0f})
        for (float b : {0.2f, -0.07f, 0.0f}) {
            CHECK(bn::ibb_lt<float>(0.5f, a, b) == a);
            CHECK(bn::ibb_gt<float>(0.5f, a, b) == a);
            CHECK(std::abs(bn::ibb_lt<double>(0.5 - 1e-9, a, b) - bn::ibb_gt<double>(0.5 + 1e-9, a, b)) < 1e-8);
        }
    std::mt19937_64 rng(18);
    std::uniform_real_distribution<double> d(0, 1);
    const geo::ShapePtr circle = geo::cylinder({20.3, 17.6, 0}, 7.35, 2, std::nullopt);
    const geo::ShapePtr sphere = geo::sphere({12.4, 11.7, 10.2}, 5.15);
    const turbolbm::Lattice& l2 = turbolbm::lattice("d2q9");
    const turbolbm::Lattice& l3 = turbolbm::lattice("d3q19");
    std::size_t links = 0;
    double worst = 0;
    const auto exact = [](const geo::Vec3& c0, double R, const geo::Vec3& x, const geo::Vec3& c, bool two_d) {
        double a = 0, b = 0, cc = -R * R;
        for (int i = 0; i < (two_d ? 2 : 3); ++i) {
            const double p = x[static_cast<std::size_t>(i)] - c0[static_cast<std::size_t>(i)];
            a += c[static_cast<std::size_t>(i)] * c[static_cast<std::size_t>(i)];
            b += 2 * p * c[static_cast<std::size_t>(i)];
            cc += p * p;
        }
        return (-b - std::sqrt(b * b - 4 * a * cc)) / (2 * a);
    };
    for (int pass = 0; pass < 2; ++pass) {
        const bool two_d = pass == 0;
        const turbolbm::Lattice& lat = two_d ? l2 : l3;
        const geo::Shape& sh = two_d ? *circle : *sphere;
        const geo::Vec3 c0 = two_d ? geo::Vec3{20.3, 17.6, 0} : geo::Vec3{12.4, 11.7, 10.2};
        const double R = two_d ? 7.35 : 5.15;
        for (int x = 0; x < 40; ++x)
            for (int y = 0; y < 35; ++y)
                for (int z = 0; z < (two_d ? 1 : 22); ++z) {
                    const geo::Vec3 p{double(x), double(y), double(z)};
                    if (sh.inside(p, 1e-6)) continue;
                    for (int k = 1; k < lat.q; ++k) {
                        const auto& c = lat.c[static_cast<std::size_t>(k)];
                        const geo::Vec3 cv{double(c[0]), double(c[1]), double(c[2])};
                        if (!sh.inside({p[0] + cv[0], p[1] + cv[1], p[2] + cv[2]}, 1e-6)) continue;
                        const double q = geo::link_q(sh, p, cv);
                        worst = std::max(worst, std::abs(q - exact(c0, R, p, cv, two_d)));
                        ++links;
                    }
                }
    }
    MESSAGE("links " << links << ", worst |q - q_exact| " << worst);
    CHECK(links > 500);
    CHECK(worst < 1e-9);
    (void)d;
}
