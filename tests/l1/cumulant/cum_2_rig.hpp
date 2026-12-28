#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include "model/collision_cum/cum_ref.hpp"
#include "rgl_2_rig.hpp"

namespace turbolbm_cum2 {

using namespace turbolbm_rgl2;
namespace cm = turbolbm::model::cum;

inline std::string elem_of(const std::string& storage) { return storage.size() > 4 && storage.substr(4) == "_sr" ? storage.substr(0, 4) : storage; }

inline Setup cum_box(const char* storage = "f32", const char* lattice = "D3Q27") {
    Setup s;
    s.shape = {24, 16, 8};
    s.lattice = lattice;
    s.storage = storage;
    s.tau0 = 0.6;
    s.wale = std::nullopt;
    s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}, {"z-", cond("Wall")}, {"z+", cond("Wall")}};
    s.rho = "1 + 0.01*cos(2*pi*x/24)";
    s.u = "0.04*(sin(2*pi*x/24)*cos(2*pi*y/16) + 0.3*cos(2*pi*z/8)), -0.04*cos(2*pi*x/24)*sin(2*pi*y/16), 0.02*sin(2*pi*x/24)*sin(2*pi*z/8)";
    return s;
}

inline ol::Simulation make_cum(const Setup& s, std::optional<double> bulk = std::nullopt) {
    ol::Options o = options_of(s);
    o.collision.kind = "CUMULANT";
    o.collision.bulk_rate = bulk;
    ol::Simulation sim(o);
    declare(sim, s);
    return sim;
}

inline void cell_state(const Raw& r, std::uint64_t n, bool forced, const std::array<double, 3>& F, float& rho, std::array<float, 3>& u, std::array<float, 27>& pop_dir) {
    const turbolbm::Lattice& lat = *r.lat;
    for (int k = 0; k < lat.q; ++k) pop_dir[static_cast<std::size_t>(k)] = r.in(k, n);
    float s = pop_dir[0];
    for (int k = 1; k < lat.q; ++k) s = s + pop_dir[static_cast<std::size_t>(k)];
    rho = s + 1.0f;
    for (int a = 0; a < 3; ++a) {
        float j = 0.0f;
        bool first = true;
        for (int i = 1; i < lat.q; i += 2) {
            const int ci = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            if (ci == 0) continue;
            const int pp = ci > 0 ? i : lat.opp[static_cast<std::size_t>(i)];
            const int mm = lat.opp[static_cast<std::size_t>(pp)];
            j = first ? pop_dir[static_cast<std::size_t>(pp)] - pop_dir[static_cast<std::size_t>(mm)] : (j + pop_dir[static_cast<std::size_t>(pp)]) - pop_dir[static_cast<std::size_t>(mm)];
            first = false;
        }
        float v = j / rho;
        if (forced) v = v + static_cast<float>(F[static_cast<std::size_t>(a)]) / (2.0f * rho);
        u[static_cast<std::size_t>(a)] = v;
    }
}

struct CumStep {
    std::size_t cells = 0, outside = 0, identical = 0, values = 0;
    double max_f = 0.0, max_diff = 0.0, max_change = 0.0;
};

inline CumStep cum_step_check(const Setup& s, std::optional<double> bulk) {
    ol::Simulation sim = make_cum(s, bulk);
    sim.run(5);
    const Raw r0 = read_raw(sim, elem_of(s.storage));
    const Cells ct = read_cells(sim);
    const auto cfg = ol::SimulationTestAccess::impl(sim).build_config();
    const float omega = static_cast<float>(cfg.params.at("omega").v[0]);
    const float w2 = static_cast<float>(cfg.params.at("cum_omega_bulk").v[0]);
    sim.run(1);
    const Raw r1 = read_raw(sim, elem_of(s.storage));
    REQUIRE(r1.step == r0.step + 1u);
    const std::vector<float> dev = outgoing_view(r1, ct);
    const bool forced = s.body_force.has_value();
    const std::array<double, 3> F = forced ? *s.body_force : std::array<double, 3>{0, 0, 0};
    const std::array<float, 3> Ff = {static_cast<float>(F[0]), static_cast<float>(F[1]), static_cast<float>(F[2])};
    CumStep R;
    const auto Q = static_cast<std::size_t>(r0.lat->q);
    std::vector<std::array<float, 27>> refs(r0.N);
    for (std::uint64_t n = 0; n < r0.N; ++n) {
        if (ct.kind[n] != K::fluid) continue;
        float rho = 0.0f;
        std::array<float, 3> u{};
        std::array<float, 27> pop{};
        cell_state(r0, n, forced, F, rho, u, pop);
        refs[n] = Q == 19 ? cm::collide_shifted_q19<float>(pop, rho, u, forced ? Ff.data() : nullptr, omega, w2) : cm::collide_shifted<float>(pop, rho, u, forced ? Ff.data() : nullptr, omega, w2);
        for (std::size_t k = 0; k < Q; ++k) {
            R.max_f = std::max(R.max_f, static_cast<double>(std::fabs(refs[n][k])));
            R.max_change = std::max(R.max_change, static_cast<double>(std::fabs(refs[n][k] - pop[k])));
        }
        ++R.cells;
    }
    for (std::uint64_t n = 0; n < r0.N; ++n) {
        if (ct.kind[n] != K::fluid) continue;
        for (std::size_t k = 0; k < Q; ++k) {
            const float d = dev[k * r0.N + n], h = refs[n][k];
            const double diff = std::fabs(static_cast<double>(d) - static_cast<double>(h));
            R.max_diff = std::max(R.max_diff, diff);
            R.identical += bits(d) == bits(h) ? 1u : 0u;
            ++R.values;
            if (!(diff <= 4e-7 * R.max_f + 1e-9)) ++R.outside;
        }
    }
    return R;
}

}
