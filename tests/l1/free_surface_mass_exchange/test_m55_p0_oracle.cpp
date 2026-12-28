#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "m55_rig.hpp"

using namespace turbolbm_m55;

namespace {

const Par kA{};
Par par_clamp() { Par p; p.clamp = 0.02; return p; }
Par par_drop(const Oracle& o) { Par p; p.sigma = o.par.sigma; p.force = {o.par.force[0], o.par.force[1], o.par.force[2]}; return p; }

std::vector<char> gas_link_slots(const Oracle& o) {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::vector<char> m(19 * o.N(), 0);
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) m[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * o.N() + n] = 1;
    return m;
}

struct After {
    std::vector<float> in;
    std::vector<float> mass;
};

After run_p0(turbolbm_m54::Single& s, const Oracle& o) {
    start_from(s, o);
    run_pass(s.drv, "p0");
    After a;
    a.in = s.drv.incoming("f");
    a.mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    return a;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, const std::vector<char>* mask = nullptr) {
    REQUIRE(a.size() == b.size());
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (mask == nullptr || (*mask)[i] != 0) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

std::size_t changed_outside(const std::vector<float>& before, const std::vector<float>& after, const std::vector<char>& mask, const std::vector<std::uint8_t>& phase, std::size_t N) {
    std::size_t c = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (mask[i] != 0) continue;
        if (phase[i % N] != PF && phase[i % N] != PI) continue;
        c += std::memcmp(&before[i], &after[i], 4) != 0 ? 1u : 0u;
    }
    return c;
}

void check_mass(const Oracle& o, const After& a, double ulps) {
    std::size_t bad = 0;
    double worst = 0.0;
    for (std::size_t n = 0; n < o.N(); ++n) {
        if (!updated(o.phase, n)) {
            if (std::memcmp(&a.mass[n], &o.mass[n], 4) != 0) ++bad;
            continue;
        }
        const double scale = std::max({std::fabs(o.m_post[n]), std::fabs(static_cast<double>(o.mass[n])), 1e-3});
        const double d = std::fabs(full_mass_after_p0(o.phase[n], a.mass[n], a.in, o.N(), n) - o.m_post[n]);
        worst = std::max(worst, d / (kEps32 * scale));
        if (d > tol_ulps(ulps, scale)) ++bad;
    }
    CHECK_MESSAGE(bad == 0, bad << " cells differ from the oracle mass beyond " << ulps << " ulp; worst " << worst << " ulp");
}

}

TEST_CASE("flat pool at rest, gravity off, sigma 0: every population stays exactly 0, the mass is unchanged, only gas-link slots are written") {
    const Oracle o = load_oracle("rest");
    turbolbm_m54::Single& s = rig(o.d, kA);
    const After a = run_p0(s, o);
    const std::vector<char> gl = gas_link_slots(o);
    std::size_t nz = 0, zero_after = 0, junk_before = 0;
    for (std::size_t i = 0; i < gl.size(); ++i) {
        if (gl[i] == 0) continue;
        ++nz;
        junk_before += o.v_pre[i] == 0.37f ? 1u : 0u;
        zero_after += a.in[i] == 0.0f ? 1u : 0u;
    }
    REQUIRE(nz > 0);
    CHECK(junk_before == nz);
    CHECK_MESSAGE(zero_after == nz, (nz - zero_after) << " of " << nz << " reconstructed rest populations are not 0");
    CHECK(changed_outside(o.v_pre, a.in, gl, o.phase, o.N()) == 0u);
    for (std::size_t n = 0; n < o.N(); ++n)
        if (updated(o.phase, n)) {
            const float want = o.phase[n] == PF ? o.mass[n] - rho_of_in(a.in, o.N(), n) : o.mass[n];
            CHECK_MESSAGE(std::memcmp(&a.mass[n], &want, 4) == 0, "mass of cell " << n << " is " << a.mass[n] << ", expected " << want);
        }
    CHECK(max_abs_diff(a.in, o.v_post) == 0.0);
}

TEST_CASE("flat pool with a uniform velocity: reconstructed populations and masses against the oracle and against the host formula") {
    const Oracle o = load_oracle("unif");
    turbolbm_m54::Single& s = rig(o.d, kA);
    start_from(s, o);
    const Views v = read_views(s.drv);
    run_pass(s.drv, "p0");
    const std::vector<float> in = s.drv.incoming("f");
    const std::vector<float> mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    const std::vector<char> gl = gas_link_slots(o);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");

    const double e_unif = max_abs_diff(in, o.v_post);
    record_measure("unif_oracle", "err", e_unif);
    CHECK_MESSAGE(e_unif <= kBoundUnifOracle, "max |device - oracle| = " << e_unif);
    CHECK(changed_outside(o.v_pre, in, gl, o.phase, o.N()) == 0u);

    std::size_t bad = 0, checked = 0;
    for (std::size_t n = 0; n < o.N(); ++n) {
        if (o.phase[n] != PI) continue;
        for (int k = 1; k < 19; ++k) {
            if (o.phase[nb(o.d, n, k)] != PG) continue;
            const std::size_t slot = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * o.N() + n;
            const double want = host_recon(o, v, n, k, 0.0, {0, 0, 0}, o.par.clamp, 0.0);
            const double scale = std::max({std::fabs(want), std::fabs(static_cast<double>(v.out[static_cast<std::size_t>(k) * o.N() + n])), 0.05});
            ++checked;
            if (std::fabs(static_cast<double>(in[slot]) - want) > tol_ulps(kHostUlps, scale)) ++bad;
        }
    }
    REQUIRE(checked > 300);
    CHECK_MESSAGE(bad == 0, bad << " of " << checked << " reconstructed populations differ from the host formula beyond " << kHostUlps << " ulp");
    check_mass(o, After{in, mass}, kMassUlps);

    CHECK(max_abs_diff(o.v_pre, in, &gl) > 0.3);
}

TEST_CASE("the reconstruction velocity is clamped per component once: velocity 0.10 above the limit 0.02 gives the clamped result, not the unclamped one") {
    const Oracle o = load_oracle("clamp");
    REQUIRE_FALSE(o.v_post_noclamp.empty());
    turbolbm_m54::Single& s = rig(o.d, par_clamp());
    start_from(s, o);
    const Views v = read_views(s.drv);
    run_pass(s.drv, "p0");
    const std::vector<float> in = s.drv.incoming("f");
    const std::vector<char> gl = gas_link_slots(o);
    const double e_clamp = max_abs_diff(in, o.v_post);
    record_measure("clamp_oracle", "err", e_clamp);
    CHECK_MESSAGE(e_clamp <= kBoundClampOracle, "max |device - clamped oracle| = " << e_clamp);
    const double separation = max_abs_diff(o.v_post, o.v_post_noclamp, &gl);
    record_measure("clamp_oracle", "control", separation);
    REQUIRE(separation > 100.0 * kBoundClampOracle);
    CHECK(max_abs_diff(in, o.v_post_noclamp, &gl) > 0.5 * separation);
    std::size_t bad = 0;
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) {
                    const double want = host_recon(o, v, n, k, 0.0, {0, 0, 0}, 0.02, 0.0);
                    const std::size_t slot = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * o.N() + n;
                    if (std::fabs(static_cast<double>(in[slot]) - want) > tol_ulps(kHostUlps, 0.05)) ++bad;
                }
    CHECK_MESSAGE(bad == 0, bad << " reconstructed populations differ from the host formula with the clamp");
}

TEST_CASE("sphere drop, sigma 0.1 and a body force: reconstructed populations and masses against the oracle (Laplace term with the sign, half force in u_rec)") {
    const Oracle o = load_oracle("drop");
    turbolbm_m54::Single& s = rig(o.d, par_drop(o));
    start_from(s, o);
    const Views v = read_views(s.drv);
    run_pass(s.drv, "p0");
    const std::vector<float> in = s.drv.incoming("f");
    const std::vector<float> mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    const std::vector<char> gl = gas_link_slots(o);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::array<double, 3> F{o.par.force[0], o.par.force[1], o.par.force[2]};
    double e = 0.0, s6_plain = 0.0, s6_reduced = 0.0;
    std::size_t checked = 0;
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const std::size_t slot = static_cast<std::size_t>(lat.opp[ku]) * o.N() + n;
                    e = std::max(e, std::fabs(static_cast<double>(in[slot]) - host_recon(o, v, n, k, o.par.sigma, F, o.par.clamp, o.kappa[n])));
                    ++checked;
                    const double rho = o.rho[n];
                    const std::array<double, 3> u{o.u[n], o.u[o.N() + n], o.u[2 * o.N() + n]};
                    const std::array<double, 3> ur{u[0] - F[0] / (2.0 * rho), u[1] - F[1] / (2.0 * rho), u[2] - F[2] / (2.0 * rho)};
                    const double out = v.out[ku * o.N() + n];
                    s6_plain = std::max(s6_plain, std::fabs(out - host_feq_sh(k, rho, u)));
                    s6_reduced = std::max(s6_reduced, std::fabs(out - host_feq_sh(k, rho, ur)));
                }
    REQUIRE(checked > 300);
    MESSAGE("drop: gas-link out view against the own equilibrium at u: " << s6_plain << ", at u - F/(2 rho): " << s6_reduced << "; device against the oracle's v_post: " << max_abs_diff(in, o.v_post));
    CHECK_MESSAGE(s6_reduced < 1e-6, "rig premise: the gas-link out view is the S6 equilibrium with the half-force reduction (error " << s6_reduced << ")");
    record_measure("drop_host", "err", e);
    CHECK_MESSAGE(e <= kBoundDropHost, "max |device - host formula with the oracle's curvature| = " << e << " (bound " << kBoundDropHost << ")");
    const double e_drop_oracle = max_abs_diff(in, o.v_post);
    record_measure("drop_oracle", "err", e_drop_oracle);
    CHECK_MESSAGE(e_drop_oracle <= kBoundDropOracle, "max |device - oracle v_post| = " << e_drop_oracle);
    CHECK(changed_outside(o.v_pre, in, gl, o.phase, o.N()) == 0u);
    check_mass(o, After{in, mass}, 16.0);

    std::size_t neg = 0, pos = 0;
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PI) (o.kappa[n] < 0.0f ? neg : pos) += 1;
    CHECK(neg > 4 * pos);
    double sep = 0.0;
    for (std::size_t n = 0; n < o.N(); ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) {
                    const std::size_t slot = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * o.N() + n;
                    sep = std::max(sep, std::fabs(static_cast<double>(in[slot]) - host_recon(o, v, n, k, 0.0, F, o.par.clamp, 0.0)));
                }
    record_measure("drop_host", "control", sep);
    CHECK_MESSAGE(sep > 100.0 * kBoundDropHost, "device result vs the kappa = 0 formula: " << sep);

    std::ofstream csv(results_dir() / "m5_5_drop_recon_error.csv");
    csv << "x,y,z,phi,kappa_oracle,max_abs_error,n_recon\n";
    for (std::size_t n = 0; n < o.N(); ++n) {
        if (o.phase[n] != PI) continue;
        double me = 0.0;
        int cnt = 0;
        for (int k = 1; k < 19; ++k) {
            if (o.phase[nb(o.d, n, k)] != PG) continue;
            const std::size_t slot = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * o.N() + n;
            ++cnt;
            me = std::max(me, std::fabs(static_cast<double>(in[slot]) - host_recon(o, v, n, k, o.par.sigma, F, o.par.clamp, o.kappa[n])));
        }
        if (cnt == 0) continue;
        const auto c = coords_of(o.d, n);
        csv << c[0] << ',' << c[1] << ',' << c[2] << ',' << o.phi[n] << ',' << o.kappa[n] << ',' << me << ',' << cnt << '\n';
    }
}

TEST_CASE("sigma = 0 does not evaluate the curvature: a garbage fill level in the 3^3 stencil (outside the velocity set) leaves the result at the oracle, and the same state under sigma > 0 changes it") {
    const Oracle o = load_oracle("unif");
    std::size_t centre = 0;
    for (std::size_t n = 0; n < o.N() && centre == 0; ++n) {
        const auto c = coords_of(o.d, n);
        if (o.phase[n] == PI && c[0] == 5 && c[1] == 4) centre = n;
    }
    REQUIRE(centre != 0);
    const auto cc = coords_of(o.d, centre);
    const std::size_t corner = index_of(o.d, cc[0] + 1, cc[1] + 1, cc[2] + 1);
    REQUIRE(o.phase[corner] == PG);
    const std::vector<char> gl = gas_link_slots(o);
    const auto run_with_garbage = [&](const Par& p) {
        turbolbm_m54::Single& s = rig(o.d, p);
        start_from(s, o);
        std::vector<float> phi = o.phi;
        phi[corner] = 7.0f;
        s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(phi));
        run_pass(s.drv, "p0");
        return s.drv.incoming("f");
    };
    const std::vector<float> a = run_with_garbage(kA);
    const double e_garbage = max_abs_diff(a, o.v_post);
    record_measure("garbage_oracle", "err", e_garbage);
    CHECK_MESSAGE(e_garbage <= kBoundGarbageOracle, "sigma 0: the result is the oracle's, finite everywhere: " << e_garbage);
    for (const float f : a) REQUIRE(std::isfinite(f));
    Par b;
    b.sigma = 0.1;
    const std::vector<float> c = run_with_garbage(b);
    const double moved = max_abs_diff(c, o.v_post, &gl);
    record_measure("garbage_oracle", "control", moved);
    CHECK_MESSAGE(moved > 100.0 * kBoundGarbageOracle, "with sigma 0.1 the garbage must reach the result (the control of FS-23), moved by " << moved);
}
