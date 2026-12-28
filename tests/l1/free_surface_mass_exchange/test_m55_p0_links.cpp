#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include "m55_rig.hpp"

using namespace turbolbm_m55;

namespace {

struct HostMass {
    double value = 0.0, scale = 0.0;
};
HostMass host_mass(const Oracle& o, const Views& v, const std::vector<float>& mass0, const std::vector<float>& mex, std::size_t n, bool skip_wall_links = false) {
    HostMass h;
    h.value = static_cast<double>(mass0[n]);
    h.scale = std::fabs(h.value);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (int k = 1; k < lat.q; ++k) {
        const std::size_t y = nb(o.d, n, k);
        h.value += static_cast<double>(mex[y]);
        h.scale = std::max(h.scale, std::fabs(static_cast<double>(mex[y])));
        if (skip_wall_links && o.phase[y] == PW) continue;
        const double t = link_term(o, v, n, k);
        h.value += t;
        h.scale = std::max(h.scale, std::fabs(t));
    }
    return h;
}

}

TEST_CASE("per-link exchange terms are exact negatives and their sum over the grid is exactly 0; the mass after P0 equals the host recomputation within kMassUlps; negative control with a one-sided weight") {
    const Oracle o = load_oracle("drop");
    Par p;
    p.sigma = o.par.sigma;
    p.force = {o.par.force[0], o.par.force[1], o.par.force[2]};
    turbolbm_m54::Single& s = rig(o.d, p);
    start_from(s, o);
    const Views v = read_views(s.drv);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = o.N();

    std::size_t viewbad = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o.phase, n)) continue;
        for (int k = 1; k < lat.q; ++k) {
            const std::size_t y = nb(o.d, n, k);
            if (!updated(o.phase, y)) continue;
            const std::size_t kb = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]);
            viewbad += std::memcmp(&v.in[kb * N + n], &v.out[kb * N + y], 4) != 0 ? 1u : 0u;
        }
    }
    REQUIRE_MESSAGE(viewbad == 0, viewbad << " links where the incoming view of x differs from the outgoing view of its neighbour (rig precondition)");

    ExactSum all, one_sided;
    std::size_t pairs = 0, ii = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o.phase, n)) continue;
        for (int k = 1; k < lat.q; ++k) {
            const std::size_t y = nb(o.d, n, k);
            const float t = link_term(o, v, n, k);
            all.add(static_cast<double>(t));
            one_sided.add(static_cast<double>(link_term(o, v, n, k, true)));
            if (updated(o.phase, y)) {
                ++pairs;
                ii += (o.phase[n] == PI && o.phase[y] == PI) ? 1u : 0u;
                const float back = link_term(o, v, y, lat.opp[static_cast<std::size_t>(k)]);
                REQUIRE_MESSAGE(t == -back, "link (" << n << ", " << k << "): " << t << " against the partner's " << back);
            }
        }
    }
    CHECK(pairs > 10000);
    CHECK(ii > 1000);
    CHECK(all.is_zero());
    CHECK_FALSE(one_sided.is_zero());
    CHECK(std::fabs(one_sided.value()) > 1e-8);

    run_pass(s.drv, "p0");
    const std::vector<float> mass = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    std::size_t bad = 0;
    double worst = 0.0;
    std::vector<double> ulps;
    std::ofstream csv(results_dir() / "m5_5_fs25_mass_ulps.csv");
    csv << "x,y,z,phase,mass_device,mass_host,scale,error_ulps\n";
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o.phase, n)) continue;
        const HostMass h = host_mass(o, v, o.mass, o.mex, n);
        const double d = std::fabs(full_mass_after_p0(o.phase[n], mass[n], v.in, N, n) - h.value);
        const double e = d / (kEps32 * std::max(h.scale, 1e-3));
        ulps.push_back(e);
        const auto c = coords_of(o.d, n);
        csv << c[0] << ',' << c[1] << ',' << c[2] << ',' << static_cast<int>(o.phase[n]) << ',' << mass[n] << ',' << h.value << ',' << h.scale << ',' << e << '\n';
        worst = std::max(worst, e);
        if (d > tol_ulps(kMassUlps, std::max(h.scale, 1e-3))) ++bad;
    }
    std::sort(ulps.begin(), ulps.end());
    const auto q = [&](double p) { return ulps[static_cast<std::size_t>(p * static_cast<double>(ulps.size() - 1))]; };
    MESSAGE("FS-25 mass error over " << ulps.size() << " F and I cells of the drop set: median " << q(0.5) << ", 99 % " << q(0.99) << ", max " << worst << " ulp; cells above 4 ulp "
                                     << static_cast<std::size_t>(ulps.end() - std::upper_bound(ulps.begin(), ulps.end(), 4.0)));
    CHECK_MESSAGE(bad == 0, bad << " cells beyond " << kMassUlps << " ulp of the host mass; worst " << worst << " ulp");
    double sumabs = 0.0, dev = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o.phase, n)) continue;
        double rx = 0.0;
        for (int k = 1; k < lat.q; ++k) rx += static_cast<double>(o.mex[nb(o.d, n, k)]);
        dev += full_mass_after_p0(o.phase[n], mass[n], v.in, N, n) - static_cast<double>(o.mass[n]) - rx;
        for (int k = 1; k < lat.q; ++k) sumabs += std::fabs(static_cast<double>(link_term(o, v, n, k)));
    }
    CHECK_MESSAGE(std::fabs(dev) < 1e-5 * sumabs + 1e-6, "total exchange as the device leaves it: " << dev << " against sum |terms| " << sumabs);
}

TEST_CASE("wall links: the incoming view equals the own outgoing population bit for bit on every wall link of a managed cell, and the term is exactly 0, also for an interface cell that was gas one step earlier") {
    const Oracle o = load_oracle("unif");
    const Par par{};
    turbolbm_m54::Single& s = rig(o.d, par);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = o.N();
    const Words W(s.built.registry);
    const md::BitGroup& tag = W.grp("wall_adjacent");

    const std::size_t g = index_of(o.d, 1, 3, 7);
    REQUIRE(o.phase[g] == PG);
    std::vector<float> phi = o.phi;
    std::vector<float> mass = o.mass;
    phi[g] = 0.5f;
    mass[g] = 0.5f;
    const auto prepare = [&](bool clear_tag, float base) {
        start_from(s, o);
        std::vector<std::byte> words = s.drv.read_field("celltype");
        CHECK_MESSAGE((W.get(words, g) & tag.mask()) != 0u, "a gas cell next to a wall carries the wall_adjacent tag");
        W.put(words, g, "phase", "I");
        if (clear_tag) W.set(words, g, W.get(words, g) & ~tag.mask());
        s.drv.write_field("celltype", words);
        s.drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(phi));
        s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(mass));
        std::vector<float> v_in = s.drv.incoming("f");
        REQUIRE(v_in.size() == 19 * N);
        for (int k = 0; k < 19; ++k) v_in[static_cast<std::size_t>(k) * N + g] = base + 0.0013f * static_cast<float>(k);
        s.drv.write_incoming("f", v_in);
    };
    prepare(false, 0.011f);

    Oracle o2 = o;
    o2.phase[g] = PI;
    o2.phi = phi;
    const Views v = read_views(s.drv);
    std::size_t walls = 0, bad = 0, nonzero = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o2.phase, n)) continue;
        for (int k = 1; k < lat.q; ++k) {
            if (o2.phase[nb(o2.d, n, k)] != PW) continue;
            const std::size_t kb = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]);
            ++walls;
            if (std::memcmp(&v.in[kb * N + n], &v.out[static_cast<std::size_t>(k) * N + n], 4) != 0) {
                ++bad;
                if (n == g) INFO("the converted cell, direction " << k << ": in " << v.in[kb * N + n] << ", out " << v.out[static_cast<std::size_t>(k) * N + n]);
            }
            nonzero += link_term(o2, v, n, k) != 0.0f ? 1u : 0u;
        }
    }
    REQUIRE(walls > 100);
    CHECK_MESSAGE(bad == 0, bad << " wall links where the incoming population differs from the own outgoing one");
    CHECK(nonzero == 0u);

    run_pass(s.drv, "p0");
    const std::vector<float> after = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    const HostMass without = host_mass(o2, v, mass, o.mex, g, true);
    const HostMass with = host_mass(o2, v, mass, o.mex, g, false);
    CHECK(without.value == with.value);
    CHECK_MESSAGE(std::fabs(static_cast<double>(after[g]) - without.value) <= tol_ulps(kMassUlps, std::max(without.scale, 1e-3)),
                  "mass of the converted cell " << after[g] << " against the host value " << without.value << " (wall-link terms left out)");
    std::size_t bad_mass = 0;
    double worst_mass = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!updated(o2.phase, n)) continue;
        bool wall_adj = false;
        for (int k = 1; k < lat.q; ++k) wall_adj = wall_adj || o2.phase[nb(o2.d, n, k)] == PW;
        if (!wall_adj) continue;
        const HostMass h = host_mass(o2, v, mass, o.mex, n, true);
        const double got = full_mass_after_p0(o2.phase[n], after[n], v.in, o.N(), n);
        worst_mass = std::max(worst_mass, std::fabs(got - h.value) / (kEps32 * std::max(h.scale, 1e-3)));
        if (std::fabs(got - h.value) > tol_ulps(kMassUlps, std::max(h.scale, 1e-3))) ++bad_mass;
    }
    MESSAGE("FS-37 mass error of the wall-adjacent F and I cells of the unif set: max " << worst_mass << " ulp");
    CHECK_MESSAGE(bad_mass == 0, bad_mass << " wall-adjacent cells whose mass differs from the host value without wall-link terms");

    const double omega = config_of_par(o.d, par).params.at("omega").v.at(0);
    struct PostErr {
        double g = 0.0, others = 0.0;
        std::size_t links = 0;
    };
    const auto post_collision_error = [&](bool clear_tag, float base) {
        prepare(clear_tag, base);
        const Views vb = read_views(s.drv);
        step_p0_fused(s.drv);
        const std::vector<float> in_after = s.drv.incoming("f");
        if (clear_tag) {
            const std::vector<std::byte> w = s.drv.read_field("celltype");
            REQUIRE_MESSAGE((W.get(w, g) & tag.mask()) == 0u, "control precondition: the tag of the converted cell is still cleared after the step (nothing re-ran the tag pass)");
        }
        PostErr r;
        for (std::size_t n = 0; n < N; ++n) {
            if (!updated(o2.phase, n)) continue;
            const std::array<double, 19> f = host_loaded(o2, vb, n, 0.0, {0.0, 0.0, 0.0}, par.clamp, 0.0);
            const HostMoments m = host_moments(f, {0.0, 0.0, 0.0}, par.clamp);
            for (int k = 1; k < lat.q; ++k) {
                if (o2.phase[nb(o2.d, n, k)] != PW) continue;
                const std::size_t ku = static_cast<std::size_t>(k);
                const double post = f[ku] + omega * (host_feq_sh(k, m.rho, m.u) - f[ku]);
                const double e = std::fabs(static_cast<double>(in_after[static_cast<std::size_t>(lat.opp[ku]) * N + n]) - post);
                ++r.links;
                (n == g ? r.g : r.others) = std::max(n == g ? r.g : r.others, e);
            }
        }
        return r;
    };
    const PostErr tagged = post_collision_error(false, 0.011f);
    REQUIRE(tagged.links > 100);
    record_measure("wall_g", "err", tagged.g);
    record_measure("wall_others", "err", tagged.others);
    CHECK_MESSAGE(tagged.g <= kBoundWallG, "the converted cell loads on a wall link " << tagged.g << " away from its own post-collision population");
    CHECK_MESSAGE(tagged.others <= kBoundWallOthers, "a wall-adjacent F or I cell loads on a wall link " << tagged.others << " away from its own post-collision population");
    const PostErr untagged = post_collision_error(true, 0.017f);
    record_measure("wall_g", "control", untagged.g);
    CHECK_MESSAGE(untagged.g > 100.0 * kBoundWallG, "control: without the wall_adjacent tag the converted cell still loads its own post-collision population (error " << untagged.g << ")");
}
