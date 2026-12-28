#include "m6_4b_iface.hpp"

namespace {

#if M64B_HAVE_SHADE
struct Count {
    std::size_t hits = 0, rays = 0, coplanar = 0;
};

Count run_plane(int z0, int mode, std::size_t want_hits) {
    constexpr int NX = 24;
    const int nz = z0 + 24;
    std::vector<float> phi(static_cast<std::size_t>(NX) * NX * static_cast<std::size_t>(nz));
    std::vector<unsigned char> wall(phi.size(), 0);
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < NX; ++y)
            for (int x = 0; x < NX; ++x) {
                const double s = (z - z0) + 0.3 * (x - 12) + 0.2 * (y - 12);
                phi[static_cast<std::size_t>(x + NX * (y + NX * z))] = static_cast<float>(std::min(1.0, std::max(0.0, 0.5 - s / 8.0)));
            }
    turbolbm::render::ray::HostScene sc = m64b::default_scene(NX, NX, nz, phi.data(), wall.data(), 0);
    if (mode == 1) m64b::set_secondary_offset(sc, false);
    const double nl = std::sqrt(0.3 * 0.3 + 0.2 * 0.2 + 1.0);
    const double nrm[3] = {0.3 / nl, 0.2 / nl, 1.0 / nl};
    double e1[3] = {1.0, 0.0, -0.3}, e2[3];
    {
        const double d1 = e1[0] * nrm[0] + e1[1] * nrm[1] + e1[2] * nrm[2];
        for (int k = 0; k < 3; ++k) e1[k] -= d1 * nrm[k];
        const double l = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        for (double& v : e1) v /= l;
        e2[0] = nrm[1] * e1[2] - nrm[2] * e1[1];
        e2[1] = nrm[2] * e1[0] - nrm[0] * e1[2];
        e2[2] = nrm[0] * e1[1] - nrm[1] * e1[0];
    }
    m64b::Rng rng(53 + static_cast<std::uint64_t>(z0));
    Count c;
    const float hi[3] = {NX - 1.0f - 1e-3f, NX - 1.0f - 1e-3f, nz - 1.0f - 1e-3f};
    for (std::size_t attempt = 0; c.hits < want_hits && attempt < 2 * want_hits; ++attempt) {
        const double cosv = (attempt % 4 == 3) ? 0.02 + 0.10 * rng.uniform() : 0.02 + 0.98 * rng.uniform();
        const double sinv = std::sqrt(1.0 - cosv * cosv), ph = 6.283185307179586 * rng.uniform();
        double d[3];
        for (int k = 0; k < 3; ++k) d[k] = -cosv * nrm[k] + sinv * (std::cos(ph) * e1[k] + std::sin(ph) * e2[k]);
        const double x = rng.uniform(6.0, 18.0), y = rng.uniform(6.0, 18.0), z = z0 - 0.3 * (x - 12.0) - 0.2 * (y - 12.0);
        const std::array<float, 3> df = m64a::unit_f(d[0], d[1], d[2]);
        const float o[3] = {static_cast<float>(x - 3.0 * df[0]), static_cast<float>(y - 3.0 * df[1]), static_cast<float>(z - 3.0 * df[2])};
        float rgb[3];
        turbolbm::render::ray::TraceStats st;
        st.record = true;
        turbolbm::render::ray::host_trace(sc, o, df.data(), 0.0f, rgb, &st);
        if (st.surface_hits < 1) continue;
        ++c.hits;
        for (const auto& seg : st.secondary) {
            ++c.rays;
            bool in = true;
            for (int a = 0; a < 3; ++a) in = in && seg[static_cast<std::size_t>(3 + a)] > 1e-3f && seg[static_cast<std::size_t>(3 + a)] < hi[a];
            c.coplanar += in;
        }
    }
    return c;
}
#endif

}

TEST_CASE("start of a secondary ray: no secondary ray of a tilted flat surface hits a coplanar triangle of the same surface first, at 20, 200 and 1000 cells; control: without the offset at least 1 per 1e5 hits do at 1000") {
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/host_trace.hpp (host_trace, HostScene, TraceStats)");
#if M64B_HAVE_SHADE
    constexpr std::size_t kHits = 200000;
    for (int z0 : {20, 200, 1000}) {
        INFO("plane at z = " << z0);
        const Count c = run_plane(z0, 0, kHits);
        MESSAGE("offset " << z0 << ", as shipped: " << c.hits << " hits, " << c.rays << " secondary rays, " << c.coplanar << " hit a coplanar triangle first");
        REQUIRE_MESSAGE(c.hits >= kHits, "only " << c.hits << " shaded hits");
        REQUIRE_MESSAGE(c.rays >= 2 * c.hits - c.hits / 100, "only " << c.rays << " secondary rays for " << c.hits << " hits");
        CHECK_MESSAGE(c.coplanar == 0, c.coplanar << " of " << c.rays << " secondary rays hit a coplanar triangle of the same surface first at offset " << z0);
    }
    for (int z0 : {20, 200, 1000}) {
        const Count c = run_plane(z0, 1, kHits);
        MESSAGE("offset " << z0 << ", offset switched off: " << c.hits << " hits, " << c.rays << " secondary rays, " << c.coplanar << " hit a coplanar triangle first (" << 1e5 * static_cast<double>(c.coplanar) / static_cast<double>(c.hits) << " per 1e5 hits)");
        if (z0 == 1000) CHECK_MESSAGE(c.coplanar * 100000 >= c.hits, "without the offset only " << c.coplanar << " of " << c.hits << " hits give a coplanar secondary hit: the case is too weak to see the fault (the check script: 8.6e-4 per ray at 1000)");
    }
#endif
}
