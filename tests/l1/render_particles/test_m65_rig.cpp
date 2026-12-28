#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

Setup rig_setup(const U3& blocks, bool two_way) {
    Setup s;
    s.blocks = blocks;
    s.periodic = {true, true, true};
    s.scene = m62::empty_scene({48, 40, 32});
    s.u = shear_u({48, 40, 32});
    s.two_way = two_way;
    s.raster = outside_camera();
    m62::Rng rng(0x65B10Cull);
    for (int k = 0; k < 60; ++k) s.particles.push_back(P{{rng.uniform(0.0, 48.0), rng.uniform(0.0, 40.0), rng.uniform(3.0, 28.0)}, two_way && k % 3 == 0, true});
    s.particles.push_back(P{{47.9, 20.5, 10.25}, false, true});
    s.particles.push_back(P{{24.0, 20.0, 16.0}, false, true});
    s.particles.push_back(P{{10.5, 10.5, 10.5}, false, false});
    return s;
}

#endif

}

TEST_CASE("rig: the engine holds the created particles as given on 1, 2 and 8 blocks, with and without particles.two_way, and the velocity of the case") {
#if M62_HAVE_ENGINE
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 1, 1}, U3{2, 2, 2}})
        for (bool two_way : {false, true}) {
            INFO("blocks " << blocks[0] << "x" << blocks[1] << "x" << blocks[2] << (two_way ? ", two_way" : ""));
            const Setup s = rig_setup(blocks, two_way);
            Prepared p = prepare(s);
            REQUIRE(p.image.owned.size() == s.particles.size());
            std::size_t kinds_fc = 0;
            for (std::size_t k = 0; k < s.particles.size(); ++k) {
                const lag::ParticleRecord want = record_of(s.particles[k]);
                const lag::ParticleRecord& got = p.image.owned[k];
                CHECK(got.id == k);
                CHECK(got.index == want.index);
                CHECK(std::memcmp(got.offset.data(), want.offset.data(), 12) == 0);
                CHECK(got.kind == want.kind);
                CHECK(got.active == want.active);
                kinds_fc += got.kind == kForceCarrying;
            }
            CHECK((kinds_fc > 0) == two_way);
            CHECK(p.boxes.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
            const std::vector<float> want_u = shear_u(s.scene.shape);
            REQUIRE(p.u_host.size() == want_u.size());
            double worst = 0;
            std::size_t at = 0, n_bad = 0;
            for (std::size_t k = 0; k < want_u.size(); ++k) {
                const std::size_t layer = (k % (want_u.size() / 3)) / (48 * 40);
                if (layer == 0 || layer == 31) continue;
                const double d = std::abs(p.u_host[k] - want_u[k]);
                n_bad += d > 1e-6;
                if (d > worst) {
                    worst = d;
                    at = k;
                }
            }
            const std::size_t N = want_u.size() / 3;
            CHECK_MESSAGE(worst < 1e-6, "the velocity field read back (layers 1 to 30 in z) differs from the shear by " << worst << " at component " << at / N << ", cell (" << (at % N) % 48 << "," << ((at % N) / 48) % 40 << "," << (at % N) / (48 * 40) << "), read "
                                                                                                    << p.u_host[at] << " wanted " << want_u[at] << "; " << n_bad << " values differ");
        }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("rig: after 3 steps on 8 blocks with force-carrying particles near the cuts no particle is lost and the crossers of the ownership case have crossed") {
#if M62_HAVE_ENGINE
    Setup s = rig_setup({2, 2, 2}, true);
    s.particles.clear();
    m62::Rng rng(0x65B20Cull);
    for (int k = 0; k < 40; ++k) s.particles.push_back(P{{24.0 + rng.uniform(-0.3, 0.3), rng.uniform(2.0, 38.0), rng.uniform(4.0, 27.0)}, k % 2 == 0, true});
    for (int k = 0; k < 6; ++k) {
        s.particles.push_back(P{{23.97, 31.0 + 1.5 * k, 10.0 + k}, k % 3 == 0, true});
        s.particles.push_back(P{{47.97, 31.5 + 1.5 * k, 10.0 + k}, k % 3 == 1, true});
    }
    s.steps = 3;
    Prepared p = prepare(s);
    REQUIRE(p.image.owned.size() == s.particles.size());
    std::size_t active = 0, moved = 0, crossed_cut = 0, crossed_wrap = 0;
    for (std::size_t k = 0; k < s.particles.size(); ++k) {
        const lag::ParticleRecord made = record_of(s.particles[k]);
        const lag::ParticleRecord& now = p.image.owned[k];
        active += now.active;
        moved += (now.index != made.index || std::memcmp(now.offset.data(), made.offset.data(), 12) != 0) ? 1 : 0;
        crossed_cut += (made.index[0] == 23 && now.index[0] >= 24) ? 1 : 0;
        crossed_wrap += (made.index[0] == 47 && now.index[0] <= 1) ? 1 : 0;
    }
    CHECK_MESSAGE(active == s.particles.size(), (s.particles.size() - active) << " particles were deactivated in 3 steps");
    CHECK_MESSAGE(moved >= 40, "only " << moved << " particles moved");
    CHECK_MESSAGE(crossed_cut >= 6, "only " << crossed_cut << " particles crossed the x cut");
    CHECK_MESSAGE(crossed_wrap >= 6, "only " << crossed_wrap << " particles crossed the periodic face in x");
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("judge: the comparison of a frame with the reference accepts the frame built from the reference and reports a missing, a displaced, a deeper and a recoloured tracer (no device)") {
#if M62_HAVE_ENGINE
    constexpr std::uint32_t W = 40, H = 30;
    m62::Rng rng(0x65EE11ull);
    std::vector<Ref> refs;
    std::vector<std::uint32_t> colour;
    for (int k = 0; k < 160; ++k) {
        Ref r;
        r.in_view = true;
        r.px = rng.uniform(0.0, W);
        r.py = rng.uniform(0.0, H);
        r.ix = static_cast<std::uint32_t>(r.px);
        r.iy = static_cast<std::uint32_t>(r.py);
        r.dist = rng.uniform(20.0, 80.0);
        r.edge = k < 3;
        refs.push_back(r);
        colour.push_back(m62::pack64({rng.uniform(), rng.uniform(), rng.uniform()}));
    }
    const Expected e = expected_frame(refs, W, H);
    auto build = [&]() {
        m62::rd::Composite f;
        f.w = W;
        f.h = H;
        f.colour.assign(W * H, kEmpty);
        f.depth.assign(W * H, kEmpty);
        for (std::size_t k = 0; k < f.colour.size(); ++k)
            if (e.owner[k] >= 0) {
                f.colour[k] = colour[static_cast<std::size_t>(e.owner[k])];
                f.depth[k] = m62::key_of_float(static_cast<float>(refs[static_cast<std::size_t>(e.owner[k])].dist));
            }
        return f;
    };
    std::size_t covered = 0, shared = 0, exempt = 0;
    for (std::size_t k = 0; k < e.owner.size(); ++k) {
        covered += e.owner[k] >= 0;
        exempt += e.exempt[k];
    }
    for (std::size_t k = 0; k < refs.size(); ++k) shared += e.owner[static_cast<std::size_t>(refs[k].iy) * W + refs[k].ix] != static_cast<int>(k);
    REQUIRE(covered >= 100);
    REQUIRE(shared >= 1);
    REQUIRE(exempt >= 6);
    const Judge ok = judge_tracers(build(), e, refs, colour, 1e-6, 1);
    CHECK(ok.mask_bad == 0);
    CHECK(ok.depth_bad == 0);
    CHECK(ok.colour_bad == 0);
    CHECK(ok.covered == covered);
    std::size_t px = 0;
    while (e.owner[px] < 0 || e.exempt[px]) ++px;
    {
        m62::rd::Composite f = build();
        f.colour[px] = kEmpty;
        f.depth[px] = kEmpty;
        CHECK(judge_tracers(f, e, refs, colour, 1e-6, 1).mask_bad == 1);
    }
    {
        m62::rd::Composite f = build();
        std::size_t q = 0;
        while (e.owner[q] >= 0 || e.exempt[q]) ++q;
        f.colour[q] = 1;
        f.depth[q] = m62::key_of_float(5.0f);
        CHECK(judge_tracers(f, e, refs, colour, 1e-6, 1).mask_bad == 1);
    }
    {
        m62::rd::Composite f = build();
        f.depth[px] = m62::key_of_float(static_cast<float>(refs[static_cast<std::size_t>(e.owner[px])].dist * (1.0 + 1e-5)));
        CHECK(judge_tracers(f, e, refs, colour, 1e-6, 1).depth_bad == 1);
        f = build();
        f.colour[px] = (f.colour[px] & 0xFFFFFF00u) | (((f.colour[px] & 0xFFu) + 2u) & 0xFFu);
        const Judge j = judge_tracers(f, e, refs, colour, 1e-6, 1);
        CHECK(j.colour_bad == 1);
    }
    {
        std::size_t k = 0;
        while (e.owner[static_cast<std::size_t>(refs[k].iy) * W + refs[k].ix] == static_cast<int>(k)) ++k;
        const std::size_t at = static_cast<std::size_t>(refs[k].iy) * W + refs[k].ix;
        if (!e.exempt[at]) {
            m62::rd::Composite f = build();
            f.colour[at] = colour[k];
            f.depth[at] = m62::key_of_float(static_cast<float>(refs[k].dist));
            const Judge j = judge_tracers(f, e, refs, colour, 1e-6, 1);
            CHECK(j.depth_bad == 1);
        }
    }
#else
    M62_NEED_ENGINE();
#endif
}
