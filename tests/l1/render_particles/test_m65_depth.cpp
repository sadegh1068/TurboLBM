#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

struct Pick {
    std::uint32_t i = 0, j = 0;
    double t_front = 0, t_behind = 0;
};

bool inside_cavity(const V3& x) { return x[0] >= 1.0 && x[0] <= 46.0 && x[1] >= 1.0 && x[1] <= 38.0 && x[2] >= 1.0 && x[2] <= 30.0; }

bool solid_neighbourhood(const m62::BoxReference& ref, std::uint32_t i, std::uint32_t j, std::uint8_t kind) {
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const std::size_t k = static_cast<std::size_t>(j + dy) * ref.w + (i + dx);
            if (ref.kind[k] != kind || ref.exempt[k]) return false;
        }
    return true;
}

#endif

}

TEST_CASE("depth test: a tracer behind a wall face is hidden, one in front is visible, the rest of the frame is the frame of I1") {
#if M62_HAVE_ENGINE
    Setup s;
    s.scene = m62::wall_box_scene();
    s.raster = outside_camera();
    s.tracer.colour = {0.1f, 0.9f, 1.0f};
    s.tracer.count_points = true;
    const m62::Basis64 b = m62::camera_basis(s.raster);
    const m62::BoxReference ref = m62::box_reference(s.raster, s.scene.shape, m62::kBoxLo, m62::kBoxHi);
    const V3 bmin{m62::kBoxLo[0] - 0.5, m62::kBoxLo[1] - 0.5, m62::kBoxLo[2] - 0.5}, bmax{m62::kBoxHi[0] + 0.5, m62::kBoxHi[1] + 0.5, m62::kBoxHi[2] + 0.5};
    std::vector<Pick> box, cavity;
    for (std::uint32_t j = 2; j + 2 < ref.h; j += 8)
        for (std::uint32_t i = 2; i + 2 < ref.w; i += 9) {
            const std::size_t k = static_cast<std::size_t>(j) * ref.w + i;
            const V3 d = m62::ray64(b, i, j);
            Pick p;
            p.i = i;
            p.j = j;
            if (ref.kind[k] == 1 && solid_neighbourhood(ref, i, j, 1)) {
                const m62::Slab bx = m62::slab(b.p, d, bmin, bmax);
                p.t_front = ref.depth[k] - 4.0;
                p.t_behind = bx.t1 + 1.0;
                if (inside_cavity(m62::add(b.p, m62::mul(d, p.t_front))) && inside_cavity(m62::add(b.p, m62::mul(d, p.t_behind)))) box.push_back(p);
            } else if (ref.kind[k] == 2 && solid_neighbourhood(ref, i, j, 2)) {
                p.t_front = ref.depth[k] - 4.0;
                if (inside_cavity(m62::add(b.p, m62::mul(d, p.t_front)))) cavity.push_back(p);
            }
        }
    REQUIRE_MESSAGE(box.size() >= 16, "the reference has only " << box.size() << " usable box pixels, 16 are needed");
    REQUIRE_MESSAGE(cavity.size() >= 8, "the reference has only " << cavity.size() << " usable cavity pixels, 8 are needed");
    struct Tr {
        std::uint32_t i, j;
        bool front;
        double depth_ref;
    };
    std::vector<Tr> trs;
    for (int k = 0; k < 8; ++k) {
        s.particles.push_back(P{m62::add(b.p, m62::mul(m62::ray64(b, box[static_cast<std::size_t>(k)].i, box[static_cast<std::size_t>(k)].j), box[static_cast<std::size_t>(k)].t_front)), false, true});
        trs.push_back({box[static_cast<std::size_t>(k)].i, box[static_cast<std::size_t>(k)].j, true, 0});
    }
    for (int k = 8; k < 16; ++k) {
        const Pick& p = box[static_cast<std::size_t>(k)];
        s.particles.push_back(P{m62::add(b.p, m62::mul(m62::ray64(b, p.i, p.j), p.t_behind)), false, true});
        trs.push_back({p.i, p.j, false, ref.depth[static_cast<std::size_t>(p.j) * ref.w + p.i]});
    }
    for (int k = 0; k < 8; ++k) {
        const Pick& p = cavity[static_cast<std::size_t>(k)];
        s.particles.push_back(P{m62::add(b.p, m62::mul(m62::ray64(b, p.i, p.j), p.t_front)), false, true});
        trs.push_back({p.i, p.j, true, 0});
    }
    Prepared prep = prepare(s);
    REQUIRE(prep.image.owned.size() == trs.size());
    std::vector<Ref> refs;
    for (std::size_t k = 0; k < trs.size(); ++k) {
        const Ref r = reference_of(b, xi_of(prep.image.owned[k]));
        refs.push_back(r);
        INFO("tracer " << k);
        REQUIRE(r.in_view);
        CHECK_FALSE(r.edge);
        CHECK((r.ix == trs[k].i && r.iy == trs[k].j));
        const double wall = ref.depth[static_cast<std::size_t>(trs[k].j) * ref.w + trs[k].i];
        if (trs[k].front) CHECK(r.dist < wall - 3.0);
        else CHECK(r.dist > wall + 1.0);
    }
    const Frames fr = render_frame(prep, s);
    const m62::rd::Composite& f = fr.frame;
    const std::uint32_t tracer_colour = colour_packed(s.tracer.colour);
    std::size_t visible_ok = 0, hidden_ok = 0;
    for (std::size_t k = 0; k < trs.size(); ++k) {
        const std::size_t at = static_cast<std::size_t>(trs[k].j) * f.w + trs[k].i;
        INFO("tracer " << k << (trs[k].front ? " (in front)" : " (behind)") << " at pixel " << trs[k].i << "," << trs[k].j);
        if (trs[k].front) {
            const double rel = std::abs(static_cast<double>(m62::float_of_key(f.depth[at])) - refs[k].dist) / refs[k].dist;
            CHECK_MESSAGE(m62::channel_diff(f.colour[at], tracer_colour) <= 1, "a tracer in front of the wall is not visible: colour " << f.colour[at]);
            CHECK_MESSAGE(rel <= 1e-6, "the depth of a visible tracer differs from |x - p| by " << rel);
            visible_ok += m62::channel_diff(f.colour[at], tracer_colour) <= 1;
        } else {
            const std::uint32_t wall_colour = ref.colour[static_cast<std::size_t>(trs[k].j) * ref.w + trs[k].i];
            const double rel = std::abs(static_cast<double>(m62::float_of_key(f.depth[at])) - trs[k].depth_ref) / trs[k].depth_ref;
            CHECK_MESSAGE(m62::channel_diff(f.colour[at], wall_colour) <= 1, "a tracer behind the wall shows: colour " << f.colour[at] << ", the wall has " << wall_colour);
            CHECK_MESSAGE(rel <= 1e-5, "the depth at the pixel of a hidden tracer differs from the wall depth by " << rel);
            hidden_ok += m62::channel_diff(f.colour[at], wall_colour) <= 1;
        }
    }
    CHECK(visible_ok == 16);
    CHECK(hidden_ok == 8);
    m62::BoxReference rest = ref;
    for (const Tr& t : trs) rest.exempt[static_cast<std::size_t>(t.j) * rest.w + t.i] = 1;
    const m62::Judge j = m62::judge_frame(f, rest, 1e-5, 1);
    CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels outside the tracer pixels differ in coverage from the frame of I1");
    CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " pixels outside the tracer pixels differ in depth from the frame of I1");
    CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " pixels outside the tracer pixels differ in colour from the frame of I1");
    REQUIRE(fr.counts.size() == 1);
    CHECK_MESSAGE(fr.counts[0] == 24, "the point counter is " << fr.counts[0] << ", expected 24 (the hidden tracers are drawn into the depth test)");
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("depth test: two tracers on one pixel, the nearer wins, and the frame does not depend on the order of creation") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    Setup base;
    base.scene = m62::empty_scene(shape);
    base.u = shear_u(shape);
    base.raster = outside_camera();
    base.colour_by = "u";
    base.tracer.range_min = 0.0f;
    base.tracer.range_max = 0.08f;
    const m62::Basis64 b = m62::camera_basis(base.raster);
    const V3 cmin{1.0, 1.0, 1.0}, cmax{46.0, 38.0, 30.0};
    struct Pair {
        std::uint32_t i, j;
        P near_p, far_p;
    };
    std::vector<Pair> pairs;
    for (std::uint32_t j = 6; j + 6 < base.raster.camera.height && pairs.size() < 20; j += 11)
        for (std::uint32_t i = 6; i + 6 < base.raster.camera.width && pairs.size() < 20; i += 17) {
            const V3 d = m62::ray64(b, i, j);
            const m62::Slab c = m62::slab(b.p, d, cmin, cmax);
            if (!c.hit || c.t0 <= 0 || c.t1 - c.t0 < 12.0) continue;
            P a{m62::add(b.p, m62::mul(d, c.t0 + 0.25 * (c.t1 - c.t0))), false, true};
            P f{m62::add(b.p, m62::mul(d, c.t0 + 0.75 * (c.t1 - c.t0))), false, true};
            if (std::floor(a.x[1]) < 1 || std::floor(f.x[1]) < 1 || std::floor(a.x[1]) == std::floor(f.x[1])) continue;
            pairs.push_back({i, j, a, f});
        }
    REQUIRE_MESSAGE(pairs.size() == 20, "the frame offers only " << pairs.size() << " pixels with a ray that crosses the lattice, 20 are needed");
    std::vector<std::vector<P>> orders(3);
    for (const Pair& p : pairs) {
        orders[0].push_back(p.near_p);
        orders[0].push_back(p.far_p);
    }
    for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
        orders[1].push_back(it->far_p);
        orders[1].push_back(it->near_p);
    }
    orders[2] = orders[0];
    {
        m62::Rng rng(0x65D0DEull);
        std::vector<std::uint32_t> perm(orders[2].size());
        for (std::uint32_t k = 0; k < perm.size(); ++k) perm[k] = k;
        rng.shuffle(perm);
        std::vector<P> shuffled;
        for (std::uint32_t k : perm) shuffled.push_back(orders[0][k]);
        orders[2] = shuffled;
    }
    std::vector<m62::rd::Composite> frames;
    for (std::size_t o = 0; o < 3; ++o) {
        INFO("order " << o);
        Setup s = base;
        s.particles = orders[o];
        Prepared prep = prepare(s);
        REQUIRE(prep.image.owned.size() == 40);
        std::vector<Ref> refs;
        std::vector<std::uint32_t> colour;
        for (const lag::ParticleRecord& r : prep.image.owned) {
            refs.push_back(reference_of(b, xi_of(r)));
            colour.push_back(grey_packed(speed_at(prep.u_host, shape, s.periodic, r.index), 0.0, 0.08));
        }
        if (o == 0) {
            std::map<std::size_t, std::vector<std::size_t>> by_pixel;
            for (std::size_t k = 0; k < refs.size(); ++k) by_pixel[static_cast<std::size_t>(refs[k].iy) * s.raster.camera.width + refs[k].ix].push_back(k);
            CHECK(by_pixel.size() == 20);
            int min_dc = 255;
            double min_gap = 1e9;
            for (const auto& [px, v] : by_pixel) {
                INFO("pixel " << px);
                REQUIRE(v.size() == 2);
                CHECK(m62::channel_diff(colour[v[0]], colour[v[1]]) >= 6);
                CHECK(std::abs(refs[v[0]].dist - refs[v[1]].dist) > 5.0);
                min_dc = std::min(min_dc, m62::channel_diff(colour[v[0]], colour[v[1]]));
                min_gap = std::min(min_gap, std::abs(refs[v[0]].dist - refs[v[1]].dist));
            }
            MESSAGE("two on a pixel: smallest colour difference near/far " << min_dc << " LSB, smallest distance gap " << min_gap << " cells");
        }
        const Expected e = expected_frame(refs, s.raster.camera.width, s.raster.camera.height);
        const Frames fr = render_frame(prep, s);
        const Judge j = judge_tracers(fr.frame, e, refs, colour, 1e-6, 1);
        CHECK_MESSAGE(j.covered == 20, "the composite has " << j.covered << " covered pixels, expected 20");
        CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels differ in coverage");
        CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " pixels where the depth is not that of the nearer tracer (worst " << j.worst_depth << ")");
        CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " pixels where the colour is not that of the nearer tracer (worst " << j.worst_colour << " LSB)");
        frames.push_back(fr.frame);
    }
    REQUIRE(frames.size() == 3);
    for (std::size_t o = 1; o < 3; ++o) {
        CHECK_MESSAGE(frames[o].depth == frames[0].depth, "the depth of order " << o << " differs from order 0");
        CHECK_MESSAGE(frames[o].colour == frames[0].colour, "the colour of order " << o << " differs from order 0");
    }
#else
    M62_NEED_ENGINE();
#endif
}
