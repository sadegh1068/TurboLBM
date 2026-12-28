#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

const U3 kShape{48, 40, 32};
const std::array<bool, 3> kPeriodic{true, true, true};

std::vector<P> particle_list(std::size_t& n_tracers, std::size_t& n_fc) {
    m62::Rng rng(0x65A0A0ull);
    std::vector<P> v;
    auto add = [&](double x, double y, double z, bool fc) { v.push_back(P{{x, y, z}, fc, true}); };
    for (int k = 0; k < 140; ++k) add(rng.uniform(0.0, 48.0), rng.uniform(0.0, 40.0), rng.uniform(3.0, 28.0), k >= 90);
    const double cut[3] = {24.0, 20.0, 16.0};
    const double dist[4] = {-0.3, -0.05, 0.05, 0.3};
    for (int a = 0; a < 3; ++a)
        for (int d = 0; d < 4; ++d)
            for (int fc = 0; fc < 2; ++fc) {
                double p[3] = {rng.uniform(2.0, 46.0), rng.uniform(2.0, 38.0), rng.uniform(4.0, 27.0)};
                p[a] = cut[a] + dist[d];
                add(p[0], p[1], p[2], fc == 1 && d % 2 == 0);
            }
    const double wrap_x[4] = {0.1, 47.9, 0.4, 47.6}, wrap_y[4] = {0.1, 39.9, 0.4, 39.6};
    for (int k = 0; k < 4; ++k) {
        add(wrap_x[k], rng.uniform(1.0, 39.0), rng.uniform(4.0, 27.0), k % 2 == 1);
        add(rng.uniform(1.0, 47.0), wrap_y[k], rng.uniform(4.0, 27.0), k % 2 == 0);
    }
    for (int k = 0; k < 6; ++k) {
        add(23.97, 31.0 + 1.5 * k, rng.uniform(4.0, 27.0), k % 3 == 0);
        add(47.97, 31.5 + 1.5 * k, rng.uniform(4.0, 27.0), k % 3 == 1);
    }
    n_tracers = n_fc = 0;
    for (const P& p : v) (p.force_carrying ? n_fc : n_tracers) += 1;
    return v;
}

std::size_t owner_block(const std::vector<m62::BlockBox>& boxes, const lag::ParticleRecord& r) {
    std::array<std::uint32_t, 3> c{};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::int64_t L = kShape[a], i = r.index[a];
        c[a] = static_cast<std::uint32_t>(kPeriodic[a] ? ((i % L) + L) % L : std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1));
    }
    const int b = m62::owner_of(boxes, c[0], c[1], c[2]);
    REQUIRE(b >= 0);
    return static_cast<std::size_t>(b);
}

struct Run {
    U3 blocks;
    Prepared prep;
    std::vector<Ref> refs;
    std::vector<std::uint32_t> colour;
    Frames fr;
};

#endif

}

TEST_CASE("ownership: on 1, 2 and 8 blocks every particle is drawn once, by the block that owns its index cell, ghost copies are not drawn, the frames are equal") {
#if M62_HAVE_ENGINE
    std::size_t n_tracers = 0, n_fc = 0;
    Setup base;
    base.scene = m62::empty_scene(kShape);
    base.periodic = kPeriodic;
    base.u = shear_u(kShape);
    base.two_way = true;
    base.raster = outside_camera();
    base.colour_by = "u";
    base.tracer.range_min = 0.0f;
    base.tracer.range_max = 0.08f;
    base.tracer.count_points = true;
    base.steps = 1;
    base.particles = particle_list(n_tracers, n_fc);
    const m62::Basis64 b = m62::camera_basis(base.raster);
    const std::vector<U3> partitions{{1, 1, 1}, {2, 1, 1}, {2, 2, 2}};
    std::vector<Run> runs;
    for (const U3& blocks : partitions) {
        Setup s = base;
        s.blocks = blocks;
        Run r{blocks, prepare(s), {}, {}, {}};
        REQUIRE(r.prep.image.owned.size() == base.particles.size());
        for (const lag::ParticleRecord& rec : r.prep.image.owned) {
            Ref ref = reference_of(b, xi_of(rec));
            ref.in_view = ref.in_view && rec.active != 0;
            r.refs.push_back(ref);
            r.colour.push_back(grey_packed(speed_at(r.prep.u_host, kShape, kPeriodic, rec.index), 0.0, 0.08));
        }
        runs.push_back(std::move(r));
    }
    {
        const Run& r = runs[2];
        std::size_t near_cut = 0, near_cut_fc = 0, crossed = 0, wrap_cells = 0, offset_y = 0, in_view = 0, tracers_in_view = 0, still_active = 0;
        for (std::size_t k = 0; k < r.prep.image.owned.size(); ++k) {
            const lag::ParticleRecord& rec = r.prep.image.owned[k];
            const std::array<int, 3> cut{24, 20, 16};
            bool near = false;
            for (std::size_t a = 0; a < 3; ++a) near = near || std::abs(rec.index[a] - cut[a]) <= 1 || std::abs(rec.index[a] + 1 - cut[a]) <= 1;
            near_cut += near;
            near_cut_fc += near && rec.kind == kForceCarrying;
            const lag::ParticleRecord made = record_of(base.particles[k]);
            crossed += (made.index[0] != rec.index[0] && (made.index[0] == 23 || made.index[0] == 47)) ? 1 : 0;
            wrap_cells += (rec.index[0] == 0 || rec.index[0] == 47) ? 1 : 0;
            offset_y += (rec.kind == kTracer && rec.offset[1] > 0.55f) ? 1 : 0;
            in_view += r.refs[k].in_view;
            tracers_in_view += r.refs[k].in_view && rec.kind == kTracer;
            still_active += rec.active;
        }
        CHECK_MESSAGE(near_cut >= 20, "only " << near_cut << " particles lie near a cut");
        CHECK_MESSAGE(near_cut_fc >= 8, "only " << near_cut_fc << " force-carrying particles lie near a cut: no ghost copies to be drawn by mistake");
        CHECK_MESSAGE(crossed >= 6, "only " << crossed << " particles changed their index cell across the x cut or the periodic face in the step");
        CHECK_MESSAGE(wrap_cells >= 4, "only " << wrap_cells << " particles have the index cell 0 or 47 in x");
        CHECK_MESSAGE(offset_y >= 10, "only " << offset_y << " tracers have an offset above 0.55 in y");
        CHECK_MESSAGE(in_view >= 100, "only " << in_view << " particles are in view");
        CHECK_MESSAGE(tracers_in_view >= 60, "only " << tracers_in_view << " tracers are in view");
        CHECK_MESSAGE(still_active == base.particles.size(), "particles were deactivated in the step: " << base.particles.size() - still_active);
        CHECK(n_tracers + n_fc == base.particles.size());
        CHECK(n_fc >= 40);
    }
    for (Run& r : runs) {
        Setup s = base;
        s.blocks = r.blocks;
        r.fr = render_frame(r.prep, s);
    }
    auto judge_reading = [&](const Run& r, bool all_kinds) {
        std::vector<Ref> refs = r.refs;
        for (std::size_t k = 0; k < refs.size(); ++k)
            if (!all_kinds && r.prep.image.owned[k].kind != kTracer) refs[k].in_view = false;
        const Expected e = expected_frame(refs, base.raster.camera.width, base.raster.camera.height);
        return std::make_pair(judge_tracers(r.fr.frame, e, refs, r.colour, 1e-6, 1), refs);
    };
    const bool all_kinds = true;
    {
        std::size_t fc_in_view = 0, tracers_in_view = 0;
        for (std::size_t k = 0; k < runs[0].refs.size(); ++k)
            if (runs[0].refs[k].in_view) (runs[0].prep.image.owned[k].kind == kForceCarrying ? fc_in_view : tracers_in_view) += 1;
        std::size_t drawn = 0;
        for (std::uint32_t c : runs[0].fr.counts) drawn += c;
        MESSAGE("in view on 1 block: " << tracers_in_view << " tracers and " << fc_in_view << " force-carrying particles; the device drew " << drawn << " points");
        CHECK_MESSAGE(fc_in_view >= 10, "only " << fc_in_view << " force-carrying particles are in view");
        CHECK_MESSAGE(drawn == tracers_in_view + fc_in_view, "the device drew " << drawn << " points, the owned active particles of all kinds in view number " << tracers_in_view + fc_in_view);
        CHECK_MESSAGE(drawn != tracers_in_view, "the tracers-only count equals the device count: the force-carrying particles are not drawn or the control is blind");
    }
    std::vector<std::size_t> expected_points;
    for (const Run& r : runs) {
        INFO("blocks " << r.blocks[0] << "x" << r.blocks[1] << "x" << r.blocks[2]);
        const auto [j, refs] = judge_reading(r, all_kinds);
        const std::size_t n_blocks = r.prep.boxes.size();
        CHECK_MESSAGE(j.mask_bad == 0, j.mask_bad << " pixels differ in coverage from the reference");
        CHECK_MESSAGE(j.depth_bad == 0, j.depth_bad << " depth keys are outside relative 1e-6 of |x - p| (worst " << j.worst_depth << ")");
        CHECK_MESSAGE(j.colour_bad == 0, j.colour_bad << " colours differ from the grey map at the index cell by more than 1 LSB (worst " << j.worst_colour << ")");
        std::vector<std::uint32_t> per_block(n_blocks, 0);
        std::size_t total = 0;
        for (std::size_t k = 0; k < refs.size(); ++k)
            if (refs[k].in_view) {
                per_block[owner_block(r.prep.boxes, r.prep.image.owned[k])] += 1;
                ++total;
            }
        expected_points.push_back(total);
        REQUIRE_MESSAGE(r.fr.counts.size() == n_blocks, "the counter has " << r.fr.counts.size() << " entries, expected one per block (" << n_blocks << ")");
        std::size_t sum = 0;
        for (std::size_t bl = 0; bl < n_blocks; ++bl) {
            CHECK_MESSAGE(r.fr.counts[bl] == per_block[bl], "block " << bl << " drew " << r.fr.counts[bl] << " points, the particles whose index cell it owns and that are in view number " << per_block[bl]);
            sum += r.fr.counts[bl];
        }
        CHECK_MESSAGE(sum == total, "the blocks drew " << sum << " points together, the particles in view number " << total << ": a particle was drawn twice or not at all");
    }
    CHECK_MESSAGE((expected_points[0] == expected_points[1] && expected_points[0] == expected_points[2]), "the number of drawn particles differs between the partitions: " << expected_points[0] << ", " << expected_points[1] << ", " << expected_points[2]);
    for (std::size_t p = 1; p < runs.size(); ++p) {
        const rd::Composite& f = runs[p].fr.frame;
        const rd::Composite& g = runs[0].fr.frame;
        std::size_t bad = 0, first = 0;
        for (std::size_t k = 0; k < f.colour.size(); ++k)
            if (f.colour[k] != g.colour[k] || f.depth[k] != g.depth[k]) {
                if (bad == 0) first = k;
                ++bad;
            }
        CHECK_MESSAGE(bad == 0, "the frame of " << runs[p].prep.boxes.size() << " blocks differs from the frame of 1 block in " << bad << " pixels (first: pixel " << first << ")");
    }
#else
    M62_NEED_ENGINE();
#endif
}
