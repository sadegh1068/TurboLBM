#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

const U3 kShape{48, 40, 32};

Setup stale_setup(const U3& blocks) {
    Setup s;
    s.blocks = blocks;
    s.scene = m62::empty_scene(kShape);
    s.periodic = {false, true, true};
    s.modules = {"boundary.equilibrium"};
    s.scene.fill(m62::k_equilibrium, {0, 0, 0}, {0, kShape[1] - 1, kShape[2] - 1});
    s.scene.fill(m62::k_equilibrium, {kShape[0] - 1, 0, 0}, {kShape[0] - 1, kShape[1] - 1, kShape[2] - 1});
    s.u.assign(3 * s.scene.cells(), 0.0f);
    for (std::size_t n = 0; n < s.scene.cells(); ++n) s.u[n] = 0.05f;
    s.raster = outside_camera();
    s.raster.camera.width = 64;
    s.raster.camera.height = 48;
    s.tracer.count_points = true;
    m62::Rng rng(0x65FA11ull);
    for (int k = 0; k < 160; ++k) s.particles.push_back(P{{rng.uniform(46.9, 47.95), rng.uniform(1.0, 39.0), rng.uniform(1.0, 31.0)}, false, true});
    return s;
}

std::vector<std::uint32_t> expected_per_block(const Prepared& p, const m62::Basis64& b, std::size_t* total_active) {
    std::vector<std::uint32_t> per(p.boxes.size(), 0);
    std::size_t active = 0;
    for (const lag::ParticleRecord& r : p.image.owned) {
        if (!r.active) continue;
        ++active;
        if (!reference_of(b, xi_of(r)).in_view) continue;
        std::array<std::uint32_t, 3> c{};
        for (std::size_t a = 0; a < 3; ++a) c[a] = static_cast<std::uint32_t>(a == 0 ? std::min<std::int64_t>(std::max<std::int64_t>(r.index[a], 0), static_cast<std::int64_t>(kShape[a]) - 1) : ((r.index[a] % static_cast<std::int64_t>(kShape[a])) + kShape[a]) % kShape[a]);
        const int blk = m62::owner_of(p.boxes, c[0], c[1], c[2]);
        REQUIRE(blk >= 0);
        per[static_cast<std::size_t>(blk)] += 1;
    }
    if (total_active) *total_active = active;
    return per;
}

#endif

}

TEST_CASE("stale count: with a frame every step and particles removed during the run, the point counter equals the number of active owned particles in view of an identical run read out at the same steps, on both partitions") {
#if M62_HAVE_ENGINE
    std::vector<std::vector<std::size_t>> sums;
    std::vector<std::set<std::uint64_t>> ids_at_end;
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO("blocks " << blocks[0] << "x" << blocks[1] << "x" << blocks[2]);
        const Setup s = stale_setup(blocks);
        const m62::Basis64 b = m62::camera_basis(s.raster);
        Prepared a = prepare(s);
        Prepared r = prepare(s);
        sa::ProbeFrameOptions opt;
        opt.width = s.raster.camera.width;
        opt.height = s.raster.camera.height;
        opt.every = 1;
        m62::set_raster(opt, s.raster);
        M65_SET_TRACERS(opt, s.tracer);
        sa::ImageOutputs out(*a.eng, opt);
        std::size_t active_prev = 0, in_view0 = 0, falling_intervals = 0, active_start = 0, active_now = 0;
        for (std::uint32_t c : expected_per_block(r, b, &active_start)) in_view0 += c;
        active_prev = active_start;
        CHECK_MESSAGE(in_view0 >= 40, "only " << in_view0 << " particles are in view at the start");
        std::string trace = "active " + std::to_string(active_start);
        sums.emplace_back();
        for (unsigned t = 1; t <= 20; ++t) {
            a.eng->run(1);
            r.eng->run(1);
            if (t % 5 != 0) continue;
            CHECK(sa::last_frame_time(out) == t);
            const std::vector<std::uint32_t> counts = tracer_counts(out);
            r.image = r.eng->particle_image();
            const std::vector<std::uint32_t> want = expected_per_block(r, b, &active_now);
            REQUIRE(counts.size() == want.size());
            std::size_t sum = 0;
            for (std::size_t k = 0; k < want.size(); ++k) {
                CHECK_MESSAGE(counts[k] == want[k], "step " << t << ", block " << k << ": the frame drew " << counts[k] << " points, the active owned particles in view number " << want[k]);
                sum += counts[k];
            }
            sums.back().push_back(sum);
            falling_intervals += active_now < active_prev;
            active_prev = active_now;
            trace += " -> " + std::to_string(active_now);
        }
        std::set<std::uint64_t> ids;
        for (const lag::ParticleRecord& rec : r.image.owned)
            if (rec.active) ids.insert(rec.id);
        ids_at_end.push_back(ids);
        CHECK_MESSAGE(active_start >= active_now + 10, "only " << active_start - active_now << " particles were removed in 20 steps (" << trace << ")");
        CHECK_MESSAGE(falling_intervals >= 3, "the active count fell in only " << falling_intervals << " of the 4 intervals (" << trace << "): the removal is not spread over the run");
        MESSAGE("stale count, " << blocks[0] << "x" << blocks[1] << "x" << blocks[2] << " blocks, active at 0, 5, 10, 15, 20: " << trace);
    }
    REQUIRE(sums.size() == 2);
    CHECK_MESSAGE(sums[0] == sums[1], "the counter sums of 1 block and of 2 x 2 x 2 blocks differ at the compared steps");
    CHECK_MESSAGE(ids_at_end[0] == ids_at_end[1], "the sets of active ids at step 20 differ between 1 block (" << ids_at_end[0].size() << ") and 2 x 2 x 2 blocks (" << ids_at_end[1].size() << ")");
#else
    M62_NEED_ENGINE();
#endif
}
