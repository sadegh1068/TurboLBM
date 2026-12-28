#include "m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

struct Bad {
    std::uint32_t x, y, z;
    float value;
};
const Bad kBad[4] = {{22, 20, 28, std::numeric_limits<float>::quiet_NaN()}, {24, 22, 4, std::numeric_limits<float>::quiet_NaN()},
                     {12, 20, 16, std::numeric_limits<float>::infinity()}, {36, 20, 13, -std::numeric_limits<float>::infinity()}};

#endif

}

TEST_CASE("non-finite scalar values: no fragment from the dual cells that read them, no error, the rest of the frame unchanged; 1 and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = empty_scene(shape);
    std::vector<float> bad_field = field_sphere(shape), zero_field = bad_field;
    for (const Bad& b : kBad) {
        const std::size_t i = b.x + static_cast<std::size_t>(shape[0]) * (b.y + static_cast<std::size_t>(shape[1]) * b.z);
        bad_field[i] = b.value;
        zero_field[i] = 0.0f;
    }
    std::set<std::uint32_t> blocked;
    for (const Bad& b : kBad)
        for (int dz = -1; dz <= 0; ++dz)
            for (int dy = -1; dy <= 0; ++dy)
                for (int dx = -1; dx <= 0; ++dx) {
                    const int x = static_cast<int>(b.x) + dx, y = static_cast<int>(b.y) + dy, z = static_cast<int>(b.z) + dz;
                    if (x >= 0 && y >= 0 && z >= 0 && x < 47 && y < 39 && z < 31) blocked.insert(static_cast<std::uint32_t>(x + 48 * (y + 40 * z)));
                }
    const std::vector<HostTri> full = host_mesh(shape, {false, false, false}, zero_field, sc.kind, kIso);
    std::vector<HostTri> kept;
    for (const HostTri& t : full)
        if (!blocked.count(t.cell)) kept.push_back(t);
    const std::size_t removed = full.size() - kept.size();
    MESSAGE("non-finite: " << blocked.size() << " dual cells read a non-finite cell; " << removed << " triangles of the zero-filled field are in them and are removed from the reference");
    CHECK(removed >= 8);
    const rd::RasterScene rs = iso_raster();
    const RefImage ref = reference_image(rs, kept, kSurfaceColour);
    const RefImage ref_full = reference_image(rs, full, kSurfaceColour);
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO("blocks " << blocks_label(blocks));
        Cuts cuts;
        if (blocks[0] > 1) cuts = {std::vector<std::uint32_t>{22}, std::vector<std::uint32_t>{23}, std::vector<std::uint32_t>{13}};
        IsoRun run;
        bool threw = false;
        try {
            run = run_iso_scene(sc, bad_field, blocks, rs, kIso, true, {false, false, false}, blocks[0] > 1 ? &cuts : nullptr);
        } catch (const turbolbm::Error& e) {
            threw = true;
            MESSAGE("error: " << e.what());
        }
        REQUIRE_MESSAGE(!threw, "non-finite values of the scalar are not an error");
        const TriCompare c = compare_triangles(kept, run.records);
        std::size_t in_blocked = 0;
        for (const auto& blk : run.records)
            for (const TriRec& t : blk) in_blocked += blocked.count(t.cell);
        const Verdict v = judge(run.frame, ref, 1e-5, 1);
        const Verdict w = judge(run.frame, ref_full, 1e-5, 1);
        const TriCompare u = compare_triangles(full, run.records);
        MESSAGE(blocks_label(blocks) << ": device " << c.device << " triangles, host (reduced) " << c.host << ", missing " << c.missing << ", extra " << c.extra << ", duplicates " << c.duplicates << ", bad vertices " << c.vertex_bad
                                     << ", triangles in dual cells that read a non-finite cell " << in_blocked << "; frame: mask " << v.mask_bad << ", depth " << v.depth_bad << ", colour " << v.colour_bad << ", exempt share " << v.exempt_share
                                     << "; control (cells not removed): missing " << u.missing << ", judged bad pixels " << w.mask_bad + w.depth_bad + w.colour_bad);
        CHECK_MESSAGE(in_blocked == 0, in_blocked << " triangles come from dual cells that read a non-finite value");
        CHECK(c.missing == 0);
        CHECK(c.extra == 0);
        CHECK(c.duplicates == 0);
        CHECK(c.vertex_bad == 0);
        CHECK(c.device == c.host);
        CHECK(v.exempt_share <= 0.06);
        CHECK_MESSAGE(v.mask_bad == 0, v.mask_bad << " pixels differ in coverage from the frame of the same field without the dual cells that read a non-finite cell");
        CHECK_MESSAGE(v.depth_bad == 0, v.depth_bad << " depth keys differ");
        CHECK_MESSAGE(v.colour_bad == 0, v.colour_bad << " colours differ");
        CHECK_MESSAGE(u.missing >= 8, "the comparison does not see the removal of the dual cells (" << u.missing << " triangles missing against the unfiltered mesh)");
        CHECK_MESSAGE(w.mask_bad + w.depth_bad + w.colour_bad >= 5, "the frame comparison does not see the removal (" << w.mask_bad + w.depth_bad + w.colour_bad << " judged pixels differ)");
    }
#else
    M62_NEED_ENGINE();
#endif
}
