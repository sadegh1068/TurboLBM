#include "m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

rd::RasterScene wall_face_raster() {
    rd::RasterScene s;
    s.camera.name = "wall_faces";
    s.camera.position = {-14.0f, -10.0f, 20.0f};
    s.camera.look_at = {12.0f, 10.0f, 8.0f};
    s.camera.up = {0.0f, 0.0f, 1.0f};
    s.camera.fov_y = 0.6283185f;
    s.camera.near_distance = 1.0f;
    s.camera.width = kImgW;
    s.camera.height = kImgH;
    s.wall_colour = {0.8f, 0.7f, 0.6f};
    s.sky.nadir = {0.0f, 0.0f, 0.0f};
    s.sky.zenith = {1.0f, 1.0f, 1.0f};
    s.count_fragments = true;
    return s;
}

#endif

}

TEST_CASE("rig: the wall-face scene builds on 1 and 8 blocks and holds the cell types it was given") {
#if M62_HAVE_ENGINE
    const Scene sc = wall_face_scene();
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO("blocks " << blocks[0] << "x" << blocks[1] << "x" << blocks[2]);
        std::unique_ptr<sa::Engine> eng = make_scene_engine(sc, blocks);
        CHECK(eng->block_count() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
        const md::BitGroup* kind = eng->celltypes().find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t width = md::elem_bytes(eng->celltypes().elem());
        const std::vector<std::byte> bytes = eng->host("celltype").bytes;
        REQUIRE(bytes.size() == sc.cells() * width);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < sc.cells(); ++i) {
            std::uint32_t word = 0;
            std::memcpy(&word, &bytes[i * width], width);
            bad += kind->code(kind_name(static_cast<Kind>(sc.kind[i]))) != (word & kind->mask());
        }
        CHECK_MESSAGE(bad == 0, bad << " cells of the scene differ in the kind that the engine holds");
        if (blocks[0] == 2) {
            std::vector<BlockBox> boxes;
            for (const auto& p : eng->partition()) boxes.push_back({p.offset, p.owned});
            const Analysis an = analyse(sc, wall_face_raster());
            const CutStats cs = cut_stats(sc, an, boxes);
            MESSAGE("rig: " << an.expected << " drawn faces, " << an.n_culled << " culled, " << cs.seen << " with at least 3 pixel centres in the frame, " << cs.across_cut << " across a cut (" << cs.across_cut_seen
                            << " seen), " << an.outward << " wall sides toward the outside, " << an.to_open << " faces toward pressure or equilibrium cells drawn, " << an.to_open_culled << " culled");
            CHECK(cs.seen >= 200);
            CHECK(cs.across_cut_seen >= 20);
            CHECK(an.outward >= 100);
            CHECK(an.to_open >= 2);
            CHECK(an.to_open_culled >= 2);
            CHECK(an.n_culled >= 100);
        }
    }
#else
    M62_NEED_ENGINE();
#endif
}

TEST_CASE("wall faces: every drawn face at a cut is drawn once by the owner of its wall cell; culled faces and faces beyond a non-periodic face give no fragment; pressure and equilibrium are not drawn") {
#if M62_HAVE_ENGINE
    const Scene sc = wall_face_scene();
    const U3& n = sc.shape;
    const rd::RasterScene rs = wall_face_raster();
    const std::size_t slots = 6 * sc.cells();
    const Analysis an = analyse(sc, rs);
    const std::vector<std::uint8_t>& expect = an.expect;
    const std::vector<Bounds>& bounds = an.bounds;

    const Run one = render_scene(sc, {1, 1, 1}, rs);
    const Run eight = render_scene(sc, {2, 2, 2}, rs);
    REQUIRE(one.counts.size() == 1);
    REQUIRE(eight.counts.size() == 8);
    for (const auto& c : one.counts) REQUIRE(c.size() == slots);
    for (const auto& c : eight.counts) REQUIRE(c.size() == slots);
    REQUIRE(eight.blocks.size() == 8);
    const auto owner = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return owner_of(eight.blocks, x, y, z); };

    const CutStats cs = cut_stats(sc, an, eight.blocks);
    MESSAGE("GFX-21: " << an.expected << " drawn faces, " << an.n_culled << " culled faces, " << cs.seen << " drawn faces with at least 3 pixel centres in the frame, " << cs.across_cut << " across a cut (" << cs.across_cut_seen
                       << " seen), " << an.outward << " wall sides toward the outside, " << an.to_open << " faces toward pressure or equilibrium cells drawn, " << an.to_open_culled << " culled");
    REQUIRE(cs.seen >= 200);
    REQUIRE(cs.across_cut_seen >= 20);
    REQUIRE(an.outward >= 100);
    REQUIRE(an.to_open >= 2);
    REQUIRE(an.to_open_culled >= 2);
    REQUIRE(an.n_culled >= 100);

    std::size_t bad_zero = 0, bad_culled = 0, bad_range = 0, nonzero_faces = 0;
    for (std::size_t s = 0; s < slots; ++s) {
        const std::uint32_t c = one.counts[0][s];
        if (!expect[s]) {
            bad_zero += c != 0;
            bad_culled += an.culled[s] && c != 0;
        } else {
            bad_range += c < bounds[s].lo || c > bounds[s].hi;
            nonzero_faces += c != 0;
        }
    }
    CHECK_MESSAGE(bad_culled == 0, bad_culled << " culled faces (n . (c - p) <= 0) emitted fragments (1 block): culling is missing or reversed");
    CHECK_MESSAGE(bad_zero == 0, bad_zero << " slots that are not drawn faces (culled, toward a wall, toward the outside, of a pressure or equilibrium cell, or of a fluid cell) hold fragments (1 block)");
    CHECK_MESSAGE(bad_range == 0, bad_range << " drawn faces hold a fragment count outside the analytic bounds (1 block)");
    CHECK(nonzero_faces >= cs.seen);
    CHECK(nonzero_faces < an.expected + an.n_culled);

    std::size_t bad_sum = 0, bad_owner = 0, bad_other = 0, neighbour_drew = 0, control_nonzero = 0;
    for (std::uint32_t z = 0; z < n[2]; ++z)
        for (std::uint32_t y = 0; y < n[1]; ++y)
            for (std::uint32_t x = 0; x < n[0]; ++x)
                for (int d = 0; d < 6; ++d) {
                    const std::size_t s = 6 * sc.index(x, y, z) + d;
                    std::uint64_t sum = 0;
                    int reporting = 0, last = -1;
                    for (std::size_t k = 0; k < eight.counts.size(); ++k) {
                        sum += eight.counts[k][s];
                        if (eight.counts[k][s] != 0) {
                            ++reporting;
                            last = static_cast<int>(k);
                        }
                    }
                    if (!expect[s]) {
                        bad_other += sum != 0;
                        continue;
                    }
                    bad_sum += sum != one.counts[0][s];
                    if (reporting > 1 || (reporting == 1 && last != owner(x, y, z))) ++bad_owner;
                    const int axis = d / 2, sgn = (d & 1) ? 1 : -1;
                    std::array<long long, 3> nb{x, y, z};
                    nb[axis] += sgn;
                    const int ob = owner(static_cast<std::uint32_t>(nb[0]), static_cast<std::uint32_t>(nb[1]), static_cast<std::uint32_t>(nb[2]));
                    if (ob != owner(x, y, z)) {
                        neighbour_drew += eight.counts[static_cast<std::size_t>(ob)][s] != 0;
                        control_nonzero += one.counts[0][s] != 0;
                    }
                }
    CHECK_MESSAGE(bad_other == 0, bad_other << " slots that are not drawn faces hold fragments (8 blocks)");
    CHECK_MESSAGE(bad_sum == 0, bad_sum << " faces: the fragments of the 8 blocks do not add up to the 1-block count");
    CHECK_MESSAGE(bad_owner == 0, bad_owner << " faces are drawn by more than one block or by a block that does not own the wall cell");
    CHECK_MESSAGE(neighbour_drew == 0, neighbour_drew << " faces across a cut are also drawn by the block of the neighbour cell");
    CHECK(control_nonzero >= 20);
    CHECK(one.frame.colour == eight.frame.colour);
    CHECK(one.frame.depth == eight.frame.depth);
#else
    M62_NEED_ENGINE();
#endif
}
