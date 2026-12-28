#include "../../l1/render_rays/m6_4a_rig.hpp"

namespace {

using namespace turbolbm_m64a;

#if M62_HAVE_ENGINE

struct Scn {
    std::string name;
    Scene scene;
    std::vector<float> field;
};

CutSet cuts_for(const Scn& s, const U3& blocks) {
    CutSet c;
    c[0] = {22};
    if (blocks[1] == 2) c[1] = {23};
    if (blocks[2] == 2) c[2] = {s.name == "I2 plane" ? 16u : 13u};
    return c;
}

std::vector<Scn> scenes() {
    const U3 shape{48, 40, 32};
    std::vector<Scn> v;
    v.push_back({"I2 plane", empty_scene(shape), field_plane(shape)});
    v.push_back({"I3 sphere", empty_scene(shape), field_sphere(shape)});
    const Scene ws = wall_sphere_scene();
    v.push_back({"sphere and walls", ws, wall_sphere_field(ws)});
    return v;
}

struct Diff {
    std::size_t depth = 0, mask = 0, colour = 0;
};
Diff diff_of(const rd::Composite& a, const rd::Composite& b, std::vector<std::string>* first, const std::string& label) {
    Diff d;
    for (std::size_t k = 0; k < a.depth.size(); ++k) {
        const bool md = a.depth[k] != b.depth[k], mm = (a.depth[k] != 0xFFFFFFFFu) != (b.depth[k] != 0xFFFFFFFFu), mc = a.colour[k] != b.colour[k];
        d.depth += md;
        d.mask += mm;
        d.colour += mc;
        if ((md || mm) && first && first->size() < 20)
            first->push_back(label + "," + std::to_string(k % a.w) + "," + std::to_string(k / a.w) + "," + std::to_string(a.depth[k]) + "," + std::to_string(b.depth[k]));
    }
    return d;
}

#endif

}

TEST_CASE("I8 for I4: the depth buffer and the hit mask of primary rays are bit-identical on 1, 2 and 8 blocks, cuts through the surface and the walls; control: a vertex moved by a few ulp is detected") {
#if M62_HAVE_ENGINE
    const rd::RasterScene rs = iso_raster();
    std::vector<std::string> first;
    for (const Scn& s : scenes()) {
        INFO("scene " << s.name);
        const RayRun one = run_scene_frame(s.scene, s.field, {1, 1, 1}, rs, kIso, true);
        const std::size_t covered = covered_pixels(one.frame);
        CHECK_MESSAGE(covered >= 1500, "the scene is hit by only " << covered << " pixels");
        for (const U3& blocks : {U3{2, 1, 1}, U3{2, 2, 2}}) {
            INFO("blocks " << blocks_label(blocks));
            const CutSet cutset = cuts_for(s, blocks);
            const RayRun r = run_scene_frame(s.scene, s.field, blocks, rs, kIso, true, {false, false, false}, &cutset);
            REQUIRE(r.blocks.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
            REQUIRE(r.block_frames.size() == r.blocks.size());
            for (int ax = 0; ax < 3; ++ax) {
                if (blocks[static_cast<std::size_t>(ax)] < 2) continue;
                std::set<std::uint32_t> cuts;
                for (const BlockBox& bb : r.blocks)
                    if (bb.offset[static_cast<std::size_t>(ax)] != 0) cuts.insert(bb.offset[static_cast<std::size_t>(ax)]);
                REQUIRE(!cuts.empty());
                for (std::uint32_t cut : cuts) {
                    if (s.name == "I2 plane") {
                        if (ax == 2) CHECK_MESSAGE(cut == 16, "the z cut is at " << cut << ", not on the layer of dual cells (15, 16) of the plane");
                    } else {
                        const double lo = kSphereC[ax] - kSphereR, hi = kSphereC[ax] + kSphereR;
                        CHECK_MESSAGE((cut > lo && cut < hi), "the cut at " << cut << " on axis " << ax << " misses the sphere (" << lo << " .. " << hi << ")");
                    }
                }
            }
            if (s.name == "sphere and walls" && blocks[2] == 2) {
                for (int ax = 0; ax < 3; ++ax) {
                    bool crosses = false;
                    for (const BlockBox& bb : r.blocks) {
                        const std::uint32_t cut = bb.offset[static_cast<std::size_t>(ax)];
                        if (cut == 0) continue;
                        for (const auto& box : {std::make_pair(kWsLo, kWsHi), std::make_pair(kPlateLo, kPlateHi)})
                            crosses = crosses || (cut > box.first[static_cast<std::size_t>(ax)] && cut <= box.second[static_cast<std::size_t>(ax)]);
                    }
                    CHECK_MESSAGE(crosses, "no cut of the 8-block partition crosses a wall box on axis " << ax);
                }
            }
            const Diff d = diff_of(one.frame, r.frame, &first, s.name + "," + blocks_label(blocks));
            MESSAGE(s.name << " on " << blocks_label(blocks) << ": depth keys differ in " << d.depth << " pixels, hit mask in " << d.mask << ", colour (reported) in " << d.colour);
            CHECK_MESSAGE(d.depth == 0, d.depth << " depth keys of the " << blocks_label(blocks) << " frame differ from the 1-block frame");
            CHECK_MESSAGE(d.mask == 0, d.mask << " hit-mask pixels of the " << blocks_label(blocks) << " frame differ from the 1-block frame");
            std::size_t blocks_with_hits = 0, below_composite = 0;
            for (const rd::Frame& bf : r.block_frames) {
                std::size_t hits = 0;
                for (std::size_t k = 0; k < bf.depth.size(); ++k) {
                    hits += bf.depth[k] != 0xFFFFFFFFu;
                    below_composite += bf.depth[k] < r.frame.depth[k];
                }
                blocks_with_hits += hits > 0;
            }
            CHECK_MESSAGE(blocks_with_hits >= 2, "only " << blocks_with_hits << " block(s) have a primary-ray hit on " << blocks_label(blocks));
            CHECK_MESSAGE(below_composite == 0, below_composite << " block pixels have a depth below the composited frame");
        }
    }
    if (!first.empty()) {
        std::ofstream csv(output_dir("img_i8_for_i4") / "first_differences.csv");
        csv << "scene,blocks,i,j,depth_one,depth_other\n";
        for (const std::string& line : first) csv << line << "\n";
    }
    const Scn sphere = scenes()[1];
    const RayRun base = run_scene_frame(sphere.scene, sphere.field, {1, 1, 1}, rs, kIso, true);
    const RayRun moved = run_scene_frame(sphere.scene, sphere.field, {1, 1, 1}, rs, kIso + 0x1p-20f, true);
    const Diff cd = diff_of(base.frame, moved.frame, nullptr, "");
    MESSAGE("I8 for I4 control: isovalue + 2^-20: " << cd.depth << " of " << base.frame.depth.size() << " depth keys differ");
    CHECK_MESSAGE(cd.depth >= 20, "the comparison does not detect a vertex moved by a few ulp (" << cd.depth << " depth keys differ): the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
