#include "../../l1/render_isosurface/m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

struct Scn {
    std::string name;
    Scene scene;
    std::vector<float> field;
};

std::vector<Scn> scenes() {
    const U3 shape{48, 40, 32};
    std::vector<Scn> v;
    v.push_back({"I2 plane", empty_scene(shape), field_plane(shape)});
    v.push_back({"I3 sphere", empty_scene(shape), field_sphere(shape)});
    v.push_back({"saddle", empty_scene(shape), field_saddle(shape)});
    const Scene ws = wall_sphere_scene();
    v.push_back({"sphere and walls", ws, wall_sphere_field(ws)});
    return v;
}

Cuts cuts_for(const Scn& s, const U3& blocks) {
    Cuts c;
    c[0] = {22};
    if (blocks[1] > 1) c[1] = {23};
    if (blocks[2] > 1) c[2] = {s.name == "I2 plane" ? 16u : 13u};
    return c;
}

std::vector<std::string> first_differences(const rd::Composite& a, const rd::Composite& b, std::size_t limit = 20) {
    std::vector<std::string> out;
    for (std::size_t k = 0; k < a.colour.size() && out.size() < limit; ++k)
        if (a.colour[k] != b.colour[k] || a.depth[k] != b.depth[k])
            out.push_back(std::to_string(k % a.w) + "," + std::to_string(k / a.w) + "," + std::to_string(a.depth[k]) + "," + std::to_string(b.depth[k]) + "," + std::to_string(a.colour[k]) + "," + std::to_string(b.colour[k]));
    return out;
}

#endif

}

TEST_CASE("I8 for I2, I3: the isosurface frame is bit-identical on 1, 2 and 8 blocks, cuts through the surface and the walls; control: a vertex moved by a few ulp is detected") {
#if M62_HAVE_ENGINE
    const rd::RasterScene rs = iso_raster();
    std::ofstream diff_csv(output_dir("img_partitions_iso") / "first_differences.csv");
    diff_csv << "scene,blocks,i,j,depth_one,depth_other,colour_one,colour_other\n";
    for (const Scn& s : scenes()) {
        INFO("scene " << s.name);
        const IsoRun one = run_iso_scene(s.scene, s.field, {1, 1, 1}, rs, kIso, false);
        std::size_t covered = 0;
        for (std::uint32_t d : one.frame.depth) covered += d != 0xFFFFFFFFu;
        CHECK_MESSAGE(covered >= 1500, "the scene is seen by only " << covered << " pixels");
        for (const U3& blocks : {U3{2, 1, 1}, U3{2, 2, 2}}) {
            INFO("blocks " << blocks_label(blocks));
            const Cuts split_cuts = cuts_for(s, blocks);
            const IsoRun r = run_iso_scene(s.scene, s.field, blocks, rs, kIso, false, {false, false, false}, &split_cuts);
            REQUIRE(r.blocks.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
            for (int ax = 0; ax < 3; ++ax) {
                if (blocks[static_cast<std::size_t>(ax)] < 2) continue;
                std::set<std::uint32_t> cuts;
                for (const BlockBox& bb : r.blocks)
                    if (bb.offset[static_cast<std::size_t>(ax)] != 0) cuts.insert(bb.offset[static_cast<std::size_t>(ax)]);
                REQUIRE(!cuts.empty());
                for (std::uint32_t cut : cuts) {
                    if (s.name == "I2 plane") {
                        if (ax == 2) CHECK_MESSAGE(cut == 16, "the z cut is at " << cut << ", not on the layer of dual cells (15, 16) of the plane");
                        else CHECK_MESSAGE((cut > 0 && cut < (ax == 0 ? 47u : 39u)), "the cut at " << cut << " on axis " << ax << " is outside the plane");
                    } else if (s.name == "I3 sphere" || s.name == "sphere and walls") {
                        const double lo = kSphereC[ax] - kSphereR, hi = kSphereC[ax] + kSphereR;
                        CHECK_MESSAGE((cut > lo && cut < hi), "the cut at " << cut << " on axis " << ax << " misses the sphere (" << lo << " .. " << hi << ")");
                    }
                }
            }
            const rd::Composite& a = one.frame;
            const std::size_t differ = frames_differ(a, r.frame);
            for (const std::string& line : first_differences(a, r.frame)) diff_csv << s.name << "," << blocks_label(blocks) << "," << line << "\n";
            CHECK_MESSAGE(differ == 0, differ << " pixels of the " << blocks_label(blocks) << " frame differ from the 1-block frame (colour or depth key)");
        }
        if (s.name == "sphere and walls") {
            const Cuts split_cuts = cuts_for(s, {2, 2, 2});
            const IsoRun r = run_iso_scene(s.scene, s.field, {2, 2, 2}, rs, kIso, false, {false, false, false}, &split_cuts);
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
    }
    const Scn sphere = scenes()[1];
    const IsoRun base = run_iso_scene(sphere.scene, sphere.field, {1, 1, 1}, rs, kIso, false);
    const IsoRun moved = run_iso_scene(sphere.scene, sphere.field, {1, 1, 1}, rs, kIso + 0x1p-20f, false);
    const std::size_t d = frames_differ(base.frame, moved.frame);
    MESSAGE("I8 control: isovalue + 2^-20: " << d << " of " << base.frame.colour.size() << " pixels differ");
    CHECK_MESSAGE(d >= 20, "the comparison does not detect a vertex moved by a few ulp (" << d << " pixels differ): the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
