#include "m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

struct SceneCase {
    std::string name;
    Scene scene;
    std::vector<float> field;
};

std::vector<SceneCase> scenes() {
    const U3 shape{48, 40, 32};
    std::vector<SceneCase> v;
    v.push_back({"sphere", empty_scene(shape), field_sphere(shape)});
    v.push_back({"tilted_plane", empty_scene(shape), field_tilted_plane(shape)});
    v.push_back({"saddle", empty_scene(shape), field_saddle(shape)});
    v.push_back({"random", random_scene(shape), field_random(shape, 20261124)});
    return v;
}

#endif

}

TEST_CASE("device triangles equal the host triangles: sphere, tilted plane, saddle and random field with walls, 1 block and 2 x 2 x 2 blocks") {
#if M62_HAVE_ENGINE
    const std::array<bool, 3> open{false, false, false};
    for (const SceneCase& sc : scenes())
        for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
            INFO("scene " << sc.name << ", blocks " << blocks_label(blocks));
            const IsoRun run = run_iso_scene(sc.scene, sc.field, blocks, iso_raster(), kIso, true);
            REQUIRE(run.records.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
            const std::vector<HostTri> host = host_mesh(sc.scene.shape, open, sc.field, sc.scene.kind, kIso);
            const TriCompare c = compare_triangles(host, run.records);
            MESSAGE(sc.name << " " << blocks_label(blocks) << ": host " << c.host << " triangles, device " << c.device << ", missing " << c.missing << ", extra " << c.extra << ", duplicates " << c.duplicates
                            << ", triangles compared bit for bit " << c.exact_checked << " and in wall-adjacent dual cells " << c.wall_checked << " (3 vertices each), bad " << c.vertex_bad);
            CHECK(c.host >= 3000);
            CHECK_MESSAGE(c.missing == 0, c.missing << " host triangles are not emitted by the device");
            CHECK_MESSAGE(c.extra == 0, c.extra << " device triangles have no host triangle (a dual cell beyond the rule, or a wrong table entry)");
            CHECK_MESSAGE(c.duplicates == 0, c.duplicates << " triangles are emitted twice");
            CHECK_MESSAGE(c.vertex_bad == 0, c.vertex_bad << " triangles differ in a vertex");
            CHECK(c.device == c.host);
            if (sc.name == "random") {
                CHECK(c.wall_checked >= 20);
                const std::vector<HostTri> rev = host_mesh(sc.scene.shape, open, sc.field, sc.scene.kind, kIso, true, nullptr, false, true);
                const TriCompare r = compare_triangles(rev, run.records);
                MESSAGE("control: reverse-order substitute: " << r.vertex_bad << " of " << r.wall_checked << " wall-adjacent triangles (" << 3 * r.wall_checked << " vertices) differ from the device");
                CHECK_MESSAGE(r.vertex_bad >= 1, "the comparison does not see the order of the wall substitute: no vertex differs with the sum in reverse order");
            }
            if (sc.name == "sphere" && blocks[0] == 1) {
                const std::vector<HostTri> other = host_mesh(sc.scene.shape, open, sc.field, sc.scene.kind, 0.5001f);
                const TriCompare d = compare_triangles(other, run.records);
                MESSAGE("control: host at the isovalue 0.5001 against the device records: missing " << d.missing << ", extra " << d.extra << ", vertex differences " << d.vertex_bad);
                CHECK_MESSAGE(d.missing + d.extra + d.vertex_bad >= 1000, "the comparison does not see an isovalue shifted by 1e-4");
            }
        }
#else
    M62_NEED_ENGINE();
#endif
}
