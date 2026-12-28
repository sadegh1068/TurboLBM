#include "../../l1/render_walls/m6_2_rig.hpp"

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_ENGINE

struct Diff {
    std::size_t pixels = 0;
    std::vector<std::string> first;
};

Diff compare_frames(const rd::Composite& a, const rd::Composite& b, std::size_t limit = 20) {
    Diff d;
    REQUIRE(a.colour.size() == b.colour.size());
    REQUIRE(a.depth.size() == b.depth.size());
    for (std::size_t k = 0; k < a.colour.size(); ++k)
        if (a.colour[k] != b.colour[k] || a.depth[k] != b.depth[k]) {
            ++d.pixels;
            if (d.first.size() < limit) d.first.push_back(std::to_string(k % a.w) + "," + std::to_string(k / a.w) + "," + std::to_string(a.depth[k]) + "," + std::to_string(b.depth[k]) + "," + std::to_string(a.colour[k]) + "," + std::to_string(b.colour[k]));
        }
    return d;
}

float fl_shift(float p, float o) {
    volatile float shifted = p - o;
    volatile float back = shifted + o;
    return back;
}

#endif

}

TEST_CASE("I8 for I1: the wall box frame is bit-identical on 1, 2 and 8 blocks; control: block-shifted FP32 coordinates differ") {
#if M62_HAVE_ENGINE
    const rd::RasterScene rs = wall_box_raster();
    const Scene sc = wall_box_scene();
    const Run one = render_scene(sc, {1, 1, 1}, rs);
    std::size_t covered = 0;
    for (std::uint32_t d : one.frame.depth) covered += d != 0xFFFFFFFFu;
    REQUIRE(covered >= 500);

    const std::filesystem::path dir = output_dir("img_partitions_wall_box");
    std::ofstream diff_csv(dir / "first_differences.csv");
    diff_csv << "blocks,i,j,depth_one,depth_other,colour_one,colour_other\n";
    std::vector<BlockBox> last_blocks;
    for (const U3& blocks : {U3{2, 1, 1}, U3{2, 2, 2}}) {
        const std::string label = std::to_string(blocks[0]) + "x" + std::to_string(blocks[1]) + "x" + std::to_string(blocks[2]);
        INFO("blocks " << label);
        const Run r = render_scene(sc, blocks, rs);
        REQUIRE(r.blocks.size() == static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2]);
        for (int ax = 0; ax < 3; ++ax) {
            if (blocks[ax] < 2) continue;
            for (const BlockBox& bb : r.blocks) {
                const std::uint32_t cut = bb.offset[ax];
                if (cut == 0) continue;
                CHECK_MESSAGE((cut > kBoxLo[ax] && cut <= kBoxHi[ax]), "axis " << ax << ": the cut at cell " << cut << " does not cross the box " << kBoxLo[ax] << ".." << kBoxHi[ax]);
            }
        }
        const Diff d = compare_frames(one.frame, r.frame);
        for (const std::string& line : d.first) diff_csv << label << "," << line << "\n";
        CHECK_MESSAGE(d.pixels == 0, d.pixels << " pixels of the " << label << " frame differ from the 1-block frame (colour or depth key)");
        last_blocks = r.blocks;
    }

    rd::RasterScene shifted = rs;
    bool changed = false;
    std::string how;
    for (const BlockBox& bb : last_blocks) {
        for (int k = 0; k < 3; ++k) shifted.camera.position[k] = fl_shift(rs.camera.position[k], static_cast<float>(bb.offset[k]));
        if (shifted.camera.position != rs.camera.position) {
            changed = true;
            how = "(p - o) + o with o = (" + std::to_string(bb.offset[0]) + ", " + std::to_string(bb.offset[1]) + ", " + std::to_string(bb.offset[2]) + ")";
            break;
        }
    }
    if (!changed) {
        for (int k = 0; k < 3; ++k) shifted.camera.position[k] = std::nextafter(rs.camera.position[k], 1e9f);
        how = "one ulp per component";
    }
    const Run ctl = render_scene(sc, {1, 1, 1}, shifted);
    const Diff cd = compare_frames(one.frame, ctl.frame);
    MESSAGE("I8 control: camera " << how << ": " << cd.pixels << " of " << one.frame.colour.size() << " pixels differ from the frame of p");
    CHECK_MESSAGE(cd.pixels >= 20, "the comparison does not see a change of the FP32 camera position by one rounding step: the control is too weak");
#else
    M62_NEED_ENGINE();
#endif
}
