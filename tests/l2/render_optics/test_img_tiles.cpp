#include "m6_4b_rig.hpp"

namespace {

using namespace turbolbm_m64b;

#if M62_HAVE_ENGINE

struct Tiles {
    std::uint32_t w, h;
};

struct TileRun {
    rd::Composite frame;
    std::vector<rd::Frame> blocks;
    std::vector<std::uint32_t> launches;
};

TileRun frame_with_tile(sa::Engine& eng, rd::RasterScene rs, const Tiles& t) {
    enable_iso(rs, kIso, kSurfaceColour, false);
    sa::ProbeFrameOptions opt;
    opt.width = rs.camera.width;
    opt.height = rs.camera.height;
    opt.every = 1;
    opt.iso_field = "iso";
    set_raster(opt, rs);
    set_raytrace_option(opt);
    m64b::set_ray_shading(opt, 1, 1.333f);
    m64b::set_ray_tile(opt, t.w, t.h);
    sa::ImageOutputs out(eng, opt);
    TileRun r;
    r.frame = composite_of(out);
    r.blocks = last_block_frames(out);
    r.launches = m64b::ray_launches(out);
    return r;
}

std::size_t blocks_differ(const std::vector<rd::Frame>& a, const std::vector<rd::Frame>& b) {
    std::size_t n = 0;
    if (a.size() != b.size()) return 1;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < a[i].depth.size(); ++k) n += a[i].depth[k] != b[i].depth[k] || a[i].colour[k] != b[i].colour[k];
    return n;
}

#endif

}

TEST_CASE("tiles of the ray pass: depth, hit mask and colour of the frame are bit-identical for the tile sizes whole frame, 64 x 64 and 16 x 8 on 1 and 2 x 2 x 2 blocks, and the launches per block equal the number of tiles") {
#if M62_HAVE_ENGINE
    const Scene sc = wall_sphere_scene();
    const std::vector<float> field = wall_sphere_field(sc);
    const rd::RasterScene rs = iso_raster();
    const std::uint32_t W = rs.camera.width, H = rs.camera.height;
    const Tiles tiles[3] = {{W, H}, {64, 64}, {16, 8}};
    const std::uint32_t expect[3] = {1, 6, 150};
    for (std::size_t q = 0; q < 3; ++q) REQUIRE(expect[q] == ((W + tiles[q].w - 1) / tiles[q].w) * ((H + tiles[q].h - 1) / tiles[q].h));
    for (const U3& blocks : {U3{1, 1, 1}, U3{2, 2, 2}}) {
        INFO("blocks " << blocks_label(blocks));
        std::unique_ptr<sa::Engine> eng = make_iso_engine(sc, field, blocks);
        const TileRun whole = frame_with_tile(*eng, rs, tiles[0]);
        std::size_t hits = 0, with_hits = 0;
        for (std::uint32_t d : whole.frame.depth) hits += d != 0xFFFFFFFFu;
        for (const rd::Frame& f : whole.blocks) {
            std::size_t h = 0;
            for (std::uint32_t d : f.depth) h += d != 0xFFFFFFFFu;
            with_hits += h > 0;
        }
        REQUIRE_MESSAGE(hits >= 1500, "the whole-frame run hits only " << hits << " pixels");
        if (blocks[0] > 1) REQUIRE_MESSAGE(with_hits >= 2, "only " << with_hits << " blocks have hits");
        CHECK(whole.launches == std::vector<std::uint32_t>(whole.blocks.size(), expect[0]));
        for (std::size_t q = 1; q < 3; ++q) {
            const TileRun t = frame_with_tile(*eng, rs, tiles[q]);
            std::size_t depth_diff = 0, colour_diff = 0, lost = 0;
            for (std::size_t k = 0; k < t.frame.depth.size(); ++k) {
                depth_diff += t.frame.depth[k] != whole.frame.depth[k];
                colour_diff += t.frame.colour[k] != whole.frame.colour[k];
                lost += t.frame.depth[k] == 0xFFFFFFFFu && whole.frame.depth[k] != 0xFFFFFFFFu;
            }
            const std::size_t bd = blocks_differ(t.blocks, whole.blocks);
            MESSAGE(blocks_label(blocks) << ", tile " << tiles[q].w << " x " << tiles[q].h << ": depth keys differ in " << depth_diff << " pixels, colours in " << colour_diff << ", block frames in " << bd << ", pixels lost " << lost << ", launches per block " << (t.launches.empty() ? 0 : t.launches[0]));
            CHECK_MESSAGE(depth_diff == 0, depth_diff << " depth keys differ from the whole-frame run with tile " << tiles[q].w << " x " << tiles[q].h);
            CHECK_MESSAGE(colour_diff == 0, colour_diff << " colours differ from the whole-frame run with tile " << tiles[q].w << " x " << tiles[q].h);
            CHECK_MESSAGE(bd == 0, bd << " pixels of the block frames differ from the whole-frame run with tile " << tiles[q].w << " x " << tiles[q].h);
            CHECK_MESSAGE(lost == 0, lost << " pixels are left at the clear value where the whole-frame run has a hit (partial tiles not covered)");
            CHECK_MESSAGE(t.launches == std::vector<std::uint32_t>(t.blocks.size(), expect[q]), "the launches per block are not " << expect[q] << " (the number of tiles of " << tiles[q].w << " x " << tiles[q].h << ")");
        }
    }
#else
    M62_NEED_ENGINE();
#endif
}
