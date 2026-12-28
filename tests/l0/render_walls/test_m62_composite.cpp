#include "m6_2_iface.hpp"

#include <algorithm>
#include <numeric>

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_RASTER

namespace rd = turbolbm::render;
constexpr std::uint32_t kW = 24, kH = 16, kEmpty = 0xFFFFFFFFu;

rd::Frame random_block(Rng& rng) {
    rd::Frame f;
    f.w = kW;
    f.h = kH;
    f.colour.assign(kW * kH, kEmpty);
    f.depth.assign(kW * kH, kEmpty);
    const float depths[5] = {3.5f, 7.25f, 7.25f + 1.0f / 1024.0f, 12.0f, 40.0f};
    for (std::size_t i = 0; i < f.colour.size(); ++i) {
        if (rng.below(10) < 3) continue;
        f.depth[i] = key_of_float(depths[rng.below(5)]);
        f.colour[i] = static_cast<std::uint32_t>(rng.next() & 0x00FFFFFFu);
    }
    return f;
}

std::uint64_t pixel_word(const rd::Frame& f, std::size_t i, bool colour_first) {
    return colour_first ? (static_cast<std::uint64_t>(f.colour[i]) << 32) | f.depth[i] : (static_cast<std::uint64_t>(f.depth[i]) << 32) | f.colour[i];
}

#endif

}

TEST_CASE("host compositing: minimum of (key, colour) over the blocks, any order; sky for empty pixels") {
#if M62_HAVE_RASTER
    rd::CameraSetup cam;
    cam.name = "cam_composite";
    cam.position = {-9.5f, 4.25f, 11.0f};
    cam.look_at = {5.0f, 4.0f, 1.0f};
    cam.up = {0, 0, 1};
    cam.fov_y = 0.9f;
    cam.near_distance = 1.0f;
    cam.width = kW;
    cam.height = kH;
    rd::SkySpec sky;
    sky.nadir = {0.0f, 0.0f, 0.0f};
    sky.zenith = {1.0f, 0.5f, 0.25f};

    Rng rng(20);
    for (const std::size_t nblocks : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        INFO("blocks: " << nblocks);
        std::vector<rd::Frame> blocks;
        for (std::size_t b = 0; b < nblocks; ++b) blocks.push_back(random_block(rng));

        std::vector<std::uint32_t> ref_colour(kW * kH), ref_depth(kW * kH), alt_colour(kW * kH), alt_depth(kW * kH);
        std::size_t ties_with_different_colours = 0, rule_disagrees = 0, sky_pixels = 0;
        for (std::size_t i = 0; i < kW * kH; ++i) {
            std::uint64_t w = ~0ull, wc = ~0ull;
            std::size_t at_min = 0;
            for (const rd::Frame& f : blocks) {
                w = std::min(w, pixel_word(f, i, false));
                wc = std::min(wc, pixel_word(f, i, true));
            }
            std::uint32_t first_colour = 0;
            bool different = false;
            for (const rd::Frame& f : blocks)
                if (f.depth[i] == static_cast<std::uint32_t>(w >> 32) && f.depth[i] != kEmpty) {
                    if (at_min++ == 0) first_colour = f.colour[i];
                    else different = different || f.colour[i] != first_colour;
                }
            ties_with_different_colours += different;
            ref_depth[i] = static_cast<std::uint32_t>(w >> 32);
            ref_colour[i] = static_cast<std::uint32_t>(w & 0xFFFFFFFFu);
            alt_colour[i] = static_cast<std::uint32_t>(wc >> 32);
            alt_depth[i] = static_cast<std::uint32_t>(wc & 0xFFFFFFFFu);
            if (ref_depth[i] == kEmpty) {
                ref_colour[i] = twin_sky_pixel(cam, sky, static_cast<std::uint32_t>(i % kW), static_cast<std::uint32_t>(i / kW));
                ++sky_pixels;
            }
            rule_disagrees += (alt_colour[i] != ref_colour[i] || alt_depth[i] != ref_depth[i]) && ref_depth[i] != kEmpty;
        }
        if (nblocks >= 3) {
            CHECK(ties_with_different_colours >= 20);
            CHECK(rule_disagrees >= 20);
        }
        CHECK(sky_pixels >= 1);

        std::vector<std::uint32_t> order(nblocks);
        std::iota(order.begin(), order.end(), 0u);
        std::size_t orders = 0;
        do {
            std::vector<rd::Frame> permuted;
            for (std::uint32_t b : order) permuted.push_back(blocks[b]);
            const rd::Composite c = rd::composite_blocks(permuted, cam, sky);
            REQUIRE(c.w == kW);
            REQUIRE(c.h == kH);
            REQUIRE(c.colour.size() == kW * kH);
            REQUIRE(c.depth.size() == kW * kH);
            std::size_t bad = 0;
            for (std::size_t i = 0; i < kW * kH; ++i) bad += c.colour[i] != ref_colour[i] || c.depth[i] != ref_depth[i];
            CHECK_MESSAGE(bad == 0, bad << " of " << kW * kH << " pixels differ from the minimum of (key << 32) | colour, order " << orders);
            if (nblocks >= 3) {
                std::size_t same_as_alt = 0;
                for (std::size_t i = 0; i < kW * kH; ++i) same_as_alt += c.colour[i] == alt_colour[i] && c.depth[i] == alt_depth[i];
                CHECK(same_as_alt < kW * kH);
            }
            ++orders;
        } while (std::next_permutation(order.begin(), order.end()));
        CHECK(orders == (nblocks == 1 ? 1u : nblocks == 2 ? 2u : nblocks == 3 ? 6u : 24u));
    }
#else
    M62_NEED_RASTER();
#endif
}
