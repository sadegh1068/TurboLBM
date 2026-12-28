#include "m6_4b_iface.hpp"

namespace {

#if M64B_HAVE_SHADE && M62_HAVE_RASTER
constexpr int kBound[5] = {4, 10, 22, 46, 94};

struct Counts {
    int largest = 0, smallest = 1 << 30;
    std::size_t over_prev_bound = 0, mismatch_record = 0, pixels = 0;
    double mean = 0.0;
};

Counts count_depth(const std::vector<float>& phi, const std::vector<unsigned char>& wall, int n, int depth) {
    constexpr std::uint32_t W = 48, H = 36;
    const turbolbm::render::cam::Basis cam = m64b::make_cam({2.0, 12.3, 12.2}, {12.0, 12.0, 12.0}, {0.0, 0.0, 1.0}, 0.872664626, 0.5, W, H);
    turbolbm::render::ray::HostScene sc = m64b::default_scene(n, n, n, phi.data(), wall.data(), depth);
    Counts c;
    double sum = 0;
    for (std::uint32_t j = 0; j < H; ++j)
        for (std::uint32_t i = 0; i < W; ++i) {
            float dir[3], rgb[3] = {0, 0, 0};
            turbolbm::render::cam::pixel_ray(cam, i, j, dir);
            turbolbm::render::ray::TraceStats st;
            st.record = true;
            turbolbm::render::ray::host_trace(sc, cam.p, dir, turbolbm::render::cam::ray_start(cam, dir), rgb, &st);
            c.largest = std::max(c.largest, st.traversals);
            c.smallest = std::min(c.smallest, st.traversals);
            c.over_prev_bound += depth > 0 && st.traversals > kBound[depth - 1];
            c.mismatch_record += st.traversals != 1 + static_cast<int>(st.secondary.size());
            sum += st.traversals;
            ++c.pixels;
        }
    c.mean = sum / static_cast<double>(c.pixels);
    return c;
}
#endif

}

TEST_CASE("count: at most 4 traversals per pixel at depth 0, 10 at depth 1 (22, 46 and 94 at depth 2 to 4) over a scene with two drops and walls; controls: the counter reaches 4, 1 and 7 and agrees with the record of secondary rays") {
    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/shade.h (host_trace, HostScene, TraceStats)");
    M62_NEED_RASTER();
#if M64B_HAVE_SHADE && M62_HAVE_RASTER
    constexpr int N = 24;
    std::vector<float> phi(static_cast<std::size_t>(N) * N * N, 0.0f);
    std::vector<unsigned char> wall(phi.size(), 0);
    for (int z = 0; z < N; ++z)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                const std::size_t i = static_cast<std::size_t>(x + N * (y + N * z));
                if (x == 0 || y == 0 || z == 0 || x == N - 1 || y == N - 1 || z == N - 1) {
                    wall[i] = 1;
                    continue;
                }
                double v = 0.0;
                for (double cx : {7.5, 16.5}) {
                    const double r = std::sqrt((x - cx) * (x - cx) + (y - 12.0) * (y - 12.0) + (z - 12.0) * (z - 12.0));
                    v = std::max(v, std::min(1.0, std::max(0.0, 0.5 - (r - 3.5))));
                }
                phi[i] = static_cast<float>(v);
            }
    std::size_t liquid = 0;
    for (float v : phi) liquid += v >= 0.5f;
    REQUIRE_MESSAGE(liquid >= 100, "the scene holds only " << liquid << " liquid cells");
    Counts cs[5];
    for (int depth = 0; depth <= 4; ++depth) {
        cs[depth] = count_depth(phi, wall, N, depth);
        MESSAGE("depth " << depth << ": traversals per pixel: smallest " << cs[depth].smallest << ", largest " << cs[depth].largest << " (bound " << kBound[depth] << "), mean " << cs[depth].mean << ", pixels above the bound of depth " << depth - 1 << ": " << cs[depth].over_prev_bound);
        CHECK_MESSAGE(cs[depth].largest <= kBound[depth], "depth " << depth << ": a pixel costs " << cs[depth].largest << " traversals, the bound is " << kBound[depth]);
        CHECK_MESSAGE(cs[depth].mismatch_record == 0, "depth " << depth << ": the counter disagrees with the record of secondary rays in " << cs[depth].mismatch_record << " pixels");
    }
    CHECK_MESSAGE(cs[0].largest == 4, "depth 0: the largest count is " << cs[0].largest << ", a ray that enters a drop and leaves it costs 4");
    CHECK_MESSAGE(cs[0].smallest == 1, "depth 0: the smallest count is " << cs[0].smallest << ", a ray that hits a wall costs 1");
    CHECK_MESSAGE(cs[1].largest >= 7, "depth 1: the largest count is " << cs[1].largest << ", a ray whose secondary rays meet the second drop costs 7 or more");
    CHECK_MESSAGE(cs[1].over_prev_bound >= 1, "depth 1: no pixel exceeds the bound of depth 0: the depth is not used");
    for (int depth = 1; depth <= 4; ++depth) CHECK_MESSAGE(cs[depth].largest >= cs[depth - 1].largest, "the largest count falls from depth " << depth - 1 << " to " << depth);
    CHECK_MESSAGE(cs[1].mean > cs[0].mean, "the mean count does not grow from depth 0 to depth 1");
#endif
}
