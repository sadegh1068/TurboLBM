#include <cmath>

#include "m6_3_common.hpp"

using namespace m63;

namespace {

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void naive(const int a[3], float va, const int b[3], float vb, float iso, float out[3]) {
    const float t = (iso - va) / (vb - va);
    for (int k = 0; k < 3; ++k) out[k] = static_cast<float>(a[k]) + t * (static_cast<float>(b[k]) - static_cast<float>(a[k]));
}

struct Counts {
    long edges = 0;
    long real_differ = 0;
    long off_exact = 0;
    long naive_lower = 0;
    long naive_own = 0;
};

}

TEST_CASE("vertex rule: the 4 dual cells around a cut edge form bit-identical FP32 vertices") {
    if (!TURBOLBM_M63_HAVE_VERTEX) FAIL("src/render/mc/mc_vertex.h does not exist yet (interface: see m6_3_common.hpp)");
#if TURBOLBM_M63_HAVE_VERTEX
    using turbolbm::render::mc::mc_vertex;
    const bool reversed_slot[12] = {false, true, true, false, false, true, true, false, false, true, true, false};
    Rng rng(20261123);
    const int L = 6;
    Counts C;
    for (int trial = 0; trial < 1000; ++trial) {
        const float iso = (trial & 1) ? 0.37f : 0.5f;
        int org[3];
        for (int k = 0; k < 3; ++k) org[k] = rng.below(500);
        float val[L][L][L];
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z) {
                    const int m = rng.below(10);
                    val[x][y][z] = (m == 0) ? 0.0f : (m == 1) ? 1.0f : (m == 2) ? iso : rng.unit();
                }
        for (int axis = 0; axis < 3; ++axis) {
            const int u = (axis + 1) % 3, w = (axis + 2) % 3;
            for (int i = 0; i < L - 1; ++i)
                for (int j = 1; j < L - 1; ++j)
                    for (int k = 1; k < L - 1; ++k) {
                        int p[3];
                        p[axis] = i; p[u] = j; p[w] = k;
                        int q[3] = {p[0], p[1], p[2]};
                        ++q[axis];
                        const float vp = val[p[0]][p[1]][p[2]], vq = val[q[0]][q[1]][q[2]];
                        if ((vp >= iso) == (vq >= iso)) continue;
                        ++C.edges;
                        std::uint32_t ref[3] = {0, 0, 0};
                        bool differ = false, naive_l_differ = false, naive_o_differ = false;
                        float naive_ref_l[3] = {0, 0, 0}, naive_ref_o[3] = {0, 0, 0};
                        for (int cell = 0; cell < 4; ++cell) {
                            const int ku = cell & 1, kw = cell >> 1;
                            const int slot = edge_of((ku << u) | (kw << w), (ku << u) | (kw << w) | (1 << axis));
                            int ga[3], gb[3];
                            for (int c = 0; c < 3; ++c) { ga[c] = org[c] + p[c]; gb[c] = org[c] + q[c]; }
                            const auto v1 = mc_vertex(ga[0], ga[1], ga[2], vp, gb[0], gb[1], gb[2], vq, iso);
                            const auto v2 = mc_vertex(gb[0], gb[1], gb[2], vq, ga[0], ga[1], ga[2], vp, iso);
                            const std::uint32_t b[3] = {bits(v1.x), bits(v1.y), bits(v1.z)};
                            const std::uint32_t b2[3] = {bits(v2.x), bits(v2.y), bits(v2.z)};
                            if (cell == 0) std::memcpy(ref, b, sizeof ref);
                            for (int c = 0; c < 3; ++c)
                                if (b[c] != ref[c] || b2[c] != ref[c]) differ = true;
                            if (cell == 0) {
                                const double t = (static_cast<double>(iso) - vp) / (static_cast<double>(vq) - vp);
                                const float got[3] = {v1.x, v1.y, v1.z};
                                for (int c = 0; c < 3; ++c) {
                                    const double exact = (c == axis) ? ga[c] + t : ga[c];
                                    if (std::fabs(got[c] - exact) > 1.5e-4) ++C.off_exact;
                                    if (c != axis && got[c] != static_cast<float>(ga[c])) ++C.off_exact;
                                }
                            }
                            float nl[3], no[3];
                            naive(ga, vp, gb, vq, iso, nl);
                            if (reversed_slot[slot]) naive(gb, vq, ga, vp, iso, no); else naive(ga, vp, gb, vq, iso, no);
                            if (cell == 0) { std::memcpy(naive_ref_l, nl, sizeof nl); std::memcpy(naive_ref_o, no, sizeof no); }
                            for (int c = 0; c < 3; ++c) {
                                if (bits(nl[c]) != bits(naive_ref_l[c])) naive_l_differ = true;
                                if (bits(no[c]) != bits(naive_ref_o[c])) naive_o_differ = true;
                            }
                        }
                        C.real_differ += differ;
                        C.naive_lower += naive_l_differ;
                        C.naive_own += naive_o_differ;
                    }
        }
    }
    if (verbose())
        std::fprintf(stderr, "[m6_3] vertex rule: %ld cut edges; mc_vertex differs %ld, off exact %ld; control naive lower-first differs %ld, own order differs %ld\n", C.edges, C.real_differ,
                     C.off_exact, C.naive_lower, C.naive_own);
    CHECK(C.edges > 50000);
    CHECK(C.real_differ == 0);
    CHECK(C.off_exact == 0);
    CHECK(C.naive_lower == 0);
    CHECK(C.naive_own > 0);
#endif
}

TEST_CASE("inside rule: a corner is inside when its value is at least the iso value; the cube index sets bit c for corner c") {
    if (!TURBOLBM_M63_HAVE_VERTEX) FAIL("src/render/mc/mc_vertex.h does not exist yet (interface: see m6_3_common.hpp)");
#if TURBOLBM_M63_HAVE_VERTEX
    using turbolbm::render::mc::mc_cube_index;
    using turbolbm::render::mc::mc_inside;
    CHECK(mc_inside(0.5f, 0.5f));
    CHECK(mc_inside(0.5000001f, 0.5f));
    CHECK_FALSE(mc_inside(0.49999997f, 0.5f));
    Rng rng(99);
    long wrong = 0;
    for (int i = 0; i < 20000; ++i) {
        const float iso = (i & 1) ? 0.5f : 0.25f;
        float v[8];
        unsigned want = 0;
        for (int c = 0; c < 8; ++c) {
            const int m = rng.below(8);
            v[c] = (m == 0) ? iso : (m == 1) ? 0.0f : (m == 2) ? 1.0f : rng.unit();
            if (v[c] >= iso) want |= 1u << c;
        }
        if (mc_cube_index(v, iso) != want) ++wrong;
    }
    CHECK(wrong == 0);
    float tie[8] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    CHECK(mc_cube_index(tie, 0.5f) == 255u);
#endif
}
