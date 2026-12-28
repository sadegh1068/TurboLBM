#include "m6_4a_iface.hpp"

TEST_CASE("F3 large origin: the start in a block and the wall hit accept origins 8e6 cells from the region, in both directions") {
#if M64A_HAVE_TRAVERSE && M64A_HAVE_HITS
    namespace rt = turbolbm::render::ray;
    REQUIRE(static_cast<double>(-7999900.0f) == -7999900.0);
    REQUIRE(static_cast<double>(8000199.5f) == 8000199.5);
    REQUIRE(static_cast<double>(7999599.5f) == 7999599.5);
    const int lo[3] = {200, 100, 100}, hi[3] = {457, 101, 101};
    for (const int mirrored : {0, 1}) {
        INFO("mirrored = " << mirrored);
        const float o[3] = {mirrored ? 7999900.0f : -7999900.0f, 100.25f, 100.75f}, d[3] = {mirrored ? -1.0f : 1.0f, 0.0f, 0.0f};
        rt::Trav t;
        const int entered = rt::trav_enter(&t, o, d, lo, hi, 9.0e6f);
        CHECK_MESSAGE(entered == 1, "trav_enter does not find the region from 8e6 cells away (the ray is lost)");
        if (entered == 1) {
            CHECK_MESSAGE((t.c[0] == (mirrored ? 456 : 200) && t.c[1] == 100 && t.c[2] == 100), "the state is the cell (" << t.c[0] << ", " << t.c[1] << ", " << t.c[2] << "), expected (" << (mirrored ? 456 : 200) << ", 100, 100)");
            const float want = mirrored ? (456.0f - o[0]) * (1.0f / d[0]) : (201.0f - o[0]) * (1.0f / d[0]);
            CHECK(rt::trav_tmax(&t, 0) == want);
        }
        const int mlo[3] = {198, 99, 100}, mn[3] = {262, 3, 3};
        std::vector<unsigned char> flag(static_cast<std::size_t>(mn[0]) * mn[1] * mn[2], 0);
        flag[static_cast<std::size_t>(300 - mlo[0]) + mn[0] * (static_cast<std::size_t>(100 - mlo[1]) + mn[1] * static_cast<std::size_t>(101 - mlo[2]))] = 1;
        rt::WallMap map{};
        map.flag = flag.data();
        for (int a = 0; a < 3; ++a) { map.lo[a] = mlo[a]; map.n[a] = mn[a]; }
        const int own_lo[3] = {200, 95, 95}, own_hi[3] = {457, 105, 105}, n[3] = {1000, 1000, 1000}, per[3] = {0, 0, 0};
        float rlo[3], rhi[3];
        rt::ray_region(own_lo, own_hi, n, per, 1, rlo, rhi);
        rt::WallHit h{};
        const int got = rt::wall_hit(&map, o, d, rlo, rhi, &h);
        CHECK_MESSAGE(got == 1, "wall_hit does not report the wall cell at x = 300 from 8e6 cells away");
        if (got == 1) {
            CHECK(h.t == (mirrored ? 7999599.5f : 8000199.5f));
            CHECK((h.cell[0] == 300 && h.cell[1] == 100 && h.cell[2] == 101));
            CHECK(h.axis == 0);
        }
    }
#else
    M64A_NEED(M64A_HAVE_TRAVERSE && M64A_HAVE_HITS, "src/render/ray/traverse.h and hits.h");
#endif
}
