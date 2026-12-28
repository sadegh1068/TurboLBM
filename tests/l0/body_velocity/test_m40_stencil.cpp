#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>

#include "../assembler/fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

using Off = std::array<std::int32_t, 3>;

std::set<Off> non_zero(const Stencil& s) {
    std::set<Off> out;
    for (const Off& o : s.offsets)
        if (o[0] != 0 || o[1] != 0 || o[2] != 0) out.insert(o);
    return out;
}

std::set<Off> expected_box(int lo, int hi) {
    std::set<Off> out;
    for (int x = lo; x <= hi; ++x)
        for (int y = lo; y <= hi; ++y)
            for (int z = lo; z <= hi; ++z)
                if (x != 0 || y != 0 || z != 0) out.insert(Off{x, y, z});
    return out;
}

int halo_width(const Stencil& s) {
    int w = 0;
    for (const Off& o : s.offsets)
        for (const std::int32_t c : o) w = std::max(w, std::abs(static_cast<int>(c)));
    return w;
}

}

TEST_CASE("box uses: offsets of box(lo,hi) in a 3D block, halo width max(|lo|,|hi|)") {
    M11World w;
    const PlanHolder ph(w);
    const struct { int lo, hi; } boxes[] = {{-1, 1}, {0, 1}, {-1, 0}, {0, 2}, {-2, 0}, {-2, 1}, {-1, 2}, {-2, 2}, {2, 2}, {-2, -2}, {1, 1}};
    for (const auto& b : boxes) {
        INFO("box(" << b.lo << "," << b.hi << ")");
        UseDecl u;
        u.field = "T";
        u.where = "box";
        u.box = {b.lo, b.hi};
        const Stencil s = parse_stencil(u, ph.plan, "m11.base");
        const std::set<Off> want = expected_box(b.lo, b.hi);
        CHECK(non_zero(s) == want);
        CHECK(s.neighbours == !want.empty());
        CHECK(halo_width(s) == std::max(std::abs(b.lo), std::abs(b.hi)));
    }
    SUBCASE("box(0,0) is the own cell: no neighbours, width 0") {
        UseDecl u;
        u.field = "T";
        u.where = "box";
        u.box = {0, 0};
        const Stencil s = parse_stencil(u, ph.plan, "m11.base");
        CHECK_FALSE(s.neighbours);
        CHECK(halo_width(s) == 0);
    }
    SUBCASE("negative control: faces and full keep their rings (width 1, 6 and 26 offsets)") {
        UseDecl f, g;
        f.field = g.field = "T";
        f.where = "faces";
        g.where = "full";
        const Stencil sf = parse_stencil(f, ph.plan, "m11.base"), sg = parse_stencil(g, ph.plan, "m11.base");
        CHECK(non_zero(sf).size() == 6);
        CHECK(non_zero(sg).size() == 26);
        CHECK(non_zero(sg) == expected_box(-1, 1));
        CHECK(non_zero(sf) != expected_box(-1, 1));
    }
}
