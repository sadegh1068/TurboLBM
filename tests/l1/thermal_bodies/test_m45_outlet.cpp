#include <doctest/doctest.h>

#include <algorithm>

#include "bodies/bodies_world_rig.hpp"
#include "thermal_body_rig.hpp"

using namespace turbolbm_m45;

namespace {

using turbolbm_m09b::bits_of;
using turbolbm_m09b::floats_of;

std::vector<float> payload(sm::Driver& d, const char* field) { return floats_of(d.read_field(field)); }

}

TEST_CASE("thermal outlet state with a moving body: a covered cell leaves the lists, a newly listed cell starts at T' = T_a and outlet_u_prev at u_a, kept entries keep their payload bit for bit") {
    Setup s;
    s.d3 = false;
    s.box = {28, 20, 1};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    BodyDecl b;
    b.U = {-0.02, 0.0, 0.0};
    World w = random_world(s, 4521, 1.3f, 0.2f);
    for (std::uint32_t y = 0; y < 20; ++y) w.kind[turbolbm_m41::index_of(s, 27, y, 0)] = "pressure";
    Hand h(config_of(s, b, false, {}, true));
    Mover mv(w, h.built.registry.celltypes, b);
    const turbolbm::Lattice& tl = *mv.tl;
    const turbolbm::Lattice& hl = *mv.hl;
    const std::size_t N = mv.N();
    const std::vector<std::uint8_t> m22 = bd::ball_mask(mv.c, 22.0, 10.0, 0.0, 3.0), m23 = bd::ball_mask(mv.c, 23.0, 10.0, 0.0, 3.0);
    mv.stamp(w, m22);
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(12, "lean");

    const std::size_t cell = turbolbm_m41::index_of(s, 26, 10, 0);
    const std::vector<std::uint64_t> listT0 = mv.outlet_list(m22, tl), listU0 = mv.outlet_list(m22, hl);
    const std::vector<float> T0p = payload(h.drv, "thermal_outlet_T"), U0p = payload(h.drv, "outlet_u_prev");
    REQUIRE(T0p.size() == listT0.size());
    REQUIRE(U0p.size() == 3 * listU0.size());
    REQUIRE(std::binary_search(listT0.begin(), listT0.end(), cell));
    REQUIRE(std::binary_search(listU0.begin(), listU0.end(), cell));
    REQUIRE(mv.move(h.drv, m23));
    const std::vector<std::uint64_t> listT1 = mv.outlet_list(m23, tl), listU1 = mv.outlet_list(m23, hl);
    REQUIRE(listT1.size() + 1 == listT0.size());
    REQUIRE(!std::binary_search(listT1.begin(), listT1.end(), cell));
    const std::vector<float> T1p = payload(h.drv, "thermal_outlet_T"), U1p = payload(h.drv, "outlet_u_prev");
    REQUIRE(T1p.size() == listT1.size());
    REQUIRE(U1p.size() == 3 * listU1.size());
    std::size_t bad_keep1 = 0;
    for (std::size_t e = 0; e < listT1.size(); ++e) {
        const std::size_t at = static_cast<std::size_t>(std::lower_bound(listT0.begin(), listT0.end(), listT1[e]) - listT0.begin());
        bad_keep1 += bits_of(T1p[e]) != bits_of(T0p[at]) ? 1u : 0u;
    }
    for (std::size_t e = 0; e < listU1.size(); ++e) {
        const std::size_t at = static_cast<std::size_t>(std::lower_bound(listU0.begin(), listU0.end(), listU1[e]) - listU0.begin());
        for (std::size_t c = 0; c < 3; ++c) bad_keep1 += bits_of(U1p[c * listU1.size() + e]) != bits_of(U0p[c * listU0.size() + at]) ? 1u : 0u;
    }
    CHECK(bad_keep1 == 0);
    CHECK(listT1.size() >= 15);

    h.drv.run(5, "lean");
    const std::vector<float> T1q = payload(h.drv, "thermal_outlet_T"), U1q = payload(h.drv, "outlet_u_prev");
    const Conv r = mv.convert(m22);
    std::size_t j_unc = r.cv.cells.size();
    for (const std::size_t j : r.cv.unc)
        if (r.cv.cells[j] == cell) j_unc = j;
    REQUIRE(j_unc < r.cv.cells.size());
    REQUIRE(r.qt[static_cast<std::size_t>(std::find(r.cv.unc.begin(), r.cv.unc.end(), j_unc) - r.cv.unc.begin())].size() == 2);
    const std::vector<float> Tout = temperatures_of(h.drv.outgoing("g"), N, tl.q, static_cast<float>(s.T_ref));
    const float Ta = mv.T_a(r, Tout)[j_unc];
    const float T_field = floats_of(h.drv.read_field("T"))[cell], T_ref = static_cast<float>(s.T_ref);
    CHECK(bits_of(Ta) != bits_of(T_field));
    CHECK(bits_of(Ta) != bits_of(T_ref));
    REQUIRE(mv.move(h.drv, m22));
    const std::vector<std::uint64_t> listT2 = mv.outlet_list(m22, tl), listU2 = mv.outlet_list(m22, hl);
    CHECK(listT2 == listT0);
    CHECK(listU2 == listU0);
    const std::vector<float> T2p = payload(h.drv, "thermal_outlet_T"), U2p = payload(h.drv, "outlet_u_prev");
    REQUIRE(T2p.size() == listT2.size());
    REQUIRE(U2p.size() == 3 * listU2.size());
    std::size_t kept = 0, added = 0, bad_keep = 0, bad_new = 0;
    for (std::size_t e = 0; e < listT2.size(); ++e) {
        const auto at = std::lower_bound(listT1.begin(), listT1.end(), listT2[e]);
        const bool was = at != listT1.end() && *at == listT2[e];
        const float want = was ? T1q[static_cast<std::size_t>(at - listT1.begin())] : Ta;
        (was ? kept : added) += 1;
        if (was) bad_keep += bits_of(T2p[e]) != bits_of(want) ? 1u : 0u;
        else bad_new += bits_of(T2p[e]) != bits_of(want) ? 1u : 0u;
        if (!was) {
            CHECK(bits_of(T2p[e]) != bits_of(T_field));
            CHECK(bits_of(T2p[e]) != bits_of(T_ref));
        }
    }
    INFO("thermal_outlet_T: " << kept << " kept entries, " << added << " new entries");
    CHECK(kept >= 15);
    CHECK(added == 1);
    CHECK(bad_keep == 0);
    CHECK(bad_new == 0);
    const std::array<float, 3> ua{-0.02f, 0.0f, 0.0f};
    std::size_t ukept = 0, uadded = 0, ubad = 0;
    for (std::size_t e = 0; e < listU2.size(); ++e) {
        const auto at = std::lower_bound(listU1.begin(), listU1.end(), listU2[e]);
        const bool was = at != listU1.end() && *at == listU2[e];
        for (std::size_t c = 0; c < 3; ++c) {
            const float want = was ? U1q[c * listU1.size() + static_cast<std::size_t>(at - listU1.begin())] : ua[c];
            ubad += bits_of(U2p[c * listU2.size() + e]) != bits_of(want) ? 1u : 0u;
        }
        (was ? ukept : uadded) += 1;
    }
    INFO("outlet_u_prev: " << ukept << " kept entries, " << uadded << " new entries");
    CHECK(ukept >= 15);
    CHECK(uadded == 1);
    CHECK(ubad == 0);
}
