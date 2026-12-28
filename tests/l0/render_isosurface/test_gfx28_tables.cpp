#include "m6_3_common.hpp"

using namespace m63;

namespace {

void report(const char* what, const Findings& F) {
    if (!verbose()) return;
    std::fprintf(stderr,
                 "[m6_3] %s: cut edges %d, triangles %d, max per configuration %d, configurations with 2+ loops %d, diagonal faces %d, face pairs %ld; "
                 "bad: mask %d, tri vertex %d, uncarried %d, mult %d, free edge %d, face set %d, diag %d, loops %d, closing %d\n",
                 what, F.cut_edges, F.triangles, F.max_triangles, F.multi_loop_cfgs, F.diag_faces, F.face_pairs, F.bad_mask, F.bad_tri_vertex, F.uncarried, F.bad_mult,
                 F.bad_free_edge, F.bad_face_set, F.bad_diag, F.bad_loops, F.bad_closing);
}

}

TEST_CASE("tables: 256 configurations, vertices on cut edges, closed surface, face rule, closing across faces") {
    if (!TURBOLBM_M63_HAVE_TABLES) FAIL("src/render/mc/mc_tables.hpp does not exist yet (interface: see m6_3_common.hpp)");
    TableData t;
    REQUIRE_MESSAGE(load_real(t), "accessors of mc_tables.hpp out of range, or kMcEdgeCorner differs from the numbering of m6_3_common.hpp");
    const Findings F = check_table(t);
    report("delivered table", F);
    CHECK_MESSAGE(F.bad_mask == 0, "edge table differs from the cut edges of the configuration in " << F.bad_mask << " configurations");
    CHECK_MESSAGE(F.bad_tri_vertex == 0, F.bad_tri_vertex << " configurations have a triangle vertex off a cut edge or a repeated edge");
    CHECK_MESSAGE(F.uncarried == 0, F.uncarried << " configurations have a cut edge without a vertex");
    CHECK_MESSAGE(F.bad_mult == 0, F.bad_mult << " configurations have a triangle edge shared by 3 triangles or a face segment shared by 2");
    CHECK_MESSAGE(F.bad_free_edge == 0, F.bad_free_edge << " configurations have a triangle edge of one triangle outside every cube face");
    CHECK_MESSAGE(F.bad_face_set == 0, F.bad_face_set << " configurations whose face segments differ from the rule 'separate the inside corners'");
    CHECK_MESSAGE(F.bad_diag == 0, F.bad_diag << " configurations with a diagonal-face segment that does not cut off an inside corner");
    CHECK_MESSAGE(F.bad_loops == 0, F.bad_loops << " configurations whose triangles do not span each loop of face segments by its own disk");
    CHECK_MESSAGE(F.bad_closing == 0, F.bad_closing << " face pairs of neighbouring cubes do not close");
    CHECK(F.cut_edges == 1536);
    CHECK(F.face_pairs == 3 * 4096);
    CHECK(t.count[0] == 0);
    CHECK(t.count[255] == 0);
    CHECK(F.triangles > 0);
}

TEST_CASE("tables control: the checks accept the test's own derivation, and one reversed face rule fails them") {
    const Findings own = check_table(derive_table(0));
    report("own derivation", own);
    CHECK(own.sum() == 0);
    CHECK(own.face_pairs == 3 * 4096);
    const Findings rev = check_table(derive_table(1u));
    report("own derivation, face 0 reversed", rev);
    CHECK(rev.bad_face_set > 0);
    CHECK(rev.bad_diag > 0);
    CHECK(rev.bad_closing > 0);
    if (!TURBOLBM_M63_HAVE_TABLES) FAIL("src/render/mc/mc_tables.hpp does not exist yet (interface: see m6_3_common.hpp)");
    TableData t;
    REQUIRE(load_real(t));
    const TableData bad = derive_table(1u);
    int replaced = 0;
    for (unsigned cfg = 0; cfg < 256; ++cfg) {
        const FaceGeom& g = faces()[0];
        int nc = 0;
        for (int i = 0; i < 4; ++i) nc += ((cfg >> g.corner[i]) & 1u) != ((cfg >> g.corner[(i + 1) & 3]) & 1u);
        if (nc != 4) continue;
        t.count[cfg] = bad.count[cfg];
        std::memcpy(t.tri[cfg], bad.tri[cfg], sizeof(t.tri[cfg]));
        ++replaced;
    }
    CHECK(replaced == 32);
    const Findings mut = check_table(t);
    report("delivered table, face 0 reversed", mut);
    CHECK(mut.bad_face_set + mut.bad_closing > 0);
    CHECK(mut.bad_face_set >= replaced);
}
