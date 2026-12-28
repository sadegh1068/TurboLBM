#include "m6_3_common.hpp"

using namespace m63;

TEST_CASE("orientation: every triangle of every configuration has its normal toward the corners below the isovalue") {
    if (!TURBOLBM_M63_HAVE_TABLES) FAIL("src/render/mc/mc_tables.hpp does not exist (interface: see m6_3_common.hpp)");
    TableData t;
    REQUIRE(load_real(t));
    unsigned first = 0;
    const int bad = orientation_bad(t, &first);
    CHECK_MESSAGE(bad == 0, bad << " of " << check_table(t).triangles << " triangles have their normal toward the inside corners (first in configuration " << first << "); the generator must wind every triangle as C-27 says");
}

TEST_CASE("orientation control: the criterion passes an oriented table and fails one swapped triangle") {
    const TableData good = derive_oriented_table();
    CHECK(orientation_bad(good) == 0);
    CHECK(check_table(good).sum() == 0);
    const TableData plain = derive_table(0);
    const int plain_bad = orientation_bad(plain);
    CHECK_MESSAGE(plain_bad > 0, "the unoriented derivation must contain triangles with the wrong winding, or the criterion cannot fail");
    if (verbose()) std::fprintf(stderr, "[m6_3] orientation: unoriented derivation has %d bad triangles of %d\n", plain_bad, check_table(plain).triangles);
    for (unsigned cfg : {1u, 2u, 105u, 150u, 254u}) {
        if (good.count[cfg] == 0) continue;
        TableData one = good;
        std::swap(one.tri[cfg][0][1], one.tri[cfg][0][2]);
        CHECK_MESSAGE(orientation_bad(one) == 1, "configuration " << cfg << ": one swapped triangle must be exactly one bad triangle");
    }
    if (!TURBOLBM_M63_HAVE_TABLES) FAIL("src/render/mc/mc_tables.hpp does not exist (interface: see m6_3_common.hpp)");
    TableData t;
    REQUIRE(load_real(t));
    const int base = orientation_bad(t);
    TableData swapped = t;
    std::swap(swapped.tri[1][0][1], swapped.tri[1][0][2]);
    const int after = orientation_bad(swapped);
    CHECK_MESSAGE((after == base + 1 || after == base - 1), "one swapped triangle of the delivered table changes the count of bad triangles by exactly one (was " << base << ", is " << after << ")");
}
