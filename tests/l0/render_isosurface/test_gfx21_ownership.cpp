#include <algorithm>

#include "m6_3_common.hpp"

using namespace m63;

namespace {

std::vector<std::pair<int, int>> split(int n, int parts, Rng& rng) {
    std::vector<int> cuts;
    while (static_cast<int>(cuts.size()) < parts - 1) {
        const int c = 1 + rng.below(n - 1);
        if (std::find(cuts.begin(), cuts.end(), c) == cuts.end()) cuts.push_back(c);
    }
    std::sort(cuts.begin(), cuts.end());
    std::vector<int> edges = {0};
    edges.insert(edges.end(), cuts.begin(), cuts.end());
    edges.push_back(n);
    std::vector<std::pair<int, int>> r;
    for (int i = 0; i < parts; ++i) r.push_back({edges[i], edges[i + 1]});
    return r;
}

}

TEST_CASE("ownership: every dual cell owned once, corners inside owned cells plus the width-1 halo, none beyond a non-periodic face") {
    if (!TURBOLBM_M63_HAVE_OWNERSHIP) FAIL("src/render/mc/mc_ownership.hpp does not exist yet (interface: see m6_3_common.hpp)");
#if TURBOLBM_M63_HAVE_OWNERSHIP
    using turbolbm::render::mc::mc_owned_dual_cells;
    Rng rng(7);
    long cases = 0, blocks_total = 0, multi_owner = 0, unowned = 0, owned_nonexistent = 0, lowest_not_owned = 0, corner_outside = 0, beyond_face = 0;
    long old_beyond = 0, old_cases_with_beyond = 0, old_cases_expected_beyond = 0;
    for (int cs = 0; cs < 300; ++cs) {
        std::array<int, 3> N{};
        std::array<bool, 3> per{};
        std::array<std::vector<std::pair<int, int>>, 3> rg;
        for (int a = 0; a < 3; ++a) {
            N[a] = 3 + rng.below(7);
            per[a] = rng.below(2) == 1;
            rg[a] = split(N[a], 1 + rng.below(std::min(4, N[a] - 1)), rng);
        }
        std::vector<int> count(static_cast<std::size_t>(N[0]) * N[1] * N[2], 0);
        auto at = [&](int x, int y, int z) -> int& { return count[(static_cast<std::size_t>(z) * N[1] + y) * N[0] + x]; };
        long old_here = 0;
        bool any_nonperiodic = !(per[0] && per[1] && per[2]);
        for (const auto& bx : rg[0])
            for (const auto& by : rg[1])
                for (const auto& bz : rg[2]) {
                    ++blocks_total;
                    const std::array<int, 3> lo = {bx.first, by.first, bz.first}, hi = {bx.second, by.second, bz.second};
                    const auto box = mc_owned_dual_cells(lo, hi, N, per);
                    for (int z = lo[2]; z < hi[2]; ++z)
                        for (int y = lo[1]; y < hi[1]; ++y)
                            for (int x = lo[0]; x < hi[0]; ++x)
                                if ((!per[0] && x == N[0] - 1) || (!per[1] && y == N[1] - 1) || (!per[2] && z == N[2] - 1)) ++old_here;
                    bool empty = false;
                    for (int a = 0; a < 3; ++a) empty = empty || box.hi[a] <= box.lo[a];
                    if (empty) continue;
                    for (int a = 0; a < 3; ++a)
                        if (box.lo[a] < lo[a] || box.hi[a] > hi[a]) ++lowest_not_owned;
                    for (int z = box.lo[2]; z < box.hi[2]; ++z)
                        for (int y = box.lo[1]; y < box.hi[1]; ++y)
                            for (int x = box.lo[0]; x < box.hi[0]; ++x) {
                                const int c[3] = {x, y, z};
                                bool inside_lattice = true;
                                for (int a = 0; a < 3; ++a) {
                                    if (c[a] < 0 || c[a] >= N[a]) inside_lattice = false;
                                    else if (c[a] + 1 >= N[a] && !per[a]) ++beyond_face;
                                    if (c[a] + 1 > hi[a]) ++corner_outside;
                                }
                                if (inside_lattice) ++at(x, y, z); else ++owned_nonexistent;
                            }
                }
        old_beyond += old_here;
        old_cases_with_beyond += old_here > 0;
        old_cases_expected_beyond += any_nonperiodic;
        for (int z = 0; z < N[2]; ++z)
            for (int y = 0; y < N[1]; ++y)
                for (int x = 0; x < N[0]; ++x) {
                    const bool exists = (per[0] || x < N[0] - 1) && (per[1] || y < N[1] - 1) && (per[2] || z < N[2] - 1);
                    const int n = at(x, y, z);
                    if (exists && n == 0) ++unowned;
                    if (n > 1) ++multi_owner;
                    if (!exists && n > 0) ++owned_nonexistent;
                }
        ++cases;
    }
    if (verbose())
        std::fprintf(stderr, "[m6_3] ownership: %ld lattices, %ld blocks; unowned %ld, multiply owned %ld, owned but non-existent %ld, lowest corner not owned %ld, corner outside halo %ld, beyond face %ld; "
                             "unrevised rule: %ld dual cells beyond a face in %ld lattices (%ld lattices have a non-periodic axis)\n",
                     cases, blocks_total, unowned, multi_owner, owned_nonexistent, lowest_not_owned, corner_outside, beyond_face, old_beyond, old_cases_with_beyond, old_cases_expected_beyond);
    CHECK(cases == 300);
    CHECK(unowned == 0);
    CHECK(multi_owner == 0);
    CHECK(owned_nonexistent == 0);
    CHECK(lowest_not_owned == 0);
    CHECK(corner_outside == 0);
    CHECK(beyond_face == 0);
    CHECK(old_beyond > 0);
    CHECK(old_cases_with_beyond == old_cases_expected_beyond);
#endif
}

TEST_CASE("ownership: a block with one layer at a non-periodic outer face owns no dual cell there; an unsplit periodic axis owns all N") {
    if (!TURBOLBM_M63_HAVE_OWNERSHIP) FAIL("src/render/mc/mc_ownership.hpp does not exist yet (interface: see m6_3_common.hpp)");
#if TURBOLBM_M63_HAVE_OWNERSHIP
    using turbolbm::render::mc::mc_owned_dual_cells;
    const std::array<int, 3> N = {8, 8, 8};
    {
        const auto b = mc_owned_dual_cells({0, 0, 0}, {8, 8, 8}, N, {false, true, true});
        CHECK(b.lo[0] == 0);
        CHECK(b.hi[0] == 7);
        CHECK((b.lo[1] == 0 && b.hi[1] == 8 && b.lo[2] == 0 && b.hi[2] == 8));
    }
    {
        const auto b = mc_owned_dual_cells({7, 0, 0}, {8, 8, 8}, N, {false, true, true});
        CHECK(b.hi[0] <= b.lo[0]);
    }
    {
        const auto b = mc_owned_dual_cells({0, 0, 0}, {4, 8, 8}, N, {false, true, true});
        CHECK((b.lo[0] == 0 && b.hi[0] == 4));
    }
    {
        const auto b = mc_owned_dual_cells({4, 0, 0}, {8, 8, 8}, N, {true, true, true});
        CHECK((b.lo[0] == 4 && b.hi[0] == 8));
    }
#endif
}
