#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"

namespace rf = turbolbm::sim::refine;

namespace {

using Cell = std::array<int, 3>;

/* A patch over the cells [lo, hi) of a grid; an axis on which it reaches both ends or a wall has no ghost cells on that side. */
rf::CouplerSpec patch(const char* lattice, Cell n, Cell lo, Cell hi, std::array<bool, 3> periodic) {
    rf::CouplerSpec sp;
    sp.lat = &turbolbm::lattice(lattice);
    for (std::size_t a = 0; a < 3; ++a) {
        const bool whole = lo[a] == 0 && hi[a] == n[a];
        sp.shape_c[a] = static_cast<std::uint32_t>(n[a]);
        sp.lo[a] = static_cast<std::uint32_t>(lo[a]);
        sp.hi[a] = static_cast<std::uint32_t>(hi[a]);
        sp.periodic_c[a] = periodic[a];
        sp.pad_lo[a] = whole || (!periodic[a] && lo[a] == 0) ? 0 : 2;
        sp.pad_hi[a] = whole || (!periodic[a] && hi[a] == n[a]) ? 0 : 2;
        sp.shape_f[a] = static_cast<std::uint32_t>(a == 2 && sp.lat->dim == 2 ? 1 : 2 * (hi[a] - lo[a])) + sp.pad_lo[a] + sp.pad_hi[a];
    }
    return sp;
}

/* From the meaning: a cell within two cells, diagonals included, of a cell of the other kind (under the patch or not). */
std::set<Cell> near_the_edge(const rf::CouplerSpec& sp) {
    const Cell n = {static_cast<int>(sp.shape_c[0]), static_cast<int>(sp.shape_c[1]), static_cast<int>(sp.shape_c[2])};
    const auto under = [&](const Cell& c) {
        for (std::size_t a = 0; a < 3; ++a)
            if (c[a] < static_cast<int>(sp.lo[a]) || c[a] >= static_cast<int>(sp.hi[a])) return false;
        return true;
    };
    const int rz = sp.lat->dim == 3 ? 2 : 0;
    std::set<Cell> out;
    for (int z = 0; z < n[2]; ++z)
        for (int y = 0; y < n[1]; ++y)
            for (int x = 0; x < n[0]; ++x)
                for (int dz = -rz; dz <= rz; ++dz)
                    for (int dy = -2; dy <= 2; ++dy)
                        for (int dx = -2; dx <= 2; ++dx) {
                            Cell o = {x + dx, y + dy, z + dz};
                            bool there = true;
                            for (std::size_t a = 0; a < 3; ++a) {
                                if (sp.periodic_c[a]) o[a] = (o[a] + n[a]) % n[a];
                                there = there && o[a] >= 0 && o[a] < n[a];
                            }
                            if (there && under(o) != under({x, y, z})) out.insert({x, y, z});
                        }
    return out;
}

}

TEST_CASE("edge_cells: the cells within two rows of the edge of a patch, each once") {
    const std::array<bool, 3> all{true, true, true}, walls{true, false, true};
    const std::vector<rf::CouplerSpec> cases = {
        patch("d2q9", {24, 20, 1}, {7, 6, 0}, {16, 15, 1}, all),       // in the middle
        patch("d2q9", {24, 20, 1}, {0, 6, 0}, {9, 15, 1}, all),        // at a periodic end
        patch("d2q9", {24, 20, 1}, {15, 11, 0}, {24, 20, 1}, all),     // at two periodic ends
        patch("d2q9", {24, 20, 1}, {0, 0, 0}, {24, 8, 1}, walls),      // on a wall, over the whole length
        patch("d2q9", {24, 20, 1}, {1, 6, 0}, {22, 15, 1}, all),       // three cells left on a periodic axis: reached from both ends
        patch("d2q9", {24, 20, 1}, {7, 6, 0}, {10, 15, 1}, all),       // three cells wide: no cell two rows inside
        patch("d3q19", {14, 12, 10}, {4, 0, 3}, {11, 7, 9}, walls),
        patch("d3q19", {14, 12, 10}, {0, 3, 0}, {14, 9, 10}, all),
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        CAPTURE(i);
        const std::vector<std::uint32_t> got = rf::edge_cells(cases[i]);
        REQUIRE(got.size() % 4 == 0);
        std::set<Cell> cells;
        for (std::size_t c = 0; c < got.size(); c += 4) cells.insert({static_cast<int>(got[c]), static_cast<int>(got[c + 1]), static_cast<int>(got[c + 2])});
        CHECK(cells.size() == got.size() / 4);
        CHECK(cells == near_the_edge(cases[i]));
    }
}

TEST_CASE("the kernels of a coupler hold the eddy viscosity and the mark only for the models that need them") {
    rf::CouplerSpec sp = patch("d2q9", {24, 20, 1}, {7, 6, 0}, {16, 15, 1}, {true, true, true});
    const auto has = [&](const char* text) { return rf::generate_coupler_source(sp, 10).find(text) != std::string::npos; };
    CHECK_FALSE(has("nut_f[nf]"));
    CHECK_FALSE(has("reg_f"));
    CHECK_FALSE(has("refine_mark_edge"));
    CHECK_FALSE(has("@"));
    sp.les_mode = rf::LesMode::wale;
    CHECK(has("nut_f[nf]"));
    CHECK_FALSE(has("reg_f"));
    sp.strain = true;
    CHECK(has("reg_f[nf]"));
    CHECK(has("refine_mark_edge"));
    CHECK_FALSE(has("@"));
}
