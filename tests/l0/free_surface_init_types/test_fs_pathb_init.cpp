#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../../common/m54_fs_init_rig.hpp"

using namespace turbolbm::test::m54;

namespace {

template <class G>
void set_types(G& g, std::vector<std::uint8_t> t) {
    if constexpr (requires { g.phase_in = t; }) g.phase_in = std::move(t);
    else FAIL("path B input missing: FsInitGrid::phase_in (std::vector<std::uint8_t>, 0 unset, 1 F, 2 I, 3 G)");
}

std::size_t diff_u8(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
std::size_t diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}

std::string refusal(FsInitGrid g, turbolbm::ErrorKind* kind = nullptr) {
    try {
        fs_initialise(g);
    } catch (const turbolbm::Error& e) {
        if (kind != nullptr) *kind = e.kind();
        return e.what();
    }
    return {};
}

std::uint8_t path_a_type(float v) {
    const double c = std::fmin(std::fmax(static_cast<double>(v), 0.0), 1.0);
    return c >= 1.0 - 1e-6 ? PF : (c <= 1e-6 ? PG : PI);
}

}

TEST_CASE("S1 path B: F gives phi 1 and G or unset gives phi 0 whatever the fill level; I keeps a fill level strictly inside (0, 1), else 1/2; a type on a boundary cell is ignored") {
    const Dims d{8, 8, 8};
    const std::size_t N = cells_of(d);
    std::vector<FsKind> kind = closed_box_kind(d);
    std::vector<float> phi(N, 0.2f);
    std::vector<std::uint8_t> t(N, PN);
    for (std::uint32_t z = 1; z <= 6; ++z)
        for (std::uint32_t y = 1; y <= 6; ++y)
            for (std::uint32_t x = 1; x <= 6; ++x) {
                const std::size_t n = index_of(d, x, y, z);
                t[n] = z <= 3 ? PF : (z == 4 ? PI : ((x + y) % 2 == 0 ? PG : PN));
                if (z == 4) phi[n] = 0.25f;
                if (z >= 5) phi[n] = 0.7f;
            }
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const std::vector<std::pair<float, float>> cases = {{0.3f, 0.3f}, {1e-7f, 1e-7f}, {0.9999999f, 0.9999999f}, {0.0f, 0.5f}, {1.0f, 0.5f}, {nan, 0.5f}, {-0.5f, 0.5f}, {2.0f, 0.5f}, {inf, 0.5f}};
    std::vector<std::size_t> at;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const std::size_t n = index_of(d, 2 + static_cast<std::uint32_t>(i % 3), 2 + static_cast<std::uint32_t>(i / 3), 2);
        at.push_back(n);
        t[n] = PI;
        phi[n] = cases[i].first;
    }
    const std::size_t wF = index_of(d, 0, 3, 3), wG = index_of(d, 3, 0, 5);
    t[wF] = PF;
    t[wG] = PG;
    phi[wF] = 1.0f;

    FsInitGrid g = make_grid(d, {false, false, false}, "d3q19", phi, kind);
    set_types(g, t);
    const FsInitReport rep = fs_initialise(g);

    for (std::size_t i = 0; i < cases.size(); ++i) {
        INFO("I cell with phi_in " << cases[i].first);
        CHECK(g.phase[at[i]] == PI);
        CHECK(std::memcmp(&g.fill_level[at[i]], &cases[i].second, sizeof(float)) == 0);
        CHECK(g.mass[at[i]] == g.rho[at[i]] * cases[i].second);
    }
    std::uint64_t nF = 0, nI = 0, nG = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (kind[n] != FsKind::managed) {
            CHECK(g.phase[n] == PN);
            CHECK(g.fill_level[n] == 0.0f);
            CHECK(g.mass[n] == 0.0f);
            continue;
        }
        const auto c = coords_of(d, n);
        const std::uint8_t want = t[n] == PN ? PG : t[n];
        CHECK(g.phase[n] == want);
        if (want == PF) CHECK(g.fill_level[n] == 1.0f);
        if (want == PG) { CHECK(g.fill_level[n] == 0.0f); CHECK(g.mass[n] == 0.0f); }
        if (want == PI && c[2] == 4) CHECK(g.fill_level[n] == 0.25f);
        CHECK(g.excess_mass[n] == 0.0f);
        nF += want == PF, nI += want == PI, nG += want == PG;
    }
    CHECK(rep.repaired == 0);
    CHECK(rep.n_fluid == nF);
    CHECK(rep.n_interface == nI);
    CHECK(rep.n_gas == nG);
    CHECK(rep.clamped_input == 0);
    CHECK(rep.snapped_cells == 0);
    CHECK(rep.snapped_volume == 0.0);
}

TEST_CASE("S2 demote in path B: a fluid cell with a gas cell in N_q becomes interface and keeps phi = 1; it is repaired, not refused (D3Q19: 18, D3Q27: 26, D3Q15: 14 cells)") {
    for (const auto& [lattice, q] : {std::pair<const char*, int>{"d3q19", 19}, {"d3q27", 27}, {"d3q15", 15}}) {
        INFO("lattice " << lattice);
        const Dims d{7, 7, 7};
        const std::size_t N = cells_of(d);
        std::vector<std::uint8_t> t(N, PF);
        const std::size_t c = index_of(d, 3, 3, 3);
        t[c] = PN;
        FsInitGrid g = make_grid(d, {true, true, true}, lattice, std::vector<float>(N, 0.0f));
        set_types(g, t);
        const FsInitReport rep = fs_initialise(g);
        CHECK(rep.repaired == static_cast<std::uint64_t>(q - 1));
        CHECK(g.phase[c] == PG);
        std::size_t demoted = 0;
        for (std::size_t n = 0; n < N; ++n)
            if (g.phase[n] == PI) {
                ++demoted;
                CHECK(g.fill_level[n] == 1.0f);
                CHECK(g.mass[n] == 1.0f);
            }
        CHECK(demoted == static_cast<std::size_t>(q - 1));
        CHECK(inv1_violations(d, {true, true, true}, lattice, g.phase) == 0);
        CHECK(rep.n_fluid == N - 1 - static_cast<std::size_t>(q - 1));
    }
}

TEST_CASE("S5 in path B: an unset cell next to a prescribed-equilibrium cell is gas and refused naming its requirement code and the cell; a managed cell in the outer layer of a non-periodic face is refused naming its requirement code") {
    const Dims d{8, 8, 8};
    const std::size_t N = cells_of(d);
    std::vector<FsKind> kind = closed_box_kind(d);
    const std::size_t p = index_of(d, 4, 4, 4);
    kind[p] = FsKind::prescribed;
    std::vector<std::uint8_t> t(N, PF);
    const std::size_t g5 = index_of(d, 4, 4, 5);
    t[g5] = PN;
    FsInitGrid g = make_grid(d, {false, false, false}, "d3q19", std::vector<float>(N, 1.0f), kind);
    set_types(g, t);
    turbolbm::ErrorKind k{};
    const std::string what = refusal(g, &k);
    CHECK(k == turbolbm::ErrorKind::Configuration);
    CHECK(what.find("INV-5") != std::string::npos);
    CHECK(what.find(cell_text(d, g5)) != std::string::npos);

    std::vector<FsKind> open = closed_box_kind(d);
    open[index_of(d, 0, 4, 4)] = FsKind::managed;
    FsInitGrid h = make_grid(d, {false, false, false}, "d3q19", std::vector<float>(N, 1.0f), open);
    set_types(h, std::vector<std::uint8_t>(N, PF));
    const std::string w2 = refusal(h, &k);
    CHECK(k == turbolbm::ErrorKind::Configuration);
    CHECK(w2.find("FS-40") != std::string::npos);
    CHECK(w2.find("(0, 4, 4)") != std::string::npos);
}

TEST_CASE("path B input: a code outside 0 to 3 is refused naming the cell, an input of another size than the grid is refused") {
    const Dims d{6, 6, 6};
    const std::size_t N = cells_of(d);
    std::vector<std::uint8_t> t(N, PF);
    t[index_of(d, 2, 3, 4)] = 4;
    t[index_of(d, 5, 5, 5)] = 200;
    FsInitGrid g = make_grid(d, {true, true, true}, "d3q19", std::vector<float>(N, 1.0f));
    set_types(g, t);
    turbolbm::ErrorKind k{};
    const std::string what = refusal(g, &k);
    CHECK(k == turbolbm::ErrorKind::InvalidArgument);
    CHECK(what.find("FS-4") != std::string::npos);
    CHECK(what.find("(2, 3, 4)") != std::string::npos);

    FsInitGrid h = make_grid(d, {true, true, true}, "d3q19", std::vector<float>(N, 1.0f));
    set_types(h, std::vector<std::uint8_t>(N - 1, PF));
    const std::string w2 = refusal(h, &k);
    CHECK(k == turbolbm::ErrorKind::InvalidArgument);
    CHECK_FALSE(w2.empty());
}

TEST_CASE("path B equals path A: given the types that S1 of path A derives (before S2) and the same fill level, path B gives every output and every count bit for bit (random fields, walls, prescribed cells, three lattices)") {
    for (const char* lattice : {"d3q19", "d3q27", "d3q15"}) {
        for (std::uint64_t seed = 1; seed <= 4; ++seed) {
            INFO("lattice " << lattice << ", seed " << seed);
            const Dims d{10, 9, 8};
            const std::array<bool, 3> periodic{true, false, true};
            const std::size_t N = cells_of(d);
            Lcg rng(seed * 31 + 7);
            std::vector<FsKind> kind(N, FsKind::managed);
            for (std::uint32_t z = 0; z < d[2]; ++z)
                for (std::uint32_t x = 0; x < d[0]; ++x) {
                    kind[index_of(d, x, 0, z)] = FsKind::wall;
                    kind[index_of(d, x, d[1] - 1, z)] = FsKind::wall;
                }
            for (std::size_t n = 0; n < N; ++n)
                if (kind[n] == FsKind::managed && rng.unif() < 0.04) kind[n] = FsKind::wall;
            std::vector<float> phi(N);
            for (std::size_t n = 0; n < N; ++n) {
                const double r = rng.unif();
                phi[n] = r < 0.3 ? 1.0f : (r < 0.55 ? 0.0f : static_cast<float>(rng.unif()));
            }
            std::vector<std::size_t> presc;
            for (std::size_t n = 0; n < N; ++n)
                if (kind[n] == FsKind::managed && rng.unif() < 0.02) { kind[n] = FsKind::prescribed; presc.push_back(n); }
            const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
            for (const std::size_t p : presc)
                for_neighbours(d, periodic, lat, p, [&](int, std::size_t m) { if (kind[m] == FsKind::managed && phi[m] < 0.2f) phi[m] = 0.2f + 0.5f * static_cast<float>(rng.unif()); });

            FsInitGrid a = make_grid(d, periodic, lattice, phi, kind);
            for (std::size_t n = 0; n < N; ++n) {
                a.rho[n] = static_cast<float>(0.98 + 0.04 * rng.unif());
                for (std::size_t c = 0; c < 3; ++c) a.u[c * N + n] = static_cast<float>(0.04 * (rng.unif() - 0.5));
            }
            FsInitGrid b = a;
            std::vector<std::uint8_t> t(N, PN);
            for (std::size_t n = 0; n < N; ++n)
                if (kind[n] == FsKind::managed) t[n] = path_a_type(phi[n]);
            set_types(b, t);
            const FsInitReport ra = fs_initialise(a);
            const FsInitReport rb = fs_initialise(b);

            CHECK(diff_u8(a.phase, b.phase) == 0);
            CHECK(diff_f32(a.fill_level, b.fill_level) == 0);
            CHECK(diff_f32(a.mass, b.mass) == 0);
            CHECK(diff_f32(a.excess_mass, b.excess_mass) == 0);
            CHECK(diff_f32(a.rho, b.rho) == 0);
            CHECK(diff_f32(a.u, b.u) == 0);
            CHECK(ra.n_fluid == rb.n_fluid);
            CHECK(ra.n_interface == rb.n_interface);
            CHECK(ra.n_gas == rb.n_gas);
            CHECK(ra.repaired == rb.repaired);
            CHECK(ra.no_fluid_neighbour == rb.no_fluid_neighbour);
            CHECK(ra.warn_lo == rb.warn_lo);
            CHECK(ra.warn_hi == rb.warn_hi);
            CHECK(ra.sum_phi == rb.sum_phi);
            CHECK(ra.m_tot == rb.m_tot);
            CHECK(ra.repaired > 0);
            CHECK(ra.n_interface > 0);
            CHECK(rb.snapped_cells == 0);
        }
    }
}

TEST_CASE("path B reaches states path A cannot: an interface cell with a fill level inside the snap bands (0, 1e-6] and [1 - 1e-6, 1) stays interface with that fill level") {
    const Dims d{6, 6, 6};
    const std::size_t N = cells_of(d);
    std::vector<float> phi(N, 1.0f);
    const std::size_t lo = index_of(d, 1, 1, 1), hi = index_of(d, 4, 4, 4);
    phi[lo] = 5e-7f;
    phi[hi] = 0.9999996f;
    std::vector<std::uint8_t> t(N, PF);
    t[lo] = PI;
    t[hi] = PI;
    FsInitGrid a = make_grid(d, {true, true, true}, "d3q19", phi);
    FsInitGrid b = a;
    set_types(b, t);
    fs_initialise(a);
    fs_initialise(b);
    CHECK(a.phase[lo] == PG);
    CHECK(a.phase[hi] == PF);
    CHECK(b.phase[lo] == PI);
    CHECK(b.phase[hi] == PI);
    CHECK(b.fill_level[lo] == 5e-7f);
    CHECK(b.fill_level[hi] == 0.9999996f);
}
