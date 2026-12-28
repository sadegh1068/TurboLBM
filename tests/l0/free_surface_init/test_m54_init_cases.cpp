#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "../../common/m54_fs_init_rig.hpp"

using namespace turbolbm::test::m54;

namespace {

const turbolbm::test::Npz& oracle() {
    static const turbolbm::test::Npz z(oracle_path());
    return z;
}

std::size_t count_diff_u8(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
std::size_t count_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}

void write_csv(const std::string& name, const Dims& d, const FsInitGrid& in, const std::vector<float>& phi_in, const std::vector<std::uint8_t>& phase_ref, const std::vector<float>& phi_ref) {
    try {
        const std::filesystem::path dir = std::filesystem::path("test-output") / "m54_init_cases";
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / (name + ".csv"));
        out << "x,y,z,phi_in,phase,phi,phase_ref,phi_ref\n";
        for (std::size_t n = 0; n < cells_of(d); ++n) {
            const auto c = coords_of(d, n);
            out << c[0] << ',' << c[1] << ',' << c[2] << ',' << phi_in[n] << ',' << static_cast<int>(in.phase[n]) << ',' << in.fill_level[n] << ',' << static_cast<int>(phase_ref[n]) << ',' << phi_ref[n] << '\n';
        }
    } catch (...) {
    }
}

}

TEST_CASE("demote columns at time 0: cell types, warning count, box and liquid sum of the six cases") {
    struct Row {
        const char* name;
        std::uint64_t nF, nI, nG, repaired, warn;
        std::array<std::int64_t, 3> lo, hi;
        double sum;
        double tol;
    };
    const Row rows[] = {
        {"film1", 0, 64, 448, 64, 64, {0, 0, 3}, {7, 7, 3}, 64.0, 1e-4},
        {"film2", 0, 128, 384, 128, 128, {0, 0, 3}, {7, 7, 4}, 128.0, 1e-4},
        {"film3", 64, 128, 320, 128, 0, {-1, -1, -1}, {-1, -1, -1}, 192.0, 1e-4},
        {"cell_half", 0, 1, 511, 0, 1, {3, 3, 3}, {3, 3, 3}, 0.5, 1e-4},
        {"cell_one", 0, 1, 511, 1, 1, {3, 3, 3}, {3, 3, 3}, 1.0, 1e-4},
        {"drop_wall", 28, 72, 284, 0, 0, {-1, -1, -1}, {-1, -1, -1}, 59.32, 5e-3},
    };
    for (const Row& r : rows) {
        INFO("case " << r.name);
        const Frozen f = load_frozen(oracle(), r.name);
        FsInitGrid g = grid_of(f);
        const std::vector<float> phi_in = g.fill_level;
        const FsInitReport rep = fs_initialise(g);

        write_csv(r.name, g.dims, g, phi_in, f.phase, f.phi);

        CHECK(rep.n_fluid == r.nF);
        CHECK(rep.n_interface == r.nI);
        CHECK(rep.n_gas == r.nG);
        CHECK(rep.repaired == r.repaired);
        CHECK(rep.no_fluid_neighbour == r.warn);
        CHECK(rep.warn_lo == r.lo);
        CHECK(rep.warn_hi == r.hi);
        CHECK(rep.n_fluid == static_cast<std::uint64_t>(f.counts[0]));
        CHECK(rep.n_interface == static_cast<std::uint64_t>(f.counts[1]));
        CHECK(rep.n_gas == static_cast<std::uint64_t>(f.counts[2]));

        CHECK(count_diff_u8(g.phase, f.phase) == 0);
        CHECK(count_diff_f32(g.fill_level, f.phi) == 0);
        std::size_t mass_diff = 0, excess_nonzero = 0;
        for (std::size_t n = 0; n < g.phase.size(); ++n) {
            if (g.kind[n] != FsKind::managed) continue;
            mass_diff += std::memcmp(&g.mass[n], &f.mass[n], sizeof(float)) != 0 ? 1u : 0u;
        }
        for (const float v : g.excess_mass) excess_nonzero += v != 0.0f ? 1u : 0u;
        CHECK(mass_diff == 0);
        CHECK(excess_nonzero == 0);

        CHECK(std::fabs(rep.sum_phi - r.sum) <= r.tol);
        CHECK(std::fabs(rep.sum_phi - f.sum_phi_rho) <= 1e-9);
        CHECK(std::fabs(rep.m_tot - f.sum_mass) <= 1e-9);
        CHECK(std::fabs(rep.m_tot - rep.sum_phi) <= 1e-9);

        CHECK(inv1_violations(g.dims, g.periodic, "d3q19", g.phase) == 0);
        for (std::size_t n = 0; n < g.phase.size(); ++n)
            if (g.kind[n] == FsKind::wall) CHECK(g.phase[n] == PN);
    }
}

TEST_CASE("S1 snapping, clamping and the probes just inside: phi_in 0.9999995 and 1e-7 snap, 0.999998 and 2e-6 stay interface, values outside [0, 1] are clamped and counted") {
    const Frozen f = load_frozen(oracle(), "s1");
    FsInitGrid g = grid_of(f);
    const FsInitGrid before = g;
    const std::vector<float> phi_in = g.fill_level;
    const FsInitReport rep = fs_initialise(g);
    const Dims d = g.dims;
    const auto at = [&](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return index_of(d, x, y, z); };

    CHECK(count_diff_u8(g.phase, f.phase) == 0);
    CHECK(count_diff_f32(g.fill_level, f.phi) == 0);
    CHECK(rep.n_fluid == 4);
    CHECK(rep.n_gas == 3);
    CHECK(rep.n_interface == 505);
    CHECK(rep.repaired == 0);

    CHECK(g.phase[at(1, 1, 1)] == PF);   CHECK(g.fill_level[at(1, 1, 1)] == 1.0f);
    CHECK(g.phase[at(2, 2, 2)] == PF);   CHECK(g.fill_level[at(2, 2, 2)] == 1.0f);
    CHECK(g.phase[at(4, 4, 4)] == PG);   CHECK(g.fill_level[at(4, 4, 4)] == 0.0f);
    CHECK(g.phase[at(6, 1, 1)] == PF);   CHECK(g.fill_level[at(6, 1, 1)] == 1.0f);
    CHECK(g.phase[at(1, 6, 1)] == PG);   CHECK(g.fill_level[at(1, 6, 1)] == 0.0f);
    CHECK(g.phase[at(3, 6, 6)] == PF);   CHECK(g.fill_level[at(3, 6, 6)] == 1.0f);
    CHECK(g.phase[at(6, 6, 3)] == PG);   CHECK(g.fill_level[at(6, 6, 3)] == 0.0f);
    CHECK(g.phase[at(2, 2, 5)] == PI);   CHECK(g.fill_level[at(2, 2, 5)] == phi_in[at(2, 2, 5)]);
    CHECK(g.phase[at(5, 2, 2)] == PI);   CHECK(g.fill_level[at(5, 2, 2)] == phi_in[at(5, 2, 2)]);
    CHECK(g.phase[at(0, 0, 0)] == PI);   CHECK(g.fill_level[at(0, 0, 0)] == 0.5f);

    CHECK(rep.clamped_input == 2);
    CHECK(rep.snapped_cells == 3);
    const Ref r = ref_init(before);
    CHECK(r.snapped == 3);
    CHECK(std::fabs(rep.snapped_volume) <= 3e-6);
    const bool signed_ok = std::fabs(rep.snapped_volume - r.snapped_signed) <= 1e-12;
    const bool abs_ok = std::fabs(rep.snapped_volume - r.snapped_abs) <= 1e-12;
    CHECK((signed_ok || abs_ok));

    CHECK(g.mass[at(1, 1, 1)] == 1.0f);
    CHECK(g.mass[at(4, 4, 4)] == 0.0f);
    CHECK(g.mass[at(2, 2, 5)] == phi_in[at(2, 2, 5)]);
}

TEST_CASE("S1 upward snaps only: the reported volume change equals the sum of (1 - phi_in) of the snapped cells") {
    const Dims d{8, 8, 8};
    std::vector<float> phi(cells_of(d), 0.5f);
    phi[index_of(d, 1, 1, 1)] = 0.9999995f;
    phi[index_of(d, 5, 4, 3)] = 0.9999992f;
    phi[index_of(d, 4, 6, 6)] = 0.9999999f;
    phi[index_of(d, 6, 2, 7)] = 1.0f;
    FsInitGrid g = make_grid(d, {true, true, true}, "d3q19", phi);
    const FsInitReport rep = fs_initialise(g);
    const double expect = (1.0 - static_cast<double>(0.9999995f)) + (1.0 - static_cast<double>(0.9999992f)) + (1.0 - static_cast<double>(0.9999999f));
    CHECK(rep.snapped_cells == 3);
    CHECK(rep.clamped_input == 0);
    CHECK(rep.snapped_volume == doctest::Approx(expect).epsilon(1e-9));
    CHECK(rep.snapped_volume > 0.0);
    CHECK(rep.snapped_volume <= 3e-6);
}

TEST_CASE("S2 demote: an F cell with a G cell in N_q becomes I and keeps phi = 1; the velocity-set neighbourhood decides (D3Q19: 18, D3Q27: 26, D3Q15: 14 cells)") {
    struct L { const char* name; std::uint64_t demoted; };
    for (const L& l : {L{"d3q19", 18}, L{"d3q27", 26}, L{"d3q15", 14}}) {
        INFO("lattice " << l.name);
        const Dims d{8, 8, 8};
        std::vector<float> phi(cells_of(d), 1.0f);
        phi[index_of(d, 4, 4, 4)] = 0.0f;
        FsInitGrid g = make_grid(d, {true, true, true}, l.name, phi);
        const FsInitGrid before = g;
        const FsInitReport rep = fs_initialise(g);
        CHECK(rep.repaired == l.demoted);
        CHECK(rep.n_gas == 1);
        CHECK(rep.n_interface == l.demoted);
        CHECK(rep.n_fluid == 511 - l.demoted);
        CHECK(g.phase[index_of(d, 4, 4, 4)] == PG);
        CHECK(rep.sum_phi == doctest::Approx(511.0).epsilon(1e-12));
        for (std::size_t n = 0; n < g.phase.size(); ++n)
            if (g.phase[n] == PI) CHECK(g.fill_level[n] == 1.0f);
        CHECK(inv1_violations(d, g.periodic, l.name, g.phase) == 0);
        CHECK(g.phase[index_of(d, 5, 4, 4)] == PI);
        CHECK(g.phase[index_of(d, 5, 5, 4)] == (std::string(l.name) == "d3q15" ? PF : PI));
        CHECK(g.phase[index_of(d, 5, 5, 5)] == (std::string(l.name) == "d3q19" ? PF : PI));
        const Ref r = ref_init(before);
        CHECK(r.repaired == l.demoted);
        CHECK(count_diff_u8(g.phase, r.phase) == 0);
    }
}

TEST_CASE("S1 to S4 on random fields against the host reference: non-cubic box, walls, prescribed cells, three lattices") {
    for (const char* lattice : {"d3q19", "d3q27", "d3q15"}) {
        for (std::uint64_t seed = 1; seed <= 4; ++seed) {
            INFO("lattice " << lattice << ", seed " << seed);
            const Dims d{10, 9, 8};
            const std::array<bool, 3> periodic{true, false, true};
            const std::size_t N = cells_of(d);
            Lcg rng(seed * 17 + 3);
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
                phi[n] = r < 0.3 ? 1.0f : (r < 0.55 ? 0.0f : (r < 0.62 ? 1.2f : (r < 0.66 ? -0.3f : static_cast<float>(rng.unif()))));
            }
            std::vector<std::size_t> presc;
            for (std::size_t n = 0; n < N; ++n)
                if (kind[n] == FsKind::managed && rng.unif() < 0.02) { kind[n] = FsKind::prescribed; presc.push_back(n); }
            const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
            for (const std::size_t p : presc)
                for_neighbours(d, periodic, lat, p, [&](int, std::size_t m) { if (kind[m] == FsKind::managed && phi[m] < 0.2f) phi[m] = 0.2f + 0.5f * static_cast<float>(rng.unif()); });

            FsInitGrid g = make_grid(d, periodic, lattice, phi, kind);
            for (std::size_t n = 0; n < N; ++n) {
                g.rho[n] = static_cast<float>(0.98 + 0.04 * rng.unif());
                for (std::size_t a = 0; a < 3; ++a) g.u[a * N + n] = static_cast<float>(0.04 * (rng.unif() - 0.5));
            }
            const FsInitGrid before = g;
            const Ref r = ref_init(before);
            const FsInitReport rep = fs_initialise(g);

            CHECK(count_diff_u8(g.phase, r.phase) == 0);
            CHECK(count_diff_f32(g.fill_level, r.phi) == 0);
            CHECK(count_diff_f32(g.excess_mass, r.excess_mass) == 0);
            CHECK(count_diff_f32(g.rho, r.rho) == 0);
            CHECK(count_diff_f32(g.u, r.u) == 0);
            std::size_t mass_diff = 0;
            for (std::size_t n = 0; n < N; ++n)
                if (kind[n] == FsKind::managed) mass_diff += std::memcmp(&g.mass[n], &r.mass[n], sizeof(float)) != 0 ? 1u : 0u;
            CHECK(mass_diff == 0);

            CHECK(rep.n_fluid == r.nF);
            CHECK(rep.n_interface == r.nI);
            CHECK(rep.n_gas == r.nG);
            CHECK(rep.repaired == r.repaired);
            CHECK(rep.clamped_input == r.clamped);
            CHECK(rep.snapped_cells == r.snapped);
            CHECK(rep.no_fluid_neighbour == r.no_fluid);
            CHECK(rep.warn_lo == r.lo);
            CHECK(rep.warn_hi == r.hi);
            CHECK(std::fabs(rep.sum_phi - r.sum_phi) <= 1e-6 * (1.0 + r.sum_phi));
            CHECK(std::fabs(rep.m_tot - r.m_tot) <= 1e-6 * (1.0 + r.m_tot));
            CHECK(r.nF > 0);
            CHECK(r.nI > 0);
            CHECK(r.nG > 0);
            CHECK(r.repaired > 0);

            CHECK(inv1_violations(d, periodic, lattice, g.phase) == 0);
            for (std::size_t n = 0; n < N; ++n) {
                if (g.phase[n] == PF) { CHECK(g.fill_level[n] == 1.0f); CHECK(g.mass[n] == g.rho[n]); }
                if (g.phase[n] == PG) { CHECK(g.fill_level[n] == 0.0f); CHECK(g.mass[n] == 0.0f); CHECK(g.rho[n] == 1.0f); }
                if (g.phase[n] == PI) {
                    CHECK(g.fill_level[n] > 0.0f);
                    CHECK(g.fill_level[n] <= 1.0f);
                    if (r.phi[n] == 1.0f) CHECK(g.fill_level[n] == 1.0f);
                    else CHECK(g.fill_level[n] < 1.0f);
                    CHECK(g.mass[n] <= g.rho[n]);
                }
                if (kind[n] != FsKind::managed) CHECK(g.phase[n] == PN);
                CHECK(g.excess_mass[n] == 0.0f);
            }
        }
    }
}

TEST_CASE("host control: S2 needs the global grid, a block that sees a wall where its neighbour holds gas keeps an F cell that the global step demotes") {
    const Dims d{12, 8, 8};
    std::vector<float> phi(cells_of(d), 0.0f);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 1; x <= 5; ++x) phi[index_of(d, x, y, z)] = 1.0f;
    FsInitGrid global = make_grid(d, {false, false, false}, "d3q19", phi, closed_box_kind(d));
    const FsInitReport rep = fs_initialise(global);
    const Ref ref = ref_init(make_grid(d, {false, false, false}, "d3q19", phi, closed_box_kind(d)));
    CHECK(count_diff_u8(global.phase, ref.phase) == 0);
    CHECK(rep.repaired == 36);
    for (std::uint32_t z = 1; z + 1 < d[2]; ++z)
        for (std::uint32_t y = 1; y + 1 < d[1]; ++y) CHECK(global.phase[index_of(d, 5, y, z)] == PI);

    const Dims e{7, 8, 8};
    std::vector<float> phi_a(cells_of(e), 0.0f);
    std::vector<FsKind> kind_a = closed_box_kind(e);
    for (std::uint32_t z = 0; z < e[2]; ++z)
        for (std::uint32_t y = 0; y < e[1]; ++y)
            for (std::uint32_t x = 1; x <= 5; ++x) phi_a[index_of(e, x, y, z)] = 1.0f;
    FsInitGrid block_a = make_grid(e, {false, false, false}, "d3q19", phi_a, kind_a);
    static_cast<void>(fs_initialise(block_a));
    std::size_t differ = 0, cut_layer_differ = 0, column6_differ = 0, below5_differ = 0;
    for (std::uint32_t z = 0; z < e[2]; ++z)
        for (std::uint32_t y = 0; y < e[1]; ++y)
            for (std::uint32_t x = 0; x < e[0]; ++x) {
                const bool diff = block_a.phase[index_of(e, x, y, z)] != global.phase[index_of(d, x, y, z)];
                differ += diff ? 1u : 0u;
                cut_layer_differ += (diff && x == 5) ? 1u : 0u;
                column6_differ += (diff && x == 6) ? 1u : 0u;
                below5_differ += (diff && x < 5) ? 1u : 0u;
            }
    CHECK(differ == 72);
    CHECK(cut_layer_differ == 36);
    CHECK(column6_differ == 36);
    CHECK(below5_differ == 0);
}

TEST_CASE("S1 infinities are clamped and counted, NaN is refused naming its requirement code and the first cell (x, y, z)") {
    const Dims d{8, 8, 8};
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> phi(cells_of(d), 0.5f);
    phi[index_of(d, 1, 1, 1)] = inf;
    phi[index_of(d, 5, 5, 5)] = -inf;
    FsInitGrid g = make_grid(d, {true, true, true}, "d3q19", phi);
    const FsInitReport rep = fs_initialise(g);
    CHECK(rep.clamped_input == 2);
    CHECK(g.phase[index_of(d, 1, 1, 1)] == PF);
    CHECK(g.fill_level[index_of(d, 1, 1, 1)] == 1.0f);
    CHECK(g.phase[index_of(d, 5, 5, 5)] == PG);
    CHECK(g.fill_level[index_of(d, 5, 5, 5)] == 0.0f);
    CHECK(rep.snapped_cells == 0);

    std::vector<float> bad(cells_of(d), 0.5f);
    bad[index_of(d, 3, 2, 1)] = std::numeric_limits<float>::quiet_NaN();
    bad[index_of(d, 2, 1, 6)] = std::numeric_limits<float>::quiet_NaN();
    FsInitGrid h = make_grid(d, {true, true, true}, "d3q19", bad);
    try {
        static_cast<void>(fs_initialise(h));
        FAIL("NaN was accepted");
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(what.find("FS-4") != std::string::npos);
        CHECK(what.find("(3, 2, 1)") != std::string::npos);
    }
}
