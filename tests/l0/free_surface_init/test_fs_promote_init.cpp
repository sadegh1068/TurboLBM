#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../../common/m54_fs_init_rig.hpp"

using namespace turbolbm::test::m54;
using turbolbm::model::fs::FsRepair;

namespace {

const turbolbm::test::Npz& oracle() {
    static const turbolbm::test::Npz z(oracle_path());
    return z;
}

bool same_f32(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0); }

struct PromoteRef {
    std::vector<std::uint8_t> phase;
    std::vector<float> phi, rho, u;
    std::uint64_t promoted = 0;
    double added = 0.0, sum_phi = 0.0;
};

PromoteRef ref_promote(const FsInitGrid& g) {
    const std::size_t N = cells_of(g.dims);
    const turbolbm::Lattice& lat = turbolbm::lattice(g.lattice);
    PromoteRef r;
    r.phase.assign(N, PN);
    r.phi.assign(N, 0.0f);
    r.rho = g.rho;
    r.u = g.u;
    for (std::size_t n = 0; n < N; ++n) {
        if (g.kind[n] != FsKind::managed) continue;
        const double v = std::fmin(std::fmax(static_cast<double>(g.fill_level[n]), 0.0), 1.0);
        r.phase[n] = v >= 1.0 - 1e-6 ? PF : (v <= 1e-6 ? PG : PI);
        r.phi[n] = r.phase[n] == PF ? 1.0f : (r.phase[n] == PG ? 0.0f : static_cast<float>(v));
    }
    const std::vector<std::uint8_t> s1 = r.phase;
    for (std::size_t n = 0; n < N; ++n) {
        if (s1[n] != PG) continue;
        int k = 0;
        double rho = 0.0, u[3] = {0.0, 0.0, 0.0};
        for_neighbours(g.dims, g.periodic, lat, n, [&](int, std::size_t m) {
            if (s1[m] != PF) return;
            ++k;
            rho += g.rho[m];
            for (std::size_t a = 0; a < 3; ++a) u[a] += g.u[a * N + m];
        });
        if (k == 0) continue;
        r.phase[n] = PI;
        r.phi[n] = 0.5f;
        r.rho[n] = static_cast<float>(rho / k);
        for (std::size_t a = 0; a < 3; ++a) r.u[a * N + n] = static_cast<float>(u[a] / k);
        ++r.promoted;
        r.added += 0.5 * static_cast<double>(r.rho[n]);
    }
    for (std::size_t n = 0; n < N; ++n) {
        if (r.phase[n] == PG) {
            r.rho[n] = 1.0f;
            for (std::size_t a = 0; a < 3; ++a) r.u[a * N + n] = 0.0f;
        }
        if (r.phase[n] == PF || r.phase[n] == PI) r.sum_phi += static_cast<double>(r.phi[n]) * static_cast<double>(r.rho[n]);
    }
    return r;
}

void write_csv(const std::string& name, const Dims& d, const std::vector<float>& phi_in, const FsInitGrid& out, const std::vector<std::uint8_t>& phase_ref) {
    try {
        const std::filesystem::path dir = std::filesystem::path("test-output") / "fs_promote_init";
        std::filesystem::create_directories(dir);
        std::ofstream f(dir / (name + ".csv"));
        f << "x,y,z,phi_in,phase,phi,rho,mass,phase_ref\n";
        for (std::size_t n = 0; n < cells_of(d); ++n) {
            const auto c = coords_of(d, n);
            f << c[0] << ',' << c[1] << ',' << c[2] << ',' << phi_in[n] << ',' << static_cast<int>(out.phase[n]) << ',' << out.fill_level[n] << ',' << out.rho[n] << ',' << out.mass[n] << ','
              << static_cast<int>(phase_ref[n]) << '\n';
        }
    } catch (...) {
    }
}

}

TEST_CASE("S2: the default repair is demote, and an explicit demote gives byte-identical results") {
    CHECK(FsInitGrid{}.repair == FsRepair::demote);
    for (const char* name : {"film1", "film2", "film3", "cell_half", "cell_one", "drop_wall"}) {
        INFO("case " << name);
        const Frozen f = load_frozen(oracle(), name);
        FsInitGrid a = grid_of(f), b = grid_of(f);
        b.repair = FsRepair::demote;
        const FsInitReport ra = fs_initialise(a), rb = fs_initialise(b);
        CHECK(a.phase == b.phase);
        CHECK(same_f32(a.fill_level, b.fill_level));
        CHECK(same_f32(a.mass, b.mass));
        CHECK(same_f32(a.rho, b.rho));
        CHECK(same_f32(a.u, b.u));
        CHECK(ra.repaired == rb.repaired);
        CHECK(ra.promoted == 0);
        CHECK(ra.added_mass == 0.0);
        CHECK(turbolbm::model::fs::fs_init_notice(ra).empty());
        CHECK(a.phase == f.phase);
    }
}

TEST_CASE("promote columns at time 0: added mass, liquid sum and warning count of the six cases") {
    struct Row {
        const char* name;
        std::uint64_t promoted;
        double added, sum, tol;
        std::uint64_t warn;
    };
    const Row rows[] = {
        {"film1", 128, 64.0, 128.0, 1e-4, 0}, {"film2", 128, 64.0, 192.0, 1e-4, 0}, {"film3", 128, 64.0, 256.0, 1e-4, 0},
        {"cell_half", 0, 0.0, 0.5, 1e-4, 1},  {"cell_one", 18, 9.0, 10.0, 1e-4, 0},  {"drop_wall", 0, 0.0, 59.32, 5e-3, 0},
    };
    for (const Row& r : rows) {
        INFO("case " << r.name);
        const Frozen f = load_frozen(oracle(), r.name);
        FsInitGrid g = grid_of(f);
        g.repair = FsRepair::promote;
        const PromoteRef ref = ref_promote(g);
        const FsInitReport rep = fs_initialise(g);
        write_csv(r.name, {8, 8, 8}, f.phi_in, g, ref.phase);
        CHECK(rep.promoted == r.promoted);
        CHECK(rep.promoted == ref.promoted);
        CHECK(rep.repaired == 0);
        CHECK(std::fabs(rep.added_mass - r.added) <= 1e-4);
        CHECK(std::fabs(rep.sum_phi - r.sum) <= r.tol);
        CHECK(std::fabs(rep.m_tot - r.sum) <= r.tol);
        CHECK(rep.no_fluid_neighbour == r.warn);
        CHECK(g.phase == ref.phase);
        const std::string notice = turbolbm::model::fs::fs_init_notice(rep);
        if (r.promoted == 0) CHECK(notice.empty());
        else {
            CHECK_MESSAGE(notice.find("init_repair = promote: " + std::to_string(r.promoted) + " gas cell(s)") != std::string::npos, notice);
            CHECK_MESSAGE(notice.find("added mass " + std::to_string(rep.added_mass)) != std::string::npos, notice);
        }
    }
}

TEST_CASE("S2 promote: one fluid cell promotes its q - 1 velocity-set neighbours on D3Q15, D3Q19 and D3Q27") {
    for (const char* lattice : {"d3q15", "d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        const Dims d{7, 7, 7};
        const int q = turbolbm::lattice(lattice).q;
        std::vector<float> phi(cells_of(d), 0.0f);
        const std::size_t c = index_of(d, 3, 3, 3);
        phi[c] = 1.0f;
        FsInitGrid g = make_grid(d, {true, true, true}, lattice, phi);
        g.repair = FsRepair::promote;
        const PromoteRef ref = ref_promote(g);
        const FsInitReport rep = fs_initialise(g);
        CHECK(rep.promoted == static_cast<std::uint64_t>(q - 1));
        CHECK(rep.added_mass == doctest::Approx(0.5 * (q - 1)).epsilon(1e-12));
        CHECK(rep.n_fluid == 1);
        CHECK(rep.n_interface == static_cast<std::uint64_t>(q - 1));
        CHECK(rep.no_fluid_neighbour == 0);
        CHECK(g.phase[c] == PF);
        CHECK(g.fill_level[c] == 1.0f);
        CHECK(g.phase == ref.phase);
        CHECK(same_f32(g.fill_level, ref.phi));
        for (std::size_t n = 0; n < cells_of(d); ++n)
            if (g.phase[n] == PI) CHECK(g.mass[n] == 0.5f);
    }
}

TEST_CASE("S2 promote: a face-aligned 32 x 32 surface adds 512 cell volumes; the invariants hold and no cell is demoted") {
    const Dims d{32, 32, 8};
    std::vector<float> phi(cells_of(d), 0.0f);
    std::vector<FsKind> kind(cells_of(d), FsKind::managed);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                const std::size_t n = index_of(d, x, y, z);
                if (z == 0 || z == 7) kind[n] = FsKind::wall;
                else if (z <= 3) phi[n] = 1.0f;
            }
    for (const char* lattice : {"d3q15", "d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        FsInitGrid g = make_grid(d, {true, true, false}, lattice, phi, kind);
        g.repair = FsRepair::promote;
        const FsInitReport rep = fs_initialise(g);
        CHECK(rep.promoted == 1024);
        CHECK(rep.added_mass == doctest::Approx(512.0).epsilon(1e-12));
        CHECK(rep.repaired == 0);
        CHECK(rep.n_fluid == 3 * 1024);
        CHECK(rep.n_interface == 1024);
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                CHECK(g.phase[index_of(d, x, y, 3)] == PF);
                CHECK(g.phase[index_of(d, x, y, 4)] == PI);
                CHECK(g.phase[index_of(d, x, y, 5)] == PG);
            }
    }
}

TEST_CASE("S2 promote: a promoted cell takes the plain mean of rho and u of its fluid neighbours") {
    for (const char* lattice : {"d3q15", "d3q19", "d3q27"}) {
        INFO("lattice " << lattice);
        const Dims d{9, 8, 7};
        const std::size_t N = cells_of(d);
        Lcg rng(17);
        std::vector<float> phi(N, 0.0f);
        for (std::size_t n = 0; n < N; ++n) {
            const double v = rng.unif();
            phi[n] = v < 0.3 ? 1.0f : (v < 0.4 ? static_cast<float>(rng.unif()) : 0.0f);
        }
        FsInitGrid g = make_grid(d, {true, true, true}, lattice, phi);
        for (std::size_t n = 0; n < N; ++n) {
            g.rho[n] = static_cast<float>(0.9 + 0.2 * rng.unif());
            for (std::size_t a = 0; a < 3; ++a) g.u[a * N + n] = static_cast<float>(0.05 * (rng.unif() - 0.5));
        }
        g.repair = FsRepair::promote;
        const FsInitGrid in = g;
        const PromoteRef ref = ref_promote(g);
        const FsInitReport rep = fs_initialise(g);
        REQUIRE(ref.promoted > 0);
        CHECK(rep.promoted == ref.promoted);
        CHECK(rep.added_mass == doctest::Approx(ref.added).epsilon(1e-12));
        CHECK(g.phase == ref.phase);
        CHECK(same_f32(g.fill_level, ref.phi));
        std::size_t bad_rho = 0, bad_u = 0;
        for (std::size_t n = 0; n < N; ++n) {
            bad_rho += std::fabs(g.rho[n] - ref.rho[n]) > 1e-6f * ref.rho[n] ? 1u : 0u;
            for (std::size_t a = 0; a < 3; ++a) bad_u += std::fabs(g.u[a * N + n] - ref.u[a * N + n]) > 1e-7f ? 1u : 0u;
            if (ref.phase[n] == PF) {
                CHECK(g.rho[n] == in.rho[n]);
                CHECK(g.fill_level[n] == 1.0f);
            }
        }
        CHECK(bad_rho == 0);
        CHECK(bad_u == 0);
        CHECK(rep.sum_phi == doctest::Approx(ref.sum_phi).epsilon(1e-9));
    }
}

TEST_CASE("S2 promote on a grid of several chunks equals the reference") {
    const Dims d{48, 48, 32};
    const std::size_t N = cells_of(d);
    REQUIRE(N > 65536);
    Lcg rng(29);
    std::vector<float> phi(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const double v = rng.unif();
        phi[n] = v < 0.25 ? 1.0f : (v < 0.35 ? static_cast<float>(rng.unif()) : 0.0f);
    }
    FsInitGrid g = make_grid(d, {true, true, true}, "d3q19", phi);
    for (std::size_t n = 0; n < N; ++n) {
        g.rho[n] = static_cast<float>(0.95 + 0.1 * rng.unif());
        for (std::size_t a = 0; a < 3; ++a) g.u[a * N + n] = static_cast<float>(0.02 * (rng.unif() - 0.5));
    }
    g.repair = FsRepair::promote;
    const PromoteRef ref = ref_promote(g);
    const FsInitReport rep = fs_initialise(g);
    CHECK(rep.promoted == ref.promoted);
    CHECK(rep.added_mass == doctest::Approx(ref.added).epsilon(1e-12));
    CHECK(rep.sum_phi == doctest::Approx(ref.sum_phi).epsilon(1e-12));
    CHECK(g.phase == ref.phase);
    CHECK(same_f32(g.fill_level, ref.phi));
    CHECK(same_f32(g.rho, ref.rho));
    CHECK(same_f32(g.u, ref.u));
}

TEST_CASE("S2 promote: only F cells promote; wall and prescribed cells do not") {
    const Dims d{8, 8, 8};
    std::vector<FsKind> kind = closed_box_kind(d);
    std::vector<float> phi(cells_of(d), 0.0f);
    phi[index_of(d, 1, 1, 1)] = 1.0f;
    kind[index_of(d, 6, 6, 6)] = FsKind::prescribed;
    for (std::uint32_t z = 5; z <= 6; ++z)
        for (std::uint32_t y = 5; y <= 6; ++y)
            for (std::uint32_t x = 5; x <= 6; ++x)
                if (!(x == 6 && y == 6 && z == 6)) phi[index_of(d, x, y, z)] = 0.5f;
    FsInitGrid g = make_grid(d, {false, false, false}, "d3q19", phi, kind);
    g.repair = FsRepair::promote;
    const PromoteRef ref = ref_promote(g);
    const FsInitReport rep = fs_initialise(g);
    CHECK(g.phase == ref.phase);
    CHECK(rep.promoted == ref.promoted);
    CHECK(rep.promoted == 6);
    write_csv("walls_prescribed", d, phi, g, ref.phase);
}
