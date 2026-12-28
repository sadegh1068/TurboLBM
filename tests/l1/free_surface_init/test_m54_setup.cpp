#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <string>
#include <vector>

#include "fs_setup_rig.hpp"

using namespace turbolbm_m54;

namespace {

void write_partition_csv(const std::string& name, const Case& c, const std::vector<std::uint8_t>& phase_1block, const std::vector<std::uint8_t>& phase_other, const std::vector<float>& phi_1block, const std::vector<float>& phi_other) {
    try {
        const std::filesystem::path dir = std::filesystem::path("test-output") / "m54_partition";
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / (name + ".csv"));
        out << "x,y,z,phi_in,phase_1block,phase_other,phi_1block,phi_other\n";
        for (std::size_t n = 0; n < c.N(); ++n) {
            const auto xyz = coords_of(c.dims, n);
            out << xyz[0] << ',' << xyz[1] << ',' << xyz[2] << ',' << c.phi_in[n] << ',' << static_cast<int>(phase_1block[n]) << ',' << static_cast<int>(phase_other[n]) << ',' << phi_1block[n] << ',' << phi_other[n] << '\n';
        }
    } catch (...) {
    }
}

std::vector<std::uint8_t> phase_of(const State& s, const md::ModelRegistry& reg) { return group_codes(reg, s.words, "phase"); }

}

TEST_CASE("partition: phase, phi, m, m_ex, rho and u after setup() are bit-equal on 1 block, 2 unequal blocks along x, 2 x 2 along x and y") {
    const Case c = make_case();
    const md::ModelRegistry reg = fs_registry(c.dims);

    const State one = run_group(c, {});
    {
        const FsInitGrid in = grid_of_case(c);
        const Ref ref = ref_init(in);
        const std::vector<std::uint8_t> phase = phase_of(one, reg);
        const std::vector<float> phi = f32_of_bytes(one.phi), mass = f32_of_bytes(one.mass), mex = f32_of_bytes(one.mex);
        std::size_t bad_phase = 0, bad_phi = 0, bad_mass = 0, bad_mex = 0;
        for (std::size_t n = 0; n < c.N(); ++n) {
            bad_phase += phase[n] != ref.phase[n] ? 1u : 0u;
            if (c.kind[n] != FsKind::managed) continue;
            bad_phi += std::memcmp(&phi[n], &ref.phi[n], sizeof(float)) != 0 ? 1u : 0u;
            bad_mass += std::memcmp(&mass[n], &ref.mass[n], sizeof(float)) != 0 ? 1u : 0u;
            bad_mex += mex[n] != 0.0f ? 1u : 0u;
        }
        CHECK(bad_phase == 0);
        CHECK(bad_phi == 0);
        CHECK(bad_mass == 0);
        CHECK(bad_mex == 0);
        CHECK(ref.nF > 50);
        CHECK(ref.nI > 50);
        CHECK(ref.nG > 50);
        CHECK(ref.repaired > 30);
        std::size_t demoted_at_x_cut = 0, demoted_at_y_cut = 0;
        for (std::uint32_t z = 1; z + 1 < c.dims[2]; ++z)
            for (std::uint32_t y = 1; y + 1 < c.dims[1]; ++y)
                for (std::uint32_t x = 1; x + 1 < c.dims[0]; ++x) {
                    const std::size_t n = index_of(c.dims, x, y, z);
                    const bool demoted = c.phi_in[n] >= 1.0f && ref.phase[n] == PI;
                    demoted_at_x_cut += (demoted && (x + 1 == c.x_cut || x == c.x_cut)) ? 1u : 0u;
                    demoted_at_y_cut += (demoted && (y + 1 == c.y_cut || y == c.y_cut)) ? 1u : 0u;
                }
        CHECK(demoted_at_x_cut > 10);
        CHECK(demoted_at_y_cut > 3);
        const std::vector<std::uint8_t> mark = group_codes(reg, one.words, "mark");
        const std::vector<std::uint8_t> kindc = group_codes(reg, one.words, "kind");
        const md::BitGroup* kind = reg.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::uint8_t wall_code = static_cast<std::uint8_t>(kind->code("wall") >> kind->offset);
        for (std::size_t n = 0; n < c.N(); ++n) {
            CHECK(mark[n] == 0);
            if (kindc[n] == wall_code) CHECK(phase[n] == PN);
            else CHECK(phase[n] != PN);
        }
        const std::vector<float> rho = f32_of_bytes(one.rho), u = f32_of_bytes(one.u);
        for (std::size_t n = 0; n < c.N(); ++n)
            if (phase[n] == PG) {
                CHECK(rho[n] == 1.0f);
                for (std::size_t a = 0; a < 3; ++a) CHECK(u[a * c.N() + n] == 0.0f);
            }
    }

    struct Split { const char* label; Cuts cuts; };
    const Split splits[] = {
        {"2 along x, unequal (8 and 6 layers)", Cuts{{c.x_cut}, {}, {}}},
        {"2 x 2 along x and y", Cuts{{c.x_cut}, {c.y_cut}, {}}},
    };
    for (const Split& s : splits) {
        INFO("partition: " << s.label);
        const State split = run_group(c, s.cuts);
        const Diff d = diff_of(one, split);
        CHECK(d.words == 0);
        CHECK(d.phi == 0);
        CHECK(d.mass == 0);
        CHECK(d.mex == 0);
        CHECK(d.rho == 0);
        CHECK(d.u == 0);
    }
}

TEST_CASE("negative control: S2 per block without the global step differs from the 1-block state at a cut (test-only switch FsInitFault::per_block_s2)") {
    const Case c = make_case();
    const md::ModelRegistry reg = fs_registry(c.dims);
    const State one = run_group(c, {});
    const State cut = run_group(c, Cuts{{c.x_cut}, {c.y_cut}, {}}, sm::FsInitFault::per_block_s2);

    const std::vector<std::uint8_t> p1 = phase_of(one, reg), pc = phase_of(cut, reg);
    std::size_t differ = 0, differ_off_cut = 0;
    for (std::uint32_t z = 0; z < c.dims[2]; ++z)
        for (std::uint32_t y = 0; y < c.dims[1]; ++y)
            for (std::uint32_t x = 0; x < c.dims[0]; ++x) {
                const std::size_t n = index_of(c.dims, x, y, z);
                if (p1[n] == pc[n]) continue;
                ++differ;
                const bool at_x_cut = x + 1 == c.x_cut || x == c.x_cut, at_y_cut = y + 1 == c.y_cut || y == c.y_cut;
                if (!at_x_cut && !at_y_cut) ++differ_off_cut;
            }
    write_partition_csv("per_block_s2_vs_global", c, p1, pc, f32_of_bytes(one.phi), f32_of_bytes(cut.phi));
    CHECK(differ > 0);
    CHECK(differ_off_cut == 0);
    CHECK(diff_of(one, cut).total() > 0);
    const State one_faulty = run_group(c, {}, sm::FsInitFault::per_block_s2);
    CHECK(diff_of(one, one_faulty).words == 0);
}

TEST_CASE("single-block Driver: setup() runs the host step; phase, phi, m and m_ex equal the host reference, and the warning reports the count") {
    const Case c = make_case();
    Single s(fs_config(c.dims));
    s.load(c);
    s.drv.setup();
    const State st = s.state();
    const FsInitGrid in = grid_of_case(c);
    const Ref ref = ref_init(in);

    const std::vector<std::uint8_t> phase = group_codes(s.built.registry, st.words, "phase");
    const std::vector<float> phi = f32_of_bytes(st.phi), mass = f32_of_bytes(st.mass), mex = f32_of_bytes(st.mex);
    std::size_t bad = 0;
    for (std::size_t n = 0; n < c.N(); ++n) {
        if (phase[n] != ref.phase[n]) ++bad;
        if (c.kind[n] != FsKind::managed) continue;
        bad += std::memcmp(&phi[n], &ref.phi[n], sizeof(float)) != 0 ? 1u : 0u;
        bad += std::memcmp(&mass[n], &ref.mass[n], sizeof(float)) != 0 ? 1u : 0u;
        bad += mex[n] != 0.0f ? 1u : 0u;
    }
    CHECK(bad == 0);

    REQUIRE(ref.no_fluid > 0);
    bool found = false;
    for (const std::string& w : s.drv.warnings())
        if (w.find("FS-4") != std::string::npos && w.find(std::to_string(ref.no_fluid)) != std::string::npos) found = true;
    CHECK(found);
}

TEST_CASE("S6: the outgoing view at time 0 holds, at an F or I cell, along a link to an F, I cell the equilibrium of the destination, along a link to a gas or wall cell its own equilibrium; gas cells store nothing") {
    const Case c = make_case();
    Single s(fs_config(c.dims));
    s.load(c);
    s.drv.setup();
    const State st = s.state();
    const std::vector<std::uint8_t> phase = group_codes(s.built.registry, st.words, "phase");
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = c.N();
    const std::vector<float> out = s.drv.outgoing("f");
    REQUIRE(out.size() == static_cast<std::size_t>(lat.q) * N);

    const auto moments = [&](std::size_t n, double& rho, std::array<double, 3>& u) {
        rho = c.rho[n];
        for (std::size_t a = 0; a < 3; ++a) u[a] = c.u[a * N + n];
    };
    const double tol = 2e-6;
    std::size_t checked = 0, bad = 0, i_to_gas_discriminating = 0, to_liquid_discriminating = 0;
    double worst = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        const bool updated = phase[n] == PF || phase[n] == PI;
        if (!updated) {
            for (int k = 0; k < lat.q; ++k) CHECK(out[static_cast<std::size_t>(k) * N + n] == 0.0f);
            continue;
        }
        double rho_own;
        std::array<double, 3> u_own;
        moments(n, rho_own, u_own);
        const auto xyz = coords_of(c.dims, n);
        for (int k = 0; k < lat.q; ++k) {
            const auto& ck = lat.c[static_cast<std::size_t>(k)];
            const std::size_t dest = index_of(c.dims, static_cast<std::uint32_t>(static_cast<int>(xyz[0]) + ck[0]), static_cast<std::uint32_t>(static_cast<int>(xyz[1]) + ck[1]), static_cast<std::uint32_t>(static_cast<int>(xyz[2]) + ck[2]));
            const bool dest_updated = k == 0 ? true : (phase[dest] == PF || phase[dest] == PI);
            double rho = rho_own;
            std::array<double, 3> u = u_own;
            if (dest_updated && k != 0) moments(dest, rho, u);
            const double expect = feq_shifted(lat, k, rho, u);
            const double got = out[static_cast<std::size_t>(k) * N + n];
            const double err = std::fabs(got - expect);
            worst = std::max(worst, err);
            ++checked;
            if (err > tol) ++bad;
            if (k != 0 && !dest_updated && phase[n] == PI) {
                const double alt = feq_shifted(lat, k, 1.0, {0.0, 0.0, 0.0});
                if (phase[dest] == PG && std::fabs(alt - expect) > 1e-4) ++i_to_gas_discriminating;
            }
            if (dest_updated && k != 0) {
                const double alt = feq_shifted(lat, k, rho_own, u_own);
                if (std::fabs(alt - expect) > 1e-4) ++to_liquid_discriminating;
            }
        }
    }
    CHECK(bad == 0);
    CHECK(worst <= tol);
    CHECK(checked > 2000);
    CHECK(i_to_gas_discriminating > 20);
    CHECK(to_liquid_discriminating > 500);
}

TEST_CASE("not at restore: a restored state is taken unchanged, the initialisation does not run again") {
    const Case c = make_case();
    Single s(fs_config(c.dims));
    s.load(c);
    s.drv.setup();
    sm::RawState raw = s.drv.raw_state();
    const FsInitGrid in = grid_of_case(c);
    const Ref ref = ref_init(in);
    std::size_t cell = c.N();
    for (std::size_t n = 0; n < c.N() && cell == c.N(); ++n)
        if (ref.phase[n] == PI && c.kind[n] == FsKind::managed) cell = n;
    REQUIRE(cell < c.N());
    bool patched = false;
    for (auto& f : raw.fields)
        if (f.first == "mass") {
            float v;
            std::memcpy(&v, &f.second[cell * sizeof(float)], sizeof(float));
            v += 0.125f;
            std::memcpy(&f.second[cell * sizeof(float)], &v, sizeof(float));
            patched = true;
        }
    REQUIRE(patched);
    s.drv.restore(raw);
    const std::vector<float> mass = f32_of_bytes(s.drv.read_field("mass"));
    CHECK(mass[cell] == ref.mass[cell] + 0.125f);
}

TEST_CASE("the host step names a cell of a core kind it cannot manage as (x, y, z), like every other S5 message") {
    const Case c = make_case();
    Single s(fs_config(c.dims));
    std::vector<std::byte> words = kind_words(s.built.registry, c.kind);
    const md::BitGroup* kind = s.built.registry.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t w = md::elem_bytes(s.built.registry.celltypes.elem());
    const std::uint32_t moving = kind->code("moving_wall");
    const std::size_t cell = index_of(c.dims, 5, 4, 3);
    std::memcpy(&words[cell * w], &moving, w);
    s.load(c);
    s.drv.write_field("celltype", words);
    try {
        s.drv.setup();
        FAIL("a moving-wall cell was accepted");
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        CHECK(what.find("FS-51") != std::string::npos);
        CHECK(what.find("(5, 4, 3)") != std::string::npos);
    }
}

TEST_CASE("strict warning policy: a refused setup() writes nothing of the initialisation, on one block and on a split group") {
    const Case c = make_case();
    for (const Cuts& cuts : {Cuts{}, Cuts{{c.x_cut}, {c.y_cut}, {}}}) {
        INFO("cuts in x: " << cuts.x.size() << ", in y: " << cuts.y.size());
        std::vector<be::Device*> devs{&be::test_device()};
        sm::BlockGroupConfig bc;
        bc.model = fs_config(c.dims);
        bc.partition.global = c.dims;
        bc.partition.cuts = {cuts.x, cuts.y, cuts.z};
        bc.partition.periodic = {false, false, false};
        bc.partition.halo = 1;
        bc.partition.devices = 1;
        bc.driver.checks = sm::CheckPolicy::strict;
        sm::BlockGroup g(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
        g.write_field("celltype", kind_words(g.model(0).registry, c.kind));
        g.write_field("rho", bytes_of_f32(c.rho));
        g.write_field("u", bytes_of_f32(c.u));
        g.write_field("fill_level", bytes_of_f32(c.phi_in));
        const auto snapshot = [&] {
            std::vector<State> v;
            for (std::size_t i = 0; i < g.size(); ++i) {
                State s;
                s.words = g.driver(i).read_field("celltype");
                s.phi = g.driver(i).read_field("fill_level");
                s.mass = g.driver(i).read_field("mass");
                s.mex = g.driver(i).read_field("excess_mass");
                v.push_back(std::move(s));
            }
            return v;
        };
        const std::vector<State> before = snapshot();
        try {
            g.setup();
            FAIL("the FS-4 warning was not refused under the strict policy");
        } catch (const turbolbm::Error& e) {
            CHECK(std::string(e.what()).find("FS-4") != std::string::npos);
        }
        const std::vector<State> after = snapshot();
        REQUIRE(after.size() == before.size());
        for (std::size_t i = 0; i < before.size(); ++i) {
            INFO("block " << i);
            CHECK(byte_diff(before[i].words, after[i].words) == 0);
            CHECK(byte_diff(before[i].phi, after[i].phi) == 0);
            CHECK(byte_diff(before[i].mass, after[i].mass) == 0);
            CHECK(byte_diff(before[i].mex, after[i].mex) == 0);
        }
    }
}

TEST_CASE("a two-dimensional lattice with the free-surface module is refused at setup() naming its requirement code") {
    const Dims dims{24, 20, 1};
    const turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{"d2q9", dims}, turbolbm_m13b::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    cfg.modules.push_back("free_surface");
    const std::size_t N = cells_of(dims);
    Single s(cfg);
    std::vector<FsKind> kind(N, FsKind::managed);
    std::vector<float> phi(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const auto xyz = coords_of(dims, n);
        if (xyz[0] == 0 || xyz[1] == 0 || xyz[0] + 1 == dims[0] || xyz[1] + 1 == dims[1]) kind[n] = FsKind::wall;
        else if (xyz[1] < 10) phi[n] = 1.0f;
    }
    s.drv.write_field("celltype", kind_words(s.built.registry, kind));
    s.drv.write_field("rho", bytes_of_f32(std::vector<float>(N, 1.0f)));
    s.drv.write_field("u", bytes_of_f32(std::vector<float>(2 * N, 0.0f)));
    s.drv.write_field("fill_level", bytes_of_f32(phi));
    try {
        s.drv.setup();
        FAIL("a two-dimensional lattice was accepted");
    } catch (const turbolbm::Error& e) {
        CHECK(std::string(e.what()).find("FS-1") != std::string::npos);
    }
}
