#include <doctest/doctest.h>

#include <bit>
#include <cmath>

#include "m55_rig.hpp"

using namespace turbolbm_m55;

namespace {

constexpr std::uint32_t kL = 12;

float mul_nofuse(float a, float b) {
    volatile float p = a * b;
    return p;
}

}

TEST_CASE("fix A fix D: the mass after P0 is m + (sum_mex + sum_ex) in interface cells and (m - rho_t) + (sum_mex + sum_ex) in fluid cells bit for bit, rho_t equals the density of the fused pass; the earlier rows differ in many cells") {
    const Dims d{kL, kL, kL};
    const std::size_t N = static_cast<std::size_t>(kL) * kL * kL;
    Par par;
    turbolbm_m54::Single& s = rig(d, par);
    std::uint64_t st = 0x9E3779B97F4A7C15ull;
    const auto uni = [&]() {
        std::uint64_t z = (st += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    };
    turbolbm_m54::Case c;
    c.dims = d;
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < kL; ++z)
        for (std::uint32_t y = 0; y < kL; ++y)
            for (std::uint32_t x = 0; x < kL; ++x) {
                const std::size_t n = index_of(d, x, y, z);
                if (x == 0 || x == kL - 1) {
                    c.kind[n] = FsKind::wall;
                    continue;
                }
                if (z == 0 || z == 7) c.phi_in[n] = 0.2f + 0.6f * uni();
                else if (z >= 1 && z <= 6) c.phi_in[n] = 1.0f;
            }
    s.load(c);
    s.drv.setup();
    const Words W(s.built.registry);
    const std::vector<std::byte> words = s.drv.read_field("celltype");
    std::vector<std::uint8_t> phase(N);
    std::size_t nf = 0, ni = 0;
    for (std::size_t n = 0; n < N; ++n) {
        phase[n] = static_cast<std::uint8_t>(W.value(words, n, "phase"));
        nf += phase[n] == PF ? 1u : 0u;
        ni += phase[n] == PI ? 1u : 0u;
    }
    REQUIRE_MESSAGE((nf == 720 && ni == 240), "the rig state has " << nf << " fluid and " << ni << " interface cells (expected 720 and 240)");
    const std::vector<float> phi = turbolbm_m54::f32_of_bytes(s.drv.read_field("fill_level"));

    std::vector<float> mass(N, 0.0f), mex(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        if (phase[n] == PF) mass[n] = 1.0f + 0.999f * uni();
        else if (phase[n] == PI) mass[n] = 0.1f + 0.8f * uni();
        mex[n] = static_cast<float>(static_cast<int>(101.0f * uni())) * 1.1920928955078125e-07f / 18.0f;
    }
    std::vector<float> v(19 * N, 0.0f);
    for (float& x : v) x = (uni() - 0.5f) * 2e-3f;
    s.drv.write_field("mass", turbolbm_m54::bytes_of_f32(mass));
    s.drv.write_field("excess_mass", turbolbm_m54::bytes_of_f32(mex));
    s.drv.write_incoming("f", v);
    const Views vw = read_views(s.drv);
    run_pass(s.drv, "p0");
    const std::vector<float> after = turbolbm_m54::f32_of_bytes(s.drv.read_field("mass"));
    REQUIRE(after.size() == N);

    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const auto nbr = [&](std::size_t n, int k) {
        const std::uint32_t x = static_cast<std::uint32_t>(n % kL), y = static_cast<std::uint32_t>((n / kL) % kL), z = static_cast<std::uint32_t>(n / (kL * kL));
        const auto w = [](std::uint32_t q, int dq) { return static_cast<std::uint32_t>((static_cast<int>(q) + dq + static_cast<int>(kL)) % static_cast<int>(kL)); };
        return index_of(d, w(x, lat.c[static_cast<std::size_t>(k)][0]), w(y, lat.c[static_cast<std::size_t>(k)][1]), w(z, lat.c[static_cast<std::size_t>(k)][2]));
    };
    std::size_t updated_cells = 0, dev_vs_d = 0, others_changed = 0, f_cells = 0, i_cells = 0, f_a_vs_d = 0, f_ord_vs_d = 0, i_old_vs_new = 0, dev_vs_fixA_f = 0, rho_bad = 0;
    std::vector<float> rho_t_of(N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        if (phase[n] != PF && phase[n] != PI) {
            others_changed += std::memcmp(&after[n], &mass[n], 4) != 0 ? 1u : 0u;
            continue;
        }
        ++updated_cells;
        float smex = 0.0f, sex = 0.0f;
        for (int k = 1; k < lat.q; ++k) {
            const std::size_t y = nbr(n, k);
            smex += mex[y];
            float a = 0.0f;
            if (phase[y] == PW) a = 0.0f;
            else if (phase[y] == PF || phase[n] == PF) a = 1.0f;
            else if (phase[y] == PI) a = 0.5f * (phi[n] + phi[y]);
            const float dl = vw.in[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * N + n] - vw.out[static_cast<std::size_t>(k) * N + n];
            sex += (a != 0.0f) ? mul_nofuse(a, dl) : 0.0f;
        }
        const float rho_t = rho_of_in(vw.in, N, n);
        rho_t_of[n] = rho_t;
        const float m_A = mass[n] + (smex + sex);
        const float m_old = (mass[n] + smex) + sex;
        if (phase[n] == PF) {
            ++f_cells;
            const float m_D = (mass[n] - rho_t) + (smex + sex);
            const float m_ord = ((mass[n] - rho_t) + smex) + sex;
            dev_vs_d += std::memcmp(&after[n], &m_D, 4) != 0 ? 1u : 0u;
            dev_vs_fixA_f += std::memcmp(&after[n], &m_A, 4) != 0 ? 1u : 0u;
            f_a_vs_d += std::memcmp(&m_A, &m_D, 4) != 0 ? 1u : 0u;
            f_ord_vs_d += std::memcmp(&m_ord, &m_D, 4) != 0 ? 1u : 0u;
        } else {
            ++i_cells;
            dev_vs_d += std::memcmp(&after[n], &m_A, 4) != 0 ? 1u : 0u;
            i_old_vs_new += std::memcmp(&m_old, &m_A, 4) != 0 ? 1u : 0u;
        }
    }
    REQUIRE(updated_cells == nf + ni);
    CHECK_MESSAGE(dev_vs_d == 0, "cells whose mass after P0 differs from the replica (fluid: (m - rho_t) + (sum_mex + sum_ex); interface: m + (sum_mex + sum_ex)): " << dev_vs_d << " of " << updated_cells << " (fluid cells that hold the fix-A value instead: " << f_cells - dev_vs_fixA_f << ")");
    CHECK_MESSAGE(others_changed == 0, "cells that P0 does not update changed their mass: " << others_changed);
    CHECK_MESSAGE(f_a_vs_d * 10 >= f_cells * 9, "control: the fix-A fluid row differs from the fix-D row in only " << f_a_vs_d << " of " << f_cells << " fluid cells");
    CHECK_MESSAGE(f_ord_vs_d * 5 >= f_cells, "control: the order ((m - rho_t) + sum_mex) + sum_ex differs from the fix-D row in only " << f_ord_vs_d << " of " << f_cells << " fluid cells");
    CHECK_MESSAGE(i_old_vs_new * 10 >= i_cells, "control: the earlier interface order differs from the fix-A row in only " << i_old_vs_new << " of " << i_cells << " interface cells");

    run_fused(s.drv);
    const std::vector<float> rho_field = turbolbm_m54::f32_of_bytes(s.drv.read_field("rho"));
    REQUIRE(rho_field.size() == N);
    for (std::size_t n = 0; n < N; ++n)
        if (phase[n] == PF) rho_bad += std::memcmp(&rho_field[n], &rho_t_of[n], 4) != 0 ? 1u : 0u;
    CHECK_MESSAGE(rho_bad == 0, "fluid cells whose density of the fused pass differs from rho_t of the replica: " << rho_bad << " of " << f_cells);
    MESSAGE("P0 rows: " << updated_cells << " updated cells (" << f_cells << " fluid, " << i_cells << " interface); fix-A vs fix-D fluid rows differ in " << f_a_vs_d << ", order control in " << f_ord_vs_d << ", earlier vs fix-A interface order in " << i_old_vs_new << "; device vs replica " << dev_vs_d);
}
