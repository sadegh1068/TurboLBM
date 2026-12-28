#include "m7_1_rig.hpp"
#include "sim/geometry/interpolated.hpp"

using namespace turbolbm_m71;
namespace geo = turbolbm::sim::geo;

TEST_CASE("test 1 (a): rest state exact with every fragment") {
    for (const char* lattice : {"D2Q9", "D3Q19", "D3Q27"}) {
        INFO(lattice);
        AllBox b;
        b.lattice = lattice;
        b.waves = false;
        ol::Simulation sim(all_options(b));
        all_declare(sim, b);
        sim.run(50);
        CHECK(nonzero_slots(read_raw(sim, "f32")) == 0u);
    }
}

TEST_CASE("test 1 (b): device against host twin for one step, every fragment") {
    for (const char* lattice : {"D2Q9", "D3Q19", "D3Q27"}) {
        INFO(lattice);
        AllBox b;
        b.lattice = lattice;
        ol::Simulation sim(all_options(b));
        all_declare(sim, b);
        sim.run(1);
        const Raw in1 = read_raw(sim, "f32");
        const Field rho0 = read_field(sim, "rho"), u0 = read_field(sim, "u");
        sim.run(1);
        const Raw r2 = read_raw(sim, "f32");
        const turbolbm::Lattice& lat = *in1.lat;
        const auto S = b.shape();
        const int ext[3] = {static_cast<int>(S[0]), static_cast<int>(S[1]), static_cast<int>(S[2])};
        const geo::ShapePtr cyl = geo::cylinder({kCyl[0], kCyl[1], 0}, kCyl[2], 2, std::nullopt);
        const auto wall = [&](int x, int y, int z) {
            x = (x % ext[0] + ext[0]) % ext[0];
            y = (y % ext[1] + ext[1]) % ext[1];
            z = (z % ext[2] + ext[2]) % ext[2];
            return cyl->inside({double(x), double(y), double(z)}, 1e-6);
        };
        const int faces = b.ibb_only() ? 0 : (1 << 0) | (2 << 2) | (3 << 4) | (3 << 6);
        const float chi = b.ibb_only() ? 0.0f : 1.2f;
        const float omega = static_cast<float>(1.0 / (3.0 * 0.05 + 0.5));
        const auto mwall = md::WallMode::one_step;
        double worst = 0;
        std::size_t cells = 0;
        for (int z = 0; z < ext[2]; ++z)
            for (int y = 0; y < ext[1]; ++y)
                for (int x = 0; x < ext[0]; ++x) {
                    if (wall(x, y, z)) continue;
                    const std::uint64_t n = cell_index(S, x, y, z);
                    std::vector<float> f(static_cast<std::size_t>(lat.q)), q(static_cast<std::size_t>(lat.q), 0.5f);
                    for (int k = 0; k < lat.q; ++k) f[static_cast<std::size_t>(k)] = in1.in(k, n);
                    for (int k = 1; k < lat.q; ++k) {
                        const auto& c = lat.c[static_cast<std::size_t>(k)];
                        if (wall(x + c[0], y + c[1], z + c[2])) q[static_cast<std::size_t>(k)] = static_cast<float>(geo::link_q(*cyl, {double(x), double(y), double(z)}, {double(c[0]), double(c[1]), double(c[2])}));
                    }
                    const auto xf_ok = [&](int k) { const auto& c = lat.c[static_cast<std::size_t>(k)]; return !wall(x - c[0], y - c[1], z - c[2]); };
                    for (int k = 1; k < lat.q; ++k) {
                        const int o = lat.opp[static_cast<std::size_t>(k)];
                        if (q[static_cast<std::size_t>(k)] < 0.5f && xf_ok(k)) f[static_cast<std::size_t>(o)] = bn::ibb_lt<float>(q[static_cast<std::size_t>(k)], f[static_cast<std::size_t>(o)], f[static_cast<std::size_t>(k)]);
                    }
                    const std::array<int, 3> xyz{x, y, z};
                    const int s = bn::wf_face(xyz, {ext[0], ext[1], ext[2]}, faces, true), g = bn::wf_face(xyz, {ext[0], ext[1], ext[2]}, faces, false);
                    const int kind = g == 0 ? bn::wf_velocity : g == 1 ? bn::wf_pressure : s >= 0 ? bn::wf_slip : 0;
                    const float fu[3] = {u0(0, x, y, z), u0(1, x, y, z), lat.dim == 3 ? u0(2, x, y, z) : 0.0f};
                    if (kind != 0) bn::wf_rebuild<float>(lat, f.data(), kind, s, g, fu[0], fu[1], fu[2], rho0(0, x, y, z));
                    float sum = f[0];
                    for (int k = 1; k < lat.q; ++k) sum = sum + f[static_cast<std::size_t>(k)];
                    float rho = sum + 1.0f;
                    std::array<float, 3> j{};
                    for (int k = 0; k < lat.q; ++k)
                        for (int a = 0; a < 3; ++a) j[static_cast<std::size_t>(a)] += static_cast<float>(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]) * f[static_cast<std::size_t>(k)];
                    std::array<float, 3> u{j[0] / rho, j[1] / rho, j[2] / rho};
                    const float ch = bn::sponge_chi(xyz, {ext[0], ext[1], ext[2]}, 1 << 3, 4, 3, chi);
                    if (kind == bn::wf_velocity) {
                        u = {fu[0], fu[1], fu[2]};
                        if (s >= 0) u[static_cast<std::size_t>(s / 2)] = 0.0f;
                    }
                    else if (kind == bn::wf_pressure) rho = rho0(0, x, y, z);
                    else if (kind == 0 && ch > 0.0f) {
                        bn::sponge_star<float>(ch, 1.0f, {0.01f, 0.0f, 0.0f}, rho, j);
                        u = {j[0] / rho, j[1] / rho, j[2] / rho};
                    }
                    std::vector<float> post(f);
                    for (int k = 0; k < lat.q; ++k) {
                        const float fe = bn::feq_shifted<float>(lat, k, rho, u[0], u[1], u[2]);
                        post[static_cast<std::size_t>(k)] = f[static_cast<std::size_t>(k)] - omega * (f[static_cast<std::size_t>(k)] - fe);
                        if (kind == 0 && ch > 0.0f) post[static_cast<std::size_t>(k)] += ch * (bn::feq_shifted<float>(lat, k, 1.0f, 0.01f, 0.0f, 0.0f) - fe);
                    }
                    const std::vector<float> a(post);
                    for (int k = 1; k < lat.q; ++k)
                        if (q[static_cast<std::size_t>(k)] > 0.5f && xf_ok(k)) post[static_cast<std::size_t>(k)] = bn::ibb_gt<float>(q[static_cast<std::size_t>(k)], a[static_cast<std::size_t>(k)], a[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)])]);
                    for (int k = 0; k < lat.q; ++k) {
                        const auto& c = lat.c[static_cast<std::size_t>(k)];
                        const std::uint64_t ad = md::outgoing_address(r2.g, lat, mwall, n, k, r2.parity, k != 0 && wall(x + c[0], y + c[1], z + c[2]));
                        worst = std::max(worst, std::abs(static_cast<double>(r2.elem(ad)) - post[static_cast<std::size_t>(k)]));
                    }
                    ++cells;
                }
        MESSAGE(std::string(lattice) << ": " << cells << " fluid cells, largest difference device - host twin " << worst);
        CHECK(worst < 1e-8);
    }
}
