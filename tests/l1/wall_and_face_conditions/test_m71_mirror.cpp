#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

struct Out {
    Field u;
    Raw raw;
};

Out run(const std::string& lattice, bool half) {
    const std::uint32_t nx = 24, ny = half ? 8 : 15, nz = lattice == "D2Q9" ? 1 : 4;
    ol::Simulation sim(opts({nx, ny, nz}, lattice, 0.05));
    sim.boundary("y-", cond("PressureOutlet", {0, 0, 0}, 1.0));
    sim.boundary("y+", half ? slip() : cond("PressureOutlet", {0, 0, 0}, 1.0));
    sim.boundary("x-", inlet());
    sim.boundary("x+", outlet(1.0));
    sim.geometry_add(box({-1, 0.5, -1}, {100, 1.5, 100}), "wall");
    if (!half) sim.geometry_add(box({-1, 12.5, -1}, {100, 13.5, 100}), "wall");
    sim.finalize();
    const auto prof = [](double y) { return (y < 2 || y > 12) ? 0.0 : 0.04 * 4 * (y - 1.5) * (12.5 - y) / 121.0; };
    edit(sim, "u", 0, [](std::uint32_t i, std::uint32_t, std::uint32_t) { return i == 0; }, [&](std::uint32_t, std::uint32_t j, std::uint32_t) { return prof(j); });
    sim.run(2000);
    Out o{read_field(sim, "u"), read_raw(sim, "f32")};
    return o;
}

}

TEST_CASE("test 3: mirror equivalence of the on-node free slip") {
    for (const char* lattice : {"D2Q9", "D3Q19"}) {
        INFO(lattice);
        const Out full = run(lattice, false), half = run(lattice, true);
        const auto Sf = full.u.shape, Sh = half.u.shape;
        double umax = 0, fmax = 0, du = 0, df = 0;
        for (float v : full.u.v) umax = std::max(umax, double(std::abs(v)));
        const turbolbm::Lattice& lat = *full.raw.lat;
        for (std::size_t a = 0; a < full.raw.incoming.size(); ++a) fmax = std::max(fmax, std::abs(full.raw.incoming[a] + lat.w[a / full.raw.N]));
        for (std::uint32_t k = 0; k < Sh[2]; ++k)
            for (std::uint32_t j = 0; j < Sh[1]; ++j)
                for (std::uint32_t i = 0; i < Sh[0]; ++i) {
                    const std::uint64_t nf = cell_index(Sf, i, j, k), nh = cell_index(Sh, i, j, k);
                    const bool updated = j >= 2 || (j == 1 && (i == 0 || i + 1 == Sh[0]));
                    for (int q = 0; q < lat.q && updated; ++q) {
                        if (j == Sh[1] - 1 && lat.c[static_cast<std::size_t>(q)][1] < 0) continue;
                        df = std::max(df, double(std::abs(full.raw.in(q, nf) - half.raw.in(q, nh))));
                    }
                    if (j + 1 < Sh[1] && i > 0 && i + 1 < Sh[0])
                        for (std::uint32_t c = 0; c < full.u.comps; ++c) du = std::max(du, double(std::abs(full.u(c, i, j, k) - half.u(c, i, j, k))));
                }
        MESSAGE(std::string(lattice) << ": max |u| " << umax << ", largest velocity difference " << du << " (" << du / umax << " of max |u|), largest population difference " << df << " (" << df / fmax << " of max |f|)");
        Csv csv(out() / ("mirror_profile_" + std::string(lattice) + ".csv"), "y,u_full,u_half");
        for (std::uint32_t j = 0; j < Sf[1]; ++j) csv.row(j, full.u(0, 12, j, 0), j + 1 < Sh[1] ? std::to_string(half.u(0, 12, j, 0)) : std::string("nan"));
        CHECK(du <= 1e-5 * umax);
        CHECK(df <= 1e-5 * fmax);
    }
}
