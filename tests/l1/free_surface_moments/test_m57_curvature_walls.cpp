#include <doctest/doctest.h>

#include <vector>

#include "m57_rig.hpp"

using namespace turbolbm_m57;

TEST_CASE("curvature at walls and prescribed cells: sigma 0.05, interface cells with a wall or a boundary.equilibrium cell in the stencil; the bring-up equals the writing step in all cells (times 0, 2); negative control: the neighbouring time differs") {
    const Oracle o = load_oracle("unif");
    Par p;
    p.sigma = 0.05;
    p.equilibrium = true;
    turbolbm_m54::Single& s = rig57(o.d, p, Store::f32);
    const Dims& d = o.d;
    std::vector<std::size_t> presc;
    for (std::uint32_t y = 2; y + 2 < d[1]; ++y)
        for (std::uint32_t x = 2; x + 2 < d[0]; ++x)
            if (((x + y) & 1u) == 0u) {
                const std::size_t n = index_of(d, x, y, 5);
                REQUIRE(o.phase[n] == PF);
                presc.push_back(n);
            }
    const Post edit = [&](turbolbm_m54::Single& r) {
        const Words W(r.built.registry);
        std::vector<std::byte> words = r.drv.read_field("celltype");
        for (const std::size_t n : presc) W.put(words, n, "kind", "equilibrium");
        r.drv.write_field("celltype", words);
    };
    std::vector<char> is_presc(o.N(), 0);
    for (const std::size_t n : presc) is_presc[n] = 1;
    std::size_t gas_links = 0, with_wall = 0, with_presc = 0, with_both = 0;
    for (std::size_t n = 0; n < o.N(); ++n) {
        if (o.phase[n] != PI) continue;
        bool gas = false;
        for (int k = 1; k < 19; ++k) gas = gas || o.phase[nb(d, n, k)] == PG;
        if (!gas) continue;
        ++gas_links;
        const auto c = coords_of(d, n);
        bool wall = false, pr = false;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::size_t m = index_of(d, static_cast<std::uint32_t>(static_cast<int>(c[0]) + dx), static_cast<std::uint32_t>(static_cast<int>(c[1]) + dy), static_cast<std::uint32_t>(static_cast<int>(c[2]) + dz));
                    wall = wall || o.phase[m] == PW;
                    pr = pr || is_presc[m] != 0;
                }
        with_wall += wall ? 1u : 0u;
        with_presc += pr ? 1u : 0u;
        with_both += (wall && pr) ? 1u : 0u;
    }
    MESSAGE("T4: " << gas_links << " interface cells with a gas link; " << with_wall << " with a wall cell, " << with_presc << " with a prescribed cell, " << with_both << " with both in the 26-neighbourhood");
    CHECK(with_wall >= 10);
    CHECK(with_presc >= 10);
    CHECK(with_both >= 2);
    const sm::ParamTable tab = default_table();
    for (const std::uint64_t t : {0ull, 2ull}) {
        INFO("time " << t);
        const Bring b = bringup_at(s, o, tab, t, nullptr, edit);
        const Moments w = written_at(s, o, tab, t, nullptr, nullptr, edit);
        CHECK(b.moments_passes == 1);
        const std::size_t dr = cells_differing(b.m.rho, w.rho, 1), du = cells_differing(b.m.u, w.u, 3);
        CHECK_MESSAGE(dr == 0, dr << " cells differ in rho between the bring-up and the writing step");
        CHECK_MESSAGE(du == 0, du << " cells differ in u between the bring-up and the writing step");
        CHECK_MESSAGE(raw_differences(b.before, b.after).empty(), "the bring-up changed the raw state");
        const Moments c = t > 0 ? written_at(s, o, tab, t - 1, nullptr, nullptr, edit) : written_at(s, o, tab, 1, nullptr, nullptr, edit);
        CHECK_MESSAGE(cells_differing(b.m.u, c.u, 3) > gas_links / 2, "control: the bring-up equals the neighbouring time in u");
    }
}
