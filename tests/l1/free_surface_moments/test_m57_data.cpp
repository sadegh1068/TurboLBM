#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>

#include "m57_rig.hpp"

using namespace turbolbm_m57;

TEST_CASE("data and plot: per-interface-cell difference of the bring-up from the writing step of the same time (0) and of the previous time (control, non-zero) in the drop, f32, time 2") {
    const Oracle o = load_oracle("drop");
    turbolbm_m54::Single& s = rig57(o.d, par_of_drop(o), Store::f32);
    const sm::ParamTable tab = default_table();
    const std::uint64_t t = 2;
    const Bring b = bringup_at(s, o, tab, t);
    const Moments same = written_at(s, o, tab, t);
    const Moments prev = written_at(s, o, tab, t - 1);
    const std::size_t N = o.N();
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    (void)lat;
    const std::filesystem::path csv = out_dir() / "m5_7_bringup_diff.csv";
    std::ofstream out(csv);
    REQUIRE_MESSAGE(out.good(), "cannot write " << csv.string());
    out << "n,x,y,z,gas_links,drho_same,du_same,drho_prev,du_prev\n";
    double max_same = 0.0, max_prev = 0.0;
    std::size_t cells = 0, prev_nonzero = 0;
    const auto du_max = [&](const Bytes& a, const Bytes& c, std::size_t n) {
        double m = 0.0;
        for (std::size_t k = 0; k < 3; ++k) m = std::max(m, std::fabs(static_cast<double>(float_at(a, k * N + n)) - static_cast<double>(float_at(c, k * N + n))));
        return m;
    };
    for (std::size_t n = 0; n < N; ++n) {
        if (o.phase[n] != PI) continue;
        int gas = 0;
        for (int k = 1; k < 19; ++k) gas += o.phase[nb(o.d, n, k)] == PG ? 1 : 0;
        const auto c = coords_of(o.d, n);
        const double dr_same = std::fabs(static_cast<double>(float_at(b.m.rho, n)) - static_cast<double>(float_at(same.rho, n)));
        const double dr_prev = std::fabs(static_cast<double>(float_at(b.m.rho, n)) - static_cast<double>(float_at(prev.rho, n)));
        const double du_same = du_max(b.m.u, same.u, n), du_prev = du_max(b.m.u, prev.u, n);
        out << n << ',' << c[0] << ',' << c[1] << ',' << c[2] << ',' << gas << ',' << dr_same << ',' << du_same << ',' << dr_prev << ',' << du_prev << '\n';
        max_same = std::max({max_same, dr_same, du_same});
        max_prev = std::max({max_prev, dr_prev, du_prev});
        prev_nonzero += (dr_prev != 0.0 || du_prev != 0.0) ? 1u : 0u;
        ++cells;
    }
    out.close();
    REQUIRE(cells > 300);
    MESSAGE("FS-50 data: " << cells << " interface cells, max |bring-up - writing step of the same time| = " << max_same << ", max |bring-up - writing step of the previous time| = " << max_prev << ", " << prev_nonzero << " cells differ from the previous time; data " << csv.string());
    CHECK_MESSAGE(max_same == 0.0, "the bring-up differs from the writing step of the same time by up to " << max_same);
    CHECK_MESSAGE(prev_nonzero > cells / 2, "control: only " << prev_nonzero << " of " << cells << " interface cells differ from the previous time");
    CHECK(max_prev > 1e-6);
}
