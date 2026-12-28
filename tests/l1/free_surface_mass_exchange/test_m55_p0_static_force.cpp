#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "m55_rig.hpp"

using namespace turbolbm_m55;

namespace {

const std::array<double, 3> kBody{1e-3, -2e-3, 3e-3};

std::vector<float> static_field(const Oracle& o) {
    const std::size_t N = o.N();
    std::vector<float> f(3 * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const auto c = coords_of(o.d, n);
        const double x = c[0], y = c[1], z = c[2];
        f[n] = static_cast<float>(0.01 * std::sin(0.4 * x + 0.3 * y + 0.2));
        f[N + n] = static_cast<float>(0.01 * std::cos(0.5 * y + 0.35 * z));
        f[2 * N + n] = static_cast<float>(-0.01 * std::sin(0.3 * x + 0.6 * z + 1.0));
    }
    return f;
}

Par par_static(bool with_module) {
    Par p;
    p.force = kBody;
    p.static_force = with_module;
    return p;
}

}

TEST_CASE("static per-cell force: the reconstructed populations use F_body + F_static(x) at the own cell; negative control: the uniform force alone differs by far more than the bound") {
    const Oracle o = load_oracle("clamp");
    turbolbm_m54::Single& s = rig(o.d, par_static(true));
    const std::vector<float> fs = static_field(o);
    s.drv.write_field("force_static", turbolbm_m54::bytes_of_f32(fs));
    start_from(s, o);
    const Views v = read_views(s.drv);
    run_pass(s.drv, "p0");
    const std::vector<float> in = s.drv.incoming("f");
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const std::size_t N = o.N();
    const double clamp = Par{}.clamp;
    double err = 0.0, sep = 0.0;
    std::size_t checked = 0;
    for (std::size_t n = 0; n < N; ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) {
                    const std::size_t slot = static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * N + n;
                    const std::array<double, 3> F{kBody[0] + fs[n], kBody[1] + fs[N + n], kBody[2] + fs[2 * N + n]};
                    const double want = host_recon(o, v, n, k, 0.0, F, clamp, 0.0);
                    const double uniform_only = host_recon(o, v, n, k, 0.0, kBody, clamp, 0.0);
                    err = std::max(err, std::fabs(static_cast<double>(in[slot]) - want));
                    sep = std::max(sep, std::fabs(want - uniform_only));
                    ++checked;
                }
    REQUIRE(checked > 300);
    MESSAGE("FS-27 static force: max |device - host(F_body + F_static)| = " << err << ", separation from host(F_body) = " << sep);
    record_measure("static_host", "err", err);
    record_measure("static_host", "control", sep);
    CHECK_MESSAGE(sep > 100.0 * kBoundStatic, "negative control: the static field does not move the reconstruction enough to be seen (" << sep << ")");
    CHECK_MESSAGE(err <= kBoundStatic, "reconstructed populations against the host formula with F(x) = F_body + F_static(x): " << err);
}

TEST_CASE("an allocated static force field of zeros gives P0 bit for bit the result without the module (\"zero otherwise\")") {
    const Oracle o = load_oracle("clamp");
    const std::size_t N = o.N();
    std::size_t probe = N;
    for (std::size_t n = 0; n < N && probe == N; ++n)
        if (o.phase[n] == PI)
            for (int k = 1; k < 19; ++k)
                if (o.phase[nb(o.d, n, k)] == PG) {
                    probe = n;
                    break;
                }
    REQUIRE(probe < N);
    const auto after_p0 = [&](bool with_module, bool control = false) {
        turbolbm_m54::Single& s = rig(o.d, par_static(with_module));
        if (with_module) {
            std::vector<float> zeros(3 * N, 0.0f);
            if (control) zeros[probe] = 1.0e-3f;
            s.drv.write_field("force_static", turbolbm_m54::bytes_of_f32(zeros));
        }
        start_from(s, o);
        run_pass(s.drv, "p0");
        return std::make_pair(s.drv.incoming("f"), turbolbm_m54::f32_of_bytes(s.drv.read_field("mass")));
    };
    const auto a = after_p0(false);
    const auto b = after_p0(true);
    REQUIRE(a.first.size() == b.first.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < a.first.size(); ++i) differ += std::memcmp(&a.first[i], &b.first[i], 4) != 0 ? 1u : 0u;
    for (std::size_t i = 0; i < a.second.size(); ++i) differ += std::memcmp(&a.second[i], &b.second[i], 4) != 0 ? 1u : 0u;
    CHECK_MESSAGE(differ == 0u, differ << " values of the incoming view or the mass differ between a zero static field and no static field");
    const auto c = after_p0(true, true);
    std::size_t differ_c = 0;
    for (std::size_t i = 0; i < a.first.size(); ++i) differ_c += std::memcmp(&a.first[i], &c.first[i], 4) != 0 ? 1u : 0u;
    for (std::size_t i = 0; i < a.second.size(); ++i) differ_c += std::memcmp(&a.second[i], &c.second[i], 4) != 0 ? 1u : 0u;
    CHECK_MESSAGE(differ_c > 0u, "control: a static force of 1e-3 at one interface cell with a gas link changes no value");
}
