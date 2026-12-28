#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

Box vortex_box(std::uint32_t nx) {
    Box b;
    b.shape = {nx, 150, 2};
    b.viscosity = 0.015;
    b.faces = {{"x-", cond("EquilibriumBoundary", {0.1, 0.0, 0.0}, 1.0)}, {"x+", open_face(0.25, 150.0)}};
    b.rho = "exp(-(0.5*0.1)**2/(2/3)*exp(-((x-75)**2+(y-75)**2)/25))";
    b.u = "0.1 - 0.5*0.1*(y-75)/5*exp(-((x-75)**2+(y-75)**2)/50), 0.5*0.1*(x-75)/5*exp(-((x-75)**2+(y-75)**2)/50), 0";
    return b;
}

std::vector<float> slice_ux(const Field& u) {
    std::vector<float> s(150u * 150u);
    for (std::uint32_t j = 0; j < 150; ++j)
        for (std::uint32_t i = 0; i < 150; ++i) s[j * 150u + i] = u(0, i, j, 0);
    return s;
}

}

TEST_CASE("OPEN vortex leaving through the face: the error against the 3 times longer box is bounded (max 0.30 u0, 0.03 u0 at t = 1100)") {
    ol::Simulation sim = make(vortex_box(150));
    ol::Simulation ref = make(vortex_box(450));
    const fs::path dir = out_dir("open_vortex");
    Csv csv(dir / "error.csv", "t,e");
    std::vector<NpzArray> arrays;
    double e_max = 0.0, e_end = 0.0;
    bool finite = true;
    for (int t = 0; t <= 1100; t += 25) {
        if (t > 0) {
            sim.run(25);
            ref.run(25);
        }
        const Field u = read_field(sim, "u"), ur = read_field(ref, "u");
        double e = 0.0;
        for (std::uint32_t j = 0; j < 150; ++j)
            for (std::uint32_t i = 0; i <= 148; ++i) {
                const double du = static_cast<double>(u(0, i, j, 0)) - ur(0, i, j, 0), dv = static_cast<double>(u(1, i, j, 0)) - ur(1, i, j, 0);
                if (!std::isfinite(du) || !std::isfinite(dv)) finite = false;
                e = std::max(e, std::sqrt(du * du + dv * dv) / 0.1);
            }
        csv.row(t, e);
        e_max = std::max(e_max, e);
        e_end = e;
        if (t == 600 || t == 800) {
            const std::string tag = "t" + std::to_string(t);
            arrays.push_back({"ux_" + tag, {150, 150}, slice_ux(u), {}});
            arrays.push_back({"ux_ref_" + tag, {150, 150}, slice_ux(ur), {}});
        }
    }
    write_npz(dir / "fields.npz", arrays);
    MESSAGE("max e = " << e_max << ", e(1100) = " << e_end);
    CHECK(finite);
    CHECK_MESSAGE(e_max <= 0.30, "max error " << e_max << " u0");
    CHECK_MESSAGE(e_end <= 0.03, "error at t = 1100: " << e_end << " u0");
}

TEST_SUITE_END();
