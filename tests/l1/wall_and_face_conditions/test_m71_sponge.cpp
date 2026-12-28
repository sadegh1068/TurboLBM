#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

ol::Simulation pulse(std::optional<double> chi) {
    ol::Options o = opts({100, 100, 1}, "D2Q9", 0.005);
    if (chi) {
        ol::Sponge sp;
        sp.faces = {"x-", "x+", "y-", "y+"};
        sp.thickness = 10;
        sp.strength = *chi;
        o.sponge = sp;
    }
    ol::Simulation sim(o);
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, cond("Wall"));
    sim.init("rho", "1 + 0.001*exp(-((x-49.5)*(x-49.5) + (y-49.5)*(y-49.5))/32)");
    return sim;
}

double norm(ol::Simulation& sim) {
    const Field rho = read_field(sim, "rho");
    double s = 0;
    for (std::uint32_t j = 11; j <= 88; ++j)
        for (std::uint32_t i = 11; i <= 88; ++i) s += (rho(0, i, j, 0) - 1.0) * (rho(0, i, j, 0) - 1.0);
    return std::sqrt(s / (78.0 * 78.0));
}

}

TEST_CASE("test 4: sponge layer smoke check, acoustic pulse in a closed box") {
    ol::Simulation with = pulse(1.0), without = pulse(std::nullopt);
    Csv ser(out() / "sponge_series.csv", "t,l2_with_layers,l2_without_layers");
    double nw = 0, n0 = 0;
    for (int t = 0; t <= 400; t += 10) {
        if (t > 0) {
            with.run(10);
            without.run(10);
        }
        nw = norm(with);
        n0 = norm(without);
        ser.row(t, nw, n0);
    }
    MESSAGE("L2 of rho - 1 outside the layers at t = 400: with layers " << nw << ", without " << n0 << ", ratio " << nw / n0);
    CHECK(std::isfinite(nw));
    CHECK(nw < 0.01 * n0);

    ol::Simulation z = pulse(0.0), plain = pulse(std::nullopt);
    z.run(100);
    plain.run(100);
    const Raw a = read_raw(z, "f32"), b = read_raw(plain, "f32");
    REQUIRE(a.incoming.size() == b.incoming.size());
    std::size_t diff = 0;
    for (std::size_t i = 0; i < a.incoming.size(); ++i) diff += bits(a.incoming[i]) != bits(b.incoming[i]) ? 1 : 0;
    CHECK(diff == 0u);
}
