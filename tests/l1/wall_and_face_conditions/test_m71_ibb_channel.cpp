#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

const double kNu = 0.1, kUmax = 0.02;

struct Run {
    double err = 0, force_x = 0, injected = 0;
    std::vector<double> y, u, ua;
    std::vector<float> pops;
    double fx_raw[2] = {0, 0};
};

Run channel(std::uint32_t n, double qb, double qt, bool interpolated, std::uint64_t steps, const char* lattice = "D2Q9", const char* kind = "SRT") {
    const std::uint32_t nx = 4, ny = n + 2;
    const double yb = 1.0 - qb, yt = n + qt, H = yt - yb, F = 8.0 * kNu * kUmax / (H * H);
    const std::uint32_t nz = std::string(lattice) == "D2Q9" ? 1 : 4;
    ol::Options o = opts({nx, ny, nz}, lattice, kNu);
    o.collision.kind = kind;
    ol::Simulation sim(o);
    sim.add_body_force({F, 0, 0});
    const ol::Body bot = sim.geometry_add(half_space({0, yb, 0}, {0, 1, 0}, interpolated), "wall", std::nullopt, true);
    const ol::Body top = sim.geometry_add(half_space({0, yt, 0}, {0, -1, 0}, interpolated), "wall", std::nullopt, true);
    sim.run(steps);
    Run r;
    const ol::Simulation::ForceValue fb = sim.forces(bot), ft = sim.forces(top);
    r.fx_raw[0] = fb.force[0];
    r.fx_raw[1] = ft.force[0];
    r.force_x = fb.force[0] + ft.force[0];
    r.injected = F * nx * n * nz;
    const Field u = read_field(sim, "u");
    double e2 = 0, a2 = 0;
    for (std::uint32_t j = 1; j <= n; ++j) {
        const double ua = F / (2.0 * kNu) * (j - yb) * (yt - j), un = u(0, 1, j, 0);
        r.y.push_back((j - yb) / H);
        r.u.push_back(un);
        r.ua.push_back(ua);
        e2 += (un - ua) * (un - ua);
        a2 += ua * ua;
    }
    r.err = std::sqrt(e2 / a2);
    const Raw raw = read_raw(sim, "f32");
    r.pops = raw.incoming;
    return r;
}

}

TEST_CASE("test 5: interpolated walls off the nodes in a force-driven channel") {
    const std::uint64_t steps = 40000;
    const Run i10 = channel(10, 0.3, 0.8, true, steps), s10 = channel(10, 0.3, 0.8, false, steps);
    const Run i20 = channel(20, 0.3, 0.8, true, steps), s20 = channel(20, 0.3, 0.8, false, steps);
    Csv prof(out() / "ibb_profiles.csv", "row,y_over_H,u,u_analytic");
    Csv summ(out() / "ibb_summary.csv", "row,n,profile_error,wall_force_x,injected_x");
    const struct { const char* name; const Run* r; std::uint32_t n; } rows[] = {{"interpolated_n10", &i10, 10}, {"staircase_n10", &s10, 10}, {"interpolated_n20", &i20, 20}, {"staircase_n20", &s20, 20}};
    for (const auto& row : rows) {
        for (std::size_t k = 0; k < row.r->y.size(); ++k) prof.row(row.name, row.r->y[k], row.r->u[k], row.r->ua[k]);
        summ.row(row.name, row.n, row.r->err, row.r->force_x, row.r->injected);
        MESSAGE(std::string(row.name) << ": profile error " << row.r->err << ", wall force " << row.r->force_x << " (bottom " << row.r->fx_raw[0] << ", top " << row.r->fx_raw[1] << "), injected " << row.r->injected);
    }
    CHECK(i10.err < s10.err);
    CHECK(i20.err < s20.err);
    const double ratio = i10.err / i20.err;
    MESSAGE("interpolated error ratio n 10 / 20: " << ratio);
    CHECK(ratio > 3.0);
    CHECK(ratio < 5.5);
    for (const Run* r : {&i10, &i20}) CHECK(std::abs(r->force_x - r->injected) / r->injected < 1e-4);

    const Run h1 = channel(10, 0.5, 0.5, true, 300), h0 = channel(10, 0.5, 0.5, false, 300);
    REQUIRE(h1.pops.size() == h0.pops.size());
    std::size_t diff = 0;
    for (std::size_t a = 0; a < h1.pops.size(); ++a) diff += bits(h1.pops[a]) != bits(h0.pops[a]) ? 1 : 0;
    CHECK(diff == 0u);
    CHECK(bits(h1.fx_raw[0]) == bits(h0.fx_raw[0]));
    CHECK(bits(h1.fx_raw[1]) == bits(h0.fx_raw[1]));
}

TEST_CASE("interpolated walls off the nodes in a force-driven channel on D3Q27, SRT and CUMULANT") {
    const std::uint64_t steps = 20000;
    Csv summ(out() / "ibb_q27_summary.csv", "collision,n,interpolated,profile_error,wall_force_x,injected_x");
    for (const char* kind : {"SRT", "CUMULANT"}) {
        INFO(std::string(kind));
        const Run i10 = channel(10, 0.3, 0.8, true, steps, "D3Q27", kind), s10 = channel(10, 0.3, 0.8, false, steps, "D3Q27", kind);
        const Run i20 = channel(20, 0.3, 0.8, true, steps, "D3Q27", kind), s20 = channel(20, 0.3, 0.8, false, steps, "D3Q27", kind);
        const struct { const Run* r; int n, i; } rows[] = {{&i10, 10, 1}, {&s10, 10, 0}, {&i20, 20, 1}, {&s20, 20, 0}};
        for (const auto& row : rows) summ.row(kind, row.n, row.i, row.r->err, row.r->force_x, row.r->injected);
        const double ratio = i10.err / i20.err;
        MESSAGE(std::string(kind) << ": profile error interpolated " << i10.err << " / " << i20.err << " (ratio " << ratio << "), staircase " << s10.err << " / " << s20.err << "; wall force / injected - 1: "
                                  << i10.force_x / i10.injected - 1.0 << " / " << i20.force_x / i20.injected - 1.0);
        CHECK(i10.err < s10.err);
        CHECK(i20.err < s20.err);
        CHECK(ratio > 3.0);
        CHECK(ratio < 5.5);
        for (const Run* r : {&i10, &i20}) CHECK(std::abs(r->force_x - r->injected) / r->injected < 1e-4);
        const Run h1 = channel(10, 0.5, 0.5, true, 300, "D3Q27", kind), h0 = channel(10, 0.5, 0.5, false, 300, "D3Q27", kind);
        REQUIRE(h1.pops.size() == h0.pops.size());
        std::size_t diff = 0;
        for (std::size_t a = 0; a < h1.pops.size(); ++a) diff += bits(h1.pops[a]) != bits(h0.pops[a]) ? 1 : 0;
        CHECK(diff == 0u);
        CHECK(bits(h1.fx_raw[0]) == bits(h0.fx_raw[0]));
    }
}
