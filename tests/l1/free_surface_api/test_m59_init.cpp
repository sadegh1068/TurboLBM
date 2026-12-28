#include "m59_rig.hpp"

using namespace turbolbm_m59;

namespace {

World box8() {
    World w;
    w.shape = {8, 8, 8};
    w.all_periodic = true;
    w.gravity = false;
    w.sigma = 0.0;
    w.declare_fill = false;
    return w;
}

double sum_over_phase(ol::Simulation& s, const std::vector<std::byte>& field, std::uint8_t code) {
    const auto f = floats(field);
    const auto p = phase_of(s);
    long double m = 0.0L;
    for (std::size_t n = 0; n < p.size(); ++n)
        if (p[n] == code) m += f[n];
    return static_cast<double>(m);
}

std::string joined(const std::vector<std::string>& v) {
    std::string t;
    for (const auto& x : v) t += x + "\n";
    return t;
}

}

TEST_CASE("H6 fill(Sphere) equals the plane-per-cell inverse PLIC of the reference") {
    World w;
    ol::Simulation s = make(w);
    const auto fill = floats(s.field_host("fill_level").bytes);
    const auto phase = phase_of(s);
    std::size_t checked = 0, worst_at = 0;
    double worst = 0.0, rule_sum = 0.0;
    for (std::uint32_t k = 1; k + 1 < w.shape[2]; ++k)
        for (std::uint32_t j = 0; j < w.shape[1]; ++j)
            for (std::uint32_t i = 0; i < w.shape[0]; ++i) {
                double v = sphere_phi(w.centre, w.radius, i, j, k);
                if (v >= 1.0 - 1e-6) v = 1.0;
                if (v <= 1e-6) v = 0.0;
                const std::size_t n = lin(w.shape, i, j, k);
                rule_sum += v;
                const double d = std::fabs(static_cast<double>(fill[n]) - v);
                if (d > worst) worst = d, worst_at = n;
                ++checked;
            }
    CHECK(checked == static_cast<std::size_t>(w.shape[0]) * w.shape[1] * (w.shape[2] - 2));
    CHECK_MESSAGE(worst <= 1e-6, "largest difference to the chapter's fill " << worst << " at cell " << worst_at << " (bound 1e-6, provisional)");
    double vol = 0.0;
    for (float f : floats(s.field_host("fill_level").bytes)) vol += f;
    const double exact = (4.0 / 3.0) * 3.14159265358979323846 * 3.5 * 3.5 * 3.5;
    CHECK_MESSAGE(std::fabs(vol - rule_sum) <= 1e-4, "sum of phi " << vol << " vs the rule's own sum " << rule_sum);
    CHECK_MESSAGE(vol > exact, "the rule over-fills a convex body: " << vol << " vs " << exact);
    CHECK_MESSAGE(std::fabs(vol - exact) <= 0.025 * exact, "within 2.5 % of the sphere volume: " << vol);
    CHECK(popcount_cells(phase, 1) > 0);
}

TEST_CASE("H6 fill(Box) is the exact overlap of the box with the cell") {
    World w;
    w.declare_fill = false;
    ol::Simulation s = make(w);
    fill_shape(s, turbolbm_api::box({2.5, 2.5, 1.5}, {10.5, 8.5, 4.5}));
    long double vol = 0.0L;
    const auto f = floats(s.field_host("fill_level").bytes);
    for (float x : f) vol += x;
    CHECK_MESSAGE(std::fabs(static_cast<double>(vol) - 144.0) < 1e-9, "sum of phi = " << static_cast<double>(vol));
    CHECK(f[lin(w.shape, 5, 5, 3)] == 1.0f);
    CHECK(f[lin(w.shape, 13, 5, 3)] == 0.0f);
    for (float x : f) CHECK((x == 0.0f || x == 1.0f));
    World q;
    q.declare_fill = false;
    ol::Simulation sq = make(q);
    const std::array<double, 3> lo{2.25, 2.5, 1.75}, hi{10.5, 8.75, 4.25};
    fill_shape(sq, turbolbm_api::box(lo, hi));
    const auto g = floats(sq.field_host("fill_level").bytes);
    double worst = 0.0, sum = 0.0;
    for (std::uint32_t k = 0; k < q.shape[2]; ++k)
        for (std::uint32_t j = 0; j < q.shape[1]; ++j)
            for (std::uint32_t i = 0; i < q.shape[0]; ++i) {
                const std::array<std::uint32_t, 3> c{i, j, k};
                double v = 1.0;
                for (int a = 0; a < 3; ++a) v *= std::fmin(std::fmax(std::fmin(hi[a], c[a] + 0.5) - std::fmax(lo[a], c[a] - 0.5), 0.0), 1.0);
                worst = std::fmax(worst, std::fabs(static_cast<double>(g[lin(q.shape, i, j, k)]) - v));
                sum += g[lin(q.shape, i, j, k)];
            }
    CHECK_MESSAGE(worst <= 1e-12, "largest difference to the product formula " << worst);
    CHECK(std::fabs(sum - 8.25 * 6.25 * 2.5) <= 1e-9);
}

TEST_CASE("H6 init(\"fill_level\", expression): S1 snapping and the clamp warning") {
    World w;
    w.declare_fill = false;
    ol::Simulation s = make(w);
    s.init("fill_level", "(x==4)*(y==4)*(z==4)*(1-1e-7) + (x==5)*(y==4)*(z==4)*5e-7 + (x==6)*(y==4)*(z==4)*0.3 + (x==7)*(y==4)*(z==4)*1.5 - (x==8)*(y==4)*(z==4)*0.2");
    const auto f = floats(s.field_host("fill_level").bytes);
    CHECK(f[lin(w.shape, 4, 4, 4)] == 1.0f);
    CHECK(f[lin(w.shape, 5, 4, 4)] == 0.0f);
    CHECK(std::fabs(f[lin(w.shape, 6, 4, 4)] - 0.3f) < 1e-7f);
    CHECK(f[lin(w.shape, 7, 4, 4)] == 1.0f);
    CHECK(f[lin(w.shape, 8, 4, 4)] == 0.0f);
    const std::string warn = joined(s.warnings());
    CHECK_MESSAGE(has(warn, "clamp"), "the warning for values outside [0, 1] says so (S1): " << warn);
    CHECK_MESSAGE(has(warn, "2"), "and counts the two clamped cells: " << warn);
}

TEST_CASE("H6 S2 demote: the invariant holds after setup, demoted cells are I with phi 1") {
    World w;
    w.declare_fill = false;
    ol::Simulation s = make(w);
    s.init("fill_level", "(z>=1)*(z<=4)");
    const auto phase = phase_of(s);
    const auto fill = floats(s.field_host("fill_level").bytes);
    std::string bad;
    CHECK_MESSAGE(inv1_holds(phase, w.shape, &bad), "INV-1 after setup, first offender " << bad);
    std::uint64_t demoted = 0;
    for (std::uint32_t k = 1; k + 1 < w.shape[2]; ++k)
        for (std::uint32_t j = 0; j < w.shape[1]; ++j)
            for (std::uint32_t i = 0; i < w.shape[0]; ++i) {
                const std::size_t n = lin(w.shape, i, j, k);
                if (k == 4) {
                    CHECK_MESSAGE(phase[n] == 2, "top layer cell (" << i << ", " << j << ", " << k << ") is I");
                    CHECK(fill[n] == 1.0f);
                    demoted += phase[n] == 2;
                } else if (k >= 1 && k <= 3) {
                    CHECK_MESSAGE(phase[n] == 1, "cell (" << i << ", " << j << ", " << k << ") is F");
                } else {
                    CHECK(phase[n] == 3);
                }
            }
    const Mass m = mass_of(s);
    CHECK(m.n_i == demoted);
    CHECK(m.n_i == static_cast<std::uint64_t>(w.shape[0]) * w.shape[1]);
    CHECK_MESSAGE(std::fabs(m.mass - 4.0 * w.shape[0] * w.shape[1]) < 1e-3, "demote does not change the liquid volume: M_tot = " << m.mass);
}

struct ThinCase {
    const char* name;
    const char* expr;
    int warning_count;
    const char* box;
    double fluid[3];
    double parked2;
};

TEST_CASE("H6 thin structures through the front end (demote)") {
    const ThinCase cases[] = {
        {"film h = 1", "(z==3)", 64, "(0, 0, 3) to (7, 7, 3)", {64, 0, 0}, 64.0},
        {"film h = 2", "(z>=3)*(z<=4)", 128, "(0, 0, 3) to (7, 7, 4)", {128, 0, 0}, 128.0},
        {"film h = 3", "(z>=3)*(z<=5)", 0, "", {192, 192, 192}, 0.0},
        {"interface cell phi = 0.5", "0.5*(x==3)*(y==3)*(z==3)", 1, "(3, 3, 3) to (3, 3, 3)", {0.5, 0, 0}, 0.5},
        {"fluid cell", "(x==3)*(y==3)*(z==3)", 1, "(3, 3, 3) to (3, 3, 3)", {1, 0, 0}, 1.0},
    };
    for (const ThinCase& c : cases) {
        CAPTURE(c.name);
        World w = box8();
        ol::Simulation s = make(w);
        s.init("fill_level", c.expr);
        const Mass m0 = mass_of(s);
        const std::string warn = joined(s.warnings());
        if (c.warning_count > 0) {
            CHECK_MESSAGE(has(warn, std::to_string(c.warning_count) + " interface cell"), c.name << ": warning count " << c.warning_count << ": " << warn);
            CHECK_MESSAGE(has(warn, c.box), c.name << ": bounding box " << c.box << ": " << warn);
        } else {
            CHECK_MESSAGE(!has(warn, "no fluid neighbour"), c.name << ": no warning: " << warn);
        }
        CHECK_MESSAGE(std::fabs(m0.fluid_mass - c.fluid[0]) <= 1e-4, c.name << " time 0: " << m0.fluid_mass);
        s.run(1);
        const Mass m1 = mass_of(s);
        CHECK_MESSAGE(std::fabs(m1.fluid_mass - c.fluid[1]) <= 1e-4, c.name << " time 1: " << m1.fluid_mass);
        s.run(1);
        const Mass m2 = mass_of(s);
        CHECK_MESSAGE(std::fabs(m2.fluid_mass - c.fluid[2]) <= 1e-4, c.name << " time 2: " << m2.fluid_mass);
        CHECK_MESSAGE(std::fabs(sum_over_phase(s, s.field_host("mass").bytes, 3) - c.parked2) <= 1e-4, c.name << " parked mass at time 2");
        CHECK_MESSAGE(((std::fabs(m1.mass - m0.mass) <= 1e-4 && std::fabs(m2.mass - m0.mass) <= 1e-4)), c.name << ": M_tot unchanged");
    }
}

TEST_CASE("H6 no init_repair key in version 1") {
    World w;
    ol::Simulation s = make(w);
    const auto t = catch_error([&] { s.set_parameter("init_repair", {1.0}); });
    CHECK(t.thrown);
    CHECK_MESSAGE(has(t.message, "init_repair"), t.message);
}

TEST_CASE("H6 S5: sigma outside [0, 1/6) is refused") {
    for (double bad : {1.0 / 6.0, 0.2, -0.01}) {
        World w;
        w.sigma = 0.0;
        ol::Simulation s = make(w);
        const auto t = catch_error([&] {
            s.set_parameter("sigma", {bad});
            s.run(1);
        });
        CHECK_MESSAGE(t.thrown, "sigma = " << bad);
        CHECK_MESSAGE(((has(t.message, "sigma") && (has(t.message, "FS-45") || has(t.message, "range")))), t.message);
    }
    World w;
    w.sigma = 0.16666;
    ol::Simulation ok = make(w);
    CHECK_NOTHROW(ok.run(1));
}

TEST_CASE("H6 S5: gas next to a prescribed-equilibrium cell is refused at setup") {
    auto build = [](const char* fill_expr) {
        World w;
        w.declare_fill = false;
        w.declare_faces = false;
        ol::Simulation s = make(w);
        for (const char* f : {"y-", "y+"}) s.boundary(f, turbolbm_api::fc_periodic());
        for (const char* f : {"z-", "z+", "x+"}) s.boundary(f, turbolbm_api::fc_wall());
        s.boundary("x-", turbolbm_api::fc_vel("EquilibriumBoundary", {0.0, 0.0, 0.0}));
        s.init("fill_level", fill_expr);
        return s;
    };
    {
        ol::Simulation s = build("(x<=4)");
        const auto t = catch_error([&] { s.finalize(); });
        CHECK_MESSAGE(!t.thrown, "control: " << t.message);
    }
    {
        ol::Simulation s = build("(x>=6)");
        const auto t = catch_error([&] { s.finalize(); });
        CHECK(t.thrown);
        CHECK_MESSAGE(((has(t.message, "FS-52") || has(t.message, "INV-5"))), t.message);
        CHECK_MESSAGE(has(t.message, "("), "the message names the first offending cell as (x, y, z): " << t.message);
    }
}

TEST_CASE("H6 fill after finalisation is refused") {
    World w;
    ol::Simulation s = make(w);
    s.run(2);
    const Snap before = snap(s);
    const auto t = catch_error([&] { fill_shape(s, sphere({5.0, 5.0, 5.0}, 2.0)); });
    CHECK(t.thrown);
    CHECK_MESSAGE(((has(t.message, "IO-1") || has(t.message, "FS-4"))), t.message);
    CHECK(same(before, snap(s)));
}

TEST_CASE("H6 parameters of the module by name and their ranges") {
    World w;
    ol::Simulation s = make(w);
    s.run(1);
    CHECK_NOTHROW(s.set_parameter("mark_epsilon", {0.05}));
    CHECK_NOTHROW(s.set_parameter("velocity_clamp", {1.0}));
    CHECK_NOTHROW(s.set_parameter("sigma", {0.02}));
    const auto t1 = catch_error([&] { s.set_parameter("mark_epsilon", {0.2}); });
    CHECK(t1.thrown);
    CHECK_MESSAGE(has(t1.message, "mark_epsilon"), t1.message);
    const auto t2 = catch_error([&] { s.set_parameter("velocity_clamp", {0.001}); });
    CHECK(t2.thrown);
    CHECK_MESSAGE(has(t2.message, "velocity_clamp"), t2.message);
}

TEST_CASE("H6 curvature reader and field") {
    World w;
    w.curvature = true;
    w.gravity = false;
    ol::Simulation s = make(w);
    const Mass m = mass_of(s);
    const Curv c = curv_of(s, 0.0);
    CHECK(c.count > 0);
    CHECK(c.count <= m.n_i);
    CHECK_MESSAGE(c.abs_dev >= 0.0, "abs_dev " << c.abs_dev);
    CHECK_MESSAGE(c.sum < 0.0, "kappa = -1/R on a drop (FS-28): the sum over the interface cells is negative: " << c.sum);
    CHECK_MESSAGE(std::fabs(c.sum / static_cast<double>(c.count) + 1.0 / 3.5) <= 0.3 / 3.5, "the mean is within 30 % of -1/R (provisional: R = 3.5 is coarse): " << c.sum / static_cast<double>(c.count));
    const auto kappa = floats(s.field_host("curvature").bytes);
    long double ssum = 0.0L;
    for (float k : kappa) ssum += k;
    CHECK_MESSAGE(std::fabs(static_cast<double>(ssum) - c.sum) <= 1e-3 * c.count, "the field sums to the reader: " << static_cast<double>(ssum) << " vs " << c.sum);
    World n;
    n.gravity = false;
    ol::Simulation plain = make(n);
    const auto t = catch_error([&] { (void)plain.field_host("curvature"); });
    CHECK(t.thrown);
    CHECK_MESSAGE(((has(t.message, "free_surface.curvature") || has(t.message, "curvature"))), t.message);
}
