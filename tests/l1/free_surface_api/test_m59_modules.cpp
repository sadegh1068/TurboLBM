#include "m59_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m59;

namespace {

using turbolbm::test::count_of;

}

TEST_CASE("H1 force.uniform: zero force added by the front end equals an explicit zero force") {
    World none;
    none.gravity = false;
    World zero = none;
    zero.gravity = true;
    zero.force = {0.0, 0.0, 0.0};
    World grav;

    ol::Simulation a = make(none), b = make(zero), c = make(grav);
    const std::string da = a.describe(), db = b.describe(), dc = c.describe();
    CHECK_MESSAGE(has(da, "force.uniform"), "no force given: the front end must add force.uniform");
    CHECK(has(db, "force.uniform"));
    CHECK(has(dc, "force.uniform"));
    CHECK_MESSAGE(count_of(da, "force.uniform") == count_of(dc, "force.uniform"), "the module is added once whether the user gives a force or not");
    CHECK(count_of(db, "force.uniform") == count_of(dc, "force.uniform"));

    a.run(20);
    b.run(20);
    c.run(20);
    const Snap sa = snap(a), sb = snap(b), sc = snap(c);
    CHECK_MESSAGE(same(sa, sb), "zero force added by the front end is bit-identical to an explicit zero force (fill_level, mass, excess_mass after 20 steps)");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.field_host("u").bytes, b.field_host("u").bytes), "u bit-identical");
    CHECK_MESSAGE(turbolbm_api::same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes), "rho bit-identical");
    CHECK_MESSAGE(!same(sa, sc), "negative control: a body force of 1e-4 changes the state");
    World twice = grav;
    ol::Simulation d = make(twice);
    d.add_body_force({0.0, 0.0, -1.0e-4});
    CHECK(count_of(d.describe(), "force.uniform") == count_of(dc, "force.uniform"));
}

TEST_CASE("H1 the added force is zero: a resting block of liquid stays at rest") {
    World w;
    w.gravity = false;
    w.sigma = 0.0;
    w.centre = {7.5, 5.5, 3.0};
    w.radius = 2.0;
    ol::Simulation s = make(w);
    s.run(10);
    const std::vector<float> u = floats(s.field_host("u").bytes);
    double umax = 0.0;
    for (float v : u) umax = std::fmax(umax, std::fabs(v));
    CHECK_MESSAGE(umax < 1e-3, "a surface-tension-free drop with no force and u = 0 develops only the interface noise of the reconstruction (provisional bound 1e-3), umax = " << umax);
}

TEST_CASE("H9 free surface with reflect = implicit is refused") {
    World w;
    ol::Options o = options_of(w);
    o.wall_mode = "implicit";
    ol::Simulation s(std::move(o));
    declare(s, w);
    const auto t = catch_error([&] { s.finalize(); });
    CHECK(t.thrown);
    CHECK_MESSAGE(has(t.message, "FS-37"), "the message names FS-37: " << t.message);
    ol::Simulation ok = make(w);
    CHECK_NOTHROW(ok.finalize());
}

TEST_CASE("H9 free surface with a moving body is refused") {
    World w;
    w.declare_fill = false;
    ol::Simulation s = make(w);
    ol::Motion m;
    m.times = {0.0, 100.0};
    m.position = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}};
    ol::ShapeSpec ball = turbolbm_api::sphere({4.0, 5.5, 6.0}, 1.5);
    const auto t = catch_error([&] {
        s.geometry_add_moving(ball, m);
        s.finalize();
    });
    CHECK(t.thrown);
    CHECK_MESSAGE(((has(t.message, "FS-51") || has(t.message, "ARCH-28"))), "the message names FS-51 or the ARCH-28 conflict: " << t.message);
    CHECK_MESSAGE(((has(t.message, "free_surface") || has(t.message, "moving"))), t.message);
}

TEST_CASE("H9 free surface with a moving wall (face or body) is refused") {
    {
        World w;
        w.declare_faces = false;
        ol::Simulation s = make(w);
        for (const char* f : {"x-", "x+", "y-", "y+"}) s.boundary(f, turbolbm_api::fc_periodic());
        s.boundary("z-", turbolbm_api::fc_wall());
        s.boundary("z+", turbolbm_api::fc_vel("MovingWall", {0.02, 0.0, 0.0}));
        const auto t = catch_error([&] { s.finalize(); });
        CHECK(t.thrown);
        CHECK_MESSAGE(((has(t.message, "FS-51") || has(t.message, "moving_wall"))), t.message);
    }
    {
        World w;
        ol::Simulation s = make(w);
        s.geometry_add(turbolbm_api::box({1, 1, 1}, {2, 2, 2}), "moving_wall", std::array<double, 3>{0.01, 0.0, 0.0});
        const auto t = catch_error([&] { s.finalize(); });
        CHECK(t.thrown);
        CHECK_MESSAGE(((has(t.message, "FS-51") || has(t.message, "moving_wall"))), t.message);
    }
}

TEST_CASE("H9 free surface with the pressure outlet is refused") {
    World w;
    w.declare_faces = false;
    ol::Simulation s = make(w);
    for (const char* f : {"y-", "y+"}) s.boundary(f, turbolbm_api::fc_periodic());
    for (const char* f : {"z-", "z+"}) s.boundary(f, turbolbm_api::fc_wall());
    s.boundary("x-", turbolbm_api::fc_wall());
    s.boundary("x+", turbolbm_api::fc_pressure(1.0));
    const auto t = catch_error([&] { s.finalize(); });
    CHECK(t.thrown);
    CHECK_MESSAGE(((has(t.message, "FS-51") || has(t.message, "CORE-31"))), t.message);
}

TEST_CASE("H9 lattice and streaming refusals; D3Q15 and D3Q27 accepted") {
    {
        World w;
        w.shape = {16, 12, 1};
        w.lattice = "D2Q9";
        w.declare_fill = false;
        w.declare_faces = false;
        ol::Simulation s(options_of(w));
        const auto t = catch_error([&] { s.finalize(); });
        CHECK(t.thrown);
        CHECK_MESSAGE(((has(t.message, "FS-1") || has(t.message, "d3q"))), "the message names FS-1 or the required lattice set: " << t.message);
    }
    {
        World w;
        ol::Options o = options_of(w);
        o.streaming = "two_array";
        ol::Simulation s(std::move(o));
        declare(s, w);
        const auto t = catch_error([&] { s.finalize(); });
        CHECK(t.thrown);
        CHECK_MESSAGE(has(t.message, "streaming.inplace"), t.message);
    }
    for (const char* lat : {"D3Q15", "D3Q27"}) {
        World w;
        w.lattice = lat;
        ol::Simulation s = make(w);
        CHECK_NOTHROW(s.run(2));
        CHECK_MESSAGE(mass_of(s).n_i > 0, lat);
    }
}
