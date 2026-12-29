#include <ostream>

#include <doctest/doctest.h>

#include "sgw_1_rig.hpp"

using namespace turbolbm_sgw1;

namespace {

ol::ShapeSpec ball() {
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args = {{"center", {8.0, 8.0, 8.0}}, {"radius", {3.0}}};
    s.interpolated = true;
    s.wall_function = 5.0;
    return s;
}

Outcome with(const std::function<void(ol::Simulation&)>& declare) {
    ol::Options o = options({16, 16, 16}, "D3Q19", "HRR");
    return build(o, [&](ol::Simulation& s) {
        s.add_subgrid("wale", 0.325);
        declare(s);
    });
}

}

TEST_CASE("wall function (C++): the limit of sigma holds when the parameter is set before the wall is added") {
    for (const double sigma : {0.8, 0.95}) {
        const Outcome r = with([&](ol::Simulation& s) {
            s.set_parameter("reg_sigma", {sigma});
            s.geometry_add(ball(), "wall");
        });
        if (sigma > 0.9) check_refused(r, "BND-21", "reg_sigma 0.95");
        else check_accepted(r, "reg_sigma 0.8");
    }
}

TEST_CASE("wall function (C++): only a stationary interpolated wall can have one") {
    check_accepted(with([](ol::Simulation& s) { s.geometry_add(ball(), "wall"); }), "a stationary interpolated wall");
    check_refused(with([](ol::Simulation& s) {
                      ol::ShapeSpec b = ball();
                      b.interpolated = false;
                      s.geometry_add(b, "wall");
                  }),
                  "BND-21", "a wall that is not interpolated");
    check_refused(with([](ol::Simulation& s) { s.geometry_add(ball(), "moving_wall", std::array<double, 3>{0.01, 0.0, 0.0}); }), "BND-", "a wall with a velocity");
    check_refused(with([](ol::Simulation& s) {
                      ol::Motion m;
                      m.times = {0.0, 100.0};
                      m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
                      s.geometry_add_moving(ball(), m);
                  }),
                  "REG-13", "a moving body");
}
