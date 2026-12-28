#include <ostream>

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/model.hpp"
#include "model/program/pf_checks.hpp"
#include "sim/geometry/consistency.hpp"
#include "sim/geometry/faces.hpp"

namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;

namespace {

geo::Grid grid2d(std::uint32_t nx, std::uint32_t ny) {
    geo::Grid g;
    g.shape = {nx, ny, 1};
    g.dim = 2;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    g.kind.assign(n, 0);
    g.user.assign(n, 0);
    g.outflow.assign(n, 0);
    g.rho.assign(n, 1.0f);
    g.u.assign(2 * n, 0.0f);
    return g;
}

geo::FaceSpec face(geo::Face f, geo::Condition c, std::uint32_t order) {
    geo::FaceSpec s;
    s.face = f;
    s.cond = c;
    s.order = order;
    return s;
}

std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.what();
    }
    return "";
}

md::ModelConfig pf_config() {
    md::ModelConfig c;
    c.modules = {"phasefield.d2q9", "streaming.inplace", "boundary.wall", "output.fields"};
    return c;
}

}

TEST_CASE("outflow face in the geometry: kind fluid with the outflow mark on the face layer; every edge goes to the other face, declared before or after") {
    const std::uint32_t nx = 8, ny = 6;
    for (const bool outflow_last : {false, true}) {
        geo::Grid g = grid2d(nx, ny);
        std::vector<geo::FaceSpec> specs;
        std::uint32_t o = 0;
        if (!outflow_last) specs.push_back(face(geo::Face::xp, geo::Condition::outflow, o++));
        specs.push_back(face(geo::Face::xm, geo::Condition::equilibrium, o++));
        specs.push_back(face(geo::Face::ym, geo::Condition::wall, o++));
        specs.push_back(face(geo::Face::yp, geo::Condition::equilibrium, o++));
        if (outflow_last) specs.push_back(face(geo::Face::xp, geo::Condition::outflow, o++));
        geo::apply_faces(g, specs);
        INFO("outflow declared " << (outflow_last ? "last" : "first"));
        for (std::uint32_t j = 1; j + 1 < ny; ++j) {
            const std::size_t c = (nx - 1) + static_cast<std::size_t>(nx) * j;
            CHECK(g.kind[c] == 0);
            CHECK(g.outflow[c] == 1);
        }
        const std::size_t lo = nx - 1, hi = (nx - 1) + static_cast<std::size_t>(nx) * (ny - 1);
        CHECK(g.kind[lo] == 1);
        CHECK(g.outflow[lo] == 0);
        CHECK(g.kind[hi] == 3);
        CHECK(g.outflow[hi] == 0);
        std::size_t marked = 0;
        for (const std::uint8_t v : g.outflow) marked += v;
        CHECK(marked == ny - 2);
        const std::vector<geo::Issue> issues = geo::consistency(g, specs, {true, true, false, true, false});
        for (const geo::Issue& i : issues) CHECK_MESSAGE(i.requirement != "MEM-23", i.text);
    }
}

TEST_CASE("model level: boundary.pf_equilibrium and boundary.pf_outflow are accepted with the phase field; the single-phase boundary.equilibrium stays refused") {
    {
        md::ModelConfig c = pf_config();
        c.modules.push_back("boundary.pf_equilibrium");
        c.modules.push_back("boundary.pf_outflow");
        CHECK(refusal([&] { md::check_pf_model(c); }).empty());
    }
    {
        md::ModelConfig c = pf_config();
        c.modules.push_back("boundary.pf_outflow");
        c.modules.push_back("boundary.equilibrium");
        CHECK(refusal([&] { md::check_pf_model(c); }).find("PF-13") != std::string::npos);
    }
}
