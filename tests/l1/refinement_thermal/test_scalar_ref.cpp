#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <regex>
#include <sstream>
#include <string>

#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

ol::Options topts(std::array<std::uint32_t, 3> shape, const std::string& lattice, double tauT, double beta = 0.0, std::array<double, 3> gravity = {0, 0, 0}) {
    ol::Options o = opts(shape, lattice, 0.1);
    ol::Thermal th;
    th.tau = tauT;
    th.beta = beta;
    th.gravity = gravity;
    th.T0 = 1.0;
    o.thermal = th;
    return o;
}

ol::ShapeSpec box2(double x0, double y0, double x1, double y1) { return box({x0, y0, 0}, {x1, y1, 0}); }

void refused(const std::function<void()>& go, std::initializer_list<const char*> words) {
    try {
        go();
        FAIL("no refusal, expected " << *words.begin());
    } catch (const turbolbm::Error& e) {
        INFO(std::string(e.what()));
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        for (const char* w : words) CHECK(std::string(e.what()).find(w) != std::string::npos);
    }
}

void accepted(ol::Simulation& sim) {
    CHECK_NOTHROW(sim.finalize());
    CHECK_NOTHROW(sim.run(2));
}

std::vector<float> floats(const ol::FieldArray& a) {
    std::vector<float> v(a.bytes.size() / sizeof(float));
    std::memcpy(v.data(), a.bytes.data(), a.bytes.size());
    return v;
}

ol::Simulation base2d(std::array<std::uint32_t, 3> lo = {16, 8, 0}, std::array<std::uint32_t, 3> hi = {48, 32, 1}, double beta = 0.0, std::array<double, 3> g = {0, 0, 0}) {
    ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6, beta, g));
    s.add_refinement(lo, hi);
    return s;
}

}

TEST_CASE("buoyancy: beta, gravity and T0 that are set before the first run act as declared, with a fixed patch and with sim.amr") {
    using Log = std::vector<std::pair<std::string, std::vector<double>>>;
    const auto dir = [](bool tiles) { return out() / (tiles ? "buoyancy_tiles" : "buoyancy_patch"); };
    const auto state = [](ol::Simulation& s, bool tiles) {
        std::vector<std::byte> v;
        for (const char* name : {"T", "u"})
            for (std::size_t p = 0; p < (tiles ? 1u : 2u); ++p) {
                const ol::FieldArray a = tiles ? s.amr_composite(name) : s.field_host_patch(name, p);
                v.insert(v.end(), a.bytes.begin(), a.bytes.end());
            }
        return v;
    };
    const auto blob = [&](bool tiles, double beta, double gy, double T0, const Log& log, bool restart = false) {   // T and u after 40 steps
        ol::Options o = topts({32, 32, 1}, "D2Q9", 0.56, beta, {0, gy, 0});
        o.thermal->T0 = T0;
        o.thermal->T_ref = 1.0;
        ol::Simulation s(o);
        s.init("T", "1.0 + 0.2*exp(-((x - 16)**2 + (y - 12)**2)/18.0)");
        if (tiles) {
            ol::Amr a;
            a.block = 8;
            a.sensor = "scalar";
            a.u_ref = 0.2;
            a.refine = 0.02;
            a.every = 0;
            a.fill = false;
            s.amr(a);
        } else {
            s.add_refinement({8, 8, 0}, {24, 24, 1});
        }
        for (const auto& [name, value] : log) s.set_parameter(name, value);
        if (restart) {
            fs::remove_all(dir(tiles));
            s.checkpoint(dir(tiles), 1000000, 1);
        }
        s.run(restart ? 20 : 40);
        if (tiles) CHECK(!s.amr_tiles(1).empty());
        if (!restart) return state(s, tiles);
        s.write_checkpoint();
        ol::Simulation again = ol::Simulation::restart(dir(tiles));
        again.run(20);
        return state(again, tiles);
    };
    constexpr double g = 4e-4;
    for (const bool tiles : {false, true}) {
        CAPTURE(tiles);
        const std::vector<std::byte> want = blob(tiles, 1.0, -g, 1.0, {}), passive = blob(tiles, 0.0, -g, 1.0, {});
        CHECK((want != passive));
        CHECK((blob(tiles, 0.0, -g, 1.0, {{"beta", {1.0}}}) == want));
        CHECK((blob(tiles, 1.0, 0.0, 1.0, {{"gravity", {0.0, -g, 0.0}}}) == want));
        CHECK((blob(tiles, 1.0, -g, 0.5, {{"T0", {1.0}}}) == want));
        CHECK((blob(tiles, 1.0, -g, 1.0, {{"beta", {0.0}}}) == passive));
        CHECK((blob(tiles, 1.0, -g, 1.0, {}, true) == want));   // the restart without and with a record of values that were set
        CHECK((blob(tiles, 0.0, -g, 1.0, {{"beta", {1.0}}}, true) == want));
        CHECK((blob(tiles, 1.0, 0.0, 1.0, {{"gravity", {0.0, -g, 0.0}}}, true) == want));
        CHECK((blob(tiles, 0.0, 0.0, 1.0, {{"beta", {1.0}}, {"gravity", {0.0, -g, 0.0}}}, true) == want));
    }
}

TEST_CASE("buoyancy is not switched on in a refined run that was set up without it") {
    {
        auto s = base2d({16, 8, 0}, {48, 32, 1}, 0.01, {0, 0, 0});
        accepted(s);
    }
    {
        auto s = base2d({16, 8, 0}, {48, 32, 1}, 0.0, {0, -1e-4, 0});
        accepted(s);
    }
    {
        auto s = base2d({16, 8, 0}, {48, 32, 1}, 0.0, {0, -1e-4, 0});
        s.finalize();
        refused([&] { s.set_parameter("beta", {0.01}); }, {"buoyancy"});
        CHECK_NOTHROW(s.set_parameter("beta", {0.0}));
        s.run(1);
    }
    {
        auto s = base2d({16, 8, 0}, {48, 32, 1}, 0.01, {0, 0, 0});
        s.finalize();
        refused([&] { s.set_parameter("gravity", {0.0, -1e-4, 0.0}); }, {"buoyancy"});
        CHECK_NOTHROW(s.set_parameter("gravity", {0.0, 0.0, 0.0}));
        s.run(1);
    }
}

TEST_CASE("thermal rule cells keep the clearances") {
    const auto fixed_body = [](double x0) {
        auto s = base2d();
        s.geometry_add(box2(x0, 16, x0 + 3.75, 24), "wall", std::nullopt, false, 1.5);
        return s;
    };
    refused([&] { auto s = fixed_body(17.75); s.finalize(); }, {"NEW-11"});
    {
        auto s = fixed_body(18.25);
        accepted(s);
    }
    const auto moving_body = [](double x1) {
        auto s = base2d();
        s.geometry_add(box2(x1 - 3, 16, x1, 24), "moving_wall", std::array<double, 3>{0.01, 0, 0});
        return s;
    };
    refused([&] { auto s = moving_body(12); s.finalize(); }, {"NEW-11"});
    {
        auto s = moving_body(11);
        accepted(s);
    }
    refused([] {
        ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6));
        ol::FaceCondition in = cond("VelocityInlet", {0.02, 0, 0});
        in.temperature = 1.2;
        s.boundary("x-", in);
        s.boundary("x+", cond("PressureOutlet"));
        s.add_refinement({0, 8, 0}, {24, 32, 1});
        s.finalize();
    }, {"NEW-11"});
    {
        auto s = base2d({16, 0, 0}, {48, 24, 1});
        s.boundary("y-", cond("Wall"));
        s.boundary("y+", cond("Wall"));
        accepted(s);
    }
    {
        ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6));
        ol::FaceCondition hot = cond("Wall"), cold = cond("Wall");
        hot.temperature = 1.5;
        cold.temperature = 0.5;
        s.boundary("y-", hot);
        s.boundary("y+", cold);
        s.add_refinement({0, 0, 0}, {64, 16, 1});
        accepted(s);
    }
}

TEST_CASE("fixed-T wall accepted, a moving wall with a fluid neighbour across the periodic wrap of the patch refused") {
    const auto make = [](const char* kind) {
        ol::Simulation s(topts({4, 34, 4}, "D3Q19", 1.0));
        ol::FaceCondition hot = cond(kind, {0.01, 0, 0}), cold = cond("Wall");
        hot.temperature = 1.5;
        cold.temperature = 0.5;
        s.boundary("y-", hot);
        s.boundary("y+", cold);
        s.add_refinement({0, 0, 0}, {4, 10, 4});
        return s;
    };
    {
        auto s = make("Wall");
        accepted(s);
    }
    refused([&] { auto s = make("MovingWall"); s.finalize(); }, {"has a fluid neighbour across the periodic wrap of the patch grid", "NEW-11", "EXT-51"});
}

TEST_CASE("a wall face on one side of a periodic axis with an interior patch (wrap-aware clearance)") {
    SUBCASE("one-sided heated wall, interior patch: accepted") {
        ol::Simulation s(topts({4, 34, 4}, "D3Q19", 1.0));
        ol::FaceCondition hot = cond("Wall");
        hot.temperature = 1.5;
        s.boundary("y-", hot);
        const std::uint32_t p1 = s.add_refinement({0, 12, 0}, {4, 22, 4});
        REQUIRE_NOTHROW(s.finalize());
        REQUIRE_NOTHROW(s.run(5));
        for (std::uint32_t p : {0u, p1}) {
            CAPTURE(p);
            const std::vector<float> T = floats(s.field_host_patch("T", p));
            std::size_t bad = 0;
            for (float v : T) bad += std::isfinite(v) ? 0 : 1;
            CHECK(bad == 0u);
        }
    }
}

TEST_CASE("a heated face under a ghost layer is refused") {
    refused([] {
        ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6));
        ol::FaceCondition hot = cond("Wall"), cold = cond("Wall");
        hot.temperature = 1.5;
        cold.temperature = 0.5;
        s.boundary("y-", hot);
        s.boundary("y+", cold);
        s.add_refinement({16, 0, 0}, {48, 24, 1});
        s.finalize();
    }, {"NEW-11"});
}

TEST_CASE("thermal inlet and outlet faces stay on the coarse level") {
    const auto make = [](std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi) {
        ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6));
        ol::FaceCondition in = cond("EquilibriumBoundary", {0.02, 0, 0});
        in.temperature = 2.0;
        s.boundary("x-", in);
        s.boundary("x+", cond("PressureOutlet"));
        s.add_refinement(lo, hi);
        return s;
    };
    refused([&] { auto s = make({0, 8, 0}, {24, 32, 1}); s.finalize(); }, {"thermal inlet and outlet"});
    refused([&] { auto s = make({40, 8, 0}, {64, 32, 1}); s.finalize(); }, {"thermal inlet and outlet"});
    {
        auto s = make({24, 8, 0}, {40, 32, 1});
        accepted(s);
    }
}

TEST_CASE("particles and moving bodies stay refused with thermal; checkpoints are accepted") {
    refused([] {
        ol::Options o = topts({32, 32, 1}, "D2Q9", 0.6);
        o.particles.push_back(ol::Particles{});
        ol::Simulation s(o);
        s.add_refinement({8, 8, 0}, {24, 24, 1});
        s.finalize();
    }, {"particles"});
    refused([] {
        ol::Simulation s(topts({32, 32, 1}, "D2Q9", 0.6));
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0, 0, 0}, {1, 0, 0}};
        s.geometry_add_moving(box2(12, 12, 14, 14), m);
        s.add_refinement({8, 8, 0}, {24, 24, 1});
        s.finalize();
    }, {"moving bodies"});
    {
        const std::filesystem::path root = out() / "ckpt_thermal_refined";
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
        ol::Simulation s(topts({32, 32, 1}, "D2Q9", 0.6));
        s.checkpoint(root, 100);
        s.add_refinement({8, 8, 0}, {24, 24, 1});
        accepted(s);
        CHECK_NOTHROW(s.write_checkpoint());
        ol::Simulation r = ol::Simulation::restart(root);
        CHECK(r.time() == 2);
        CHECK(r.patch_count() == 2);
    }
}

namespace {

double tauT_in(const std::string& d, std::size_t p) {
    std::istringstream in(d);
    std::string line;
    const std::string head = "  patch " + std::to_string(p) + ":";
    const std::regex re("tau_T[ =:]*([0-9]+(?:\\.[0-9]*)?(?:e[+-]?[0-9]+)?)");
    while (std::getline(in, line))
        if (line.rfind(head, 0) == 0) {
            std::smatch m;
            if (std::regex_search(line, m, re)) return std::stod(m[1].str());
        }
    return -1.0;
}

std::size_t ext18_warnings(ol::Simulation& s) {
    std::size_t n = 0;
    for (const std::string& w : s.warnings())
        if (w.find("EXT-18") != std::string::npos) ++n;
    return n;
}

void check_taus(ol::Simulation& s, double tau0) {
    const std::string d = s.describe();
    for (std::size_t p = 0; p < 3; ++p) {
        CAPTURE(p);
        CHECK(tauT_in(d, p) == doctest::Approx(0.5 + std::pow(2.0, static_cast<double>(p)) * (tau0 - 0.5)).epsilon(1e-5));
    }
}

ol::Simulation two_levels(double tau) {
    ol::Simulation s(topts({64, 48, 1}, "D2Q9", tau));
    const std::uint32_t p1 = s.add_refinement({8, 6, 0}, {40, 38, 1});
    s.add_refinement({12, 12, 0}, {52, 52, 1}, p1);
    return s;
}

}

TEST_CASE("tau_T per patch, 1/2 + 2^l (tau_T0 - 1/2), after set_parameter before and after finalisation") {
    {
        auto s = two_levels(0.6);
        s.finalize();
        check_taus(s, 0.6);
        CHECK(ext18_warnings(s) == 0u);
        s.set_parameter("alpha", {0.2});
        check_taus(s, 1.1);
        s.set_parameter("tau", {0.7});
        check_taus(s, 0.7);
        s.run(2);
        check_taus(s, 0.7);
    }
    {
        auto s = two_levels(0.6);
        s.set_parameter("alpha", {0.2});
        s.finalize();
        check_taus(s, 1.1);
        CHECK(ext18_warnings(s) >= 1u);
    }
    {
        auto s = two_levels(0.9);
        s.finalize();
        CHECK(ext18_warnings(s) >= 1u);
    }
}

TEST_CASE("a T init expression lands in T of every patch at the patch's own cell centres, u unchanged") {
    ol::Simulation s(topts({64, 40, 1}, "D2Q9", 0.6));
    s.init("T", "0.5 + 0.01*x + 0.02*y");
    s.init("u", "0.03, 0.01");
    const std::uint32_t p1 = s.add_refinement({16, 8, 0}, {48, 32, 1});
    for (std::uint32_t p : {0u, p1}) {
        CAPTURE(p);
        const ol::RefinementPatch info = s.patch_info(p);
        const ol::FieldArray Ta = s.field_host_patch("T", p), ua = s.field_host_patch("u", p);
        const std::vector<float> T = floats(Ta), u = floats(ua);
        const std::uint32_t nx = Ta.shape[0], ny = Ta.shape[1];
        REQUIRE(ua.components >= 2u);
        const std::size_t N = static_cast<std::size_t>(nx) * ny * Ta.shape[2];
        double dT = 0, du = 0;
        for (std::uint32_t j = 0; j < ny; ++j)
            for (std::uint32_t i = 0; i < nx; ++i) {
                const double x = p == 0 ? i : info.lo[0] - 0.25 + 0.5 * i, y = p == 0 ? j : info.lo[1] - 0.25 + 0.5 * j;
                const std::size_t c = i + static_cast<std::size_t>(nx) * j;
                dT = std::max(dT, std::fabs(static_cast<double>(T[c]) - (0.5 + 0.01 * x + 0.02 * y)));
                du = std::max(du, std::max(std::fabs(static_cast<double>(u[c]) - 0.03), std::fabs(static_cast<double>(u[N + c]) - 0.01)));
            }
        MESSAGE("patch " << p << ": max |T - init| " << dT << ", max |u - init| " << du);
        CHECK(dT < 5e-6);
        CHECK(du < 1e-6);
    }
}

TEST_CASE("rest state bit-equal to T_ref, uniform T with uniform u stays uniform") {
    {
        ol::Simulation s(topts({24, 16, 16}, "D3Q19", 0.6));
        ol::FaceCondition w = cond("Wall");
        w.temperature = 1.0;
        s.boundary("y-", w);
        s.boundary("y+", w);
        const std::uint32_t p1 = s.add_refinement({0, 0, 0}, {24, 6, 16});
        s.run(50);
        for (std::uint32_t p : {0u, p1}) {
            CAPTURE(p);
            const std::vector<float> T = floats(s.field_host_patch("T", p));
            std::size_t bad = 0;
            for (float v : T) bad += bits(v) == bits(1.0f) ? 0 : 1;
            CHECK(bad == 0u);
        }
    }
    {
        ol::Simulation s(topts({24, 16, 16}, "D3Q19", 0.6));
        s.init("T", "1.3");
        s.init("u", "0.05, 0, 0");
        const std::uint32_t p1 = s.add_refinement({6, 4, 4}, {18, 12, 12});
        s.run(50);
        for (std::uint32_t p : {0u, p1}) {
            CAPTURE(p);
            const std::vector<float> T = floats(s.field_host_patch("T", p));
            double worst = 0;
            for (float v : T) worst = std::max(worst, std::fabs(static_cast<double>(v) - 1.3));
            MESSAGE("patch " << p << ": max |T - 1.3| " << worst);
            CHECK(worst <= 1e-6);
        }
    }
}

TEST_CASE("thermal inflow and outflow with an interior patch, finite and bounded (heated-channel geometry, L = 64)") {
    ol::Simulation s(topts({66, 4, 4}, "D3Q19", 1.0));
    ol::FaceCondition in = cond("EquilibriumBoundary", {0.05, 0, 0});
    in.temperature = 2.0;
    s.boundary("x-", in);
    s.boundary("x+", cond("PressureOutlet"));
    s.init("u", "0.05, 0, 0");
    const std::uint32_t p1 = s.add_refinement({24, 0, 0}, {40, 4, 4});
    s.run(1600);
    for (std::uint32_t p : {0u, p1}) {
        CAPTURE(p);
        const std::vector<float> T = floats(s.field_host_patch("T", p));
        double lo = 1e30, hi = -1e30;
        for (float v : T) {
            REQUIRE(std::isfinite(v));
            lo = std::min(lo, static_cast<double>(v));
            hi = std::max(hi, static_cast<double>(v));
        }
        MESSAGE("patch " << p << ": T in [" << lo << ", " << hi << "]");
        CHECK(lo >= 0.99);
        CHECK(hi <= 2.01);
    }
}
