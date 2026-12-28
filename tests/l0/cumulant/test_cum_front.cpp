#include <ostream>

#include <doctest/doctest.h>

#include <fstream>

#include "cum_1_rig.hpp"
#include "sim/case/case.hpp"

using namespace turbolbm_cum1;

namespace {

ol::Options cum(std::optional<double> bulk = std::nullopt, const char* lattice = "D3Q27", std::array<std::uint32_t, 3> shape = {16, 12, 4}) {
    ol::Options o = options(shape, lattice, "CUMULANT");
    o.collision.bulk_rate = bulk;
    return o;
}

double param_of(const turbolbm::model::ModelConfig& c, const std::string& name, double missing = -1.0) {
    const auto it = c.params.find(name);
    return it == c.params.end() || it->second.v.empty() ? missing : it->second.v[0];
}

}

TEST_CASE("front end (C++): kind CUMULANT (any case) selects collision.cumulant with omega and cum_omega_bulk (default 1); bulk_rate is refused with every other kind and outside (0, 2)") {
    {
        ol::Simulation s(cum());
        const auto c = config_of(s);
        CHECK(has_module(c, "collision.cumulant"));
        CHECK_FALSE(has_module(c, "collision.srt"));
        CHECK(param_of(c, "cum_omega_bulk") == 1.0);
        CHECK(std::fabs(param_of(c, "omega") - 1.0 / (3.0 * 0.05 + 0.5)) <= 1e-15);
        ol::Options o = cum(1.5);
        o.collision.kind = "cumulant";
        ol::Simulation t(o);
        CHECK(param_of(config_of(t), "cum_omega_bulk") == 1.5);
        CHECK(has_module(config_of(t), "collision.cumulant"));
    }
    for (const char* kind : {"SRT", "TRT"}) {
        ol::Simulation s(options({16, 12, 4}, "D3Q27", kind));
        CHECK(config_of(s).params.count("cum_omega_bulk") == 0u);
        CHECK_FALSE(has_module(config_of(s), "collision.cumulant"));
    }
    check_accepted(build(cum()), "CUMULANT");
    check_accepted(build(cum(1.5)), "CUMULANT, bulk_rate 1.5");
    for (const char* kind : {"SRT", "TRT", "MRT", "RR", "HRR"}) {
        ol::Options o = options({16, 12, 4}, "D3Q19", kind);
        o.collision.bulk_rate = 1.0;
        check_refused(build(o), "CUM-10", std::string(kind) + " with bulk_rate");
    }
    for (const double b : {0.0, 2.0, -0.5, 2.5, std::nan("")}) check_refused(build(cum(b)), "CUM-4", "bulk_rate " + std::to_string(b));
    {
        ol::Options a = cum();
        a.collision.magic = 3.0 / 16.0;
        check_refused(build(a), "CORE-8", "CUMULANT with magic");
        ol::Options b = cum();
        b.collision.bulk_viscosity = 0.05;
        check_refused(build(b), "CORE-30", "CUMULANT with bulk_viscosity");
        ol::Options x = cum();
        x.collision.kind = "CUMULANTX";
        const Outcome r = build(x);
        check_refused(r, "CORE-7", "unknown kind");
        CHECK_MESSAGE((contains(r.message, "SRT, TRT, MRT, RR, HRR") && contains(r.message, "CUMULANT")), r.message);
    }
}

TEST_CASE("run parameter cum_omega_bulk: set_parameter accepts (0, 2) on CUMULANT and refuses 0, 2, -1, NaN and two values naming its requirement code") {
    ol::Simulation sim(cum());
    sim.finalize();
    CHECK_NOTHROW(sim.set_parameter("cum_omega_bulk", {1.5}));
    CHECK_NOTHROW(sim.run(2));
    for (const double v : {0.0, 2.0, -1.0, std::nan("")}) CHECK_THROWS_WITH_AS(sim.set_parameter("cum_omega_bulk", {v}), doctest::Contains("CUM-4"), std::exception);
    CHECK_THROWS_WITH_AS(sim.set_parameter("cum_omega_bulk", {1.0, 1.0}), doctest::Contains("CUM-4"), std::exception);
}

TEST_CASE("front end (case file): kind = \"CUMULANT\" with and without bulk_rate; bulk_rate with another kind names its requirement code, out of range") {
    namespace cs = turbolbm::sim::cases;
    const fs::path dir = out_dir("cum_case_file");
    const auto write = [&](const std::string& name, const std::string& lattice, const std::string& collision_lines) {
        const fs::path p = dir / name;
        std::ofstream out(p, std::ios::binary);
        REQUIRE(out.good());
        out << "[simulation]\nshape = [16, 12, 4]\nlattice = \"" << lattice << "\"\ndevices = \"auto\"\nsteps = 2\n\n[simulation.collision]\nviscosity = 0.05\n" << collision_lines;
        return p;
    };
    const auto outcome = [&](const fs::path& p) {
        Outcome r;
        try {
            auto loaded = cs::load_case(p, turbolbm_test::test_devices());
            loaded.first.finalize();
        } catch (const std::exception& e) {
            r.thrown = true;
            r.message = e.what();
        }
        return r;
    };
    const auto param = [&](const fs::path& p) {
        auto loaded = cs::load_case(p, "auto");
        return param_of(ol::SimulationTestAccess::impl(loaded.first).build_config(), "cum_omega_bulk");
    };
    const fs::path with = write("cum_bulk.toml", "D3Q27", "kind = \"CUMULANT\"\nbulk_rate = 1.5\n");
    const fs::path without = write("cum.toml", "D3Q27", "kind = \"CUMULANT\"\n");
    CHECK(param(with) == 1.5);
    CHECK(param(without) == 1.0);
    check_accepted(outcome(with), "kind = CUMULANT, bulk_rate = 1.5");
    check_accepted(outcome(without), "kind = CUMULANT");
    check_refused(outcome(write("srt_bulk.toml", "D3Q19", "kind = \"SRT\"\nbulk_rate = 1.0\n")), "CUM-10", "kind = SRT with bulk_rate");
    check_accepted(outcome(write("srt.toml", "D3Q19", "kind = \"SRT\"\n")), "kind = SRT (control)");
    check_refused(outcome(write("cum_big.toml", "D3Q27", "kind = \"CUMULANT\"\nbulk_rate = 2.0\n")), "CUM-4", "bulk_rate = 2");
    check_accepted(outcome(write("cum_q19.toml", "D3Q19", "kind = \"CUMULANT\"\n")), "CUMULANT on D3Q19 (CUM-14)");
    check_refused(outcome(write("cum_q15.toml", "D3Q15", "kind = \"CUMULANT\"\n")), "CUM-8", "CUMULANT on D3Q15");
}

TEST_CASE("refusals: D3Q15, D2Q9, free surface, thermal, particles, a moving body, f16s and f16c storage name its requirement code; f32, f16s_sr, f16c_sr, two blocks, a body force and grid refinement are accepted (subgrid models and open faces: tests/py/api/test_cum_keys.py)") {
    const auto moving_sphere = [](ol::Simulation& s) {
        ol::ShapeSpec sh;
        sh.type = "Sphere";
        sh.args = {{"center", {8.0, 6.0, 2.0}}, {"radius", {2.0}}};
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
        s.geometry_add_moving(sh, m);
    };
    struct Row {
        const char* what;
        std::function<ol::Options(const char*)> options;
        std::function<void(ol::Simulation&)> declare;
    };
    const auto base = [](const char* k) { return options({16, 12, 4}, "D3Q27", k); };
    const auto none = [](ol::Simulation&) {};
    const Row rows[] = {
        {"D3Q15", [](const char* k) { return options({16, 12, 4}, "D3Q15", k); }, none},
        {"D2Q9", [](const char* k) { return options({16, 12, 1}, "D2Q9", k); }, none},
        {"free surface", [&](const char* k) { ol::Options o = base(k); o.free_surface = ol::FreeSurface{}; return o; }, none},
        {"thermal", [&](const char* k) { ol::Options o = base(k); ol::Thermal t; t.alpha = 0.05; o.thermal = t; return o; }, none},
        {"particles", [&](const char* k) { ol::Options o = base(k); ol::Particles p; p.coupling = "one_way"; o.particles.push_back(p); return o; }, none},
        {"a moving body", [&](const char* k) { return base(k); }, moving_sphere},
        {"f16s", [&](const char* k) { ol::Options o = base(k); o.storage = "f16s"; return o; }, none},
        {"f16c", [&](const char* k) { ol::Options o = base(k); o.storage = "f16c"; return o; }, none},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.what));
        check_accepted(build(r.options("SRT"), r.declare), std::string(r.what) + " with SRT (control)");
        check_refused(build(r.options("CUMULANT"), r.declare), "CUM-8", std::string(r.what) + " with CUMULANT");
    }
    for (const char* st : {"f32", "f16s_sr", "f16c_sr"}) {
        ol::Options o = cum();
        o.storage = st;
        check_accepted(build(o), std::string("storage ") + st);
    }
    check_accepted(build(cum(), [](ol::Simulation& s) { s.add_body_force({1e-5, 0.0, 0.0}); }), "body force");
    {
        ol::Simulation s(cum(1.5, "D3Q19"));
        const auto c = config_of(s);
        CHECK(has_module(c, "collision.cumulant_d3q19"));
        CHECK_FALSE(has_module(c, "collision.cumulant"));
        CHECK(param_of(c, "cum_omega_bulk") == 1.5);
        for (const char* st : {"f16s", "f16c"}) {
            ol::Options o = cum(std::nullopt, "D3Q19");
            o.storage = st;
            check_refused(build(o), "CUM-8", std::string("D3Q19 with ") + st);
        }
    }
    check_accepted(build(options({16, 16, 16}, "D3Q27", "CUMULANT"), [](ol::Simulation& s) { s.add_refinement({4, 4, 4}, {12, 12, 12}); }), "grid refinement");
    {
        ol::Options o = cum();
        o.blocks = {2, 1, 1};
        check_accepted(build(o), "two blocks");
    }
}
