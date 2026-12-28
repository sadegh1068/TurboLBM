#include <ostream>

#include <doctest/doctest.h>

#include <fstream>

#include "model/program/reg_checks.hpp"
#include "rgl_1_rig.hpp"
#include "sim/case/case.hpp"

using namespace turbolbm_rgl1;

namespace {

ol::Options opts(const char* collision, std::optional<double> sigma = std::nullopt) {
    ol::Options o = options({16, 12, 4}, "D3Q19", collision);
    if (sigma && !set_sigma(o.collision, sigma)) FAIL("interface missing: turbolbm::Collision::sigma (include/turbolbm/turbolbm.hpp, REG-11)");
    return o;
}

double param_of(const turbolbm::model::ModelConfig& c, const std::string& name, double missing = -1.0) {
    const auto it = c.params.find(name);
    return it == c.params.end() || it->second.v.empty() ? missing : it->second.v[0];
}

ol::FaceCondition open_face() {
    ol::FaceCondition c;
    c.kind = "CharacteristicBoundary";
    c.density = 1.0;
    return c;
}

}

TEST_CASE("front end (C++): kinds RR and HRR (any case), sigma optional, modules collision.rr and collision.hrr, parameter reg_sigma; unknown kinds are its requirement code with the list of five") {
    {
        ol::Simulation s(opts("HRR"));
        const auto c = config_of(s);
        CHECK(has_module(c, "collision.hrr"));
        CHECK_FALSE(has_module(c, "collision.rr"));
        CHECK(param_of(c, "reg_sigma") == 0.9);
        CHECK(std::fabs(param_of(c, "omega") - 1.0 / (3.0 * 0.05 + 0.5)) <= 1e-15);
        ol::Simulation t(opts("hrr", 0.7));
        CHECK(param_of(config_of(t), "reg_sigma") == 0.7);
        CHECK(has_module(config_of(t), "collision.hrr"));
    }
    {
        ol::Simulation s(opts("rr"));
        const auto c = config_of(s);
        CHECK(has_module(c, "collision.rr"));
        CHECK_FALSE(has_module(c, "collision.hrr"));
        CHECK(c.params.find("reg_sigma") == c.params.end());
        CHECK(std::fabs(param_of(c, "omega") - 1.0 / (3.0 * 0.05 + 0.5)) <= 1e-15);
    }
    for (const char* kind : {"SRT", "TRT", "MRT"}) {
        ol::Simulation s(opts(kind));
        const auto c = config_of(s);
        CHECK_FALSE(has_module(c, "collision.rr"));
        CHECK_FALSE(has_module(c, "collision.hrr"));
        CHECK(c.params.find("reg_sigma") == c.params.end());
    }
    check_accepted(build(opts("RR")), "RR");
    check_accepted(build(opts("HRR")), "HRR");
    check_accepted(build(opts("rr")), "rr");
    check_accepted(build(opts("HRR", 1.0)), "HRR with sigma = 1 (legal, REG-9 b)");
    check_accepted(build(opts("HRR", 0.95)), "HRR with sigma = 0.95");
    {
        const Outcome r = build(opts("xrr"));
        check_refused(r, "CORE-7", "xrr");
        CHECK_MESSAGE(contains(r.message, "SRT, TRT, MRT, RR, HRR"), "the message does not list the kinds as 'SRT, TRT, MRT, RR, HRR': " << r.message);
    }
    for (const double sg : {0.0, -0.1, 1.1}) check_refused(build(opts("HRR", sg)), "REG-6", "sigma " + std::to_string(sg));
    for (const char* kind : {"RR", "HRR"}) {
        ol::Options a = opts(kind);
        a.collision.magic = 3.0 / 16.0;
        check_refused(build(a), "CORE-8", std::string(kind) + " with magic");
        ol::Options b = opts(kind);
        b.collision.bulk_viscosity = 0.05;
        check_refused(build(b), "CORE-30", std::string(kind) + " with bulk_viscosity");
    }
    {
        ol::Options a = opts("SRT");
        a.collision.magic = 3.0 / 16.0;
        check_refused(build(a), "CORE-8", "SRT with magic (control)");
    }
}

TEST_CASE("front end (case file): kind = \"HRR\" with and without sigma, kind = \"RR\" with sigma is refused naming its requirement code, an unknown key and a sigma out of range are refused") {
    namespace cs = turbolbm::sim::cases;
    const fs::path dir = out_dir("reg_case_file");
    const auto write = [&](const std::string& name, const std::string& collision_lines) {
        const fs::path p = dir / name;
        std::ofstream out(p, std::ios::binary);
        REQUIRE(out.good());
        out << "[simulation]\nshape = [16, 12, 4]\nlattice = \"D3Q19\"\ndevices = \"auto\"\nsteps = 2\n\n[simulation.collision]\nviscosity = 0.05\n" << collision_lines;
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
    const auto param = [&](const fs::path& p, const char* key) -> double {
        auto loaded = cs::load_case(p, "auto");
        return param_of(ol::SimulationTestAccess::impl(loaded.first).build_config(), key);
    };
    {
        const fs::path with = write("hrr_sigma.toml", "kind = \"HRR\"\nsigma = 0.7\n");
        const fs::path without = write("hrr.toml", "kind = \"HRR\"\n");
        const fs::path rr = write("rr.toml", "kind = \"RR\"\n");
        CHECK_NOTHROW((void)cs::read_case(with));
        CHECK_NOTHROW((void)cs::read_case(without));
        CHECK_NOTHROW((void)cs::read_case(rr));
        CHECK(param(with, "reg_sigma") == 0.7);
        CHECK(param(without, "reg_sigma") == 0.9);
        CHECK(param(rr, "reg_sigma") == -1.0);
        check_accepted(outcome(with), "kind = HRR, sigma = 0.7");
        check_accepted(outcome(without), "kind = HRR");
        check_accepted(outcome(rr), "kind = RR");
        check_accepted(outcome(write("srt.toml", "kind = \"SRT\"\n")), "kind = SRT (control)");
    }
    {
        check_refused(outcome(write("rr_sigma.toml", "kind = \"RR\"\nsigma = 0.9\n")), "REG-11", "kind = RR with sigma");
    }
    {
        const fs::path p = write("hrr_key.toml", "kind = \"HRR\"\nsigmax = 0.9\n");
        try {
            (void)cs::read_case(p);
            FAIL("the unknown key sigmax of the collision table was accepted");
        } catch (const turbolbm::Error& e) {
            const std::string m = e.what();
            CHECK_MESSAGE(contains(m, "hrr_key.toml"), m);
            CHECK_MESSAGE(contains(m, "simulation.collision.sigmax"), m);
            CHECK_MESSAGE(contains(m, "line "), m);
        }
    }
    {
        check_refused(outcome(write("hrr_zero.toml", "kind = \"HRR\"\nsigma = 0.0\n")), "REG-6", "case file sigma = 0");
        check_refused(outcome(write("hrr_big.toml", "kind = \"HRR\"\nsigma = 1.1\n")), "REG-6", "case file sigma = 1.1");
        check_refused(outcome(write("xrr.toml", "kind = \"xrr\"\n")), "CORE-7", "case file kind = xrr");
    }
}

TEST_CASE("refusals: D3Q15, D3Q27, free surface, thermal (a second population set), particles, a moving body and two blocks with HRR are refused naming its requirement code; D3Q19 and D2Q9 are accepted") {
    struct Row {
        const char* what;
        std::function<ol::Options(const char*)> options;
        std::function<void(ol::Simulation&)> declare;
        bool hrr_only;
    };
    const auto moving_sphere = [](ol::Simulation& s) {
        ol::ShapeSpec sh;
        sh.type = "Sphere";
        sh.args = {{"center", {8.0, 6.0, 2.0}}, {"radius", {2.0}}};
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
        s.geometry_add_moving(sh, m);
    };
    const auto base = [](const char* kind) { return opts(kind); };
    const Row rows[] = {
        {"D3Q15", [](const char* k) { return options({16, 12, 4}, "D3Q15", k); }, [](ol::Simulation&) {}, false},
        {"D3Q27", [](const char* k) { return options({16, 12, 4}, "D3Q27", k); }, [](ol::Simulation&) {}, false},
        {"free surface", [&](const char* k) { ol::Options o = base(k); o.free_surface = ol::FreeSurface{}; return o; }, [](ol::Simulation&) {}, false},
        {"thermal (a second population set)", [&](const char* k) { ol::Options o = base(k); ol::Thermal t; t.alpha = 0.05; o.thermal = t; return o; }, [](ol::Simulation&) {}, false},
        {"particles", [&](const char* k) { ol::Options o = base(k); ol::Particles p; p.coupling = "one_way"; o.particles.push_back(p); return o; }, [](ol::Simulation&) {}, false},
        {"a moving body", [&](const char* k) { return base(k); }, moving_sphere, false},
        {"two blocks", [&](const char* k) { ol::Options o = base(k); o.blocks = {2, 1, 1}; return o; }, [](ol::Simulation&) {}, true},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.what));
        check_accepted(build(r.options("SRT"), r.declare), std::string(r.what) + " with SRT");
        for (const char* kind : {"HRR", "RR"}) {
            if (r.hrr_only && std::string(kind) == "RR") continue;
            check_refused(build(r.options(kind), r.declare), "REG-13", std::string(r.what) + " with " + kind);
        }
    }
    struct Lattice {
        const char* name;
        std::array<std::uint32_t, 3> shape;
    };
    for (const Lattice& lat : {Lattice{"D3Q19", {16, 12, 4}}, Lattice{"D2Q9", {32, 24, 1}}})
        for (const char* kind : {"RR", "HRR"}) {
            const auto o = [&] { return options(lat.shape, lat.name, kind); };
            const std::string tag = std::string(lat.name) + " " + kind;
            check_accepted(build(o()), tag);
            check_accepted(build(o(), [](ol::Simulation& s) { s.add_body_force({1e-5, 0.0, 0.0}); }), tag + " with a body force");
            check_accepted(build(o(), [](ol::Simulation& s) { s.add_subgrid("smagorinsky", 0.1); }), tag + " with Smagorinsky");
            check_accepted(build(o(), [](ol::Simulation& s) { s.add_subgrid("wale", 0.5); }), tag + " with WALE");
            check_accepted(build(o(), [](ol::Simulation& s) { s.add_body_force({1e-5, 0.0, 0.0}); s.add_subgrid("wale", 0.5); }), tag + " with a body force and WALE");
            const auto open = [](ol::Simulation& s) {
                s.boundary("x-", open_face());
                s.boundary("x+", open_face());
            };
            check_accepted(build(options(lat.shape, lat.name, "SRT"), open), tag + " control: SRT with open faces");
            check_accepted(build(o(), open), tag + " with characteristic (open) faces");
            check_accepted(build(o(), [&](ol::Simulation& s) { open(s); s.add_subgrid("wale", 0.5); }), tag + " with open faces and WALE");
        }
}

TEST_CASE("model level: check_reg_model refuses a reg_sigma outside (0, 1] or not a single number, naming its requirement code, and accepts 0.9 and 1") {
    ol::Simulation sim(opts("HRR"));
    turbolbm::model::ModelConfig cfg = config_of(sim);
    REQUIRE(cfg.params.count("reg_sigma") == 1u);
    for (const double ok : {0.9, 1.0, 1e-3}) {
        cfg.params["reg_sigma"].v = {ok};
        CHECK_NOTHROW(turbolbm::model::check_reg_model(cfg));
    }
    for (const std::vector<double>& bad : {std::vector<double>{0.0}, {1.5}, {-0.2}, {std::nan("")}, {0.5, 0.5}, {}}) {
        INFO("value count " << bad.size() << (bad.empty() ? 0.0 : bad[0]));
        cfg.params["reg_sigma"].v = bad;
        try {
            turbolbm::model::check_reg_model(cfg);
            FAIL("check_reg_model accepted a reg_sigma outside (0, 1]");
        } catch (const std::exception& e) {
            CHECK_MESSAGE(contains(e.what(), "REG-6"), e.what());
        }
    }
    {
        ol::Simulation rr(opts("RR"));
        CHECK_NOTHROW(turbolbm::model::check_reg_model(config_of(rr)));
    }
}

TEST_CASE("sigma at run time: set_parameter(\"reg_sigma\") is accepted on HRR in (0, 1], refused naming its requirement code at 0 and 1.5, and unknown on RR") {
    {
        ol::Simulation sim(opts("HRR"));
        sim.finalize();
        CHECK_NOTHROW(sim.set_parameter("reg_sigma", {0.95}));
        CHECK_NOTHROW(sim.set_parameter("reg_sigma", {1.0}));
        CHECK_NOTHROW(sim.run(2));
        for (const double v : {0.0, 1.5, -0.2}) {
            INFO("value " << v);
            try {
                sim.set_parameter("reg_sigma", {v});
                FAIL("set_parameter accepted a sigma outside (0, 1]");
            } catch (const std::exception& e) {
                CHECK_MESSAGE(contains(e.what(), "REG-6"), e.what());
            }
        }
    }
    {
        ol::Simulation sim(opts("RR"));
        sim.finalize();
        try {
            sim.set_parameter("reg_sigma", {0.95});
            FAIL("set_parameter(\"reg_sigma\") was accepted on an RR simulation");
        } catch (const std::exception& e) {
            CHECK_MESSAGE(contains(e.what(), "reg_sigma"), e.what());
            CHECK_MESSAGE(!contains(e.what(), "REG-6"), "the unknown-name error of RR names REG-6: " << e.what());
        }
    }
    {
        ol::Simulation sim(opts("SRT"));
        sim.finalize();
        CHECK_THROWS(sim.set_parameter("reg_sigma", {0.95}));
    }
}
