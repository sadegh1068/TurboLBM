#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include "assembler/m17b_support.hpp"
#include "sgw_1_rig.hpp"
#include "sim/case/case.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_sgw1;

namespace {

using turbolbm::test::hex;

ol::Options opts(const char* collision = "SRT") { return options({16, 12, 4}, "D3Q19", collision); }

turbolbm::model::ModelConfig config_of(ol::Simulation& sim) { return ol::SimulationTestAccess::impl(sim).build_config(); }
bool has_module(const turbolbm::model::ModelConfig& c, const std::string& m) { return std::find(c.modules.begin(), c.modules.end(), m) != c.modules.end(); }

}

TEST_CASE("front end (C++): add_subgrid(\"wale\", c) selects subgrid.wale and the parameter wale_cw; the range and the warning; unknown models are its requirement code") {
    {
        ol::Simulation w(opts());
        w.add_subgrid("wale", 0.5);
        const auto cw = config_of(w);
        CHECK(has_module(cw, "subgrid.wale"));
        CHECK_FALSE(has_module(cw, "subgrid.smagorinsky"));
        const auto p = cw.params.find("wale_cw");
        REQUIRE(p != cw.params.end());
        REQUIRE(p->second.v.size() == 1u);
        CHECK(p->second.v[0] == 0.5);
        CHECK(cw.params.find("les_cs") == cw.params.end());

        ol::Simulation s(opts());
        s.add_subgrid("smagorinsky", 0.1);
        const auto cs = config_of(s);
        CHECK(has_module(cs, "subgrid.smagorinsky"));
        CHECK_FALSE(has_module(cs, "subgrid.wale"));
        REQUIRE(cs.params.find("les_cs") != cs.params.end());
        CHECK(cs.params.find("les_cs")->second.v[0] == 0.1);
        CHECK(cs.params.find("wale_cw") == cs.params.end());
    }
    for (const double c : {-0.1, 4.5}) check_refused(build(opts(), [&](ol::Simulation& s) { s.add_subgrid("wale", c); }), "WALE-3", "constant " + std::to_string(c));
    for (const double c : {0.0, 0.325, 0.5, 1.0, 4.0}) {
        const Outcome r = build(opts(), [&](ol::Simulation& s) { s.add_subgrid("wale", c); });
        check_accepted(r, "constant " + std::to_string(c));
        if (!r.thrown) {
            bool named = false;
            for (const std::string& w : r.warnings) named = named || contains(w, "WALE-3");
            CHECK_MESSAGE((!named || c > 1.0), "a warning names WALE-3 for the constant " << c << " (it is due above 1.0 only)");
        }
    }
    {
        const Outcome r = build(opts(), [](ol::Simulation& s) { s.add_subgrid("wale", 1.5); });
        check_accepted(r, "constant 1.5");
        bool named = false;
        for (const std::string& w : r.warnings) named = named || contains(w, "WALE-3");
        CHECK_MESSAGE(named, "no warning names WALE-3 for the constant 1.5");
    }
    {
        check_refused(build(opts(), [](ol::Simulation& s) { s.add_subgrid("smagorinsky", 1.5); }), "CORE-29", "Smagorinsky 1.5");
        check_accepted(build(opts(), [](ol::Simulation& s) { s.add_subgrid("smagorinsky", 0.1); }), "Smagorinsky 0.1");
    }
    {
        const Outcome r = build(opts(), [](ol::Simulation& s) { s.add_subgrid("vreman", 0.1); });
        check_refused(r, "CORE-29", "vreman");
        CHECK_MESSAGE(contains(r.message, "smagorinsky, wale"), "the message does not list the models as 'smagorinsky, wale': " << r.message);
    }
}

TEST_CASE("front end (case file): model = \"wale\" with and without constant, the per-model default, an unknown key and a bad constant are refused") {
    namespace cs = turbolbm::sim::cases;
    const fs::path dir = out_dir("wale_case_file");
    const auto write = [&](const std::string& name, const std::string& module_lines) {
        const fs::path p = dir / name;
        std::ofstream out(p, std::ios::binary);
        REQUIRE(out.good());
        out << "[simulation]\nshape = [16, 12, 4]\nlattice = \"D3Q19\"\ndevices = \"auto\"\nsteps = 2\n\n[simulation.collision]\nkind = \"SRT\"\nviscosity = 0.05\n\n"
            << "[[simulation.modules]]\nkind = \"Subgrid\"\n" << module_lines;
        return p;
    };
    const auto params_of = [&](const fs::path& p, const char* key) -> double {
        auto loaded = cs::load_case(p, "auto");
        const auto cfg = ol::SimulationTestAccess::impl(loaded.first).build_config();
        const auto it = cfg.params.find(key);
        return it == cfg.params.end() || it->second.v.empty() ? -1.0 : it->second.v[0];
    };
    {
        const fs::path with = write("wale_c.toml", "model = \"wale\"\nconstant = 0.7\n");
        const fs::path without = write("wale.toml", "model = \"wale\"\n");
        CHECK_NOTHROW((void)cs::read_case(with));
        CHECK_NOTHROW((void)cs::read_case(without));
        CHECK(params_of(with, "wale_cw") == 0.7);
        CHECK(params_of(without, "wale_cw") == 0.5);
        const fs::path smag = write("smag.toml", "model = \"smagorinsky\"\n");
        CHECK_NOTHROW((void)cs::read_case(smag));
        CHECK(params_of(smag, "les_cs") == 0.1);
        const fs::path implicit = write("implicit.toml", "");
        CHECK(params_of(implicit, "les_cs") == 0.1);
    }
    {
        const fs::path p = write("wale_key.toml", "model = \"wale\"\nconstantx = 0.5\n");
        try {
            (void)cs::read_case(p);
            FAIL("the unknown key constantx of a wale module was accepted");
        } catch (const turbolbm::Error& e) {
            const std::string m = e.what();
            CHECK_MESSAGE(contains(m, "wale_key.toml"), m);
            CHECK_MESSAGE(contains(m, "simulation.modules.constantx"), m);
            CHECK_MESSAGE(contains(m, "line "), m);
        }
    }
    {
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
        check_refused(outcome(write("wale_neg.toml", "model = \"wale\"\nconstant = -0.1\n")), "WALE-3", "case file constant -0.1");
        check_refused(outcome(write("wale_big.toml", "model = \"wale\"\nconstant = 4.5\n")), "WALE-3", "case file constant 4.5");
        const Outcome v = outcome(write("vreman.toml", "model = \"vreman\"\n"));
        check_refused(v, "CORE-29", "case file model vreman");
        CHECK_MESSAGE(contains(v.message, "smagorinsky, wale"), v.message);
    }
}

TEST_CASE("refusals: MRT, Smagorinsky together with WALE, free surface, thermal (a second population set), particles, a moving body and two blocks are refused naming its requirement code; SRT and TRT with and without a body force are accepted") {
    struct Row {
        const char* what;
        std::function<ol::Options()> options;
        std::function<void(ol::Simulation&)> declare;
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
    const Row rows[] = {
        {"MRT", [] { return opts("MRT"); }, [](ol::Simulation&) {}},
        {"free surface", [] { ol::Options o = opts(); o.free_surface = ol::FreeSurface{}; return o; }, [](ol::Simulation&) {}},
        {"thermal (a second population set)", [] { ol::Options o = opts(); ol::Thermal t; t.alpha = 0.05; o.thermal = t; return o; }, [](ol::Simulation&) {}},
        {"particles", [] { ol::Options o = opts(); ol::Particles p; p.coupling = "one_way"; o.particles.push_back(p); return o; }, [](ol::Simulation&) {}},
        {"a moving body", [] { return opts(); }, moving_sphere},
        {"two blocks", [] { ol::Options o = opts(); o.blocks = {2, 1, 1}; return o; }, [](ol::Simulation&) {}},
    };
    for (const Row& r : rows) {
        INFO(r.what);
        check_accepted(build(r.options(), r.declare), std::string(r.what) + " without WALE");
        check_refused(build(r.options(), [&](ol::Simulation& s) {
                          r.declare(s);
                          s.add_subgrid("wale", 0.5);
                      }),
                      "WALE-12", r.what);
    }
    check_refused(build(opts("MRT"), [](ol::Simulation& s) { s.add_subgrid("wale", 0.5); }), "WALE-12", "MRT, WALE declared first");
    check_refused(build(opts(), [](ol::Simulation& s) {
                      s.add_subgrid("smagorinsky", 0.1);
                      s.add_subgrid("wale", 0.5);
                  }),
                  "WALE-12", "smagorinsky then wale");
    check_refused(build(opts(), [](ol::Simulation& s) {
                      s.add_subgrid("wale", 0.5);
                      s.add_subgrid("smagorinsky", 0.1);
                  }),
                  "WALE-12", "wale then smagorinsky");
    for (const char* coll : {"SRT", "TRT"})
        for (const bool force : {false, true})
            check_accepted(build(opts(coll), [&](ol::Simulation& s) {
                               if (force) s.add_body_force({1e-5, 0.0, 0.0});
                               s.add_subgrid("wale", 0.5);
                           }),
                           std::string(coll) + (force ? " with a body force" : " without a body force"));
}

TEST_CASE("configurations without the module: program text byte for byte as before the package (Smagorinsky run, run without a subgrid model)") {
    using namespace turbolbm_m17b;
    struct Row {
        const char* what;
        const char* lattice;
        const char* collision;
        std::array<std::uint32_t, 3> shape;
        bool smagorinsky;
        bool force;
    };
    const Row rows[] = {
        {"D3Q19 SRT with Smagorinsky", "D3Q19", "SRT", {16, 12, 4}, true, false},
        {"D3Q19 TRT with Smagorinsky and a body force", "D3Q19", "TRT", {16, 12, 4}, true, true},
        {"D2Q9 SRT with Smagorinsky", "D2Q9", "SRT", {32, 24, 1}, true, false},
        {"D3Q19 SRT without a subgrid model", "D3Q19", "SRT", {16, 12, 4}, false, false},
        {"D3Q19 TRT without a subgrid model, with a body force", "D3Q19", "TRT", {16, 12, 4}, false, true},
    };
    constexpr std::size_t kRows = 5;
    const std::uint64_t kFrozen[kRows] = {0x4f572eb3725897b8ull, 0xd249ddf981299e02ull, 0x2261187f9cae3f63ull, 0x5363760a7c172e8cull, 0x3428dd1a37b557faull};
    const md::ModuleRegistry reg = registry_with();
    for (std::size_t i = 0; i < kRows; ++i) {
        INFO("row " << i << ": " << rows[i].what);
        ol::Simulation sim(options(rows[i].shape, rows[i].lattice, rows[i].collision));
        if (rows[i].force) sim.add_body_force({1e-5, 0.0, 0.0});
        if (rows[i].smagorinsky) sim.add_subgrid("smagorinsky", 0.1);
        const md::ProgramSource ps = md::assemble(reg, config_of(sim));
        const std::uint64_t h = fnv1a64(ps.text);
        INFO("hash " << hex(h));
        CHECK(h == kFrozen[i]);
        CHECK_FALSE(has(ps.text, "wale"));
    }
}
