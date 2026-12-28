#include <ostream>

#include <doctest/doctest.h>

#include <cctype>
#include <fstream>
#include <iterator>

#include "rgl_2_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_rgl2;

namespace {

using turbolbm::test::lower;

std::string find_line(const std::string& d, const std::vector<std::string>& tokens) {
    for (const std::string& l : lines_of(d)) {
        const std::string t = lower(l);
        bool all = true;
        for (const std::string& k : tokens) all = all && txt_has(t, lower(k));
        if (all) return l;
    }
    return "";
}

std::size_t add_read(std::string& toml, const std::string& pass, const std::string& text) {
    std::size_t edits = 0, from = 0;
    while (true) {
        const std::size_t name_at = toml.find("\"" + pass + "\"", from);
        if (name_at == std::string::npos) break;
        const std::size_t reads_at = toml.find("reads", name_at);
        if (reads_at == std::string::npos) break;
        const std::size_t b = toml.find('[', reads_at);
        if (b == std::string::npos) break;
        toml.insert(b + 1, text);
        ++edits;
        from = b + text.size() + 1;
    }
    return edits;
}

struct Outcome {
    bool thrown = false;
    std::string message;
};

Outcome attempt(const Setup& s, const std::string& kind, const std::function<void(ol::Options&)>& tweak = {}, const std::function<void(ol::Simulation&)>& more = {}) {
    Outcome r;
    try {
        ol::Options o = reg_options(s, kind, std::nullopt);
        if (tweak) tweak(o);
        ol::Simulation sim(o);
        declare(sim, s);
        if (more) more(sim);
        sim.finalize();
    } catch (const std::exception& e) {
        r.thrown = true;
        r.message = e.what();
    }
    return r;
}

Setup small() {
    Setup s;
    s.shape = {16, 12, 4};
    s.wale = std::nullopt;
    return s;
}

}

TEST_CASE("describe lines: operator line with sigma and the third-order set, the pass line derived from its declaration, the state line, the lag and the hyperviscosity estimate; RR only the operator line") {
    const Setup s = reg_box();
    ol::Simulation sim = make_reg(s, "HRR", 0.9);
    const std::string d = sim.describe();
    INFO(d);
    const std::string op = find_line(d, {"hrr", "0.9", "third"});
    CHECK_MESSAGE(!op.empty(), "no operator line with hrr, sigma 0.9 and the third-order set");
    CHECK_MESSAGE(!find_line(d, {"hrr", "second order"}).empty(), "no operator line that says the equilibrium is of second order");
    const std::string pass = find_line(d, {"reg_strain", "cells(kind:fluid)", "reads", "writes", "reg_s", "pins the writing flavour"});
    REQUIRE_MESSAGE(!pass.empty(), "no pass line with reg_strain, the domain cells(kind:fluid), reads, writes reg_s and 'pins the writing flavour'");
    CHECK(txt_has(pass, "celltype"));
    CHECK_MESSAGE((txt_has(pass, " B per cell") || txt_has(pass, "bytes per cell") || txt_has(pass, "B/cell")), "no byte figure in the pass line: " << pass);
    CHECK_MESSAGE(!find_line(d, {"reg_s", "checkpointed"}).empty(), "no state line (reg_s, checkpointed)");
    CHECK_MESSAGE(!find_line(d, {"lag"}).empty(), "no line that states the one-step lag of the strain");
    const std::string hyper = find_line(d, {"hyperviscosity"});
    CHECK_MESSAGE((txt_has(hyper, "0.020") || txt_has(hyper, "0.0204") || txt_has(hyper, "0.02 ")), "no hyperviscosity estimate (0.020 (1 - sigma) / sigma) in: " << hyper);
    {
        ol::Simulation s95 = make_reg(s, "HRR", 0.95);
        const std::string d95 = s95.describe();
        CHECK_MESSAGE(!find_line(d95, {"hrr", "0.95", "third"}).empty(), "the operator line does not show sigma 0.95");
    }
    CHECK_FALSE(txt_has(pass, "P.omega"));
    const fs::path tree = out_dir("reg_describe_tree") / "modules";
    std::error_code ec;
    fs::remove_all(tree, ec);
    fs::create_directories(tree.parent_path());
    fs::copy(fs::path(TURBOLBM_SOURCE_DIR) / "modules", tree, fs::copy_options::recursive);
    const fs::path manifest = tree / "collision" / "hrr" / "module.toml";
    std::string toml;
    {
        std::ifstream in(manifest, std::ios::binary);
        REQUIRE_MESSAGE(in.good(), "cannot read " << manifest.string());
        toml.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    REQUIRE(add_read(toml, "reg_strain", "\"P.omega\", ") >= 1u);
    {
        std::ofstream out(manifest, std::ios::binary);
        out << toml;
    }
    ol::Options o = reg_options(s, "HRR", 0.9);
    o.modules_dir = tree;
    ol::Simulation sim2(o);
    declare(sim2, s);
    const std::string line2 = find_line(sim2.describe(), {"reg_strain", "cells(kind:fluid)", "reads"});
    CHECK_MESSAGE(txt_has(line2, "P.omega"), "the edited declaration (P.omega added to the reads of reg_strain) is not in the line: " << line2);

    {
        ol::Simulation rr = make_reg(s, "RR");
        const std::string dr = rr.describe();
        INFO(dr);
        CHECK_MESSAGE(!find_line(dr, {"rr", "third"}).empty(), "no operator line for RR");
        CHECK_FALSE(txt_has(dr, "reg_strain"));
        CHECK_FALSE(txt_has(dr, "reg_sigma"));
        CHECK_MESSAGE(find_line(dr, {"hyperviscosity"}).empty(), "an RR describe() states a hyperviscosity");
        CHECK_MESSAGE(find_line(dr, {"reg_s", "checkpointed"}).empty(), "an RR describe() has a state line for reg_s");
    }
}

TEST_CASE("refusals at finalisation: D3Q15, D3Q27, free surface, thermal, particles, a moving body and two blocks with HRR name its requirement code; the same boxes with SRT are accepted") {
    struct Row {
        const char* what;
        std::function<void(Setup&)> setup;
        std::function<void(ol::Options&)> tweak;
        std::function<void(ol::Simulation&)> more;
        bool hrr_only;
    };
    const auto moving_sphere = [](ol::Simulation& sim) {
        ol::ShapeSpec sh;
        sh.type = "Sphere";
        sh.args = {{"center", {8.0, 6.0, 2.0}}, {"radius", {2.0}}};
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
        sim.geometry_add_moving(sh, m);
    };
    const std::vector<Row> rows = {
        {"D3Q15", [](Setup& s) { s.lattice = "D3Q15"; }, {}, {}, false},
        {"D3Q27", [](Setup& s) { s.lattice = "D3Q27"; }, {}, {}, false},
        {"free surface", {}, [](ol::Options& o) { o.free_surface = ol::FreeSurface{}; }, {}, false},
        {"thermal (a second population set)", {}, [](ol::Options& o) { ol::Thermal t; t.alpha = 0.05; o.thermal = t; }, {}, false},
        {"particles", {}, [](ol::Options& o) { ol::Particles p; p.coupling = "one_way"; o.particles.push_back(p); }, {}, false},
        {"a moving body", {}, {}, moving_sphere, false},
        {"two blocks", {}, [](ol::Options& o) { o.blocks = {2, 1, 1}; }, {}, true},
    };
    for (const Row& r : rows) {
        INFO(std::string(r.what));
        Setup s = small();
        if (r.setup) r.setup(s);
        {
            const Outcome c = attempt(s, "SRT", r.tweak, r.more);
            CHECK_MESSAGE(!c.thrown, std::string(r.what) << " with SRT refused: " << c.message);
        }
        for (const char* kind : {"HRR", "RR"}) {
            if (r.hrr_only && std::string(kind) == "RR") continue;
            const Outcome o = attempt(s, kind, r.tweak, r.more);
            CHECK_MESSAGE(o.thrown, std::string(r.what) << " with " << kind << " was accepted");
            if (o.thrown) CHECK_MESSAGE(txt_has(o.message, "REG-13"), std::string(r.what) << " with " << kind << ": " << o.message);
        }
    }
    {
        Setup s = small();
        s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        s.wale = 0.5;
        for (const char* kind : {"RR", "HRR"}) {
            const Outcome o = attempt(s, kind);
            CHECK_MESSAGE(!o.thrown, std::string(kind) << " with a body force and WALE refused: " << o.message);
        }
        Setup t = small();
        t.smag = 0.1;
        for (const char* kind : {"RR", "HRR"}) {
            const Outcome o = attempt(t, kind);
            CHECK_MESSAGE(!o.thrown, std::string(kind) << " with Smagorinsky refused: " << o.message);
        }
    }
}
