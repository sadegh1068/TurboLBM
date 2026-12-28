#include <ostream>

#include <doctest/doctest.h>

#include <iomanip>
#include <sstream>

#include "sgw_2_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_sgw2;

namespace {

using turbolbm::test::hex;

struct Outcome {
    bool thrown = false;
    std::string message;
};

Outcome attempt(const Setup& s, const std::function<void(ol::Options&)>& tweak = {}) {
    Outcome r;
    try {
        ol::Options o = options_of(s);
        if (tweak) tweak(o);
        ol::Simulation sim(o);
        declare(sim, s);
        sim.finalize();
    } catch (const std::exception& e) {
        r.thrown = true;
        r.message = e.what();
    }
    return r;
}

std::size_t index_of(const std::vector<std::string>& sec, const std::string& needle, std::size_t from = 0) {
    for (std::size_t i = from; i < sec.size(); ++i)
        if (txt_has(sec[i], needle)) return i;
    return sec.size();
}

Setup small(bool wale, double smag) {
    Setup s;
    s.shape = {16, 12, 4};
    s.wale = wale ? std::optional<double>(0.5) : std::nullopt;
    s.smag = smag;
    return s;
}

}

TEST_CASE("schedule: fused (writing, pinned by wale_nu) then wale_nu; nothing of the module in finalisation; wale_nu_t is 0 after set-up; no exchange is executed; no race error") {
    Setup s = box_of_test_2();
    ol::Simulation sim = make(s);
    const std::string d = sim.describe();
    INFO(d);
    const std::vector<std::string> lines = lines_of(d);
    const std::vector<std::string> writing = section(lines, "step class writing");
    REQUIRE_MESSAGE(!writing.empty(), "no step class writing");
    const std::size_t fused = index_of(writing, "fused ");
    const std::size_t pass = index_of(writing, "pass wale_nu:");
    REQUIRE_MESSAGE(fused < writing.size(), "no fused pass in the writing class");
    REQUIRE_MESSAGE(pass < writing.size(), "no pass wale_nu in the writing class");
    CHECK_MESSAGE(fused < pass, "wale_nu does not come after the fused pass");
    CHECK_MESSAGE(txt_has(writing[fused], "(writing)"), writing[fused]);
    CHECK_MESSAGE(txt_has(writing[pass], "domain cells(kind:fluid)"), writing[pass]);
    for (std::size_t i = fused + 1; i < pass; ++i)
        CHECK_MESSAGE(txt_has(writing[i], "exchange"), "a record between fused and wale_nu that is not an exchange: " << writing[i]);
    const std::vector<std::string> lean = section(lines, "step class lean");
    if (!lean.empty()) {
        const std::size_t lf = index_of(lean, "fused "), lp = index_of(lean, "pass wale_nu:");
        CHECK_MESSAGE((lf < lean.size() && lp < lean.size() && lf < lp), "the lean class does not run wale_nu after the fused pass");
    }
    CHECK_MESSAGE(txt_has(d, "exchange transport: none (one block)"), "an exchange is executed on the one block");
    std::string pins;
    for (const std::string& l : lines)
        if (l.rfind("writing pinned by:", 0) == 0) pins = l;
    CHECK_MESSAGE(txt_has(pins, "wale_nu"), "the writing flavour is not pinned by wale_nu: " << pins);
    for (const char* name : {"finalisation:", "on demand:"})
        for (const std::string& l : section(lines, name)) CHECK_MESSAGE(!(txt_has(l, "pass wale_nu") || txt_has(l, "mp_subgrid_wale")), name << " " << l);
    const std::vector<float> nu = read_nu(sim);
    std::size_t nonzero = 0;
    for (const float v : nu) nonzero += bits(v) != 0u ? 1u : 0u;
    CHECK_MESSAGE(nonzero == 0u, nonzero << " cells hold a wale_nu_t that is not +0.0 after set-up");
    const Field u = read_field(sim, "u");
    double umax = 0.0;
    for (const float v : u.v) umax = std::max(umax, static_cast<double>(std::fabs(v)));
    CHECK_MESSAGE(umax > 1e-3, "the initial velocity is zero: the check of WALE-8 cannot fail");
    sim.run(2);
    CHECK(sim.time() == 2u);
}

TEST_CASE("without the module the step sequence and the program text are those before the package (SRT run, Smagorinsky run)") {
    struct Row {
        const char* what;
        Setup setup;
    };
    const Row rows[] = {{"D3Q19 SRT without a subgrid model", small(false, 0.0)}, {"D3Q19 SRT with Smagorinsky", small(false, 0.1)}};
    const std::uint64_t kProgram[2] = {0x5363760a7c172e8cull, 0x4f572eb3725897b8ull};
    const std::uint64_t kSequence[2] = {0xe4eb3aa3a33cc6a0ull, 0xe4eb3aa3a33cc6a0ull};
    for (std::size_t i = 0; i < 2; ++i) {
        INFO(rows[i].what);
        ol::Simulation sim = make(rows[i].setup);
        const std::string prog = program_text(sim);
        const std::string seq = sequence_text(sim.describe());
        REQUIRE_FALSE(seq.empty());
        CHECK_MESSAGE(fnv1a64(prog) == kProgram[i], "program text: " << hex(fnv1a64(prog)));
        CHECK_MESSAGE(fnv1a64(seq) == kSequence[i], "step sequence: " << hex(fnv1a64(seq)));
        CHECK_FALSE(txt_has(prog, "wale"));
        CHECK_FALSE(txt_has(seq, "wale"));
    }
}

TEST_CASE("refusals at finalisation (the ones that need the assembled model): MRT, Smagorinsky together with WALE, a second population set name its requirement code") {
    {
        const Outcome r = attempt(small(true, 0.0));
        CHECK_MESSAGE(!r.thrown, "refused: " << r.message);
    }
    {
        const Outcome r = attempt(small(true, 0.0), [](ol::Options& o) { o.collision.kind = "MRT"; });
        CHECK_MESSAGE(r.thrown, "MRT with WALE was accepted");
        if (r.thrown) CHECK_MESSAGE(txt_has(r.message, "WALE-12"), r.message);
    }
    {
        const Outcome r = attempt(small(true, 0.1));
        CHECK_MESSAGE(r.thrown, "WALE together with Smagorinsky was accepted");
        if (r.thrown) CHECK_MESSAGE(txt_has(r.message, "WALE-12"), r.message);
    }
    {
        const Outcome r = attempt(small(true, 0.0), [](ol::Options& o) {
            ol::Thermal t;
            t.alpha = 0.05;
            o.thermal = t;
        });
        CHECK_MESSAGE(r.thrown, "WALE with a second population set (thermal) was accepted");
        if (r.thrown) CHECK_MESSAGE(txt_has(r.message, "WALE-12"), r.message);
    }
}

namespace {

std::string wale_line(const std::string& d, const std::vector<std::string>& needles) {
    for (const std::string& l : lines_of(d)) {
        if (!txt_has(l, "subgrid.wale:")) continue;
        bool all = true;
        for (const std::string& n : needles) all = all && txt_has(l, n);
        if (all) return l;
    }
    return "";
}

bool reads_array_of(const std::string& toml, const std::string& pass, std::size_t& open_bracket) {
    const std::size_t name_at = toml.find("\"" + pass + "\"");
    if (name_at == std::string::npos) return false;
    const std::size_t reads_at = toml.find("reads", name_at);
    if (reads_at == std::string::npos) return false;
    const std::size_t b = toml.find('[', reads_at);
    if (b == std::string::npos) return false;
    open_bracket = b;
    return true;
}

}

TEST_CASE("describe lines: model, gradient and lag, the pass line derived from its declaration, the fragment, the state, the samples") {
    const Setup s = box_of_test_2();
    ol::Simulation sim = make(s);
    const std::string d = sim.describe();
    INFO(d);
    CHECK_MESSAGE(!wale_line(d, {"C_w 0.5"}).empty(), "no subgrid.wale line with the model and C_w 0.5");
    CHECK_MESSAGE(!wale_line(d, {"gradient", "lag"}).empty(), "no subgrid.wale line with the gradient and the one-step lag");
    const std::string pass = wale_line(d, {"pass wale_nu"});
    REQUIRE_MESSAGE(!pass.empty(), "no subgrid.wale line for the pass wale_nu");
    CHECK(txt_has(pass, "cells(kind:fluid)"));
    CHECK(txt_has(pass, "reads"));
    CHECK(txt_has(pass, "writes"));
    CHECK(txt_has(pass, "wale_nu_t"));
    CHECK_MESSAGE(txt_has(pass, "pins the writing flavour"), pass);
    CHECK_MESSAGE((txt_has(pass, " B per cell") || txt_has(pass, "bytes per cell")), "no byte figure in the pass line: " << pass);
    CHECK_MESSAGE(!wale_line(d, {"fragment wale_relax"}).empty(), "no subgrid.wale line for the fragment wale_relax");
    CHECK_MESSAGE(!wale_line(d, {"wale_nu_t", "checkpointed"}).empty(), "no subgrid.wale state line (wale_nu_t, checkpointed)");
    CHECK_MESSAGE(!wale_line(d, {"nu_t samples"}).empty(), "no subgrid.wale samples line");
    CHECK_MESSAGE(!txt_has(d, "open faces: the face relaxation time"), "the open-boundary line is present without boundary.open");
    CHECK_FALSE(txt_has(pass, "P.omega"));
    const fs::path tree = out_dir("wale_describe_tree") / "modules";
    std::error_code ec;
    fs::remove_all(tree, ec);
    fs::create_directories(tree.parent_path());
    fs::copy(fs::path(TURBOLBM_SOURCE_DIR) / "modules", tree, fs::copy_options::recursive);
    const fs::path manifest = tree / "subgrid" / "wale" / "module.toml";
    std::string toml;
    {
        std::ifstream in(manifest, std::ios::binary);
        REQUIRE_MESSAGE(in.good(), "cannot read " << manifest.string());
        toml.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    std::size_t at = 0;
    REQUIRE(reads_array_of(toml, "wale_nu", at));
    toml.insert(at + 1, "\"P.omega\", ");
    {
        std::ofstream out(manifest, std::ios::binary);
        out << toml;
    }
    ol::Options o = options_of(s);
    o.modules_dir = tree;
    ol::Simulation sim2(o);
    declare(sim2, s);
    const std::string line2 = wale_line(sim2.describe(), {"pass wale_nu"});
    CHECK_MESSAGE(txt_has(line2, "P.omega"), "the edited declaration (P.omega added to the reads of wale_nu) is not in the line: " << line2);
}
