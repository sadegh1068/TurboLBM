#include <ostream>

#include <doctest/doctest.h>

#include <cstdio>
#include <iomanip>
#include <sstream>

#include "rgl_2_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_rgl2;

namespace {

using turbolbm::test::hex;

std::size_t index_of(const std::vector<std::string>& sec, const std::string& needle, std::size_t from = 0) {
    for (std::size_t i = from; i < sec.size(); ++i)
        if (txt_has(sec[i], needle)) return i;
    return sec.size();
}

Setup small() {
    Setup s;
    s.shape = {16, 12, 4};
    s.wale = std::nullopt;
    return s;
}

ol::FaceCondition open_cond() {
    ol::FaceCondition c;
    c.kind = "CharacteristicBoundary";
    c.density = 1.0;
    return c;
}

}

TEST_CASE("without the modules the program text and the step sequence are those before the package (SRT, Smagorinsky, TRT, MRT, WALE, open faces)") {
    struct Row {
        const char* what;
        Setup setup;
    };
    std::vector<Row> rows;
    rows.push_back({"D3Q19 SRT without a subgrid model", small()});
    {
        Setup s = small();
        s.smag = 0.1;
        rows.push_back({"D3Q19 SRT with Smagorinsky", s});
    }
    {
        Setup s = small();
        s.collision = "TRT";
        rows.push_back({"D3Q19 TRT", s});
    }
    {
        Setup s = small();
        s.collision = "MRT";
        rows.push_back({"D3Q19 MRT", s});
    }
    rows.push_back({"the open-face WALE configuration: the box of test 2 with WALE", box_of_test_2()});
    {
        Setup s = small();
        s.collision = "TRT";
        s.wale = 0.5;
        s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
        rows.push_back({"D3Q19 TRT with WALE and a body force", s});
    }
    {
        Setup s = small();
        s.faces = {{"x-", open_cond()}, {"x+", open_cond()}};
        rows.push_back({"D3Q19 SRT with open faces x- and x+", s});
        s.wale = 0.5;
        rows.push_back({"D3Q19 SRT with open faces and WALE", s});
    }
    const std::uint64_t kProgram[] = {0x5363760a7c172e8cull, 0x4f572eb3725897b8ull, 0x71ea0a1ce6a0e376ull, 0xdfd8318b3948bd38ull, 0xb478b94b437f179bull, 0x68847f4c1f4a977aull, 0x7b548a411dd30f01ull, 0x8e837a3637d3d9d3ull};
    const std::uint64_t kSequence[] = {0xe4eb3aa3a33cc6a0ull, 0xe4eb3aa3a33cc6a0ull, 0xe4eb3aa3a33cc6a0ull, 0xe4eb3aa3a33cc6a0ull, 0xbc8c8fcf909cdb7bull, 0x0fd5630074f2cc24ull, 0x7716eb158186b7caull, 0x52ad6d565d70433aull};
    REQUIRE(rows.size() == sizeof kProgram / sizeof kProgram[0]);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        INFO("row " << i << ": " << rows[i].what);
        ol::Simulation sim = make(rows[i].setup);
        const std::string prog = program_text(sim);
        const std::string seq = sequence_text(sim.describe());
        REQUIRE_FALSE(seq.empty());
        if (kProgram[i] == 0ull) std::printf("FROZEN row %zu program %s sequence %s\n", i, hex(fnv1a64(prog)).c_str(), hex(fnv1a64(seq)).c_str());
        CHECK_MESSAGE(fnv1a64(prog) == kProgram[i], "program text: " << hex(fnv1a64(prog)));
        CHECK_MESSAGE(fnv1a64(seq) == kSequence[i], "step sequence: " << hex(fnv1a64(seq)));
        CHECK_FALSE(txt_has(prog, "reg_strain"));
        CHECK_FALSE(txt_has(prog, "reg_sigma"));
        CHECK_FALSE(txt_has(seq, "reg_strain"));
    }
}

TEST_CASE("schedule: fused (writing, pinned by reg_strain) then reg_strain; nothing of the module in finalisation; reg_s is +0.0 after set-up; RR has no pass and pins nothing; with WALE both passes follow fused") {
    {
        const Setup s = []() {
            Setup t = reg_box();
            return t;
        }();
        ol::Simulation sim = make_reg(s, "HRR", 0.9);
        const std::string d = sim.describe();
        INFO(d);
        const std::vector<std::string> lines = lines_of(d);
        const std::vector<std::string> writing = section(lines, "step class writing");
        REQUIRE_MESSAGE(!writing.empty(), "no step class writing");
        const std::size_t fused = index_of(writing, "fused ");
        const std::size_t pass = index_of(writing, "pass reg_strain:");
        REQUIRE_MESSAGE(fused < writing.size(), "no fused pass in the writing class");
        REQUIRE_MESSAGE(pass < writing.size(), "no pass reg_strain in the writing class");
        CHECK_MESSAGE(fused < pass, "reg_strain does not come after the fused pass");
        CHECK_MESSAGE(txt_has(writing[fused], "(writing)"), writing[fused]);
        CHECK_MESSAGE(txt_has(writing[pass], "domain cells(kind:fluid)"), writing[pass]);
        for (std::size_t i = fused + 1; i < pass; ++i) CHECK_MESSAGE(txt_has(writing[i], "exchange"), "a record between fused and reg_strain that is not an exchange: " << writing[i]);
        const std::vector<std::string> lean = section(lines, "step class lean");
        if (!lean.empty()) {
            const std::size_t lf = index_of(lean, "fused "), lp = index_of(lean, "pass reg_strain:");
            CHECK_MESSAGE((lf < lean.size() && lp < lean.size() && lf < lp), "the lean class does not run reg_strain after the fused pass");
        }
        CHECK_MESSAGE(txt_has(d, "exchange transport: none (one block)"), "an exchange is executed on the one block");
        std::string pins;
        for (const std::string& l : lines)
            if (l.rfind("writing pinned by:", 0) == 0) pins = l;
        CHECK_MESSAGE(txt_has(pins, "reg_strain"), "the writing flavour is not pinned by reg_strain: " << pins);
        for (const char* name : {"finalisation:", "on demand:"})
            for (const std::string& l : section(lines, name)) CHECK_MESSAGE(!txt_has(l, "pass reg_strain"), name << " " << l);
        CHECK_MESSAGE(nonzero_bits(read_reg_s(sim)) == 0u, "reg_s is not +0.0 after set-up");
        double umax = 0.0;
        for (const float v : read_field(sim, "u").v) umax = std::max(umax, static_cast<double>(std::fabs(v)));
        CHECK_MESSAGE(umax > 1e-3, "the initial velocity is zero: the check cannot fail");
        sim.run(2);
        CHECK(sim.time() == 2u);
        CHECK_MESSAGE(nonzero_bits(read_reg_s(sim)) > 0u, "reg_s is still zero after two steps");
    }
    {
        ol::Simulation sim = make_reg(reg_box(), "RR");
        const std::string d = sim.describe();
        INFO(d);
        CHECK_MESSAGE(!txt_has(d, "reg_strain"), "RR has a pass reg_strain");
        std::string pins;
        for (const std::string& l : lines_of(d))
            if (l.rfind("writing pinned by:", 0) == 0) pins = l;
        CHECK_MESSAGE(!txt_has(pins, "reg"), "RR pins the writing flavour: " << pins);
    }
    {
        Setup s = reg_box();
        s.wale = 0.5;
        ol::Simulation sim = make_reg(s, "HRR", 0.9);
        const std::string d = sim.describe();
        INFO(d);
        const std::vector<std::string> writing = section(lines_of(d), "step class writing");
        const std::size_t fused = index_of(writing, "fused "), a = index_of(writing, "pass wale_nu:"), b = index_of(writing, "pass reg_strain:");
        REQUIRE(fused < writing.size());
        REQUIRE_MESSAGE(a < writing.size(), "no pass wale_nu");
        REQUIRE_MESSAGE(b < writing.size(), "no pass reg_strain");
        CHECK(fused < a);
        CHECK(fused < b);
        std::string pins;
        for (const std::string& l : lines_of(d))
            if (l.rfind("writing pinned by:", 0) == 0) pins = l;
        CHECK_MESSAGE((txt_has(pins, "wale_nu") && txt_has(pins, "reg_strain")), "both passes pin the writing flavour: " << pins);
        sim.run(2);
        CHECK(sim.time() == 2u);
    }
}
