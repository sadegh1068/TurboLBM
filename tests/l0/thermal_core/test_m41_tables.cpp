#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"

using namespace turbolbm::model;

namespace {

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

ModelConfig one_set(const char* lattice, const char* streaming, bool force) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, streaming, "boundary.wall", "collision.srt"};
    if (force) c.modules.push_back("force.uniform");
    c.modules.push_back("output.fields");
    c.storage["f"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    const bool d3 = std::string(lattice) != "d2q9";
    c.block = BlockGeometry{d3 ? std::array<std::uint32_t, 3>{12, 10, 8} : std::array<std::uint32_t, 3>{16, 16, 1}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    if (force) c.params["body_force"] = ParamValue{{1e-5, -2e-5, d3 ? 1.5e-5 : 0.0}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModelConfig thermal(bool d3) {
    ModelConfig c = one_set(d3 ? "d3q19" : "d2q9", "streaming.inplace", true);
    c.modules.insert(c.modules.end() - 1, d3 ? "thermal.d3q7" : "thermal.d2q5");
    c.storage["g"] = Elem::f32;
    c.derived_outputs = {"rho", "u", "T"};
    c.params["tau_T"] = ParamValue{{0.8}, false};
    c.params["beta"] = ParamValue{{0.01}, false};
    c.params["gravity"] = ParamValue{{0.0, d3 ? 0.0 : -1.0, d3 ? -1.0 : 0.0}, false};
    c.params["T0"] = ParamValue{{1.0}, false};
    c.params["T_ref"] = ParamValue{{1.0}, false};
    return c;
}

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (const unsigned char ch : s) {
        h ^= ch;
        h *= 1099511628211ull;
    }
    return h;
}

struct Frozen {
    const char* name;
    ModelConfig cfg;
};
std::vector<Frozen> frozen_models() {
    std::vector<Frozen> v;
    v.push_back({"d3q19_srt_force_inplace", one_set("d3q19", "streaming.inplace", true)});
    v.push_back({"d3q19_srt_force_two_array", one_set("d3q19", "streaming.two_array", true)});
    v.push_back({"d2q9_srt_noforce_inplace", one_set("d2q9", "streaming.inplace", false)});
    return v;
}

std::string env_value(const char* name) {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv(name)) v = env;
#endif
    return v;
}

std::string frozen_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m4_1_text_hashes.txt"; }

std::string hex(std::uint64_t h) { return std::format("{:016x}", h); }

std::string line_with(const std::string& text, const std::string& head) {
    const std::size_t a = text.find(head);
    if (a == std::string::npos) return "";
    const std::size_t b = text.find('\n', a);
    return text.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

std::string expected_w_line(const char* name, const turbolbm::Lattice& lat, const std::string& prefix) {
    std::string t = "CONSTANT float " + prefix + "W[" + std::to_string(lat.q) + "] = { ";
    for (int k = 0; k < lat.q; ++k) {
        const std::string a = std::format("{:a}", static_cast<float>(lat.w[static_cast<std::size_t>(k)]));
        t += (k ? ", " : "") + std::string("0x") + a + "f";
    }
    (void)name;
    return t + " };";
}

}

TEST_CASE("thermal lattice tables: weights, c_s,T^2 and the pairing rule") {
    const turbolbm::Lattice& d3 = turbolbm::lattice("d3q7");
    CHECK(d3.q == 7);
    CHECK(d3.dim == 3);
    CHECK(d3.cs2 == 0.25);
    CHECK(d3.w[0] == 0.25);
    for (int k = 1; k < 7; ++k) CHECK(d3.w[static_cast<std::size_t>(k)] == 0.125);
    const turbolbm::Lattice& d2 = turbolbm::lattice("d2q5");
    CHECK(d2.q == 5);
    CHECK(d2.dim == 2);
    CHECK(d2.cs2 == doctest::Approx(1.0 / 3.0).epsilon(1e-15));
    CHECK(d2.w[0] == doctest::Approx(1.0 / 3.0).epsilon(1e-15));
    for (int k = 1; k < 5; ++k) CHECK(d2.w[static_cast<std::size_t>(k)] == doctest::Approx(1.0 / 6.0).epsilon(1e-15));
    for (const turbolbm::Lattice* L : {&d3, &d2}) {
        INFO("lattice " << std::string(L->name));
        double s0 = 0.0;
        double s1[3] = {0, 0, 0}, s2[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int k = 0; k < L->q; ++k) {
            const double w = L->w[static_cast<std::size_t>(k)];
            s0 += w;
            for (int a = 0; a < 3; ++a) {
                s1[a] += w * L->c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
                for (int b = 0; b < 3; ++b)
                    s2[a][b] += w * L->c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] * L->c[static_cast<std::size_t>(k)][static_cast<std::size_t>(b)];
            }
        }
        CHECK(s0 == doctest::Approx(1.0).epsilon(1e-15));
        for (int a = 0; a < 3; ++a) {
            CHECK(std::fabs(s1[a]) < 1e-15);
            for (int b = 0; b < 3; ++b) CHECK(s2[a][b] == doctest::Approx(a == b && a < L->dim ? L->cs2 : 0.0).epsilon(1e-15).scale(1.0));
        }
        CHECK(L->opp[0] == 0);
        for (int k = 1; k < L->q; k += 2) {
            CHECK(L->opp[static_cast<std::size_t>(k)] == k + 1);
            CHECK(L->opp[static_cast<std::size_t>(k + 1)] == k);
        }
    }
}

TEST_CASE("tables of the second population set: g_Q, g_CX, g_CY, g_CZ, g_W, first set unprefixed") {
    const ModuleRegistry reg = load();
    for (const bool d3 : {true, false}) {
        const turbolbm::Lattice& hydro = turbolbm::lattice(d3 ? "d3q19" : "d2q9");
        const turbolbm::Lattice& scal = turbolbm::lattice(d3 ? "d3q7" : "d2q5");
        INFO("thermal lattice " << std::string(scal.name));
        const ProgramSource ps = assemble(reg, thermal(d3));
        const std::string& t = ps.text;
        CHECK(t.find("#define Q " + std::to_string(hydro.q)) != std::string::npos);
        CHECK(t.find("#define g_Q " + std::to_string(scal.q)) != std::string::npos);
        CHECK(line_with(t, "CONSTANT float W[") == expected_w_line("W", hydro, ""));
        CHECK(line_with(t, "CONSTANT float g_W[") == expected_w_line("g_W", scal, "g_"));
        for (int a = 0; a < (d3 ? 3 : 2); ++a) {
            const char axis = static_cast<char>('X' + a);
            std::string expect = std::string("CONSTANT int g_C") + axis + "[" + std::to_string(scal.q) + "] = { ";
            for (int k = 0; k < scal.q; ++k) expect += (k ? ", " : "") + std::to_string(scal.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]);
            expect += " };";
            CHECK(line_with(t, std::string("CONSTANT int g_C") + axis + "[") == expect);
        }
        if (t.find("g_OPP[") != std::string::npos) {
            std::string expect = "CONSTANT int g_OPP[" + std::to_string(scal.q) + "] = { ";
            for (int k = 0; k < scal.q; ++k) expect += (k ? ", " : "") + std::to_string(scal.opp[static_cast<std::size_t>(k)]);
            CHECK(line_with(t, "CONSTANT int g_OPP[") == expect + " };");
        }
        CHECK(t.find("CONSTANT float W[") == t.rfind("CONSTANT float W["));
        CHECK(t.find("#define Q ") == t.rfind("#define Q "));
    }
}

TEST_CASE("the text of a one-set model is byte-identical to the earlier text (frozen hashes; negative control: a prefixed first set)") {
    const ModuleRegistry reg = load();
    std::map<std::string, std::string> golden;
    {
        std::ifstream in(frozen_path());
        REQUIRE_MESSAGE(in.good(), "missing " << frozen_path());
        std::string name, h;
        while (in >> name >> h) golden[name] = h;
    }
    for (const Frozen& m : frozen_models()) {
        INFO("model " << m.name);
        const ProgramSource ps = assemble(reg, m.cfg);
        REQUIRE(golden.count(m.name) == 1);
        CHECK(hex(fnv1a(ps.text)) == golden[m.name]);
        std::string prefixed = ps.text;
        const char* const swaps[3][2] = {{"CONSTANT float W[", "CONSTANT float f_W["}, {"CONSTANT int CX[", "CONSTANT int f_CX["}, {"#define Q ", "#define f_Q "}};
        for (const auto& sw : swaps) {
            const std::size_t p = prefixed.find(sw[0]);
            if (p == std::string::npos) {
                REQUIRE(std::string(sw[0]) != "#define Q ");
                continue;
            }
            prefixed.replace(p, std::string(sw[0]).size(), sw[1]);
        }
        CHECK(hex(fnv1a(prefixed)) != golden[m.name]);
    }
}

TEST_CASE("freeze one-set text hashes" * doctest::skip(env_value("TURBOLBM_M41_FREEZE_OUT").empty())) {
    const ModuleRegistry reg = load();
    const std::string out_path = env_value("TURBOLBM_M41_FREEZE_OUT");
    REQUIRE_FALSE(out_path.empty());
    std::ofstream out(out_path);
    REQUIRE(out.good());
    for (const Frozen& m : frozen_models()) out << m.name << " " << hex(fnv1a(assemble(reg, m.cfg).text)) << "\n";
}
