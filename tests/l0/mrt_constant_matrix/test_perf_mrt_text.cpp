#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "assembler/m17b_support.hpp"
#include "model/assembler/assembler.hpp"
#include "model/collision/mrt.hpp"
#include "regularized/rgl_1_rig.hpp"
#include "sim/bench/bench.hpp"
#include "sim/bench/m114.hpp"
#include "../../common/text_util.hpp"

namespace {

namespace md = turbolbm::model;
namespace bn = turbolbm::sim::bench;
using turbolbm_rgl1::ol::Simulation;

const md::ModuleRegistry& reg() {
    static const md::ModuleRegistry r = turbolbm_m17b::registry_with();
    return r;
}

bool has(const std::string& s, const std::string& t) { return s.find(t) != std::string::npos; }

using turbolbm::test::count_of;

md::ModelConfig mrt_config(const char* lattice, bool force, double viscosity = 0.05) {
    const bool two_d = std::string(lattice) == "D2Q9";
    turbolbm_rgl1::ol::Options o = turbolbm_rgl1::options(two_d ? std::array<std::uint32_t, 3>{32, 24, 1} : std::array<std::uint32_t, 3>{16, 12, 4}, lattice, "MRT");
    o.collision.viscosity = viscosity;
    Simulation sim(o);
    if (force) sim.add_body_force({1e-5, 0.0, 0.0});
    return turbolbm_rgl1::config_of(sim);
}

struct ArrayBlock {
    std::size_t n = 0;
    std::vector<std::uint32_t> bits;
    std::vector<std::size_t> per_line;
};

std::vector<ArrayBlock> array_blocks(const std::string& text, const std::string& name) {
    std::vector<ArrayBlock> out;
    const std::string head = "const float p_" + name + "[";
    for (std::size_t p = text.find(head); p != std::string::npos; p = text.find(head, p + 1)) {
        ArrayBlock b;
        b.n = static_cast<std::size_t>(std::strtoull(text.c_str() + p + head.size(), nullptr, 10));
        const std::size_t open = text.find("= {", p);
        const std::size_t close = text.find("};", open);
        REQUIRE(open != std::string::npos);
        REQUIRE(close != std::string::npos);
        const std::string body = text.substr(open + 3, close - open - 3);
        std::size_t line_start = 0;
        while (line_start < body.size()) {
            std::size_t line_end = body.find('\n', line_start);
            if (line_end == std::string::npos) line_end = body.size();
            const std::string line = body.substr(line_start, line_end - line_start);
            std::size_t on_line = 0;
            std::size_t i = 0;
            while (i < line.size()) {
                while (i < line.size() && (line[i] == ' ' || line[i] == ',' || line[i] == '\r' || line[i] == '\t')) ++i;
                if (i >= line.size()) break;
                std::size_t j = i;
                while (j < line.size() && line[j] != ',' && line[j] != ' ') ++j;
                std::string lit = line.substr(i, j - i);
                CHECK_MESSAGE(lit.size() > 3, "literal '" << lit << "'");
                CHECK_MESSAGE(has(lit, "0x"), "not a hexadecimal literal: '" << lit << "'");
                CHECK_MESSAGE(lit.back() == 'f', "no float suffix: '" << lit << "'");
                if (!lit.empty() && lit.back() == 'f') lit.pop_back();
                b.bits.push_back(std::bit_cast<std::uint32_t>(std::strtof(lit.c_str(), nullptr)));
                ++on_line;
                i = j;
            }
            if (on_line > 0) b.per_line.push_back(on_line);
            line_start = line_end + 1;
        }
        out.push_back(std::move(b));
    }
    return out;
}

std::vector<std::uint32_t> float_bits(const std::vector<double>& v) {
    std::vector<std::uint32_t> b;
    for (const double x : v) b.push_back(std::bit_cast<std::uint32_t>(static_cast<float>(x)));
    return b;
}

std::vector<std::string> signature_rows(const md::ProgramSource& ps) {
    std::vector<std::string> rows;
    for (const md::KernelInfo& k : ps.kernels)
        for (const md::KernelArg& a : k.args) rows.push_back(k.name + "|" + a.name + "|" + std::to_string(static_cast<int>(a.type)));
    return rows;
}

bool any_arg(const md::ProgramSource& ps, const std::string& name) {
    for (const md::KernelInfo& k : ps.kernels)
        for (const md::KernelArg& a : k.args)
            if (a.name == name) return true;
    return false;
}

std::string without_blocks(std::string text) {
    const std::string head = "const float p_mrt_q[";
    for (std::size_t p = text.find(head); p != std::string::npos; p = text.find(head, p)) {
        const std::size_t close = text.find("};", p);
        REQUIRE(close != std::string::npos);
        text.erase(p, close + 2 - p);
    }
    return text;
}

struct LatCase {
    const char* lattice;
    std::size_t q;
};
const LatCase kLats[] = {{"D2Q9", 9}, {"D3Q15", 15}, {"D3Q19", 19}};

}

TEST_CASE("front end: mrt_q is folded by default; the folded text has no p_mrt_q argument and the exact literals of the matrix, one row per line") {
    for (const LatCase& lc : kLats)
        for (const bool force : {false, true}) {
            INFO(lc.lattice << (force ? " with a body force" : " without a body force"));
            const md::ModelConfig cfg = mrt_config(lc.lattice, force);
            REQUIRE(cfg.params.count("mrt_q") == 1);
            const md::ParamValue& q = cfg.params.at("mrt_q");
            CHECK(q.fold);
            REQUIRE(q.v.size() == lc.q * lc.q);
            const md::ProgramSource ps = md::assemble(reg(), cfg);
            CHECK_FALSE(any_arg(ps, "p_mrt_q"));
            CHECK_FALSE(has(ps.text, "GLOBAL float* restrict p_mrt_q"));
            CHECK((has(ps.text, "mrt_collide_noforce") || has(ps.text, "mrt_collide")));
            const std::vector<ArrayBlock> blocks = array_blocks(ps.text, "mrt_q");
            REQUIRE_FALSE(blocks.empty());
            CHECK(blocks.size() == count_of(ps.text, "const float* mrt_q;"));
            const std::vector<std::uint32_t> expect = float_bits(q.v);
            for (const ArrayBlock& b : blocks) {
                CHECK(b.n == lc.q * lc.q);
                CHECK(b.bits == expect);
                REQUIRE(b.per_line.size() == lc.q);
                for (const std::size_t c : b.per_line) CHECK(c == lc.q);
            }
            CHECK(count_of(ps.text, "P.mrt_q[k * Q + l]") >= 1);
        }
}

TEST_CASE("opt-out: fold = false gives the buffer argument p_mrt_q and no constant array") {
    for (const LatCase& lc : kLats)
        for (const bool force : {false, true}) {
            INFO(lc.lattice << (force ? " with a body force" : " without a body force"));
            md::ModelConfig cfg = mrt_config(lc.lattice, force);
            cfg.params["mrt_q"].fold = false;
            const md::ProgramSource ps = md::assemble(reg(), cfg);
            CHECK(any_arg(ps, "p_mrt_q"));
            for (const md::KernelInfo& k : ps.kernels)
                for (const md::KernelArg& a : k.args)
                    if (a.name == "p_mrt_q") CHECK((a.type == turbolbm::ArgType::buffer_const));
            CHECK_FALSE(has(ps.text, "const float p_mrt_q["));
            CHECK_FALSE(has(ps.text, "const float* mrt_q;"));
        }
}

TEST_CASE("unfolded text unchanged: the buffer form of rgl_1 rows 5 and 6 hashes to the values before the package") {
    struct Row {
        const char* what;
        const char* lattice;
        std::array<std::uint32_t, 3> shape;
        bool force;
        std::uint64_t before;
    };
    const Row rows[] = {{"D3Q19 MRT", "D3Q19", {16, 12, 4}, false, 0x851ac9c59db478d2ull}, {"D2Q9 MRT with a body force", "D2Q9", {32, 24, 1}, true, 0xfa2194cf9a6713a0ull}};
    for (const Row& r : rows) {
        INFO(r.what);
        Simulation sim(turbolbm_rgl1::options(r.shape, r.lattice, "MRT"));
        if (r.force) sim.add_body_force({1e-5, 0.0, 0.0});
        md::ModelConfig cfg = turbolbm_rgl1::config_of(sim);
        REQUIRE(cfg.params.count("mrt_q") == 1);
        const std::string folded = md::assemble(reg(), cfg).text;
        cfg.params["mrt_q"].fold = false;
        const std::string unfolded = md::assemble(reg(), cfg).text;
        CHECK(turbolbm_m17b::fnv1a64(unfolded) == r.before);
        CHECK(turbolbm_m17b::fnv1a64(folded) != r.before);
    }
}

TEST_CASE("two matrices: the same kernels and arguments, the texts differ only in the constant arrays") {
    for (const LatCase& lc : kLats)
        for (const bool force : {false, true}) {
            INFO(lc.lattice << (force ? " with a body force" : " without a body force"));
            const md::ModelConfig a = mrt_config(lc.lattice, force, 0.05);
            md::ModelConfig b = a;
            md::MrtRates rates;
            rates.omega = 1.2;
            rates.preset = md::MrtPreset::unity;
            b.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(turbolbm::lattice(lc.q == 9 ? "d2q9" : (lc.q == 15 ? "d3q15" : "d3q19")), rates), true};
            REQUIRE(b.params.at("mrt_q").v != a.params.at("mrt_q").v);
            const md::ProgramSource pa = md::assemble(reg(), a), pb = md::assemble(reg(), b);
            CHECK(pa.text != pb.text);
            CHECK(signature_rows(pa) == signature_rows(pb));
            CHECK(without_blocks(pa.text) == without_blocks(pb.text));
            const std::vector<ArrayBlock> bb = array_blocks(pb.text, "mrt_q");
            REQUIRE_FALSE(bb.empty());
            for (const ArrayBlock& x : bb) CHECK(x.bits == float_bits(b.params.at("mrt_q").v));
            md::ModelConfig u = a;
            u.params["mrt_q"].fold = false;
            const md::ProgramSource pu = md::assemble(reg(), u);
            std::vector<std::string> rows_u = signature_rows(pu), rows_a = signature_rows(pa);
            std::size_t extra = 0;
            for (const std::string& r : rows_u) extra += has(r, "|p_mrt_q|") ? 1u : 0u;
            CHECK(extra >= 1);
            CHECK(rows_u.size() == rows_a.size() + extra);
        }
}

TEST_CASE("folded matrix values: negative zero, subnormal and tiny entries are exact literals") {
    md::ModelConfig cfg = mrt_config("D2Q9", false);
    std::vector<double>& v = cfg.params["mrt_q"].v;
    REQUIRE(v.size() == 81);
    v[1] = -0.0;
    v[2] = 1e-40;
    v[3] = 0.1;
    v[4] = -1.0 / 3.0;
    v[80] = 3.0e38;
    const md::ProgramSource ps = md::assemble(reg(), cfg);
    const std::vector<ArrayBlock> blocks = array_blocks(ps.text, "mrt_q");
    REQUIRE_FALSE(blocks.empty());
    for (const ArrayBlock& b : blocks) CHECK(b.bits == float_bits(v));
}

TEST_CASE("folded mrt_q of the wrong length is refused at assembly") {
    md::ModelConfig cfg = mrt_config("D3Q19", false);
    cfg.params["mrt_q"].v.pop_back();
    bool thrown = false;
    try {
        (void)md::assemble(reg(), cfg);
    } catch (const std::exception& e) {
        thrown = true;
        CHECK(has(e.what(), "mrt_q"));
    }
    CHECK(thrown);
}

TEST_CASE("bench: folded_* with --operator mrt folds the matrix, parity_* keeps the buffer; the literal variants still apply to the folded text") {
    for (const char* lattice : {"d2q9", "d3q15", "d3q19"})
        for (const char* storage : {"f32", "f16s"}) {
            INFO(lattice << " " << storage);
            const bn::RunExtras ex = bn::parse_run_extras({{"lattice", lattice}, {"operator", "mrt"}});
            const std::array<std::uint32_t, 3> box = {16, 16, std::string(lattice) == "d2q9" ? 1u : 16u};
            const bn::CaseSpec* folded = bn::find_case_spec(std::string("folded_") + storage);
            const bn::CaseSpec* parity = bn::find_case_spec(std::string("parity_") + storage);
            REQUIRE(folded != nullptr);
            REQUIRE(parity != nullptr);
            CHECK(folded->fold);
            CHECK_FALSE(parity->fold);
            md::ModelConfig cf = bn::make_config_ext(*folded, ex, box, md::LaunchShape::linear);
            md::ModelConfig cp = bn::make_config_ext(*parity, ex, box, md::LaunchShape::linear);
            REQUIRE(cf.params.count("mrt_q") == 1);
            REQUIRE(cp.params.count("mrt_q") == 1);
            CHECK(cf.params.at("mrt_q").fold);
            CHECK_FALSE(cp.params.at("mrt_q").fold);
            CHECK(cf.params.at("mrt_q").v == cp.params.at("mrt_q").v);
            for (md::ModelConfig* c : {&cf, &cp})
                if (std::find(c->flavours.begin(), c->flavours.end(), md::Flavour::moments_only) == c->flavours.end()) c->flavours.push_back(md::Flavour::moments_only);
            const md::ProgramSource pf = md::assemble(reg(), cf), pp = md::assemble(reg(), cp);
            CHECK_FALSE(any_arg(pf, "p_mrt_q"));
            CHECK(any_arg(pp, "p_mrt_q"));
            for (const ArrayBlock& b : array_blocks(pf.text, "mrt_q")) CHECK(b.bits == float_bits(cf.params.at("mrt_q").v));
            bn::VariantInput in;
            in.q = static_cast<std::uint32_t>(turbolbm::lattice(lattice).q);
            for (const double x : cf.params.at("mrt_q").v) in.mrt_q.push_back(static_cast<float>(x));
            for (const char* variant : {"private_literals", "unrolled_literals"}) {
                INFO(variant);
                bn::VariantResult r;
                CHECK_NOTHROW(r = bn::apply_variant(variant, pf.text, in));
                CHECK(r.replacements >= 1);
                CHECK(r.text != pf.text);
            }
        }
}
