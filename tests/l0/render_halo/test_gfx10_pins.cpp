#include "m6_1a_iface.hpp"

#include <xxhash.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m6_1a;
using turbolbm_m17b::config;
using turbolbm_m17b::kD3Q19;
using turbolbm_m17b::kThree;

namespace {

struct Row {
    std::string label;
    md::ModelConfig cfg;
};

void set_block(md::ModelConfig& cfg, const md::ModuleRegistry& reg, bool split) {
    if (!split) {
        cfg.block = md::BlockGeometry{{16, 12, 8}, {false, false, false}, 0};
        return;
    }
    md::ModelConfig probe = cfg;
    probe.block = md::BlockGeometry{{16, 12, 8}, {false, false, false}, 0};
    std::uint32_t h = 1;
    const md::ModelRegistry probed = md::build_registry(md::resolve(reg, probe), probe);
    for (const md::FieldSpec& f : probed.fields.fields())
        if (f.halo != md::HaloMode::none) h = std::max(h, f.halo_width);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {true, true, true}, h};
}

md::ModelConfig six(md::WallMode wall) {
    md::ModelConfig cfg = turbolbm_test_m12a::six_modules(wall);
    cfg.flavours = kThree;
    return cfg;
}
md::ModelConfig free_surface() { return config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, kThree); }
md::ModelConfig thermal_particles() {
    md::ModelConfig cfg = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"thermal.d3q7", "particles"}, kThree);
    cfg.derived_outputs = {"rho", "u", "T"};
    cfg.params["capacity"] = md::ParamValue{{5000.0}, false};
    cfg.params["tau_T"] = md::ParamValue{{0.8}, false};
    cfg.params["beta"] = md::ParamValue{{0.0}, false};
    cfg.params["gravity"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["T0"] = md::ParamValue{{1.0}, false};
    cfg.params["T_ref"] = md::ParamValue{{1.0}, false};
    return cfg;
}

std::vector<Row> rows(const md::ModuleRegistry& reg) {
    std::vector<Row> v;
    const auto add = [&](const std::string& name, const md::ModelConfig& base) {
        for (const bool split : {false, true}) {
            Row r{name + (split ? "_2x2x2" : "_1block"), base};
            set_block(r.cfg, reg, split);
            v.push_back(std::move(r));
        }
    };
    add("six_one_step", six(md::WallMode::one_step));
    add("six_implicit", six(md::WallMode::implicit));
    add("free_surface", free_surface());
    add("thermal_particles", thermal_particles());
    return v;
}

std::uint64_t pin_of(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) {
    const std::string text = md::assemble(reg, cfg).text;
    return XXH64(text.data(), text.size(), 0);
}
std::string hex(std::uint64_t v) {
    std::ostringstream s;
    s << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return s.str();
}

std::map<std::string, std::string> read_pins() {
    std::map<std::string, std::string> m;
    std::ifstream in(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m6_1a" / "pins.txt");
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::string label, h;
        if (s >> label >> h) m[label] = h;
    }
    return m;
}

}

TEST_CASE("pins: the program text of 8 configurations without requests equals the recorded text") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::vector<Row> rs = rows(reg);
    REQUIRE(rs.size() == 8);

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* cap = std::getenv("TURBOLBM_M6_1A_CAPTURE");
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (cap != nullptr && std::string(cap) == "1") {
        for (const Row& r : rs) std::cout << "PIN " << r.label << " " << hex(pin_of(reg, r.cfg)) << std::endl;
        md::ModelConfig halo2 = rs[1].cfg;
        halo2.block.halo = 2;
        std::cout << "PIN-INFO six_one_step_2x2x2_block_halo_2_no_request " << hex(pin_of(reg, halo2)) << std::endl;
        return;
    }

    const std::map<std::string, std::string> pins = read_pins();
    REQUIRE_MESSAGE(pins.size() >= 8, "tests/data/m6_1a/pins.txt has " << pins.size() << " rows, 8 expected");
    for (const Row& r : rs) {
        INFO("row " << r.label);
        const auto it = pins.find(r.label);
        REQUIRE_MESSAGE(it != pins.end(), "no pin for " << r.label);
        CHECK(hex(pin_of(reg, r.cfg)) == it->second);
    }
}

TEST_CASE("pins control: a request for celltype on 2 x 2 x 2 blocks changes the program text") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::vector<Row> rs = rows(reg);
    const Row* base = nullptr;
    for (const Row& r : rs)
        if (r.label == "six_one_step_2x2x2") base = &r;
    REQUIRE(base != nullptr);

    md::ModelConfig with = base->cfg;
    REQUIRE_MESSAGE(request_halos(with, {{"celltype", 2, md::HaloShape::full}}), kNoHalos);
    with.block.halo = std::max<std::uint32_t>(with.block.halo, 2);
    const std::uint64_t a = pin_of(reg, base->cfg);
    const std::uint64_t b = pin_of(reg, with);
    CHECK_MESSAGE(a != b, "the program text did not change with the request: " << hex(a));
}

TEST_CASE("the split program texts are the old pinned texts followed by the merged kernels (append only), the one-block texts are unchanged") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::map<std::string, std::string> old;
    {
        std::ifstream in(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m6_1a" / "pins_before_perf_x2.txt");
        REQUIRE(in.good());
        for (std::string line; std::getline(in, line);) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream s(line);
            std::string label, h;
            if (s >> label >> h) old[label] = h;
        }
    }
    REQUIRE(old.size() == 8);
    std::size_t split_rows = 0;
    for (const Row& r : rows(reg)) {
        INFO("row " << r.label);
        const std::string text = md::assemble(reg, r.cfg).text;
        REQUIRE(old.count(r.label) == 1);
        const bool split = r.label.find("_2x2x2") != std::string::npos;
        if (split) {
            const std::size_t at = text.find("KERNEL void xgpack(");
            REQUIRE(at != std::string::npos);
            CHECK(text.find("KERNEL void xgunpack(") > at);
            CHECK(hex(XXH64(text.data(), at, 0)) == old[r.label]);
            ++split_rows;
        } else {
            CHECK(text.find("xgpack") == std::string::npos);
            CHECK(hex(XXH64(text.data(), text.size(), 0)) == old[r.label]);
        }
    }
    CHECK(split_rows == 4);
}
