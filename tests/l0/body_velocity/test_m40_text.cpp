#include "m40_rig.hpp"

#include <cstdint>
#include <string>
#include <vector>

using namespace turbolbm::model;

namespace {

struct Row {
    const char* streaming;
    WallMode wall;
    bool body;
};

const Row kRows[] = {
    {"streaming.inplace", WallMode::one_step, true},
    {"streaming.two_array", WallMode::one_step, true},
    {"streaming.inplace", WallMode::one_step, false},
    {"streaming.two_array", WallMode::one_step, false},
};

std::string label_of(const Row& r) { return std::string(r.streaming) + (r.wall == WallMode::one_step ? "/one_step" : "/implicit") + (r.body ? "/body.moving" : "/plain"); }

std::vector<std::uint64_t> compute() {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::vector<std::uint64_t> out;
    for (const Row& r : kRows) {
        std::vector<std::string> extra = {"boundary.moving_wall"};
        if (r.body) extra.push_back("body.moving");
        const ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD3Q19, r.streaming, r.wall, extra, {Flavour::lean, Flavour::writing});
        out.push_back(turbolbm_m17b::fnv1a64(assemble(reg, cfg).text));
    }
    return out;
}

const std::uint64_t kExpected[4] = {8531444896493891933ull, 4255364133774524262ull, 17957072980375348196ull, 10455924802209051011ull};

}

TEST_CASE("program text of a body.moving model unchanged: FNV-1a 64 of assemble().text, D3Q19 8x6x4, lean and writing") {
    const std::vector<std::uint64_t> got = compute();
    REQUIRE(got.size() == 4);
    std::string dump;
    for (std::size_t i = 0; i < got.size(); ++i) dump += "    " + std::to_string(got[i]) + "ull,  // " + label_of(kRows[i]) + "\n";
    MESSAGE("FNV-1a 64 of assemble().text:\n" << dump);
    for (std::size_t i = 0; i < got.size(); ++i) {
        INFO("text " << i << " " << label_of(kRows[i]));
        CHECK(got[i] == kExpected[i]);
    }
    CHECK(got[0] != got[2]);
    CHECK(got[1] != got[3]);
}

TEST_CASE("the wall-velocity kernel takes the body cells from the ascending list, one work item per entry, not from the hash table") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string text = assemble(reg, turbolbm_m17b::config(turbolbm_m17b::kD3Q19, "streaming.inplace", WallMode::one_step, {"boundary.moving_wall", "body.moving"})).text;
    CHECK(text.find("const GLOBAL index_t* restrict sp_body_cells_list") != std::string::npos);
    CHECK(text.find("if (get_global_id(0) >= (size_t)sp_body_cells_count) return;") != std::string::npos);
    CHECK(text.find("const index_t n = sp_body_cells_list[entry];") != std::string::npos);
    CHECK(text.find("sp_body_cells_key[") == std::string::npos);
}
