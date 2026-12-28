#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/program/program.hpp"

using namespace turbolbm_m17b;

namespace {

struct DetCase {
    std::string name;
    md::ModelConfig cfg;
    std::size_t bytes = 0;
    std::uint64_t fnv = 0;
};

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const char ch : s) {
        h ^= static_cast<unsigned char>(ch);
        h *= 0x100000001b3ull;
    }
    return h;
}

md::ModelConfig two_way(int kernel, std::uint32_t halo, const std::vector<std::string>& extra = {}) {
    std::vector<std::string> mods = {"force.static", "particles", "particles.two_way"};
    mods.insert(mods.end(), extra.begin(), extra.end());
    md::ModelConfig c = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, mods, {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only});
    c.params["capacity"] = md::ParamValue{{5000.0}, false};
    c.params["kernel"] = md::ParamValue{{static_cast<double>(kernel)}, false};
    c.params["spreading"] = md::ParamValue{{0.0}, false};
    if (halo > 0) c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, halo};
    return c;
}

std::vector<DetCase> det_cases() {
    std::vector<DetCase> v;
    v.push_back({"phi2_one_block", two_way(0, 0), 80525, 0x3bfc558957b2b328ull});
    v.push_back({"phi3_one_block", two_way(1, 0), 80769, 0x6b18528aa480da51ull});
    v.push_back({"phi2_split_x", two_way(0, 1), 105843, 0x386221178b88551dull});
    v.push_back({"phi3_split_x", two_way(1, 2), 106534, 0x36704edba84327bbull});
    v.push_back({"phi4_split_x", two_way(2, 2), 106422, 0x8c4d79c51391cfa4ull});
    {
        md::ModelConfig c = two_way(1, 2);
        c.params.erase("spreading");
        v.push_back({"phi3_split_x_default", c, 106534, 0x36704edba84327bbull});
    }
    {
        md::ModelConfig c = two_way(0, 0);
        c.modules = {kD3Q19.module, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields", "particles"};
        v.push_back({"phi2_one_way", c, 71873, 0xd1096c50232d5b6bull});
    }
    return v;
}

}

TEST_CASE("identity: the deterministic program texts equal the recorded ones (pinned length and FNV-1a 64) and name no symbol of the fast mode") {
    const md::ModuleRegistry reg = registry_with();
    std::string dump_dir;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_FS_DUMP") == 0 && env != nullptr) {
        dump_dir = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_FS_DUMP")) dump_dir = env;
#endif
    for (const DetCase& c : det_cases()) {
        INFO(c.name);
        std::string text;
        try {
            text = md::assemble(reg, c.cfg).text;
        } catch (const std::exception& e) {
            text = std::string("ASSEMBLY ERROR: ") + e.what();
        }
        CHECK(text.find("ASSEMBLY ERROR") == std::string::npos);
        CHECK(text.size() == c.bytes);
        CHECK(fnv1a(text) == c.fnv);
        CHECK(text.find("spread_scatter") == std::string::npos);
        CHECK(text.find("zero_spread") == std::string::npos);
        CHECK(text.find("atomic_cmpxchg") == std::string::npos);
        if (!dump_dir.empty()) {
            std::ofstream f(dump_dir + "/" + c.name + ".cl", std::ios::binary);
            f << text;
        }
    }
}
