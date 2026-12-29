#include <ostream>

#include <doctest/doctest.h>

#include <cstdio>
#include <iomanip>
#include <sstream>

#include "assembler/m17b_support.hpp"
#include "rgl_1_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_rgl1;

namespace {

using turbolbm::test::hex;

ol::FaceCondition open_face() {
    ol::FaceCondition c;
    c.kind = "CharacteristicBoundary";
    c.density = 1.0;
    return c;
}

struct Row {
    const char* what;
    const char* lattice;
    const char* collision;
    std::array<std::uint32_t, 3> shape;
    const char* subgrid;
    bool force;
    bool open;
};

}

TEST_CASE("configurations without the modules: program text byte for byte as before the package (SRT, TRT, MRT, Smagorinsky, WALE, open faces)") {
    namespace md = turbolbm::model;
    const Row rows[] = {
        {"D3Q19 SRT with Smagorinsky", "D3Q19", "SRT", {16, 12, 4}, "smagorinsky", false, false},
        {"D3Q19 TRT with Smagorinsky and a body force", "D3Q19", "TRT", {16, 12, 4}, "smagorinsky", true, false},
        {"D2Q9 SRT with Smagorinsky", "D2Q9", "SRT", {32, 24, 1}, "smagorinsky", false, false},
        {"D3Q19 SRT without a subgrid model", "D3Q19", "SRT", {16, 12, 4}, "", false, false},
        {"D3Q19 TRT without a subgrid model, with a body force", "D3Q19", "TRT", {16, 12, 4}, "", true, false},
        {"D3Q19 MRT", "D3Q19", "MRT", {16, 12, 4}, "", false, false},
        {"D2Q9 MRT with a body force", "D2Q9", "MRT", {32, 24, 1}, "", true, false},
        {"D3Q19 SRT with WALE", "D3Q19", "SRT", {16, 12, 4}, "wale", false, false},
        {"D3Q19 TRT with WALE and a body force", "D3Q19", "TRT", {16, 12, 4}, "wale", true, false},
        {"D3Q19 SRT with open faces x- and x+", "D3Q19", "SRT", {16, 12, 4}, "", false, true},
        {"D3Q19 SRT with open faces and WALE", "D3Q19", "SRT", {16, 12, 4}, "wale", false, true},
    };
    constexpr std::size_t kRows = 11;
    const std::uint64_t kFrozen[kRows] = {0x4f572eb3725897b8ull, 0xd249ddf981299e02ull, 0x2261187f9cae3f63ull, 0x5363760a7c172e8cull, 0x3428dd1a37b557faull,
                                          0x17442d8935ef8bdaull, 0xa0fd27cbfcb6b80aull, 0x35b71d8cf1b8f21cull, 0x68847f4c1f4a977aull, 0xa45c8774311006b5ull, 0x10c3ba372c117f55ull};
    const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    const auto program = [&](const Row& r, const char* collision) {
        ol::Simulation sim(options(r.shape, r.lattice, collision));
        if (r.force) sim.add_body_force({1e-5, 0.0, 0.0});
        if (r.open) {
            sim.boundary("x-", open_face());
            sim.boundary("x+", open_face());
        }
        if (std::string(r.subgrid) == "smagorinsky") sim.add_subgrid("smagorinsky", 0.1);
        if (std::string(r.subgrid) == "wale") sim.add_subgrid("wale", 0.5);
        return md::assemble(reg, config_of(sim)).text;
    };
    for (std::size_t i = 0; i < kRows; ++i) {
        INFO("row " << i << ": " << rows[i].what);
        const std::string text = program(rows[i], rows[i].collision);
        const std::uint64_t h = turbolbm_m17b::fnv1a64(text);
        INFO("hash " << hex(h));
        if (kFrozen[i] == 0ull) std::printf("FROZEN row %zu %s\n", i, hex(h).c_str());
        CHECK(h == kFrozen[i]);
        if (rows[i].open) {   /* the passes over the open cells take them from the ascending list, not from the hash table */
            CHECK(contains(text, "const GLOBAL index_t* restrict sp_open_cells_list"));
            CHECK(contains(text, "const index_t n = sp_open_cells_list[get_global_id(0)];"));
            CHECK_FALSE(contains(text, "sp_open_cells_key["));
        }
        CHECK_FALSE(contains(text, "reg_sigma"));
        CHECK_FALSE(contains(text, "reg_strain"));
        CHECK_FALSE(contains(text, "rr_collide"));
        CHECK_FALSE(contains(text, "hrr_collide"));
    }
    {
        const Row& r = rows[3];
        const std::string base = program(r, "SRT");
        for (const char* kind : {"RR", "HRR"}) {
            INFO(kind);
            const std::string text = program(r, kind);
            CHECK(text != base);
            CHECK(turbolbm_m17b::fnv1a64(text) != turbolbm_m17b::fnv1a64(base));
            CHECK_MESSAGE((contains(text, "rr_collide") || contains(text, "turbolbm_reg_")), "the program text of " << kind << " has no fragment or library function of the module");
        }
    }
}
