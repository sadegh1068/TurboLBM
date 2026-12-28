#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "m51c_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m51c;

namespace {

struct Combo {
    const Lat* lat;
    const char* streaming;
    md::WallMode wall;
    std::vector<std::string> extra;
};

constexpr std::size_t kHashes = 5;

using turbolbm::test::hex;

std::string kernel_table(const md::ProgramSource& ps) {
    std::string t;
    for (const md::KernelInfo& k : ps.kernels) {
        t += k.name + "|" + k.instance + "|" + std::to_string(static_cast<int>(k.role)) + "|" + std::to_string(static_cast<int>(k.flavour)) + "|";
        for (const md::KernelArg& a : k.args) t += a.name + "," + std::to_string(static_cast<int>(a.type)) + "," + std::to_string(static_cast<int>(a.elem)) + "," + std::to_string(static_cast<int>(a.src.kind)) + "," + a.src.name + ";";
        t += "\n";
    }
    return t;
}

std::vector<std::uint64_t> hashes(const md::ProgramSource& ps) {
    return {fnv1a64(ps.text), fnv1a64(kernel_text(ps, "fused_main_lean")), fnv1a64(kernel_text(ps, "fused_main_writing")), fnv1a64(kernel_text(ps, "fused_main_moments")), fnv1a64(kernel_table(ps))};
}

const std::vector<Combo>& combos() {
    static const std::vector<Combo> v = {
        {&kD3Q19, "streaming.inplace", md::WallMode::one_step, {}},
        {&kD3Q19, "streaming.inplace", md::WallMode::implicit, {}},
        {&kD3Q19, "streaming.two_array", md::WallMode::one_step, {}},
        {&kD3Q19, "streaming.two_array", md::WallMode::implicit, {}},
        {&kD2Q9, "streaming.inplace", md::WallMode::one_step, {}},
        {&kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}},
        {&kD2Q9, "streaming.inplace", md::WallMode::one_step, {"boundary.moving_wall", "body.moving"}},
        {&kD3Q27, "streaming.two_array", md::WallMode::implicit, {}},
    };
    return v;
}

const std::uint64_t kFrozen[8][kHashes] = {
    {0x622a66b5e91ffb5eull, 0xb089d0ac86e182d4ull, 0x890cb01a257cc52full, 0x457472b38c17ea16ull, 0x26e2e6adbfb2deb4ull},
    {0x2c36e697b29a50c4ull, 0xb089d0ac86e182d4ull, 0x890cb01a257cc52full, 0x690cdfa18050db56ull, 0x26e2e6adbfb2deb4ull},
    {0xf6c49e9c24e67a18ull, 0x331b205f281a64a9ull, 0xb1a2bae99b537e94ull, 0xe8bf22bed1ce408full, 0xa0e5e529156e8748ull},
    {0x357baa437e208cf6ull, 0x331b205f281a64a9ull, 0xb1a2bae99b537e94ull, 0x74490d50f2e09841ull, 0xa0e5e529156e8748ull},
    {0x8097427068a20ad4ull, 0x6a257e97fa1ca6ccull, 0xa3b24ced162b2ae1ull, 0xab9a4fdbef0bb632ull, 0x26e2e6adbfb2deb4ull},
    {0xe959bdca41191e3dull, 0x476f06e26015e204ull, 0x8254908e4000b610ull, 0x95066ae55435d0a2ull, 0x778cf6a9ea9cb575ull},
    {0xe4b9e262ecff65eaull, 0x99d0c9293c46a398ull, 0x1a48d2ea94011a16ull, 0xf7d5e0d1c6adf843ull, 0x3ebde502f36ec3beull},
    {0x962b36ce10d1cf5cull, 0x57fd64dd812a78a5ull, 0x9786717493bf40c0ull, 0x647f09d830eab733ull, 0xa0e5e529156e8748ull},
};

}

TEST_CASE("text unchanged: models without module passes with text and without a library (six core modules, free surface, moving body) equal the frozen hashes of the tree before the change") {
    REQUIRE(combos().size() == sizeof(kFrozen) / sizeof(kFrozen[0]));
    const md::ModuleRegistry reg = registry_with();
    for (std::size_t i = 0; i < combos().size(); ++i) {
        const Combo& c = combos()[i];
        INFO("row " << i << ": " << std::string(c.lat->module) << " " << std::string(c.streaming) << " " << std::string(wall_name(c.wall)) << " +" << c.extra.size() << " modules");
        const md::ProgramSource ps = md::assemble(reg, config(*c.lat, c.streaming, c.wall, c.extra));
        CHECK_FALSE(has(ps.text, ":\\"));
        if (i == 5) {
            bool p0 = false;
            for (const md::KernelInfo& k : ps.kernels) p0 = p0 || k.name == "mp_free_surface_p0";
            CHECK(p0);
        } else {
            CHECK_FALSE(has(ps.text, "nb_at"));
            for (const md::KernelInfo& k : ps.kernels) CHECK_FALSE(k.name.rfind("mp_", 0) == 0);
        }
        const std::vector<std::uint64_t> h = hashes(ps);
        static const char* const what[kHashes] = {"text", "lean kernel", "writing kernel", "moments kernel", "kernel table"};
        for (std::size_t j = 0; j < kHashes; ++j) CHECK_MESSAGE(h[j] == kFrozen[i][j], "row " << i << " " << std::string(what[j]) << ": actual " << hex(h[j]) << ", frozen " << hex(kFrozen[i][j]));
    }
}

TEST_CASE("text unchanged: modules with passes with text and a library that are registered but not enabled change nothing") {
    Mods mods;
    for (const char* d : {"m51c_gather", "m51c_lib", "m51c_pops", "m51c_cell"}) mods.add(load(d));
    const md::ModuleRegistry reg = mods.registry();
    const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step));
    const std::vector<std::uint64_t> h = hashes(ps);
    for (std::size_t j = 0; j < kHashes; ++j) CHECK_MESSAGE(h[j] == kFrozen[0][j], "hash " << j << ": actual " << hex(h[j]));
}

TEST_CASE("text unchanged: negative control, the same comparison fails when a module with a pass with text and a library is enabled") {
    Mods mods;
    mods.add(load("m51c_lib"));
    const md::ModuleRegistry reg = mods.registry();
    const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"m51c.lib"}));
    const std::vector<std::uint64_t> h = hashes(ps);
    CHECK(h[0] != kFrozen[0][0]);
    CHECK(h[1] != kFrozen[0][1]);
    CHECK(h[4] != kFrozen[0][4]);
}
