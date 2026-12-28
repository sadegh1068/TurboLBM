#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "m51b_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m51b;

namespace {

struct Combo {
    const Lat* lat;
    const char* streaming;
    md::WallMode wall;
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
    return {fnv1a64(ps.text), fnv1a64(kernel_text(ps, "fused_main_lean")), fnv1a64(kernel_text(ps, "fused_main_writing")),
            fnv1a64(kernel_text(ps, "fused_main_moments")), fnv1a64(kernel_table(ps))};
}

const Combo kCombos[] = {
    {&kD3Q19, "streaming.inplace", md::WallMode::one_step},
    {&kD3Q19, "streaming.inplace", md::WallMode::implicit},
    {&kD3Q19, "streaming.two_array", md::WallMode::one_step},
    {&kD3Q19, "streaming.two_array", md::WallMode::implicit},
    {&kD2Q9, "streaming.inplace", md::WallMode::one_step},
};

const std::uint64_t kFrozen[5][kHashes] = {
    {0x622a66b5e91ffb5eull, 0xb089d0ac86e182d4ull, 0x890cb01a257cc52full, 0x457472b38c17ea16ull, 0x26e2e6adbfb2deb4ull},
    {0x2c36e697b29a50c4ull, 0xb089d0ac86e182d4ull, 0x890cb01a257cc52full, 0x690cdfa18050db56ull, 0x26e2e6adbfb2deb4ull},
    {0xf6c49e9c24e67a18ull, 0x331b205f281a64a9ull, 0xb1a2bae99b537e94ull, 0xe8bf22bed1ce408full, 0xa0e5e529156e8748ull},
    {0x357baa437e208cf6ull, 0x331b205f281a64a9ull, 0xb1a2bae99b537e94ull, 0x74490d50f2e09841ull, 0xa0e5e529156e8748ull},
    {0x8097427068a20ad4ull, 0x6a257e97fa1ca6ccull, 0xa3b24ced162b2ae1ull, 0xab9a4fdbef0bb632ull, 0x26e2e6adbfb2deb4ull},
};

}

TEST_CASE("text unchanged: the program of the six core modules (both wall modes, three flavours) equals the frozen hashes of the tree before the change") {
    const md::ModuleRegistry reg = registry_with();
    for (std::size_t i = 0; i < sizeof(kCombos) / sizeof(kCombos[0]); ++i) {
        const Combo& c = kCombos[i];
        INFO(c.lat->module << " " << c.streaming << " " << wall_name(c.wall));
        const md::ProgramSource ps = md::assemble(reg, config(*c.lat, c.streaming, c.wall));
        CHECK_FALSE(has(ps.text, ":\\"));
        const std::vector<std::uint64_t> h = hashes(ps);
        static const char* const what[kHashes] = {"text", "lean kernel", "writing kernel", "moments kernel", "kernel table"};
        for (std::size_t j = 0; j < kHashes; ++j) CHECK_MESSAGE(h[j] == kFrozen[i][j], std::string(what[j]) << ": actual " << hex(h[j]) << ", frozen " << hex(kFrozen[i][j]));
    }
}

TEST_CASE("text unchanged: a registered module that is not enabled changes nothing") {
    const ParsedModule pm(mock_toml(Mock{}), {{"mark.clh", mark_text()}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step));
    const std::vector<std::uint64_t> h = hashes(ps);
    for (std::size_t j = 0; j < kHashes; ++j) CHECK_MESSAGE(h[j] == kFrozen[0][j], "hash " << j << ": actual " << hex(h[j]));
}

TEST_CASE("text unchanged: negative control, the same comparison fails when the module that uses the per-group forms is enabled") {
    const ParsedModule pm(mock_toml(Mock{}), {{"mark.clh", mark_text()}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const md::ProgramSource ps = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"m51b.mark"}));
    const std::vector<std::uint64_t> h = hashes(ps);
    CHECK(h[0] != kFrozen[0][0]);
    CHECK(h[1] != kFrozen[0][1]);
    CHECK(h[3] == kFrozen[0][3]);
    CHECK(h[4] != kFrozen[0][4]);
}
