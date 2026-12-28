#include <doctest/doctest.h>

#include <string>

#include "../../common/m52_plic_rig.hpp"

using namespace turbolbm::test::m52;

TEST_CASE("fs_plic.clh: ASCII, defines fs_plic_d0, no native_ or half_ math, no approximation pragma, no include") {
    const std::string text = read_text(clh_path());
    REQUIRE_FALSE(text.empty());
    bool ascii = true;
    for (const char c : text) ascii = ascii && static_cast<unsigned char>(c) < 0x80;
    CHECK(ascii);
    CHECK(text.find("fs_plic_d0") != std::string::npos);
    CHECK(text.find("static inline float fs_plic_d0(") != std::string::npos);
    CHECK(text.find("native_") == std::string::npos);
    CHECK(text.find("half_") == std::string::npos);
    CHECK(text.find("FP_CONTRACT ON") == std::string::npos);
    CHECK(text.find("fast-relaxed-math") == std::string::npos);
    CHECK(text.find("#include") == std::string::npos);
    CHECK(text.find("__kernel") == std::string::npos);
    CHECK(text.find("KERNEL void") == std::string::npos);
}
