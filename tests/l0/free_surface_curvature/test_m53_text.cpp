#include <doctest/doctest.h>

#include <string>

#include "../../common/m53_curv_rig.hpp"
#include "model/program/fs_kernels.hpp"
#include "model/program/reduce.hpp"

using namespace turbolbm::test::m53;

namespace {
std::string file_text(const std::string& rel) { return turbolbm::test::m52::read_text(std::string(TURBOLBM_SOURCE_DIR) + "/" + rel); }
}

TEST_CASE("fs_curv.clh: ASCII, defines fs_kappa(const float phi[27], uint cand), calls fs_plic_d0, no native_ or half_ math, no approximation pragma, no include, functions only") {
    const std::string text = turbolbm::test::m52::read_text(clh_path());
    REQUIRE_FALSE(text.empty());
    bool ascii = true;
    for (const char c : text) ascii = ascii && static_cast<unsigned char>(c) < 0x80;
    CHECK(ascii);
    CHECK(text.find("static inline float fs_kappa(") != std::string::npos);
    CHECK(text.find("fs_plic_d0(") != std::string::npos);
    CHECK(text.find("static inline float fs_plic_d0(") == std::string::npos);
    CHECK(text.find("native_") == std::string::npos);
    CHECK(text.find("half_") == std::string::npos);
    CHECK(text.find("FP_CONTRACT ON") == std::string::npos);
    CHECK(text.find("fast-relaxed-math") == std::string::npos);
    CHECK(text.find("#include") == std::string::npos);
    CHECK(text.find("__kernel") == std::string::npos);
    CHECK(text.find("KERNEL void") == std::string::npos);
}

TEST_CASE("fs_kernels.cpp and the driver: the generated kernel fs_curvature and the methods Driver::fs_curvature, BlockGroup::fs_curvature exist") {
    const std::string kernels = file_text("src/model/program/fs_kernels.cpp");
    REQUIRE_FALSE(kernels.empty());
    CHECK(kernels.find("fs_curvature") != std::string::npos);
    CHECK(kernels.find("fs_kappa") != std::string::npos);
    const std::string driver = file_text("src/sim/core/driver.hpp");
    CHECK(driver.find("FsCurvatureSums") != std::string::npos);
    CHECK(driver.find("fs_curvature(float") != std::string::npos);
    const std::string blocks = file_text("src/sim/core/blocks.hpp");
    CHECK(blocks.find("fs_curvature(float") != std::string::npos);
}

TEST_CASE("the oracle file holds every array the tests read") {
    for (const char* name : {"sph_R", "sph_ncells", "sph_E64_bits", "sph_mean64_bits", "sph_E32_bits", "sph_mean32_bits", "s8_idx", "s8_phi_bits", "s8_k64_bits", "s8_k32", "s16_idx", "s16_phi_bits", "s16_k64_bits", "s16_k32",
                             "cyl_R", "cyl_ncells", "cyl_E64_bits", "cyl_mean64_bits", "c8_idx", "c8_phi_bits", "c8_k64_bits", "pl_theta_bits", "pl_delta_bits", "pl_n", "pl_mean64_bits", "pl_meanabs64_bits", "pl_mean32_bits",
                             "sym_R", "sym_max64_bits", "sym_max32_bits", "g55_phi", "g55_cand", "g55_k32_noguard", "grd_phi", "grd_cand", "grd_angle_bits", "grd_k64_bits", "grd_k32", "grd_k32_noguard", "col_phi", "col_cand", "col_k64_bits",
                             "clp_phi", "clp_cand", "clp_sign"}) {
        turbolbm::test::Npz z(oracle_path());
        CHECK_MESSAGE(z.has(name), name);
    }
}

static_assert(turbolbm::model::kFsCurvatureComponents <= turbolbm::model::kSumComponents, "fs_curvature needs more sum components than the partials buffer holds");
TEST_CASE("the sums of fs_curvature fit the partials buffer: kFsCurvatureComponents <= kSumComponents") {
    CHECK(turbolbm::model::kFsCurvatureComponents <= turbolbm::model::kSumComponents);
}
