#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* lattice, WallMode wall, std::array<std::uint32_t, 3> owned, std::array<bool, 3> split, std::uint32_t halo, LaunchShape shape = LaunchShape::linear) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = Elem::f32;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, split, halo};
    c.shape = shape;
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

std::string refile_text(const std::string& text) {
    const std::size_t a = text.find("KERNEL void refile_f(");
    const std::size_t b = text.find("KERNEL void activate_f(");
    REQUIRE(a != std::string::npos);
    REQUIRE(b != std::string::npos);
    return text.substr(a, b - a);
}

using turbolbm::test::find_kernel;
using turbolbm::test::count_of;

const std::string kGoldenRefile = R"GOLD(KERNEL void refile_f(GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_celltype_t* restrict celltype_next, const uint parity_f)
{
    if (get_global_id(0) >= 48u) return;
    const index_t id = (index_t)get_global_id(0);
    if (id >= 48u) return;
    const uint4 xyz = (uint4)((uint)(id % 8u), (uint)((id / 8u) % 6u), (uint)(id / 48u), 0u);
    const index_t n = (index_t)xyz.x + 8u * ((index_t)xyz.y + 6u * (index_t)xyz.z);
    const bool w0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)n));
    const bool w1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)n));
    {
        const index_t um = (n - ((xyz.x == 0u) ? 0u - 7u : 1u));
        const bool v0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)um));
        const bool v1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)um));
        if (w0 != w1 && !v0 && !v1) f_refile(n, xyz, 1u, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);
        else if (v0 != v1 && !w0 && !w1) f_refile(n, xyz, 1u, 1u - parity_f, (v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL), pop_f);
    }
    {
        const index_t um = (n - ((xyz.y == 0u) ? 0u - 40u : 8u));
        const bool v0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)um));
        const bool v1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)um));
        if (w0 != w1 && !v0 && !v1) f_refile(n, xyz, 3u, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);
        else if (v0 != v1 && !w0 && !w1) f_refile(n, xyz, 3u, 1u - parity_f, (v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL), pop_f);
    }
    {
        const index_t um = (n - ((xyz.x == 0u) ? 0u - 7u : 1u) - ((xyz.y == 0u) ? 0u - 40u : 8u));
        const bool v0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)um));
        const bool v1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)um));
        if (w0 != w1 && !v0 && !v1) f_refile(n, xyz, 5u, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);
        else if (v0 != v1 && !w0 && !w1) f_refile(n, xyz, 5u, 1u - parity_f, (v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL), pop_f);
    }
    {
        const index_t um = (n - ((xyz.x == 0u) ? 0u - 7u : 1u) + ((xyz.y == 5u) ? 0u - 40u : 8u));
        const bool v0 = f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)um));
        const bool v1 = f_is_wall_like(fld_celltype_ld(celltype_next, (ulong)um));
        if (w0 != w1 && !v0 && !v1) f_refile(n, xyz, 7u, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);
        else if (v0 != v1 && !w0 && !w1) f_refile(n, xyz, 7u, 1u - parity_f, (v1 ? TURBOLBM_MINUS_END_TO_WALL : TURBOLBM_MINUS_END_FROM_WALL), pop_f);
    }
}
)GOLD";

}

TEST_CASE("single block text unchanged: refile kernel") {
    const ModuleRegistry reg = load();
    SUBCASE("D2Q9 one_step: byte-identical to the earlier text, four arguments, owned domain") {
        const ProgramSource ps = assemble(reg, config("d2q9", WallMode::one_step, {8, 6, 1}, {false, false, false}, 0));
        CHECK(refile_text(ps.text) == kGoldenRefile);
        CHECK(ps.text.find("owned_only") == std::string::npos);
        const KernelInfo* k = find_kernel(ps, "refile_f");
        REQUIRE(k != nullptr);
        REQUIRE(k->args.size() == 4);
        CHECK(k->args[0].name == "pop_f");
        CHECK(k->args[1].name == "fld_celltype");
        CHECK(k->args[2].name == "celltype_next");
        CHECK(k->args[3].name == "parity_f");
        CHECK((k->domain == std::array<std::uint32_t, 3>{8, 6, 1}));
    }
    SUBCASE("D3Q19 and D2Q9 in both wall modes and both launch shapes: no owned_only, no guard") {
        for (const char* lat : {"d2q9", "d3q19"})
            for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
                for (const LaunchShape shape : {LaunchShape::linear, LaunchShape::grid3d}) {
                    INFO("lattice " << std::string(lat) << ", wall " << (wall == WallMode::one_step ? "one_step" : "implicit") << ", grid3d " << (shape == LaunchShape::grid3d));
                    const ProgramSource ps = assemble(reg, config(lat, wall, {8, 6, std::string(lat) == "d2q9" ? 1u : 4u}, {false, false, false}, 0, shape));
                    CHECK(ps.text.find("owned_only") == std::string::npos);
                    const KernelInfo* k = find_kernel(ps, "refile_f");
                    REQUIRE(k != nullptr);
                    CHECK(k->args.size() == 4);
                    CHECK((k->domain == std::array<std::uint32_t, 3>{8, 6, std::string(lat) == "d2q9" ? 1u : 4u}));
                }
    }
}

TEST_CASE("refile on a block with a split axis: padded domain and owned_only argument") {
    const ModuleRegistry reg = load();
    SUBCASE("D2Q9 8x6 split x, h = 1: domain 10x6x1, argument after parity_f, guard on the split axis only") {
        const ProgramSource ps = assemble(reg, config("d2q9", WallMode::one_step, {8, 6, 1}, {true, false, false}, 1));
        const std::string text = refile_text(ps.text);
        const std::string head =
            "KERNEL void refile_f(GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, "
            "const GLOBAL fld_celltype_t* restrict celltype_next, const uint parity_f, const uint owned_only)";
        CHECK(count_of(text, head) == 1);
        CHECK(count_of(ps.text, "KERNEL void refile_f(") == 1);
        const KernelInfo* k = find_kernel(ps, "refile_f");
        REQUIRE(k != nullptr);
        REQUIRE(k->args.size() == 5);
        CHECK(k->args[3].name == "parity_f");
        CHECK(k->args[4].name == "owned_only");
        CHECK((k->args[4].type == turbolbm::ArgType::u32));
        CHECK((k->domain == std::array<std::uint32_t, 3>{10, 6, 1}));
        CHECK(count_of(text, "f_refile(") == 8);
        CHECK(count_of(text, "1u - parity_f") == 8);
        const std::size_t own = text.find("owned_only != 0u");
        const std::size_t first_um = text.find("const index_t um");
        REQUIRE(own != std::string::npos);
        REQUIRE(first_um != std::string::npos);
        CHECK(own < first_um);
        CHECK(text.find("xyz.y >=") == std::string::npos);
        CHECK(text.find("xyz.y <") == std::string::npos);
    }
    SUBCASE("implicit mode and both launch shapes keep the argument and the padded domain") {
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
            for (const LaunchShape shape : {LaunchShape::linear, LaunchShape::grid3d}) {
                INFO("wall " << (wall == WallMode::one_step ? "one_step" : "implicit") << ", grid3d " << (shape == LaunchShape::grid3d));
                const ProgramSource ps = assemble(reg, config("d3q19", wall, {6, 5, 4}, {false, true, true}, 1, shape));
                const KernelInfo* k = find_kernel(ps, "refile_f");
                REQUIRE(k != nullptr);
                REQUIRE(k->args.size() == 5);
                CHECK(k->args[4].name == "owned_only");
                CHECK((k->domain == std::array<std::uint32_t, 3>{6, 7, 6}));
                CHECK((k->shape == shape));
            }
    }
}

TEST_CASE("refile launch shape follows the configuration") {
    const ModuleRegistry reg = load();
    for (const LaunchShape shape : {LaunchShape::linear, LaunchShape::grid3d})
        for (const bool split : {false, true}) {
            INFO("grid3d " << (shape == LaunchShape::grid3d) << ", split " << split);
            const ProgramSource ps = assemble(reg, config("d2q9", WallMode::one_step, {8, 6, 1}, {split, false, false}, split ? 1u : 0u, shape));
            const KernelInfo* k = find_kernel(ps, "refile_f");
            REQUIRE(k != nullptr);
            CHECK((k->shape == shape));
            const std::string text = refile_text(ps.text);
            CHECK((text.find("get_global_id(1)") != std::string::npos) == (shape == LaunchShape::grid3d));
            CHECK((text.find("get_global_id(2)") != std::string::npos) == (shape == LaunchShape::grid3d));
        }
}
