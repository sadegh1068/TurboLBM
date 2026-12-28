#include "m51a_rig.hpp"

using namespace turbolbm_m51a;
namespace m17 = turbolbm_m17b;

namespace {

struct Texts {
    std::string tag, force;
};

Texts texts(const char* streaming, md::WallMode wall, bool with_phase) {
    static const m17::ParsedModule phase(phase_module_toml(), {});
    std::vector<std::string> extra = {"observe.force"};
    if (with_phase) extra.push_back("test.phase_tag");
    const md::ModuleRegistry reg = m17::registry_with({&phase.module});
    const md::ProgramSource ps = md::assemble(reg, m17::config(m17::kD3Q19, streaming, wall, extra));
    return {m17::kernel_text(ps, "tag_wall_adjacent"), m17::kernel_text(ps, "force_f")};
}

const char* const kTagHead = "const bool t_f = f_is_updated(c) && (f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)";
const char* const kTagHeadPhase = "const bool t_f = !f_is_wall_like(c) && (f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)";

std::string tag_line(const std::string& tag) {
    const std::vector<std::string> v = lines_with(tag, "const bool t_f = ");
    REQUIRE(v.size() == 1);
    return v[0];
}

}

TEST_CASE("text unchanged without phase: the tag kernel and the force kernel of the core modules, both wall modes") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(m17::wall_name(wall));
        const Texts t = texts("streaming.inplace", wall, false);
        REQUIRE(!t.tag.empty());
        REQUIRE(!t.force.empty());
        const std::string line = tag_line(t.tag);
        CHECK(line.rfind(kTagHead, 0) == 0);
        CHECK(m17::count_of(line, "f_is_wall_like(") == 18);
        CHECK(m17::count_of(line, " || ") == 17);
        CHECK(line.find('!') == std::string::npos);
        CHECK(m17::count_of(t.tag, "f_is_updated(") == 1);
        CHECK(m17::has(t.tag, "fld_celltype_st(fld_celltype, (ulong)n, (celltype_t)((t_f) ? (c | CT_MASK_wall_adjacent) : (c & ~CT_MASK_wall_adjacent)));"));
        CHECK_FALSE(m17::has(t.tag, "phase"));
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID").size() == 1);
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID")[0] == "if (CELL_KIND(celltype) == KIND_FLUID && CELL_HAS(celltype, wall_adjacent)) {");
        CHECK_FALSE(m17::has(t.force, "f_is_updated"));
    }
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(m17::wall_name(wall));
        const Texts t = texts("streaming.two_array", wall, false);
        REQUIRE(!t.force.empty());
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID").size() == 1);
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID")[0] == "if (CELL_KIND(celltype) == KIND_FLUID) {");
        CHECK_FALSE(m17::has(t.force, "f_is_updated"));
    }
}

TEST_CASE("with phase: the tag test is not wall-like and a wall-like neighbour, the force pass also tests is_updated") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(m17::wall_name(wall));
        const Texts t = texts("streaming.inplace", wall, true);
        REQUIRE(!t.tag.empty());
        REQUIRE(!t.force.empty());
        const std::string line = tag_line(t.tag);
        CHECK(line.rfind(kTagHeadPhase, 0) == 0);
        CHECK(m17::count_of(line, "f_is_wall_like(") == 19);
        CHECK(m17::count_of(line, " || ") == 17);
        CHECK(m17::count_of(t.tag, "f_is_updated(") == 0);
        CHECK(m17::has(t.tag, "fld_celltype_st(fld_celltype, (ulong)n, (celltype_t)((t_f) ? (c | CT_MASK_wall_adjacent) : (c & ~CT_MASK_wall_adjacent)));"));
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID").size() == 1);
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID")[0] ==
              "if (CELL_KIND(celltype) == KIND_FLUID && CELL_HAS(celltype, wall_adjacent) && f_is_updated(celltype)) {");
    }
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(m17::wall_name(wall));
        const Texts t = texts("streaming.two_array", wall, true);
        REQUIRE(!t.force.empty());
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID").size() == 1);
        CHECK(lines_with(t.force, "if (CELL_KIND(celltype) == KIND_FLUID")[0] == "if (CELL_KIND(celltype) == KIND_FLUID && f_is_updated(celltype)) {");
    }
}

TEST_CASE("negative control: the texts with and without phase differ in exactly the tag line and the force condition") {
    const Texts a = texts("streaming.inplace", md::WallMode::one_step, false);
    const Texts b = texts("streaming.inplace", md::WallMode::one_step, true);
    CHECK(a.tag != b.tag);
    CHECK(a.force != b.force);
    const std::vector<std::string> la = m17::split_lines(a.tag), lb = m17::split_lines(b.tag);
    REQUIRE(la.size() == lb.size());
    std::size_t differing = 0;
    for (std::size_t i = 0; i < la.size(); ++i) differing += la[i] != lb[i] ? 1u : 0u;
    CHECK(differing == 1);
    const std::vector<std::string> fa = m17::split_lines(a.force), fb = m17::split_lines(b.force);
    REQUIRE(fa.size() == fb.size());
    differing = 0;
    for (std::size_t i = 0; i < fa.size(); ++i) differing += fa[i] != fb[i] ? 1u : 0u;
    CHECK(differing == 1);
}

TEST_CASE("plain flow: complete text of the tag kernel and of the force kernel without phase is frozen by hash") {
    struct Row {
        const char* streaming;
        md::WallMode wall;
        std::uint64_t tag, force;
    };
    const Row rows[] = {
        {"streaming.inplace", md::WallMode::one_step, 7494780041287161497ull, 13022635274525382183ull},
        {"streaming.inplace", md::WallMode::implicit, 7494780041287161497ull, 13022635274525382183ull},
        {"streaming.two_array", md::WallMode::one_step, 0ull, 4987510803153845720ull},
        {"streaming.two_array", md::WallMode::implicit, 0ull, 4987510803153845720ull},
    };
    for (const Row& r : rows) {
        INFO(r.streaming << " " << m17::wall_name(r.wall));
        const Texts t = texts(r.streaming, r.wall, false);
        if (r.tag == 0ull) CHECK(t.tag.empty());
        else CHECK(m17::fnv1a64(t.tag) == r.tag);
        CHECK(m17::fnv1a64(t.force) == r.force);
    }
}
