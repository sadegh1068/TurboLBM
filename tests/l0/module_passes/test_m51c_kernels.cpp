#include <algorithm>

#include "m51c_support.hpp"

using namespace turbolbm_m51c;

namespace {

std::size_t pos_of(const std::string& hay, const std::string& needle) { return hay.find(needle); }

bool has_arg(const md::KernelInfo& k, md::ArgSource::Kind kind, const std::string& name) {
    return std::any_of(k.args.begin(), k.args.end(), [&](const md::KernelArg& a) { return a.src.kind == kind && a.src.name == name; });
}

}

TEST_CASE("module pass with text: one kernel mp_<module>_<pass> per selected pass, role pass, instance = the pass name, in declared order after the fused kernels") {
    const Outcome o = assemble_with_mocks({load("m51c_gather")}, {"m51c.gather"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const md::ProgramSource& ps = o.ps;

    const md::KernelInfo* fill = find_kernel(ps, "mp_m51c_gather_fill");
    const md::KernelInfo* gather = find_kernel(ps, "mp_m51c_gather_gather");
    REQUIRE(fill != nullptr);
    REQUIRE(gather != nullptr);
    CHECK((fill->role == md::KernelRole::pass));
    CHECK((gather->role == md::KernelRole::pass));
    CHECK(fill->instance == "fill");
    CHECK(gather->instance == "gather");
    CHECK(kernels_of_instance(ps, "fill", md::KernelRole::pass) == 1);
    CHECK(kernels_of_instance(ps, "gather", md::KernelRole::pass) == 1);

    const std::size_t i_fill = static_cast<std::size_t>(fill - ps.kernels.data());
    const std::size_t i_gather = static_cast<std::size_t>(gather - ps.kernels.data());
    CHECK(i_fill < i_gather);
    for (std::size_t i = 0; i < ps.kernels.size(); ++i)
        if (ps.kernels[i].role == md::KernelRole::fused) CHECK(i < i_fill);
    CHECK(pos_of(ps.text, "KERNEL void mp_m51c_gather_fill(") < pos_of(ps.text, "KERNEL void mp_m51c_gather_gather("));

    const std::string kf = kernel_text(ps, "mp_m51c_gather_fill"), kg = kernel_text(ps, "mp_m51c_gather_gather");
    CHECK(has(kf, "FIELD_WRITE(s, n, FIELD_READ(a, n) * 2.0f + 1.0f);"));
    CHECK(has(kg, "acc += FIELD_READ(s, nb_at(2, 0, 0));"));
    CHECK_FALSE(has(kf, "nb_at(2, 0, 0)"));
    CHECK_FALSE(has(kg, "FIELD_READ(a, n)"));
    for (const char* fused : {"fused_main_lean", "fused_main_writing"}) {
        const std::string kk = kernel_text(ps, fused);
        REQUIRE_FALSE(kk.empty());
        CHECK_FALSE(has(kk, "nb_at(2, 0, 0)"));
        CHECK_FALSE(has(kk, "FIELD_READ(a, n) * 2.0f"));
    }

    CHECK(has_arg(*fill, md::ArgSource::Kind::field, "a"));
    CHECK(has_arg(*fill, md::ArgSource::Kind::field, "s"));
    CHECK(has_arg(*gather, md::ArgSource::Kind::field, "s"));
    CHECK(has_arg(*gather, md::ArgSource::Kind::field, "b"));
    CHECK(has_arg(*gather, md::ArgSource::Kind::param, "scale"));
    CHECK_FALSE(has_arg(*fill, md::ArgSource::Kind::parity, "f"));
    CHECK_FALSE(has_arg(*gather, md::ArgSource::Kind::parity, "f"));
}

TEST_CASE("module pass text is line-mapped: a line of the program maps to the module, the pass file and the line in it") {
    const Outcome o = assemble_with_mocks({load("m51c_gather")}, {"m51c.gather"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const Src s = load("m51c_gather");
    const std::string body = s.text_of("gather.clh");
    for (const char* needle : {"acc += FIELD_READ(s, nb_at(-1, 0, 0));", "FIELD_WRITE(b, n, acc * P.scale);"}) {
        INFO(needle);
        const std::uint32_t in_file = line_of(body, needle);
        const std::uint32_t in_program = line_of(o.ps.text, needle);
        REQUIRE(in_file > 0);
        REQUIRE(in_program > 0);
        const auto at = o.ps.lines.lookup(in_program);
        REQUIRE(at.has_value());
        CHECK(at->first.module == "m51c.gather");
        CHECK(has(at->first.file, "gather.clh"));
        CHECK(at->second == in_file);
    }
}

TEST_CASE("a pass that names a population set gets the argument parity_<s> (u32, bound to the parity of the set)") {
    const Outcome o = assemble_with_mocks({load("m51c_pops")}, {"m51c.pops"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    for (const char* name : {"mp_m51c_pops_pre", "mp_m51c_pops_post"}) {
        INFO(name);
        const md::KernelInfo* k = find_kernel(o.ps, name);
        REQUIRE(k != nullptr);
        CHECK((k->role == md::KernelRole::pass));
        std::size_t parity_args = 0;
        for (const md::KernelArg& a : k->args)
            if (a.name == "parity_f") {
                ++parity_args;
                CHECK((a.type == turbolbm::ArgType::u32));
                CHECK((a.src.kind == md::ArgSource::Kind::parity));
                CHECK(a.src.name == "f");
            }
        CHECK(parity_args == 1);
        const std::string kt = kernel_text(o.ps, name);
        CHECK(has(kt, "parity_f"));
        CHECK(has(kt, "const uint parity_f"));
    }
    const std::string pre = kernel_text(o.ps, "mp_m51c_pops_pre"), post = kernel_text(o.ps, "mp_m51c_pops_post");
    CHECK(has(pre, "f_LOAD_IN(n, parity_f, pin);"));
    CHECK(has(post, "f_STORE_OUT(n, parity_f, p);"));
    CHECK(count_of(o.ps.text, "#define f_LOAD_IN") == 1);
    CHECK(count_of(o.ps.text, "#define f_STORE_OUT") == 1);
    CHECK(count_of(o.ps.text, "#define f_WRITE_IN") == 1);
    CHECK(count_of(o.ps.text, "#define f_LOAD_OUT") == 1);
}

TEST_CASE("a registered module that is not enabled adds no kernel, no library and no text") {
    const Outcome o = assemble_with_mocks({load("m51c_gather"), load("m51c_lib"), load("m51c_pops"), load("m51c_cell")}, {});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    for (const md::KernelInfo& k : o.ps.kernels) CHECK_FALSE(k.name.rfind("mp_", 0) == 0);
    CHECK_FALSE(has(o.ps.text, "m51c"));
    CHECK_FALSE(has(o.ps.text, "nb_at"));
    CHECK_FALSE(has(o.ps.text, "f_LOAD_IN"));
}

TEST_CASE("a pass that `when` does not select has no kernel and no text, the others stay") {
    Src s = load("m51c_gather");
    s.sub("file   = \"gather.clh\"\n", "file   = \"gather.clh\"\nwhen   = \"no.such.capability\"\n");
    const Outcome o = assemble_with_mocks({s}, {"m51c.gather"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    CHECK(find_kernel(o.ps, "mp_m51c_gather_fill") != nullptr);
    CHECK(find_kernel(o.ps, "mp_m51c_gather_gather") == nullptr);
    CHECK_FALSE(has(o.ps.text, "nb_at(2, 0, 0)"));
    CHECK(kernels_of_instance(o.ps, "gather", md::KernelRole::pass) == 0);
}

TEST_CASE("a pass with CELL_SET stores its cell-type word once, at the end, and tests its domain before its text") {
    const Outcome o = assemble_with_mocks({load("m51c_cell")}, {"m51c.cell"});
    REQUIRE_MESSAGE(o.accepted, what_of(o));
    const md::KernelInfo* k = find_kernel(o.ps, "mp_m51c_cell_markpass");
    REQUIRE(k != nullptr);
    const std::string kt = kernel_text(o.ps, "mp_m51c_cell_markpass");
    REQUIRE(count_of(kt, "fld_celltype_st(") == 1);
    const std::size_t set_at = pos_of(kt, "CELL_SET(celltype_out, mark,");
    const std::size_t store_at = pos_of(kt, "fld_celltype_st(");
    REQUIRE(set_at != std::string::npos);
    CHECK(set_at < store_at);
    const std::size_t ret_at = pos_of(kt, "return");
    const std::size_t text_at = pos_of(kt, "uint cnt = 0u;");
    REQUIRE(ret_at != std::string::npos);
    REQUIRE(text_at != std::string::npos);
    CHECK(ret_at < text_at);

    SUBCASE("a pass without CELL_SET has no celltype_out") {
        const Outcome g = assemble_with_mocks({load("m51c_gather")}, {"m51c.gather"});
        REQUIRE_MESSAGE(g.accepted, what_of(g));
        CHECK_FALSE(has(kernel_text(g.ps, "mp_m51c_gather_gather"), "celltype_out"));
        CHECK(count_of(kernel_text(g.ps, "mp_m51c_gather_gather"), "fld_celltype_st(") == 0);
    }
}
