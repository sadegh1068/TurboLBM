#include <doctest/doctest.h>

#include "../l1_device.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"
#include "m61b_rig.hpp"

using namespace turbolbm_m61b;

namespace {
std::string hex(std::uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%X", static_cast<unsigned>(v));
    return b;
}
}

TEST_CASE("F7 the cell-type read beyond a non-periodic outer face is the wall kind; inside the domain, not held, it is all ones") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    namespace rn = turbolbm::render;
    const U3 shape{16, 16, 16};
    md::ModelConfig cfg = plain_config(shape);
    M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> eng = make_plain_engine(shape, {2, 1, 1}, cfg, {true, true, false});
    REQUIRE(eng->block_count() == 2);
    rn::BlockInputs in = eng->render_block(0);
    rn::RenderSettings st;
    st.width = 64;
    st.height = 48;
    st.iso_field = "iso";
    st.colour_field = "u";
    const rn::RenderProgram prog = rn::make_render_program(in, st);

    struct Q {
        int x, y, z;
    };
    const std::vector<Q> qs = {{5, 5, -1}, {5, 5, -2}, {5, 5, 16}, {5, 5, 17}, {5, 5, 0}, {5, 5, 5}, {12, 5, 5}};
    std::string body;
    for (std::size_t i = 0; i < qs.size(); ++i) body += "    rd_out[" + std::to_string(i) + "] = rd_ct_at(" + std::to_string(qs[i].x) + ", " + std::to_string(qs[i].y) + ", " + std::to_string(qs[i].z) + ");\n";
    const std::string src = prog.text + "\nKERNEL void rd_test_ct(const GLOBAL fld_celltype_t* restrict fld_celltype, GLOBAL uint* restrict rd_out)\n{\n" + body + "}\n";
    be::fresh_cache_dir("m61b_outer_face");
    const std::vector<be::KernelSignature> sig{{"rd_test_ct", {{"fld_celltype", turbolbm::ArgType::buffer_const}, {"rd_out", turbolbm::ArgType::buffer}}}};
    std::unique_ptr<be::Program> program = in.device->build(src, sig, be::BuildOptions{});
    be::Kernel& k = program->kernel("rd_test_ct");
    std::unique_ptr<be::Buffer> out = in.device->allocate(be::BufferDesc{qs.size() * 4, false});
    k.set("fld_celltype", in.buffer("celltype"));
    k.set("rd_out", *out);
    std::unique_ptr<be::Queue> q = in.device->queue();
    be::Launch l;
    l.dims = 1;
    l.global = {1, 1, 1};
    l.local = {1, 1, 1};
    q->launch(k, l).wait();
    std::vector<std::uint32_t> w(qs.size(), 0u);
    q->read(*out, 0, qs.size() * 4, w.data()).wait();

    const md::BitGroup* kind = eng->celltypes().find("kind");
    REQUIRE(kind != nullptr);
    const std::uint32_t wall = kind->code("wall"), fluid = kind->code("fluid"), mask = kind->mask();
    const std::uint32_t eb = md::elem_bytes(eng->celltypes().elem());
    const std::uint32_t ones = eb >= 4 ? 0xFFFFFFFFu : ((1u << (8 * eb)) - 1u);
    REQUIRE(wall != fluid);
    for (std::size_t i = 0; i < 4; ++i)
        CHECK_MESSAGE(((w[i] & mask) == wall && w[i] != 0xFFFFFFFFu && w[i] != ones), "rd_ct_at(" << qs[i].x << ", " << qs[i].y << ", " << qs[i].z << ") beyond the non-periodic face z returned 0x" << hex(w[i]) << ", expected the wall kind");
    CHECK_MESSAGE((w[4] & mask) == wall, "control: the wall cell inside the domain returned 0x" << hex(w[4]));
    CHECK_MESSAGE((w[5] & mask) == fluid, "control: the fluid cell returned 0x" << hex(w[5]));
    CHECK_MESSAGE((w[6] == 0xFFFFFFFFu || w[6] == ones), "a coordinate inside the domain that block 0 does not hold returned 0x" << hex(w[6]) << ", expected all ones");
#endif
}
