// Driver::known_step after a kernel launch that fails: only steps that the device has surely finished count, and not those that were still in its queue.
#include <doctest/doctest.h>

#include <string>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

namespace {

/* Leaves the kernel of the steps without its population buffer, so that its next launch is refused. */
void lose_buffer(Rig& r) {
    {
        const auto gone = be::test_device().allocate(be::BufferDesc{.bytes = 64});
        for (const md::KernelInfo& k : r.built.source.kernels)
            for (const auto& arg : k.args)
                if (k.name == "fused_main_lean" && arg.src.kind == md::ArgSource::Kind::population) r.built.program->kernel(k.name).set(arg.name, *gone);
    }
    sm::commit_reassembly(r.built, sm::prepare_reassembly(be::test_device(), r.built, r.built.config));
}

}

TEST_CASE("the last known step after a failed launch") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig r(reg, config16());
    r.drv.setup();
    CHECK(r.drv.known_step() == 0);
    r.drv.run(6);
    CHECK(r.drv.known_step() == 6);
    bool read = false;
    SUBCASE("finished at step 6") { (void)r.drv.finish(); }
    SUBCASE("read at step 6") {
        (void)r.drv.read_field("celltype");
        read = true;
    }
    INFO("read " << read);
    r.drv.run(4);
    CHECK(r.drv.known_step() == 10);
    lose_buffer(r);
    std::string what;
    try {
        r.drv.run(5);
    } catch (const turbolbm::Error& e) {
        what = e.what();
    }
    CHECK_MESSAGE(what.find("unbound arguments:") != std::string::npos, what);
    CHECK_THROWS_WITH_AS((void)r.drv.step(), doctest::Contains("unusable after an earlier failure"), turbolbm::Error);
    CHECK(r.drv.known_step() == 6);
}
