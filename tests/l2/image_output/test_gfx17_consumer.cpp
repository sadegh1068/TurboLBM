#include <functional>

#include "../../l1/image_output/m6_6b_rig.hpp"
#include "m6_6b_decode.hpp"

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL && M66B_HAVE_RASTER
namespace {

ol::Simulation strict_drop(const std::function<void(ol::Simulation&)>& outputs) {
    const turbolbm_m59::World w = drop();
    ol::Options o = drop_options(w);
    o.policy = "strict";
    ol::Simulation s(o);
    turbolbm_m59::declare(s, w);
    outputs(s);
    return s;
}

void same_owned(const fs::path& a, const fs::path& b, std::uint64_t step, std::size_t blocks, const std::string& what, bool expect_equal, std::size_t* differing = nullptr) {
    std::size_t diff = 0;
    for (std::size_t k = 0; k < blocks; ++k) {
        const std::string name = "block_" + std::to_string(k) + ".h5";
        const Datasets da = owned_datasets(turbolbm_api::ckpt_dir(a, step) / name), db = owned_datasets(turbolbm_api::ckpt_dir(b, step) / name);
        CHECK_MESSAGE(da.data.size() == db.data.size(), what << ": block " << k << ": dataset counts");
        for (const auto& kv : da.data) {
            const auto it = db.data.find(kv.first);
            if (it == db.data.end() || !turbolbm_api::same_bytes(kv.second, it->second)) ++diff;
        }
    }
    if (expect_equal) CHECK_MESSAGE(diff == 0, what << ": " << diff << " datasets differ at the owned cells");
    if (differing) *differing = diff;
}

State run_with(const fs::path& root, const turbolbm_m59::World& w, std::uint64_t steps, bool images_on, const fs::path& imgdir) {
    ol::Simulation s = drop_sim(w);
    if (images_on) {
        ol::Images i = images(imgdir.string(), 1, {camera("front")});
        i.size = {32, 24};
        declare_images(s, i);
    }
    s.checkpoint(root, 1000000);
    s.run(steps);
    s.write_checkpoint();
    return state_of(s);
}

}
#endif

TEST_CASE("F1 an image output coloured by a derived field works under the strict read policy; the field output of the same field is the control") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    using turbolbm::render::ImageFormat;
    const fs::path dir = out("consumer_strict");
    {
        ol::Simulation s = strict_drop([&](ol::Simulation& sim) { sim.output_fields((dir / "fields").string(), {"u"}, 2); });
        const Thrown t = catch_error([&] { s.run(4); });
        CHECK_MESSAGE(!t.thrown, "control: the field output of u under the strict policy: " << t.message);
    }
    ol::Simulation s = strict_drop([&](ol::Simulation& sim) {
        ol::Images i = images((dir / "img").string(), 2, {camera("front")});
        i.colour_by = "u";
        declare_images(sim, i);
    });
    const Thrown t = catch_error([&] { s.run(4); });
    CHECK_MESSAGE(!t.thrown, "an image output coloured by u under the strict policy: " << t.message);
    std::set<std::string> want;
    for (std::uint64_t k : {2u, 4u}) want.insert(turbolbm::render::image_file_name("frame", "front", k, ImageFormat::png));
    CHECK_MESSAGE(names_of(dir / "img") == want, "files: " << names_of(dir / "img").size() << ", expected the steps 2 and 4");
#endif
}

TEST_CASE("I7 through the front end: image outputs at every = 1 leave the raw owned slots bit-identical after 20 steps (1 block and 2 x 2 x 2 blocks); a changed force separates (control)") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    for (const Shape blocks : {Shape{1, 1, 1}, Shape{2, 2, 2}}) {
        const std::size_t nb = static_cast<std::size_t>(blocks[0]) * blocks[1] * blocks[2];
        const std::string tag = std::to_string(nb);
        INFO(nb << " block(s)");
        const fs::path dir = out("i7_front_" + tag);
        const turbolbm_m59::World w = drop(blocks);
        const State on = run_with(dir / "on", w, 20, true, dir / "img"), off = run_with(dir / "off", w, 20, false, {});
        same_state(off, on, "fields with and without image outputs");
        same_owned(dir / "off", dir / "on", 20, nb, "raw owned slots, " + tag + " block(s)", true);
        CHECK_MESSAGE(names_of(dir / "img").size() == 20, "frames written at every = 1: " << names_of(dir / "img").size());
        turbolbm_m59::World w2 = w;
        w2.force = {0.0, 0.0, -1.5e-4};
        (void)run_with(dir / "flip", w2, 20, false, {});
        std::size_t diff = 0;
        same_owned(dir / "off", dir / "flip", 20, nb, "control", false, &diff);
        CHECK_MESSAGE(diff > 0, "control: a changed force leaves the slots equal");
    }
#endif
}
