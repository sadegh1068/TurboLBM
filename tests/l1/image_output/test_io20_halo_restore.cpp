#include "m6_6b_rig.hpp"

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL
namespace {

constexpr std::uint64_t kAt = 4;

State checkpointed(const fs::path& root, bool graphics, const fs::path& imgdir) {
    std::vector<ol::Images> o;
    if (graphics) o.push_back(images(imgdir.string(), 1000, {camera("front")}));
    ol::Simulation s = drop_with_images(drop({2, 2, 2}), o, root);
    s.run(kAt);
    s.write_checkpoint();
    return state_of(s);
}

}
#endif

TEST_CASE("a checkpoint written with graphics on restores with graphics off without a partition request, and the manifest says so") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("restore_on_to_off");
    const State at = checkpointed(dir / "ck", true, dir / "img");
    REQUIRE(at.t == kAt);
    ol::RestartOptions ro;
    set_restart_images(ro, std::vector<ol::Images>{});
    std::unique_ptr<ol::Simulation> r;
    const Thrown t = catch_error([&] { r = std::make_unique<ol::Simulation>(ol::Simulation::restart(dir / "ck", {}, ro)); });
    REQUIRE_MESSAGE(!t.thrown, "the restore of a halo-only difference is refused: " << t.message);
    same_state(at, state_of(*r), "restored with graphics off");
    r->run(1);
    const toml::table m = manifest(dir / "ck");
    CHECK_MESSAGE(manifest_str(m, "restore.repartition") == "halo_width", "[restore] repartition = '" << manifest_str(m, "restore.repartition") << "'");
    if (const toml::array* a = m.get_as<toml::array>("block"))
        for (const toml::node& n : *a) CHECK(n.as_table()->get("halo")->value_or<std::int64_t>(-1) == 1);
    CHECK_FALSE(has(r->describe(), "front"));
#endif
}

TEST_CASE("a checkpoint written with graphics off restores with graphics on without a partition request, and the manifest says so") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("restore_off_to_on");
    const State at = checkpointed(dir / "ck", false, {});
    ol::RestartOptions ro;
    set_restart_images(ro, std::vector<ol::Images>{images((dir / "img").string(), 1000, {camera("front")})});
    std::unique_ptr<ol::Simulation> r;
    const Thrown t = catch_error([&] { r = std::make_unique<ol::Simulation>(ol::Simulation::restart(dir / "ck", {}, ro)); });
    REQUIRE_MESSAGE(!t.thrown, "the restore of a halo-only difference is refused: " << t.message);
    same_state(at, state_of(*r), "restored with graphics on");
    r->run(1);
    const toml::table m = manifest(dir / "ck");
    CHECK_MESSAGE(manifest_str(m, "restore.repartition") == "halo_width", "[restore] repartition = '" << manifest_str(m, "restore.repartition") << "'");
    if (const toml::array* a = m.get_as<toml::array>("block"))
        for (const toml::node& n : *a) CHECK(n.as_table()->get("halo")->value_or<std::int64_t>(-1) == 2);
    CHECK_MESSAGE(has(r->describe(), "front"), "describe() of the restarted run does not name the camera of the new image output");
#endif
}

TEST_CASE("controls: the same halo restores with no [restore] record, a stored image output continues, an asked partition still works") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    {
        const fs::path dir = out("restore_same_on");
        const State at = checkpointed(dir / "ck", true, dir / "img");
        ol::Simulation r = ol::Simulation::restart(dir / "ck");
        same_state(at, state_of(r), "restored, graphics on both times");
        r.run(1);
        CHECK_FALSE_MESSAGE(manifest_has(manifest(dir / "ck"), "restore"), "a restore with the same halo wrote a [restore] record");
        CHECK_MESSAGE(has(r.describe(), "front"), "the image output stored in the checkpoint did not come back (describe() names no camera)");
    }
    {
        const fs::path dir = out("restore_same_off");
        const State at = checkpointed(dir / "ck", false, {});
        ol::Simulation r = ol::Simulation::restart(dir / "ck");
        same_state(at, state_of(r), "restored, graphics off both times");
        r.run(1);
        CHECK_FALSE(manifest_has(manifest(dir / "ck"), "restore"));
    }
    {
        const fs::path dir = out("restore_other_blocks");
        (void)checkpointed(dir / "ck", true, dir / "img");
        ol::RestartOptions ro;
        set_restart_images(ro, std::vector<ol::Images>{});
        ro.blocks = std::array<std::uint32_t, 3>{1, 1, 1};
        const Thrown asked = catch_error([&] { ol::Simulation r = ol::Simulation::restart(dir / "ck", {}, ro); r.run(1); });
        CHECK_MESSAGE(!asked.thrown, "a restore on an asked partition: " << asked.message);
    }
#endif
}
