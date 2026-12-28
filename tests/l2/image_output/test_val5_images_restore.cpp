#include "../../l1/image_output/m6_6b_rig.hpp"
#include "m6_6b_decode.hpp"

using namespace turbolbm_m66b;

namespace {

#if M66B_HAVE_DECL && M66B_HAVE_RASTER
std::uint64_t kHalf = 20, kFull = 40;
struct Span {
    Span(std::uint64_t half, std::uint64_t full) { kHalf = half; kFull = full; }
    ~Span() { kHalf = 20; kFull = 40; }
};
std::vector<std::uint64_t> frame_steps(std::uint64_t lo, std::uint64_t hi) {
    std::vector<std::uint64_t> v;
    for (std::uint64_t t = (lo / 10 + 1) * 10; t <= hi; t += 10) v.push_back(t);
    return v;
}

ol::Images output(const fs::path& dir) { return images(dir.string(), 10); }

fs::path ck_dir(const fs::path& root, std::uint64_t step) { return turbolbm_api::ckpt_dir(root, step); }

void same_checkpoint(const fs::path& a, const fs::path& b, std::uint64_t step, const std::string& what, bool owned_only = false) {
    for (std::size_t blk = 0; blk < 8; ++blk) {
        const std::string name = "block_" + std::to_string(blk) + ".h5";
        const fs::path fa = ck_dir(a, step) / name, fb = ck_dir(b, step) / name;
        REQUIRE_MESSAGE(fs::exists(fa), "missing " << fa.string());
        REQUIRE_MESSAGE(fs::exists(fb), "missing " << fb.string());
        const Datasets da = owned_only ? owned_datasets(fa) : datasets(fa), db = owned_only ? owned_datasets(fb) : datasets(fb);
        CHECK_MESSAGE(da.data.size() == db.data.size(), what << ": block " << blk << ": " << da.data.size() << " datasets against " << db.data.size());
        for (const auto& kv : da.data) {
            const auto it = db.data.find(kv.first);
            if (it == db.data.end()) {
                CHECK_MESSAGE(false, what << ": block " << blk << ": dataset " << kv.first << " is missing in the other checkpoint");
                continue;
            }
            const bool eq = turbolbm_api::same_bytes(kv.second, it->second);
            CHECK_MESSAGE(eq, what << ": block " << blk << ": dataset " << kv.first << " differs in " << turbolbm_api::count_diff(kv.second, it->second) << " bytes");
        }
    }
}

State uninterrupted(const fs::path& dir, bool graphics) {
    std::vector<ol::Images> o;
    if (graphics) o.push_back(output(dir / "img"));
    ol::Simulation s = drop_with_images(drop({2, 2, 2}), o, dir / "ck");
    s.run(kFull);
    s.write_checkpoint();
    return state_of(s);
}
#endif

}

static void val5_a() {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path ref = out("val5_a_ref"), cut = out("val5_a_cut");
    const State full = uninterrupted(ref, true);
    State at_half;
    {
        ol::Simulation s = drop_with_images(drop({2, 2, 2}), {output(cut / "img")}, cut / "ck");
        s.run(kHalf);
        s.write_checkpoint();
        at_half = state_of(s);
    }
    REQUIRE(at_half.t == kHalf);
    ol::Simulation r = ol::Simulation::restart(cut / "ck");
    REQUIRE(r.time() == kHalf);
    same_state(at_half, state_of(r), "right after the restore");
    r.run(kFull - kHalf);
    r.write_checkpoint();
    same_state(full, state_of(r), "restored run against the uninterrupted run");
    same_checkpoint(ref / "ck", cut / "ck", kFull, "checkpoint of step 40");
    const auto fa = files_of(ref / "img"), fb = files_of(cut / "img");
    REQUIRE_MESSAGE(!fa.empty(), "the uninterrupted run wrote no image file");
    for (const char* cam : {"front", "top"})
        for (std::uint64_t t : frame_steps(0, kFull)) CHECK_MESSAGE(fa.count(turbolbm::render::image_file_name("frame", cam, t, turbolbm::render::ImageFormat::png)) == 1, "the uninterrupted run wrote no frame of " << cam << " at step " << t);
    std::set<std::string> na, nb;
    for (const auto& kv : fa) na.insert(kv.first);
    for (const auto& kv : fb) nb.insert(kv.first);
    CHECK_MESSAGE(na == nb, "the interrupted run wrote " << nb.size() << " files, the uninterrupted run " << na.size());
    for (const auto& kv : fa) {
        const auto it = fb.find(kv.first);
        if (it != fb.end()) CHECK_MESSAGE(kv.second == it->second, kv.first << " differs between the interrupted and the uninterrupted run");
    }
    CHECK_MESSAGE(!turbolbm_api::same_bytes(at_half.fields.at("u"), full.fields.at("u")), "control: the state at step 20 equals the state at step 40");
    std::set<std::vector<std::uint8_t>> distinct;
    for (const auto& kv : fa) distinct.insert(kv.second);
    CHECK_MESSAGE(distinct.size() > 1, "control: every image file of the run has the same bytes");
#endif
}

static void val5_b() {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path ref = out("val5_b_ref"), cut = out("val5_b_cut");
    const State full = uninterrupted(ref, false);
    {
        ol::Simulation s = drop_with_images(drop({2, 2, 2}), {output(cut / "img")}, cut / "ck");
        s.run(kHalf);
        s.write_checkpoint();
    }
    ol::RestartOptions ro;
    set_restart_images(ro, std::vector<ol::Images>{});
    ol::Simulation r = ol::Simulation::restart(cut / "ck", {}, ro);
    REQUIRE(r.time() == kHalf);
    r.run(kFull - kHalf);
    r.write_checkpoint();
    same_state(full, state_of(r), "restored with graphics off against the run without graphics");
    same_checkpoint(ref / "ck", cut / "ck", kFull, "checkpoint of step 40, graphics on then off, owned cells", true);
    CHECK_MESSAGE(manifest_str(manifest(cut / "ck"), "restore.repartition") == "halo_width", "the manifest does not state the halo-only restore");
    const auto names = names_of(cut / "img");
    for (const char* cam : {"front", "top"})
        for (std::uint64_t t : frame_steps(0, kHalf)) CHECK_MESSAGE(names.count(turbolbm::render::image_file_name("frame", cam, t, turbolbm::render::ImageFormat::png)) == 1, "no frame of " << cam << " at step " << t << " (the frame of the last step 20 is written at the end of the run)");
    CHECK_MESSAGE(names.size() == 2 * frame_steps(0, kHalf).size(), "files after the restore with graphics off: " << names.size() << ", expected the steps 10 to " << kHalf << " of two cameras and nothing later");
    for (const std::string& n : names) CHECK_MESSAGE([&] { for (std::uint64_t t : frame_steps(0, kHalf)) { char b[24]; std::snprintf(b, sizeof b, "%010llu", static_cast<unsigned long long>(t)); if (has(n, b)) return true; } return false; }(), "a file of the step after the restore with graphics off: " << n);
#endif
}

static void val5_c() {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path ref = out("val5_c_ref"), cut = out("val5_c_cut");
    const State full = uninterrupted(ref, true);
    {
        ol::Simulation s = drop_with_images(drop({2, 2, 2}), {}, cut / "ck");
        s.run(kHalf);
        s.write_checkpoint();
    }
    ol::RestartOptions ro;
    set_restart_images(ro, std::vector<ol::Images>{output(cut / "img")});
    ol::Simulation r = ol::Simulation::restart(cut / "ck", {}, ro);
    REQUIRE(r.time() == kHalf);
    r.run(kFull - kHalf);
    r.write_checkpoint();
    same_state(full, state_of(r), "restored with graphics on against the uninterrupted run");
    same_checkpoint(ref / "ck", cut / "ck", kFull, "checkpoint of step 40, graphics off then on, owned cells", true);
    CHECK_MESSAGE(manifest_str(manifest(cut / "ck"), "restore.repartition") == "halo_width", "the manifest does not state the halo-only restore");
    const auto fa = files_of(ref / "img"), fb = files_of(cut / "img");
    for (const char* cam : {"front", "top"})
        for (std::uint64_t t : frame_steps(kHalf, kFull)) {
            const std::string n = turbolbm::render::image_file_name("frame", cam, t, turbolbm::render::ImageFormat::png);
            INFO(n);
            REQUIRE_MESSAGE(fa.count(n) == 1, "the uninterrupted run wrote no " << n);
            REQUIRE_MESSAGE(fb.count(n) == 1, "the restored run wrote no " << n);
            CHECK_MESSAGE(fa.at(n) == fb.at(n), n << " differs from the file of the run with graphics on all the time");
        }
    for (const auto& kv : fb) CHECK_MESSAGE((fa.count(kv.first) == 1 && fa.at(kv.first) == kv.second), kv.first << " has no equal file in the uninterrupted run");
#endif
}

TEST_CASE("graphics on, checkpoint at 20, restore: fields, checkpoint and image files equal the uninterrupted run") {
    val5_a();
}

TEST_CASE("graphics on, checkpoint at 20, restore: fields, checkpoint and image files equal the uninterrupted run, the 100 + 100 steps of the gate" * doctest::test_suite("full")) {
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const Span span(100, 200);
#endif
    val5_a();
}

TEST_CASE("(b) graphics on, checkpoint at 20, restore with graphics off: fields and checkpoint equal the run without graphics") {
    val5_b();
}

TEST_CASE("(b) graphics on, checkpoint at 20, restore with graphics off: fields and checkpoint equal the run without graphics, the 100 + 100 steps of the gate" * doctest::test_suite("full")) {
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const Span span(100, 200);
#endif
    val5_b();
}

TEST_CASE("(c) graphics off, checkpoint at 20, restore with graphics on: fields equal, the files of steps 30 (and 40) equal") {
    val5_c();
}

TEST_CASE("(c) graphics off, checkpoint at 20, restore with graphics on: fields equal, the files of steps 30 (and 40) equal, the 100 + 100 steps of the gate" * doctest::test_suite("full")) {
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const Span span(100, 200);
#endif
    val5_c();
}
