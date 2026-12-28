#include "../../l1/image_output/m6_6b_rig.hpp"
#include "m6_6b_decode.hpp"

using namespace turbolbm_m66b;

namespace {

#if M66B_HAVE_DECL && M66B_HAVE_RASTER
std::uint64_t step_of(const std::string& file) {
    const std::size_t dot = file.rfind('.');
    return std::stoull(file.substr(dot - 10, 10));
}
#endif

}

TEST_CASE("F2 (a) (b) every file is complete when run() returns, and a checkpoint is written after the frames up to its step are complete") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("worker_complete");
    ol::Images i = images((dir / "img").string(), 1);
    i.size = {32, 24};
    ol::Simulation s = drop_with_images(drop({2, 2, 2}), {i});
    s.checkpoint(dir / "ck", 3, 5);
    s.run(9);
    const auto files = files_of(dir / "img");
    CHECK_MESSAGE(files.size() == 18, "frames of two cameras at every = 1 over 9 steps: " << files.size() << " files, expected 18");
    for (const auto& kv : files) {
        const Decoded d = decode_file(dir / "img" / kv.first);
        CHECK_MESSAGE(d.ok, kv.first << ": " << d.err);
        CHECK(d.w == 32);
    }
    for (std::uint64_t k : {3u, 6u, 9u}) {
        const fs::path ck = turbolbm_api::ckpt_dir(dir / "ck", k) / "checkpoint.toml";
        REQUIRE_MESSAGE(fs::exists(ck), "no checkpoint of step " << k);
        const fs::file_time_type tck = fs::last_write_time(ck);
        for (const auto& kv : files)
            if (step_of(kv.first) <= k) CHECK_MESSAGE(fs::last_write_time(dir / "img" / kv.first) <= tck, kv.first << " was completed after the checkpoint of step " << k << " was written");
    }
    s.run(1);
    s.write_checkpoint();
    for (const char* cam : {"front", "top"}) CHECK_MESSAGE(fs::exists(dir / "img" / turbolbm::render::image_file_name("frame", cam, 10, turbolbm::render::ImageFormat::png)), "no frame of " << cam << " at step 10");
    CHECK_MESSAGE(names_of(dir / "img").size() == 20, "files after step 10: " << names_of(dir / "img").size());
#endif
}

TEST_CASE("F2 (c) F7 (d) a write error of the worker is reported by run() naming the file, nothing later is written silently, and no truncated final file exists") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("worker_error");
    {
        const fs::path img = dir / "sabotaged";
        ol::Images i = images(img.string(), 1, {camera("front")});
        i.size = {32, 24};
        ol::Simulation s = drop_with_images(drop(), {i});
        s.finalize();
        fs::remove_all(img);
        write_text(img, "not a folder");
        const Thrown t = catch_error([&] { s.run(3); });
        REQUIRE_MESSAGE(t.thrown, "run() returned without an error although no frame could be written");
        CHECK_MESSAGE((has(t.message, "sabotaged") || has(t.message, "frame_front")), "the error does not name the file: " << t.message);
        CHECK(fs::is_regular_file(img));
        const std::set<std::string> before = names_of(dir);
        (void)catch_error([&] { s.run(1); });
        CHECK_MESSAGE(names_of(dir) == before, "a later run wrote files after the error");
    }
    {
        ol::Images i = images((dir / "fine").string(), 1, {camera("front")});
        i.size = {32, 24};
        ol::Simulation s = drop_with_images(drop(), {i});
        const Thrown t = catch_error([&] { s.run(3); });
        CHECK_MESSAGE(!t.thrown, t.message);
        CHECK(names_of(dir / "fine").size() == 3);
    }
    {
        const fs::path img = dir / "forced";
        ol::Images i = images(img.string(), 1, {camera("front"), camera("side", {40.0, 30.0, 25.0})});
        i.size = {32, 24};
        ol::Simulation s = drop_with_images(drop(), {i});
        s.finalize();
        fs::create_directories(img / turbolbm::render::image_file_name("frame", "front", 2, turbolbm::render::ImageFormat::png));
        const Thrown t = catch_error([&] { s.run(3); });
        CHECK_MESSAGE(t.thrown, "run() returned without an error although the final name of a frame is a folder");
        for (const auto& e : fs::directory_iterator(img))
            if (e.is_regular_file() && e.path().extension() == ".png") {
                const Decoded d = decode_file(e.path());
                CHECK_MESSAGE(d.ok, e.path().filename().string() << " is a truncated or damaged file under its final name: " << d.err);
            }
    }
#endif
}

TEST_CASE("F7 (c) a restart from step t overwrites and removes nothing below t, drops the frames above t, and the frames written again are the same bytes") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("worker_restart");
    ol::Images i = images((dir / "img").string(), 1);
    i.size = {32, 24};
    {
        ol::Simulation s = drop_with_images(drop(), {i}, dir / "ck");
        s.checkpoint(dir / "ck", 3, 5);
        s.run(6);
    }
    const auto first = files_of(dir / "img");
    REQUIRE(first.size() == 12);
    std::map<std::string, fs::file_time_type> mt;
    for (const auto& kv : first) mt[kv.first] = fs::last_write_time(dir / "img" / kv.first);
    ol::Simulation r = ol::Simulation::restart(turbolbm_api::ckpt_dir(dir / "ck", 3));
    REQUIRE(r.time() == 3);
    const auto kept = files_of(dir / "img");
    for (const auto& kv : first) {
        if (step_of(kv.first) <= 3) {
            CHECK_MESSAGE(kept.count(kv.first) == 1, kv.first << " (step <= 3) was removed by the restart");
            if (kept.count(kv.first)) {
                CHECK_MESSAGE(kept.at(kv.first) == kv.second, kv.first << " was changed by the restart");
                CHECK_MESSAGE(fs::last_write_time(dir / "img" / kv.first) == mt.at(kv.first), kv.first << " was written again by the restart");
            }
        } else {
            CHECK_MESSAGE(kept.count(kv.first) == 0, kv.first << " (step above the restored step 3) was not dropped");
        }
    }
    r.run(3);
    const auto again = files_of(dir / "img");
    CHECK(again.size() == 12);
    for (const auto& kv : first) CHECK_MESSAGE((again.count(kv.first) == 1 && again.at(kv.first) == kv.second), kv.first << " differs after the second pass");
#endif
}

TEST_CASE("F2 a write error of the worker stops the run early: run(40) with every = 2 throws naming the file after at most the third due frame") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("worker_early");
    const fs::path img = dir / "sabotaged";
    ol::Images i = images(img.string(), 2, {camera("front")});
    i.size = {32, 24};
    ol::Simulation s = drop_with_images(drop(), {i});
    s.finalize();
    fs::remove_all(img);
    write_text(img, "not a folder");
    const Thrown t = catch_error([&] { s.run(40); });
    REQUIRE_MESSAGE(t.thrown, "run(40) returned without an error");
    CHECK_MESSAGE((has(t.message, "sabotaged") || has(t.message, "frame_front")), "the error does not name the file: " << t.message);
    CHECK_MESSAGE(s.time() <= 6, "the run went on to step " << s.time() << " after the write error of the frame of step 2 (bound: step 6, the third due frame)");
#endif
}

TEST_CASE("F7 a stale <frame>.tmp left by a kill is harmless: the restart succeeds and no .tmp file remains after the run") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("worker_stale_tmp");
    ol::Images i = images((dir / "img").string(), 2, {camera("front")});
    i.size = {32, 24};
    {
        ol::Simulation s = drop_with_images(drop(), {i}, dir / "ck");
        s.run(4);
        s.write_checkpoint();
    }
    for (std::uint64_t k : {2u, 6u}) write_text(dir / "img" / (turbolbm::render::image_file_name("frame", "front", k, turbolbm::render::ImageFormat::png) + ".tmp"), "stale");
    const auto count_tmp = [&] {
        std::size_t n = 0;
        for (const auto& e : fs::directory_iterator(dir / "img")) n += e.path().extension() == ".tmp";
        return n;
    };
    REQUIRE(count_tmp() == 2);
    std::unique_ptr<ol::Simulation> r;
    const Thrown t = catch_error([&] { r = std::make_unique<ol::Simulation>(ol::Simulation::restart(dir / "ck")); r->run(4); });
    CHECK_MESSAGE(!t.thrown, "restart with stale temporary files: " << t.message);
    CHECK_MESSAGE(count_tmp() == 0, count_tmp() << " .tmp file(s) remain after the run");
    CHECK(names_of(dir / "img").size() == 4);
#endif
}
