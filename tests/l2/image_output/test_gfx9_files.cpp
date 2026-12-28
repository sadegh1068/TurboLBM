#include "../../l1/image_output/m6_6b_rig.hpp"
#include "m6_6b_decode.hpp"

using namespace turbolbm_m66b;

namespace {

#if M66B_HAVE_DECL && M66B_HAVE_RASTER
std::string expect_name(const std::string& name, const std::string& cam, std::uint64_t step, turbolbm::render::ImageFormat f) { return turbolbm::render::image_file_name(name, cam, step, f); }

struct World2 {
    ol::Simulation sim;
    fs::path png, qoi;
};
World2 make_world(const std::string& tag, std::uint64_t every) {
    const fs::path dir = out(tag);
    ol::Images p = images((dir / "png").string(), every);
    p.name = "frame";
    ol::Images q = images((dir / "qoi").string(), every);
    q.name = "snap";
    q.format = "qoi";
    return World2{drop_with_images(drop({2, 2, 2}), {p, q}), dir / "png", dir / "qoi"};
}

std::set<std::string> names_at(const std::string& name1, const std::string& name2, std::initializer_list<std::uint64_t> steps) {
    using turbolbm::render::ImageFormat;
    std::set<std::string> s;
    for (std::uint64_t t : steps)
        for (const char* cam : {"front", "top"}) {
            s.insert(expect_name(name1, cam, t, ImageFormat::png));
            s.insert(expect_name(name2, cam, t, ImageFormat::qoi));
        }
    return s;
}
#endif

}

TEST_CASE("files at the declared interval, written at the end of the run: names, count, size, decodable, equal to the frame of the hook bit for bit") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    using turbolbm::render::ImageFormat;
    World2 w = make_world("files_every3", 3);
    w.sim.finalize();
    CHECK_MESSAGE(names_of(w.png).empty(), "a file exists at step 0 (png output)");
    CHECK_MESSAGE(names_of(w.qoi).empty(), "a file exists at step 0 (qoi output)");
    w.sim.run(2);
    CHECK_MESSAGE((names_of(w.png).empty() && names_of(w.qoi).empty()), "a file was written at step 2 although no frame is due");
    w.sim.run(1);
    std::map<std::string, turbolbm::render::Composite> hook;
    for (const std::string cam : {"front", "top"})
        for (std::size_t o = 0; o < 2; ++o) hook[std::to_string(o) + cam + "3"] = turbolbm::sim::api::composite_camera_now(w.sim, o, cam);
    {
        std::set<std::string> all;
        for (const auto& n : names_of(w.png)) all.insert(n);
        for (const auto& n : names_of(w.qoi)) all.insert(n);
        CHECK_MESSAGE(all == names_at("frame", "snap", {3}), "files after run(3): " << all.size() << ", expected the step 3 of two cameras and two outputs, written at the end of the run");
    }
    w.sim.run(3);
    for (const std::string cam : {"front", "top"})
        for (std::size_t o = 0; o < 2; ++o) hook[std::to_string(o) + cam + "6"] = turbolbm::sim::api::composite_camera_now(w.sim, o, cam);
    CHECK_MESSAGE((names_of(w.png).size() == 4 && names_of(w.qoi).size() == 4), "files after run(3) to step 6: " << names_of(w.png).size() << " png, " << names_of(w.qoi).size() << " qoi, expected 4 and 4");
    for (std::size_t o = 0; o < 2; ++o)
        for (const std::string cam : {"front", "top"})
            for (std::uint64_t t : {3u, 6u}) {
                const fs::path dir = o == 0 ? w.png : w.qoi;
                const std::string file = expect_name(o == 0 ? "frame" : "snap", cam, t, o == 0 ? ImageFormat::png : ImageFormat::qoi);
                INFO(file);
                const Decoded d = decode_file(dir / file);
                REQUIRE_MESSAGE(d.ok, d.err);
                CHECK(d.w == 64);
                CHECK(d.h == 48);
                const std::vector<std::uint8_t> expect = rgba_of(hook.at(std::to_string(o) + cam + std::to_string(t)));
                CHECK_MESSAGE(d.rgba.size() == expect.size(), "pixel data size");
                CHECK_MESSAGE(count_diff_px(d.rgba, expect) == 0, "the file differs from the frame of the hook in " << count_diff_px(d.rgba, expect) << " pixels");
                for (std::size_t k = 3; k < d.rgba.size(); k += 4)
                    if (d.rgba[k] != 255) {
                        CHECK_MESSAGE(false, "alpha is not 255 at pixel " << k / 4);
                        break;
                    }
            }
    const Decoded f = decode_file(w.png / expect_name("frame", "front", 3, ImageFormat::png)), t = decode_file(w.png / expect_name("frame", "top", 3, ImageFormat::png));
    REQUIRE(f.ok);
    REQUIRE(t.ok);
    CHECK_MESSAGE(count_diff_px(f.rgba, t.rgba) > 0, "control: the frames of the two cameras are equal");
    std::vector<std::uint8_t> one = f.rgba;
    one[0] ^= 1;
    CHECK(count_diff_px(f.rgba, one) == 1);
#endif
}

TEST_CASE("run(6) with every = 3 writes the steps 3 and 6 and none at 0; a second run(3) writes step 9 and leaves step 6 untouched") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    World2 w = make_world("files_run6", 3);
    w.sim.run(6);
    std::set<std::string> all;
    for (const auto& n : names_of(w.png)) all.insert(n);
    for (const auto& n : names_of(w.qoi)) all.insert(n);
    CHECK_MESSAGE(all == names_at("frame", "snap", {3, 6}), "files after run(6): " << all.size() << ", expected the steps 3 and 6 of two cameras and two outputs (none at step 0)");
    for (const auto& n : all) CHECK_MESSAGE(!has(n, "0000000000"), "a file at step 0: " << n);
    std::map<std::string, std::pair<std::vector<std::uint8_t>, fs::file_time_type>> at6;
    for (const fs::path& dir : {w.png, w.qoi})
        for (const auto& e : fs::directory_iterator(dir))
            if (has(e.path().filename().string(), "0000000006")) at6[e.path().string()] = {read_bytes(e.path()), fs::last_write_time(e.path())};
    REQUIRE(at6.size() == 4);
    w.sim.run(3);
    std::set<std::string> all9;
    for (const auto& n : names_of(w.png)) all9.insert(n);
    for (const auto& n : names_of(w.qoi)) all9.insert(n);
    CHECK_MESSAGE(all9 == names_at("frame", "snap", {3, 6, 9}), "files after the second run(3): " << all9.size() << ", expected the steps 3, 6 and 9");
    for (const auto& kv : at6) {
        CHECK_MESSAGE(read_bytes(kv.first) == kv.second.first, kv.first << " changed");
        CHECK_MESSAGE(fs::last_write_time(kv.first) == kv.second.second, kv.first << " was written again by the second run");
    }
    World2 v = make_world("files_run6_every4", 4);
    v.sim.run(6);
    CHECK(names_of(v.png) == std::set<std::string>{expect_name("frame", "front", 4, turbolbm::render::ImageFormat::png), expect_name("frame", "top", 4, turbolbm::render::ImageFormat::png)});
#endif
}

TEST_CASE("steps without a due frame cost no transfer more than a not-due image output; a frame costs one settings upload and one download of 8 W H bytes per block and camera") {
    M66B_NEED_B();
#if M66B_HAVE_DECL && M66B_HAVE_RASTER
    const fs::path dir = out("files_traffic");
    const auto make = [&](std::uint64_t every, std::size_t ncam, const std::string& sub) {
        std::vector<ol::Camera> cs = two_cameras();
        cs.resize(ncam);
        return drop_with_images(drop({2, 2, 2}), {images((dir / sub).string(), every, cs)});
    };
    using Delta = std::array<std::uint64_t, 4>;
    const auto delta = [](ol::Simulation& s, std::uint64_t steps) {
        const turbolbm::backend::TransferStats a = turbolbm::sim::api::transfer_stats_of(s);
        s.run(steps);
        const turbolbm::backend::TransferStats b = turbolbm::sim::api::transfer_stats_of(s);
        return Delta{b.to_device_calls - a.to_device_calls, b.to_host_calls - a.to_host_calls, b.to_device_bytes - a.to_device_bytes, b.to_host_bytes - a.to_host_bytes};
    };
    for (const std::size_t ncam : {std::size_t{1}, std::size_t{2}}) {
        INFO(ncam << " camera(s)");
        ol::Simulation with = make(3, ncam, "with" + std::to_string(ncam)), idle = make(1000, ncam, "idle" + std::to_string(ncam));
        with.finalize();
        idle.finalize();
        const Delta w2 = delta(with, 2), i2 = delta(idle, 2);
        CHECK_MESSAGE(w2 == i2, "steps without a due frame: calls up/down " << w2[0] << "/" << w2[1] << " against " << i2[0] << "/" << i2[1] << ", bytes up/down " << w2[2] << "/" << w2[3] << " against " << i2[2] << "/" << i2[3]);
        const Delta w3 = delta(with, 1), i3 = delta(idle, 1);
        const std::uint64_t blocks = 8, frames = ncam;
        CHECK_MESSAGE(w3[1] - i3[1] == blocks * frames, "downloads for the frame at step 3: " << w3[1] - i3[1] << ", expected " << blocks * frames << " (one per block and camera)");
        CHECK_MESSAGE(w3[3] - i3[3] == blocks * frames * 8u * 64u * 48u, "downloaded bytes: " << w3[3] - i3[3] << ", expected " << blocks * frames * 8u * 64u * 48u << " (8 W H per block and camera)");
        CHECK_MESSAGE(w3[0] - i3[0] == blocks * frames, "settings uploads: " << w3[0] - i3[0] << ", expected " << blocks * frames << " (one per block and camera, permitted by GFX-2)");
        CHECK_MESSAGE(w3[2] - i3[2] <= blocks * frames * 256u, "uploaded bytes: " << w3[2] - i3[2] << ", at most 256 per settings buffer");
        CHECK_MESSAGE(w3[2] - i3[2] > 0, "no settings upload was counted");
        const Delta w5 = delta(with, 2), i5 = delta(idle, 2);
        CHECK(w5 == i5);
    }
#endif
}
