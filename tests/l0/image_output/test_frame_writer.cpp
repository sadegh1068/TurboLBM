#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <string>
#include <thread>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "sim/api/frame_writer.hpp"

#if TURBOLBM_GRAPHICS

namespace sa = turbolbm::sim::api;

namespace {

sa::ProbeFrameOptions::FileOutput one_camera() {
    sa::ProbeFrameOptions::FileOutput f;
    f.name = "frame";
    f.scenes.resize(1);
    f.scenes[0].camera.name = "front";
    return f;
}

std::string message_of(const std::function<void()>& call) {
    try {
        call();
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Io);
        return e.what();
    }
    return {};
}

}

TEST_CASE("a write that fails while the next frame waits for the writer is reported by that frame") {
    for (const bool released_first : {false, true}) {
        CAPTURE(released_first);
        const auto files = one_camera();
        std::promise<void> release;
        std::shared_future<void> released = release.get_future().share();
        std::atomic<int> writes{0};
        std::string first, later, drained;
        {
            sa::FrameWriter w(files, [&](std::uint64_t) {
                ++writes;
                released.wait();   // the first frame is held here, so the first two stay in the writer
                throw turbolbm::Error(turbolbm::ErrorKind::Io, "no space left");
            });
            w.push({{}, 0, 2});
            w.push({{}, 0, 4});
            std::thread later_release;
            if (released_first) release.set_value();
            else later_release = std::thread([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the push below waits by then; its result does not depend on that
                release.set_value();
            });
            first = message_of([&] { w.push({{}, 0, 6}); });
            if (later_release.joinable()) later_release.join();
            later = message_of([&] { w.push({{}, 0, 8}); });
            drained = message_of([&] { w.drain(); });   // returns only when no frame and no lock is left behind
            CHECK(w.stats().frames == 0);
        }
        CHECK_MESSAGE(first.find("0000000002") != std::string::npos, "the frame of step 6 did not report the failed file of step 2: '" << first << "'");
        CHECK(first.find("no space left") != std::string::npos);
        CHECK(first.find("IO-30", first.find("IO-30") + 1) == std::string::npos);
        CHECK(later == first);
        CHECK(drained == first);
        CHECK_MESSAGE(writes == 1, "frames written after the failure: " << writes - 1);
    }
}

#endif
