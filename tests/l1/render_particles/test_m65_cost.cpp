#include "m6_5_rig.hpp"

namespace {

using namespace turbolbm_m65;

#if M62_HAVE_ENGINE

be::TransferStats diff(const be::TransferStats& a, const be::TransferStats& b) {
    be::TransferStats r;
    r.to_device_bytes = b.to_device_bytes - a.to_device_bytes;
    r.to_host_bytes = b.to_host_bytes - a.to_host_bytes;
    r.copies_bytes = b.copies_bytes - a.copies_bytes;
    r.maps = b.maps - a.maps;
    r.map_bytes = b.map_bytes - a.map_bytes;
    r.to_device_calls = b.to_device_calls - a.to_device_calls;
    r.to_host_calls = b.to_host_calls - a.to_host_calls;
    return r;
}
bool equal(const be::TransferStats& a, const be::TransferStats& b) {
    return a.to_device_bytes == b.to_device_bytes && a.to_host_bytes == b.to_host_bytes && a.copies_bytes == b.copies_bytes && a.maps == b.maps && a.map_bytes == b.map_bytes && a.to_device_calls == b.to_device_calls &&
           a.to_host_calls == b.to_host_calls;
}
std::string text(const be::TransferStats& s) {
    return "up " + std::to_string(s.to_device_calls) + " calls " + std::to_string(s.to_device_bytes) + " B, down " + std::to_string(s.to_host_calls) + " calls " + std::to_string(s.to_host_bytes) + " B, copies " +
           std::to_string(s.copies_bytes) + " B, maps " + std::to_string(s.maps);
}

Setup cost_setup() {
    Setup s;
    s.blocks = {2, 2, 2};
    s.periodic = {true, true, true};
    s.scene = m62::empty_scene({48, 40, 32});
    s.u = shear_u({48, 40, 32});
    s.raster = outside_camera();
    s.raster.camera.width = 64;
    s.raster.camera.height = 48;
    s.tracer.range_max = 0.08f;
    m62::Rng rng(0x65C057ull);
    for (int k = 0; k < 60; ++k) s.particles.push_back(P{{rng.uniform(2.0, 46.0), rng.uniform(2.0, 38.0), rng.uniform(3.0, 28.0)}, false, true});
    return s;
}

#endif

}

TEST_CASE("cost: no transfer when no frame is due, and tracers add no transfer to a due frame (8 uploads of 256 bytes and 8 downloads of 8 W H, as without tracers)") {
#if M62_HAVE_ENGINE
    be::Device& dev = be::test_device();
    const Setup s = cost_setup();
    Prepared base = prepare(s);
    Prepared raster = prepare(s);
    {
        const be::TransferStats s0 = dev.transfer_stats();
        base.eng->run(1);
        base.eng->finish();
        const be::TransferStats s1 = dev.transfer_stats();
        (void)base.eng->particle_image();
        const be::TransferStats s2 = dev.transfer_stats();
        CHECK_MESSAGE(s2.to_host_calls > s1.to_host_calls, "the read of the particles did not show in the counters: the measurement is blind");
        CHECK(s2.to_host_bytes - s1.to_host_bytes >= 60 * 4);
        MESSAGE("window of one step of the engine without images: " << text(diff(s0, s1)));
        raster.eng->run(1);
        raster.eng->finish();
    }
    Prepared tr = prepare(s);
    tr.eng->run(1);
    tr.eng->finish();
    REQUIRE(base.eng->step() == 1);
    REQUIRE(raster.eng->step() == 1);
    REQUIRE(tr.eng->step() == 1);
    sa::ProbeFrameOptions opt;
    opt.width = s.raster.camera.width;
    opt.height = s.raster.camera.height;
    opt.every = 3;
    m62::set_raster(opt, s.raster);
    sa::ImageOutputs out_r(*raster.eng, opt);
    sa::ProbeFrameOptions opt_t = opt;
    M65_SET_TRACERS(opt_t, s.tracer);
    sa::ImageOutputs out_t(*tr.eng, opt_t);
    const std::uint64_t frame_down = 8ull * 8 * s.raster.camera.width * s.raster.camera.height;
    for (std::uint64_t t = 2; t <= 7; ++t) {
        const bool due = t % 3 == 0;
        INFO("step " << t << (due ? " (frame due)" : " (no frame due)"));
        const be::TransferStats b0 = dev.transfer_stats();
        base.eng->run(1);
        base.eng->finish();
        const be::TransferStats b1 = dev.transfer_stats();
        raster.eng->run(1);
        raster.eng->finish();
        const be::TransferStats r1 = dev.transfer_stats();
        tr.eng->run(1);
        tr.eng->finish();
        const be::TransferStats t1 = dev.transfer_stats();
        const be::TransferStats B = diff(b0, b1), R = diff(b1, r1), T = diff(r1, t1);
        if (!due) {
            CHECK_MESSAGE(equal(T, B), "no frame due: the engine with tracers moved " << text(T) << ", the engine without images " << text(B));
            CHECK_MESSAGE(equal(R, B), "no frame due: the engine with the raster consumer moved " << text(R) << ", the engine without images " << text(B));
        } else {
            CHECK_MESSAGE(equal(T, R), "frame due: the engine with tracers moved " << text(T) << ", the engine without tracers " << text(R));
            CHECK_MESSAGE(R.to_device_calls == B.to_device_calls + 8, "frame due: " << R.to_device_calls - B.to_device_calls << " uploads, expected 8 (one per block)");
            CHECK_MESSAGE(R.to_device_bytes == B.to_device_bytes + 8 * 256, "frame due: " << R.to_device_bytes - B.to_device_bytes << " bytes uploaded, expected 8 x 256");
            CHECK_MESSAGE(R.to_host_calls == B.to_host_calls + 8, "frame due: " << R.to_host_calls - B.to_host_calls << " downloads, expected 8 (one per block)");
            CHECK_MESSAGE(R.to_host_bytes == B.to_host_bytes + frame_down, "frame due: " << R.to_host_bytes - B.to_host_bytes << " bytes downloaded, expected " << frame_down);
            CHECK(R.copies_bytes == B.copies_bytes);
            CHECK(R.maps == B.maps);
            CHECK(sa::last_frame_time(out_t) == t);
        }
    }
#else
    M62_NEED_ENGINE();
#endif
}
