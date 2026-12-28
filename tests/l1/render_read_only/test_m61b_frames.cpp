#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <functional>

#include "m61b_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m61b;

namespace {

#if M61B_HAVE_IMAGES
constexpr std::uint32_t kW = 64, kH = 48;
const U3 kShape{16, 16, 16};
const U3 kBlocks{2, 2, 2};

turbolbm::sim::api::ProbeFrameOptions probe_options() {
    turbolbm::sim::api::ProbeFrameOptions o;
    o.width = kW;
    o.height = kH;
    o.colour_by = "u";
    o.iso_field = "iso";
    o.every = 1;
    return o;
}

using turbolbm::test::lower;

std::vector<std::vector<std::uint64_t>> numbers_of_lines(const std::string& text, const std::string& word) {
    std::vector<std::vector<std::uint64_t>> out;
    std::size_t from = 0;
    while (from < text.size()) {
        std::size_t to = text.find('\n', from);
        if (to == std::string::npos) to = text.size();
        const std::string line = text.substr(from, to - from);
        from = to + 1;
        if (lower(line).find(word) == std::string::npos) continue;
        std::vector<std::uint64_t> nums;
        for (std::size_t i = 0; i < line.size();) {
            if (std::isdigit(static_cast<unsigned char>(line[i]))) {
                std::uint64_t v = 0;
                while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) v = v * 10 + static_cast<std::uint64_t>(line[i++] - '0');
                nums.push_back(v);
            } else {
                ++i;
            }
        }
        out.push_back(std::move(nums));
    }
    return out;
}

bool has_number(const std::vector<std::vector<std::uint64_t>>& lines, std::uint64_t v) {
    for (const auto& l : lines)
        if (std::find(l.begin(), l.end(), v) != l.end()) return true;
    return false;
}
#endif

}

TEST_CASE("over 10 probe frames on 8 blocks the transfers are the settings uploads and the frame downloads, nothing else") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    md::ModelConfig cfg = plain_config(kShape);
    M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, cfg);
    sa::ImageOutputs out(*eng, probe_options());
    REQUIRE(eng->block_count() == 8);
    be::Device& dev = be::test_device();

    const std::uint64_t frame_bytes_per_block = 8ull * kW * kH;
    std::uint64_t settings_per_frame = 0;
    be::TransferStats total{};
    auto add = [&total](const be::TransferStats& a, const be::TransferStats& b) {
        total.to_device_bytes += b.to_device_bytes - a.to_device_bytes;
        total.to_host_bytes += b.to_host_bytes - a.to_host_bytes;
        total.to_device_calls += b.to_device_calls - a.to_device_calls;
        total.to_host_calls += b.to_host_calls - a.to_host_calls;
        total.copies_bytes += b.copies_bytes - a.copies_bytes;
        total.maps += b.maps - a.maps;
        total.map_bytes += b.map_bytes - a.map_bytes;
    };
    for (int i = 0; i < 10; ++i) {
        eng->run(1);
        const be::TransferStats s0 = dev.transfer_stats();
        const auto frames = turbolbm::sim::api::frame_now(out);
        const be::TransferStats s1 = dev.transfer_stats();
        REQUIRE(frames.size() == 8);
        add(s0, s1);
        const std::uint64_t up = s1.to_device_bytes - s0.to_device_bytes;
        CHECK_MESSAGE(s1.to_device_calls - s0.to_device_calls == 8, "frame " << i << ": settings uploads: " << (s1.to_device_calls - s0.to_device_calls) << ", expected one per block");
        CHECK_MESSAGE(s1.to_host_calls - s0.to_host_calls == 8, "frame " << i << ": downloads: " << (s1.to_host_calls - s0.to_host_calls) << ", expected one per block (colour and depth in one transfer)");
        CHECK_MESSAGE(s1.to_host_bytes - s0.to_host_bytes == 8 * frame_bytes_per_block, "frame " << i << ": downloaded bytes " << (s1.to_host_bytes - s0.to_host_bytes));
        CHECK_MESSAGE(up == 8 * 256, "frame " << i << ": settings uploaded " << up << " bytes, expected 8 blocks x 256 (the settings buffer)");
        settings_per_frame = up;
        CHECK(s1.copies_bytes == s0.copies_bytes);
        CHECK(s1.maps == s0.maps);
        CHECK(s1.map_bytes == s0.map_bytes);
    }
    CHECK(total.to_device_calls == 80);
    CHECK(total.to_host_calls == 80);
    CHECK(total.to_host_bytes == 10 * 8 * frame_bytes_per_block);
    CHECK(total.to_device_bytes == 10 * 8 * 256);
    CHECK(settings_per_frame == 8 * 256);
    CHECK(total.copies_bytes == 0);
    CHECK(total.maps == 0);

    {
        const be::TransferStats s0 = dev.transfer_stats();
        for (int i = 0; i < 10; ++i) {
            (void)turbolbm::sim::api::frame_now(out);
            if (i == 4) (void)eng->host("rho");
        }
        const be::TransferStats s1 = dev.transfer_stats();
        CHECK_MESSAGE(s1.to_host_bytes - s0.to_host_bytes > 10 * 8 * frame_bytes_per_block, "the control read of rho did not show in the counters: the measurement is blind");
    }
#endif
}

TEST_CASE("describe lists the rendering buffers with their bytes, the raised halo widths and the bring-up; a model without graphics lists none") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    {
        std::unique_ptr<sa::Engine> plain = make_plain_engine(kShape, kBlocks, plain_config(kShape));
        const std::string d = plain->describe();
        CHECK_MESSAGE(d.find("raised by graphics") == std::string::npos, "a model without graphics reports raised halo widths");
        CHECK_MESSAGE(lower(d).find("bring-up") == std::string::npos, "a model without graphics reports a bring-up");
    }
    md::ModelConfig cfg = plain_config(kShape);
    M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, cfg);
    sa::ImageOutputs out(*eng, probe_options());
    const std::uint64_t px = static_cast<std::uint64_t>(kW) * kH;

    const std::string buffers = out.describe();
    INFO("image outputs describe():\n" << buffers);
    const std::string lb = lower(buffers);
    for (const char* word : {"colour", "depth", "ray", "settings"}) CHECK_MESSAGE(lb.find(word) != std::string::npos, "describe() does not mention the " << word << " buffer");
    CHECK_MESSAGE(has_number(numbers_of_lines(buffers, "colour"), 4 * px), "colour buffer: 4 W H = " << 4 * px << " bytes per block not listed");
    CHECK_MESSAGE(has_number(numbers_of_lines(buffers, "depth"), 4 * px), "depth buffer: 4 W H = " << 4 * px << " bytes per block not listed");
    {
        const auto ray = numbers_of_lines(buffers, "ray");
        std::uint64_t sum = 0;
        for (const auto& l : ray)
            if (!l.empty()) sum += l.back();
        CHECK_MESSAGE((has_number(ray, 8 * px) || sum == 8 * px), "ray buffer: key and colour, 8 W H = " << 8 * px << " bytes per block, not listed");
    }
    {
        const auto st = numbers_of_lines(buffers, "settings");
        bool small = false;
        for (const auto& l : st)
            for (std::uint64_t v : l) small = small || (v > 0 && v <= 256);
        CHECK_MESSAGE(small, "settings buffer: at most 256 bytes, not listed");
    }

    const std::string d = eng->describe();
    INFO("engine describe():\n" << d);
    std::size_t raised = 0;
    for (std::size_t at = d.find("raised by graphics"); at != std::string::npos; at = d.find("raised by graphics", at + 1)) ++raised;
    CHECK_MESSAGE(raised >= 2, "describe() lists " << raised << " fields raised by graphics, expected celltype and iso");
    CHECK(d.find("GFX-26") != std::string::npos);
    CHECK_MESSAGE(lower(d).find("bring-up") != std::string::npos, "describe() does not list the bring-up of the frame consumer");
#endif
}

namespace {

#if M61B_HAVE_IMAGES
void check_windows(std::uint64_t every, int steps) {
    md::ModelConfig cfg = plain_config(kShape);
    M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> base = make_plain_engine(kShape, kBlocks, cfg);
    std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, cfg);
    turbolbm::sim::api::ProbeFrameOptions po = probe_options();
    po.every = every;
    sa::ImageOutputs out(*eng, po);
    be::Device& dev = be::test_device();
    const std::uint64_t frame_bytes = 8ull * 8 * kW * kH;
    for (int t = 1; t <= steps; ++t) {
        const be::TransferStats b0 = dev.transfer_stats();
        base->run(1);
        base->finish();
        const be::TransferStats b1 = dev.transfer_stats();
        eng->run(1);
        eng->finish();
        const be::TransferStats e1 = dev.transfer_stats();
        const bool due = static_cast<std::uint64_t>(t) % every == 0;
        INFO("every " << every << ", step " << t << (due ? " (frame due)" : " (no frame due)"));
        CHECK(e1.to_device_calls - b1.to_device_calls == (b1.to_device_calls - b0.to_device_calls) + (due ? 8 : 0));
        CHECK(e1.to_host_calls - b1.to_host_calls == (b1.to_host_calls - b0.to_host_calls) + (due ? 8 : 0));
        CHECK(e1.to_device_bytes - b1.to_device_bytes == (b1.to_device_bytes - b0.to_device_bytes) + (due ? 8 * 256 : 0));
        CHECK(e1.to_host_bytes - b1.to_host_bytes == (b1.to_host_bytes - b0.to_host_bytes) + (due ? frame_bytes : 0));
        CHECK(e1.copies_bytes - b1.copies_bytes == b1.copies_bytes - b0.copies_bytes);
        CHECK(e1.maps - b1.maps == b1.maps - b0.maps);
        CHECK(e1.map_bytes - b1.map_bytes == b1.map_bytes - b0.map_bytes);
        if (due) CHECK(turbolbm::sim::api::last_frame_time(out) == static_cast<std::uint64_t>(t));
    }
}
#endif

}

TEST_CASE("F5 a step with a due frame adds exactly the frame transfers; a step without a due frame (every = 5) adds none") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    check_windows(1, 3);
    check_windows(5, 6);
#endif
}

TEST_CASE("F6 the render component refuses a frame for a model that is split where the halo of a field it reads is below 2; one block and a requested halo are accepted") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    auto refusal = [](const std::function<void()>& f) {
        try {
            f();
        } catch (const turbolbm::Error& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    {
        std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, plain_config(kShape));
        sa::ImageOutputs out(*eng, probe_options());
        const std::string msg = refusal([&] { (void)turbolbm::sim::api::frame_now(out); });
        INFO("message: " << msg);
        CHECK_MESSAGE(msg.find("GFX-26") != std::string::npos, "no refusal naming GFX-26 for a split model without the halo request");
    }
    {
        std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, plain_config(kShape));
        sa::ImageOutputs out(*eng, probe_options());
        const std::string msg = refusal([&] { eng->run(2); });
        INFO("message: " << msg);
        CHECK_MESSAGE(msg.find("GFX-26") != std::string::npos, "no refusal naming GFX-26 at a due frame of a run");
    }
    {
        std::unique_ptr<sa::Engine> eng = make_plain_engine({16, 16, 16}, {1, 1, 1}, plain_config(kShape));
        sa::ImageOutputs out(*eng, probe_options());
        CHECK(refusal([&] { (void)turbolbm::sim::api::frame_now(out); }).empty());
    }
    {
        md::ModelConfig cfg = plain_config(kShape);
        M61B_NEED_HALO_REQUESTS(cfg);
        std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, cfg);
        sa::ImageOutputs out(*eng, probe_options());
        CHECK(refusal([&] { (void)turbolbm::sim::api::frame_now(out); }).empty());
    }
    {
        std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kBlocks, plain_config(kShape));
        sa::ImageOutputs out(*eng, probe_options());
        M61B_NEED_BYPASS(out);
        CHECK(refusal([&] { (void)turbolbm::sim::api::frame_now(out); }).empty());
    }
#endif
}
