#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef TURBOLBM_M66A_TEST_ZLIB
#include <zlib.h>
#endif

#include "base/error.hpp"
#include "m6_6a_decoders.hpp"
#include "render/image/image.hpp"

namespace {

using turbolbm_m66a::Bytes;
namespace img = turbolbm::render;
namespace fs = std::filesystem;

Bytes random_rgba(std::uint32_t w, std::uint32_t h, std::uint64_t seed) {
    Bytes v(std::size_t(w) * h * 4);
    std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& b : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        b = std::uint8_t(s >> 24);
    }
    return v;
}

Bytes uniform_rgba(std::uint32_t w, std::uint32_t h, std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a) {
    Bytes v(std::size_t(w) * h * 4);
    for (std::size_t i = 0; i < v.size(); i += 4) { v[i] = r; v[i + 1] = g; v[i + 2] = b; v[i + 3] = a; }
    return v;
}

Bytes extreme_rgba() {
    Bytes v;
    for (int i = 0; i < 16; ++i) for (int c = 0; c < 4; ++c) v.push_back((i >> c) & 1 ? 255 : 0);
    for (int i = 0; i < 16; ++i) for (int c = 0; c < 4; ++c) v.push_back((i >> c) & 1 ? 254 : 1);
    const Bytes rnd = random_rgba(16, 30, 7);
    v.insert(v.end(), rnd.begin(), rnd.end());
    return v;
}

struct Frame { std::string label; std::uint32_t w, h; Bytes px; };

std::vector<Frame> frames() {
    std::vector<Frame> f;
    f.push_back({"1x1", 1, 1, {12, 200, 3, 255}});
    f.push_back({"1x1 transparent extremes", 1, 1, {255, 0, 255, 0}});
    f.push_back({"161x121 random", 161, 121, random_rgba(161, 121, 11)});
    f.push_back({"uniform 64x48", 64, 48, uniform_rgba(64, 48, 10, 20, 30, 255)});
    f.push_back({"3x200 non-square random", 3, 200, random_rgba(3, 200, 5)});
    f.push_back({"200x1", 200, 1, random_rgba(200, 1, 9)});
    f.push_back({"16x32 extremes", 16, 32, extreme_rgba()});
    f.push_back({"QOI start pixel run 8x2", 8, 2, [] { Bytes v = uniform_rgba(8, 2, 0, 0, 0, 255); v[4 * 11] = 9; return v; }()});
    return f;
}

Bytes qoi_pattern() {
    Bytes v;
    auto put = [&](int r, int g, int b, int a, int n = 1) { for (int i = 0; i < n; ++i) { v.push_back(std::uint8_t(r)); v.push_back(std::uint8_t(g)); v.push_back(std::uint8_t(b)); v.push_back(std::uint8_t(a)); } };
    put(200, 100, 50, 255);
    put(200, 100, 50, 255, 70);
    put(201, 99, 50, 255);
    put(213, 109, 57, 255);
    put(10, 20, 30, 128);
    put(200, 100, 50, 255);
    put(0, 0, 0, 255);
    put(255, 0, 1, 255);
    put(255, 0, 1, 255, 130);
    return v;
}

fs::path out_dir() {
    const fs::path d = fs::path("test-output") / "m6_6a";
    fs::create_directories(d);
    return d;
}

Bytes read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool have_ref_zlib() {
#ifdef TURBOLBM_M66A_TEST_ZLIB
    return true;
#else
    return false;
#endif
}

turbolbm_m66a::PngResult decode_zlib_png(const Bytes& p) {
    turbolbm_m66a::PngResult r = turbolbm_m66a::png_parse(p);
#ifdef TURBOLBM_M66A_TEST_ZLIB
    if (!r.ok) return r;
    const std::size_t want = std::size_t(r.height) * (1 + std::size_t(r.width) * 4);
    Bytes raw(want);
    uLongf n = uLongf(want);
    const int rc = uncompress(raw.data(), &n, r.zdata.data(), uLong(r.zdata.size()));
    if (rc != Z_OK || n != want) {
        r.ok = false;
        r.err = "zlib uncompress failed";
        return r;
    }
    turbolbm_m66a::png_unfilter(r, raw);
#endif
    return r;
}

}

TEST_CASE("QOI: header, end marker and bit-exact round trip of small and large frames") {
    for (const Frame& f : frames()) {
        CAPTURE(f.label);
        const Bytes q = img::encode_qoi(f.w, f.h, f.px.data());
        REQUIRE(q.size() >= 22);
        CHECK(std::string(q.begin(), q.begin() + 4) == "qoif");
        const std::uint32_t bw = (std::uint32_t(q[4]) << 24) | (std::uint32_t(q[5]) << 16) | (std::uint32_t(q[6]) << 8) | q[7];
        const std::uint32_t bh = (std::uint32_t(q[8]) << 24) | (std::uint32_t(q[9]) << 16) | (std::uint32_t(q[10]) << 8) | q[11];
        CHECK(bw == f.w);
        CHECK(bh == f.h);
        CHECK(q[12] == 4);
        CHECK(q[13] <= 1);
        const std::uint8_t marker[8] = {0, 0, 0, 0, 0, 0, 0, 1};
        CHECK(std::equal(q.end() - 8, q.end(), marker));
        const turbolbm_m66a::QoiResult d = turbolbm_m66a::qoi_decode(q);
        REQUIRE_MESSAGE(d.ok, d.err);
        CHECK(d.width == f.w);
        CHECK(d.height == f.h);
        CHECK(d.rgba == f.px);
        Bytes g = f.px;
        g[g.size() / 2] ^= 1;
        const turbolbm_m66a::QoiResult dg = turbolbm_m66a::qoi_decode(img::encode_qoi(f.w, f.h, g.data()));
        REQUIRE(dg.ok);
        CHECK(dg.rgba != f.px);
        CHECK(dg.rgba == g);
    }
}

TEST_CASE("QOI: every operation, a run above the limit of 62, and the wrap-around difference decode bit for bit") {
    const Bytes px = qoi_pattern();
    const std::uint32_t npx = std::uint32_t(px.size() / 4);
    REQUIRE(npx == 207);
    const Bytes q = img::encode_qoi(npx, 1, px.data());
    const turbolbm_m66a::QoiResult d = turbolbm_m66a::qoi_decode(q);
    REQUIRE_MESSAGE(d.ok, d.err);
    CHECK(d.rgba == px);
    CHECK(d.n_rgb >= 1);
    CHECK(d.n_rgba >= 1);
    CHECK(d.n_index >= 1);
    CHECK(d.n_diff >= 1);
    CHECK(d.n_luma >= 1);
    CHECK(d.n_run >= 2);
    CHECK(d.n_run >= 5);
    const Bytes shorter(px.begin(), px.end() - 4);
    const turbolbm_m66a::QoiResult ds = turbolbm_m66a::qoi_decode(img::encode_qoi(npx - 1, 1, shorter.data()));
    REQUIRE(ds.ok);
    CHECK(ds.rgba != px);
}

TEST_CASE("QOI: the test's own decoder refuses a damaged file (control of the decoder)") {
    const Bytes px = random_rgba(9, 5, 3);
    const Bytes q = img::encode_qoi(9, 5, px.data());
    REQUIRE(turbolbm_m66a::qoi_decode(q).ok);
    Bytes a = q;
    a.back() = 0;
    CHECK_FALSE(turbolbm_m66a::qoi_decode(a).ok);
    Bytes b = q;
    b[0] = 'x';
    CHECK_FALSE(turbolbm_m66a::qoi_decode(b).ok);
    Bytes c(q.begin(), q.end() - 9);
    CHECK_FALSE(turbolbm_m66a::qoi_decode(c).ok);
}

TEST_CASE("PNG stored: valid chunks, CRCs, stored blocks of at most 65535 bytes, bit-exact round trip") {
    for (const Frame& f : frames()) {
        CAPTURE(f.label);
        const Bytes p = img::encode_png(f.w, f.h, f.px.data(), img::PngMode::stored);
        const turbolbm_m66a::PngResult d = turbolbm_m66a::png_decode_stored(p);
        REQUIRE_MESSAGE(d.ok, d.err);
        CHECK(d.width == f.w);
        CHECK(d.height == f.h);
        CHECK(d.rgba == f.px);
        CHECK(d.chunks.front().type == "IHDR");
        CHECK(d.chunks.back().type == "IEND");
        CHECK(d.infl.n_stored >= 1);
        CHECK(d.infl.max_stored_len <= 65535);
        const std::size_t raw = std::size_t(f.h) * (1 + std::size_t(f.w) * 4);
        CHECK(d.infl.n_stored >= (raw + 65534) / 65535);
        CHECK(d.infl.out.size() == raw);
        REQUIRE(d.infl.final_flags.size() == d.infl.n_stored);
        for (std::size_t i = 0; i + 1 < d.infl.final_flags.size(); ++i) CHECK_FALSE(d.infl.final_flags[i]);
        CHECK(d.infl.final_flags.back());
        Bytes g = f.px;
        g[g.size() - 1] ^= 0x80;
        const turbolbm_m66a::PngResult dg = turbolbm_m66a::png_decode_stored(img::encode_png(f.w, f.h, g.data(), img::PngMode::stored));
        REQUIRE(dg.ok);
        CHECK(dg.rgba != f.px);
        CHECK(dg.rgba == g);
    }
}

TEST_CASE("PNG stored: raw sizes at the block limit (65535 and 131070 bytes) give exactly 1 and 2 stored blocks") {
    struct Case { std::uint32_t w, h; std::size_t blocks; };
    for (const Case& c : {Case{64, 255, 1}, Case{64, 510, 2}}) {
        CAPTURE(c.h);
        const Bytes px = random_rgba(c.w, c.h, 77);
        const Bytes p = img::encode_png(c.w, c.h, px.data(), img::PngMode::stored);
        const turbolbm_m66a::PngResult d = turbolbm_m66a::png_decode_stored(p);
        REQUIRE_MESSAGE(d.ok, d.err);
        CHECK(d.infl.out.size() == std::size_t(c.h) * 257);
        CHECK(d.rgba == px);
        CHECK(d.infl.n_stored == c.blocks);
        REQUIRE(d.infl.final_flags.size() == c.blocks);
        for (std::size_t i = 0; i + 1 < c.blocks; ++i) CHECK_FALSE(d.infl.final_flags[i]);
        CHECK(d.infl.final_flags.back());
        CHECK(d.infl.max_stored_len <= 65535);
        Bytes g = px;
        g[g.size() / 3] ^= 1;
        const turbolbm_m66a::PngResult dg = turbolbm_m66a::png_decode_stored(img::encode_png(c.w, c.h, g.data(), img::PngMode::stored));
        REQUIRE(dg.ok);
        CHECK(dg.rgba != px);
    }
}

TEST_CASE("PNG zlib: valid file and bit-exact round trip (zlib is the reference decoder); without zlib in the build the mode is refused") {
    if (!img::png_zlib_available()) {
        const Bytes px = uniform_rgba(2, 2, 1, 2, 3, 255);
        try {
            img::encode_png(2, 2, px.data(), img::PngMode::zlib);
            FAIL("no exception");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK(std::string(e.what()).find("GFX-9") != std::string::npos);
        }
        CHECK_NOTHROW(img::encode_png(2, 2, px.data(), img::PngMode::stored));
        return;
    }
    if (!have_ref_zlib()) MESSAGE("the test was built without zlib: the zlib-mode stream is checked structurally only (chunks, CRCs, zlib header)");
    for (const Frame& f : frames()) {
        CAPTURE(f.label);
        const Bytes p = img::encode_png(f.w, f.h, f.px.data(), img::PngMode::zlib);
        const turbolbm_m66a::PngResult d = decode_zlib_png(p);
        REQUIRE_MESSAGE(d.ok, d.err);
        CHECK(d.width == f.w);
        CHECK(d.height == f.h);
        if (have_ref_zlib()) {
            CHECK(d.rgba == f.px);
            Bytes g = f.px;
            g[0] ^= 1;
            const turbolbm_m66a::PngResult dg = decode_zlib_png(img::encode_png(f.w, f.h, g.data(), img::PngMode::zlib));
            REQUIRE(dg.ok);
            CHECK(dg.rgba != f.px);
        }
    }
    const Bytes u = uniform_rgba(64, 48, 10, 20, 30, 255);
    const turbolbm_m66a::PngResult du = decode_zlib_png(img::encode_png(64, 48, u.data(), img::PngMode::zlib));
    REQUIRE_MESSAGE(du.ok, du.err);
    CHECK(du.zlib_size < 2000);
    CHECK(((du.zdata[2] >> 1) & 3) != 0);
}

TEST_CASE("PNG size guard: a raw stream above 2^31 - 1 bytes is refused before any pixel is read") {
    const Bytes dummy(16, 0);
    struct Dim { std::uint32_t w, h; };
    for (const Dim& d : {Dim{23200, 23200}, Dim{65535, 65535}}) {
        for (img::PngMode m : {img::PngMode::stored, img::PngMode::zlib}) {
            CAPTURE(d.w);
            CAPTURE(int(m == img::PngMode::zlib));
            try {
                img::encode_png(d.w, d.h, dummy.data(), m);
                FAIL("no exception");
            } catch (const turbolbm::Error& e) {
                CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
                CHECK(std::string(e.what()).find("GFX-9") != std::string::npos);
            }
        }
    }
    const Bytes px = random_rgba(64, 48, 4);
    CHECK_NOTHROW(img::encode_png(64, 48, px.data(), img::PngMode::stored));
    if (img::png_zlib_available()) CHECK_NOTHROW(img::encode_png(64, 48, px.data(), img::PngMode::zlib));
}

TEST_CASE("PNG: signature, IHDR fields and chunk order are fixed by the format; a wrong CRC is detected by the test's parser") {
    const Bytes px = random_rgba(5, 4, 21);
    for (img::PngMode m : {img::PngMode::stored, img::PngMode::zlib}) {
        if (m == img::PngMode::zlib && !img::png_zlib_available()) continue;
        const Bytes p = img::encode_png(5, 4, px.data(), m);
        const std::uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
        REQUIRE(p.size() > 8 + 25 + 12);
        CHECK(std::equal(sig, sig + 8, p.begin()));
        const std::uint8_t ihdr[8 + 13] = {0, 0, 0, 13, 'I', 'H', 'D', 'R', 0, 0, 0, 5, 0, 0, 0, 4, 8, 6, 0, 0, 0};
        CHECK(std::equal(ihdr, ihdr + 21, p.begin() + 8));
        const std::uint8_t iend[12] = {0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82};
        CHECK(std::equal(iend, iend + 12, p.end() - 12));
        const turbolbm_m66a::PngResult d = turbolbm_m66a::png_parse(p);
        REQUIRE_MESSAGE(d.ok, d.err);
        for (const auto& c : d.chunks) CHECK((c.type == "IHDR" || c.type == "IDAT" || c.type == "IEND"));
        const turbolbm_m66a::PngChunk* idat = nullptr;
        for (const auto& c : d.chunks) if (c.type == "IDAT") { idat = &c; break; }
        REQUIRE(idat != nullptr);
        Bytes bad = p;
        bad[idat->offset] ^= 0x01;
        const turbolbm_m66a::PngResult db = turbolbm_m66a::png_parse(bad);
        CHECK_FALSE(db.ok);
        CHECK(db.err.find("CRC") != std::string::npos);
        Bytes bad2 = p;
        bad2[idat->offset + idat->length + 3] ^= 0x01;
        CHECK_FALSE(turbolbm_m66a::png_parse(bad2).ok);
    }
}

TEST_CASE("PNG: CRC-32 and Adler-32 of the test match published check values (control of the test's own checksums)") {
    const char* s = "123456789";
    CHECK(turbolbm_m66a::crc32(reinterpret_cast<const std::uint8_t*>(s), 9) == 0xCBF43926u);
    CHECK(turbolbm_m66a::adler32(reinterpret_cast<const std::uint8_t*>(s), 9) == 0x091E01DEu);
    const std::uint8_t z[] = {0x01, 0x03, 0x00, 0xFC, 0xFF, 'a', 'b', 'c'};
    const turbolbm_m66a::InflateResult r = turbolbm_m66a::inflate_stored(z, sizeof z);
    REQUIRE(r.ok);
    CHECK(r.out == Bytes({'a', 'b', 'c'}));
    CHECK(turbolbm_m66a::adler32(r.out.data(), 3) == 0x024D0127u);
    std::uint8_t bad[sizeof z];
    std::copy(z, z + sizeof z, bad);
    bad[3] = 0xFB;
    CHECK_FALSE(turbolbm_m66a::inflate_stored(bad, sizeof bad).ok);
}

TEST_CASE("names: <name>_<camera>_<step, 10 digits>.<qoi|png>") {
    using img::ImageFormat;
    CHECK(img::image_file_name("frame", "cam1", 42, ImageFormat::png) == "frame_cam1_0000000042.png");
    CHECK(img::image_file_name("frame", "cam1", 42, ImageFormat::qoi) == "frame_cam1_0000000042.qoi");
    CHECK(img::image_file_name("f", "top", 0, ImageFormat::png) == "f_top_0000000000.png");
    CHECK(img::image_file_name("run7", "side_view", 9999999999ull, ImageFormat::qoi) == "run7_side_view_9999999999.qoi");
    CHECK(img::image_file_name("a", "b", 1234567890ull, ImageFormat::png) == "a_b_1234567890.png");
    CHECK(img::image_file_name("a", "b", 12345678901ull, ImageFormat::png) == "a_b_12345678901.png");
    const std::string base = img::image_file_name("frame", "cam1", 42, ImageFormat::png);
    CHECK(img::image_file_name("frame", "cam1", 43, ImageFormat::png) != base);
    CHECK(img::image_file_name("frame", "cam2", 42, ImageFormat::png) != base);
    CHECK(img::image_file_name("other", "cam1", 42, ImageFormat::png) != base);
    CHECK(img::image_file_name("frame", "cam1", 42, ImageFormat::qoi) != base);
}

TEST_CASE("files: write_qoi and write_png store exactly the encoded bytes and the files decode to the frame") {
    const fs::path d = out_dir();
    const Frame f = frames()[2];
    const fs::path pq = d / "frame_cam_0000000003.qoi";
    img::write_qoi(pq, f.w, f.h, f.px.data());
    const Bytes bq = read_file(pq);
    CHECK(bq == img::encode_qoi(f.w, f.h, f.px.data()));
    const turbolbm_m66a::QoiResult dq = turbolbm_m66a::qoi_decode(bq);
    REQUIRE_MESSAGE(dq.ok, dq.err);
    CHECK(dq.rgba == f.px);
    for (img::PngMode m : {img::PngMode::stored, img::PngMode::zlib}) {
        if (m == img::PngMode::zlib && !img::png_zlib_available()) continue;
        const fs::path pp = d / (m == img::PngMode::stored ? "frame_cam_0000000003_stored.png" : "frame_cam_0000000003_zlib.png");
        img::write_png(pp, f.w, f.h, f.px.data(), m);
        const Bytes bp = read_file(pp);
        CHECK(bp == img::encode_png(f.w, f.h, f.px.data(), m));
        const turbolbm_m66a::PngResult dp = m == img::PngMode::stored ? turbolbm_m66a::png_decode_stored(bp) : decode_zlib_png(bp);
        REQUIRE_MESSAGE(dp.ok, dp.err);
        if (m == img::PngMode::stored || have_ref_zlib()) CHECK(dp.rgba == f.px);
    }
    Bytes g = f.px;
    g[100] ^= 0x10;
    img::write_qoi(pq, f.w, f.h, g.data());
    const turbolbm_m66a::QoiResult dg = turbolbm_m66a::qoi_decode(read_file(pq));
    REQUIRE(dg.ok);
    CHECK(dg.rgba == g);
    CHECK(dg.rgba != f.px);
}

TEST_CASE("failure paths: an unwritable path and a zero size are errors, not silent") {
    const fs::path d = out_dir();
    const Bytes px = uniform_rgba(2, 2, 1, 2, 3, 255);
    const fs::path blocker = d / "not_a_directory.txt";
    { std::ofstream(blocker) << "x"; }
    const fs::path bad = blocker / "frame_cam_0000000001.png";
    CHECK_THROWS_AS(img::write_png(bad, 2, 2, px.data(), img::PngMode::stored), turbolbm::Error);
    CHECK_THROWS_AS(img::write_qoi(blocker / "frame_cam_0000000001.qoi", 2, 2, px.data()), turbolbm::Error);
    try {
        img::write_png(bad, 2, 2, px.data(), img::PngMode::stored);
        FAIL("no exception");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Io);
    }
    CHECK_FALSE(fs::exists(bad));
    for (img::PngMode m : {img::PngMode::stored, img::PngMode::zlib}) {
        if (m == img::PngMode::zlib && !img::png_zlib_available()) continue;
        CHECK_THROWS_AS(img::encode_png(0, 2, px.data(), m), turbolbm::Error);
        CHECK_THROWS_AS(img::encode_png(2, 0, px.data(), m), turbolbm::Error);
    }
    CHECK_THROWS_AS(img::encode_qoi(0, 2, px.data()), turbolbm::Error);
    CHECK_THROWS_AS(img::encode_qoi(2, 0, px.data()), turbolbm::Error);
    CHECK_THROWS_AS(img::write_qoi(d / "zero.qoi", 0, 5, px.data()), turbolbm::Error);
    CHECK_THROWS_AS(img::write_png(d / "zero.png", 5, 0, px.data(), img::PngMode::stored), turbolbm::Error);
    CHECK_FALSE(fs::exists(d / "zero.qoi"));
    CHECK_FALSE(fs::exists(d / "zero.png"));
    try {
        img::encode_qoi(0, 2, px.data());
        FAIL("no exception");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
    }
    CHECK_NOTHROW(img::write_png(d / "ok.png", 2, 2, px.data(), img::PngMode::stored));
    CHECK(fs::exists(d / "ok.png"));
}
