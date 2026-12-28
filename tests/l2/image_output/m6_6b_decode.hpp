#pragma once

#include <fstream>
#include <iterator>

#include "../../l0/image_encoding/m6_6a_decoders.hpp"
#include "../../l0/image_output/m6_6b_iface.hpp"
#include "render/image/image.hpp"
#ifdef TURBOLBM_M66B_TEST_ZLIB
#include <zlib.h>
#endif

namespace turbolbm_m66b {

struct Decoded {
    bool ok = false;
    std::string err;
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint8_t> rgba;
};

inline Decoded decode_file(const fs::path& p) {
    Decoded d;
    std::ifstream f(p, std::ios::binary);
    const turbolbm_m66a::Bytes b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.empty()) {
        d.err = "empty or missing file " + p.string();
        return d;
    }
    const std::string ext = p.extension().string();
    if (ext == ".qoi") {
        const turbolbm_m66a::QoiResult q = turbolbm_m66a::qoi_decode(b);
        d.ok = q.ok;
        d.err = q.err;
        d.w = q.width;
        d.h = q.height;
        d.rgba = q.rgba;
        return d;
    }
    turbolbm_m66a::PngResult r;
    if (turbolbm::render::png_zlib_available()) {
#ifdef TURBOLBM_M66B_TEST_ZLIB
        r = turbolbm_m66a::png_parse(b);
        if (r.ok) {
            const std::size_t want = std::size_t(r.height) * (1 + std::size_t(r.width) * 4);
            turbolbm_m66a::Bytes raw(want);
            uLongf n = uLongf(want);
            const int rc = uncompress(raw.data(), &n, r.zdata.data(), uLong(r.zdata.size()));
            if (rc != Z_OK || n != want) {
                r.ok = false;
                r.err = "zlib uncompress failed";
            } else {
                turbolbm_m66a::png_unfilter(r, raw);
            }
        }
#else
        d.err = "the build writes zlib PNG files and this test target has no zlib to decode them";
        return d;
#endif
    } else {
        r = turbolbm_m66a::png_decode_stored(b);
    }
    d.ok = r.ok;
    d.err = r.err;
    d.w = r.width;
    d.h = r.height;
    d.rgba = r.rgba;
    return d;
}

#if M66B_HAVE_RASTER
inline std::vector<std::uint8_t> rgba_of(const turbolbm::render::Composite& c) {
    std::vector<std::uint8_t> v(c.colour.size() * 4);
    for (std::size_t i = 0; i < c.colour.size(); ++i) {
        v[4 * i + 0] = static_cast<std::uint8_t>(c.colour[i] & 0xFFu);
        v[4 * i + 1] = static_cast<std::uint8_t>((c.colour[i] >> 8) & 0xFFu);
        v[4 * i + 2] = static_cast<std::uint8_t>((c.colour[i] >> 16) & 0xFFu);
        v[4 * i + 3] = 255;
    }
    return v;
}
#endif

inline std::size_t count_diff_px(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size()) / 4;
    std::size_t n = 0;
    for (std::size_t i = 0; i + 3 < a.size(); i += 4) n += a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2] || a[i + 3] != b[i + 3];
    return n;
}

}
