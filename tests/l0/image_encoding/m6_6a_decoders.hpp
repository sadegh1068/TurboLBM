#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace turbolbm_m66a {

using Bytes = std::vector<std::uint8_t>;

struct QoiResult {
    bool ok = false;
    std::string err;
    std::uint32_t width = 0, height = 0;
    int channels = 0, colorspace = -1;
    Bytes rgba;
    std::size_t n_rgb = 0, n_rgba = 0, n_index = 0, n_diff = 0, n_luma = 0, n_run = 0;
    std::size_t byte_count = 0;
};

inline QoiResult qoi_decode(const Bytes& in) {
    QoiResult r;
    auto fail = [&](const char* m) { r.err = m; return r; };
    r.byte_count = in.size();
    if (in.size() < 14 + 8) return fail("too short");
    if (std::memcmp(in.data(), "qoif", 4) != 0) return fail("magic");
    auto be32 = [&](std::size_t o) { return (std::uint32_t(in[o]) << 24) | (std::uint32_t(in[o + 1]) << 16) | (std::uint32_t(in[o + 2]) << 8) | std::uint32_t(in[o + 3]); };
    r.width = be32(4);
    r.height = be32(8);
    r.channels = in[12];
    r.colorspace = in[13];
    if (r.width == 0 || r.height == 0) return fail("zero size");
    if (r.channels != 4 && r.channels != 3) return fail("channels");
    if (r.colorspace > 1) return fail("colorspace");
    const std::size_t npx = std::size_t(r.width) * r.height;
    if (npx > (std::size_t(1) << 28)) return fail("too large");
    r.rgba.resize(npx * 4);
    std::array<std::array<std::uint8_t, 4>, 64> idx{};
    std::array<std::uint8_t, 4> px = {0, 0, 0, 255};
    const std::size_t end = in.size() - 8;
    std::size_t p = 14, o = 0;
    while (o < npx) {
        if (p >= end) return fail("data ends early");
        const std::uint8_t b = in[p++];
        std::size_t run = 1;
        if (b == 0xFE) {
            if (p + 3 > end) return fail("rgb truncated");
            px[0] = in[p++]; px[1] = in[p++]; px[2] = in[p++];
            ++r.n_rgb;
        } else if (b == 0xFF) {
            if (p + 4 > end) return fail("rgba truncated");
            px[0] = in[p++]; px[1] = in[p++]; px[2] = in[p++]; px[3] = in[p++];
            ++r.n_rgba;
        } else if ((b & 0xC0) == 0x00) {
            px = idx[b & 0x3F];
            ++r.n_index;
        } else if ((b & 0xC0) == 0x40) {
            px[0] = std::uint8_t(px[0] + ((b >> 4) & 3) - 2);
            px[1] = std::uint8_t(px[1] + ((b >> 2) & 3) - 2);
            px[2] = std::uint8_t(px[2] + (b & 3) - 2);
            ++r.n_diff;
        } else if ((b & 0xC0) == 0x80) {
            if (p >= end) return fail("luma truncated");
            const std::uint8_t b2 = in[p++];
            const int dg = (b & 0x3F) - 32;
            px[0] = std::uint8_t(px[0] + dg - 8 + ((b2 >> 4) & 0x0F));
            px[1] = std::uint8_t(px[1] + dg);
            px[2] = std::uint8_t(px[2] + dg - 8 + (b2 & 0x0F));
            ++r.n_luma;
        } else {
            run = std::size_t(b & 0x3F) + 1;
            ++r.n_run;
        }
        if (o + run > npx) return fail("run past the end of the image");
        for (std::size_t k = 0; k < run; ++k) {
            std::memcpy(&r.rgba[(o + k) * 4], px.data(), 4);
        }
        o += run;
        idx[(px[0] * 3 + px[1] * 5 + px[2] * 7 + px[3] * 11) % 64] = px;
    }
    if (p != end) return fail("bytes between the last pixel and the end marker");
    static const std::uint8_t marker[8] = {0, 0, 0, 0, 0, 0, 0, 1};
    if (std::memcmp(in.data() + end, marker, 8) != 0) return fail("end marker");
    r.ok = true;
    return r;
}

inline std::uint32_t crc32(const std::uint8_t* d, std::size_t n, std::uint32_t crc = 0) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = crc ^ 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) c = table[(c ^ d[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

inline std::uint32_t adler32(const std::uint8_t* d, std::size_t n) {
    std::uint32_t a = 1, b = 0;
    for (std::size_t i = 0; i < n; ++i) {
        a = (a + d[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

struct InflateResult {
    bool ok = false;
    std::string err;
    Bytes out;
    std::size_t end_pos = 0;
    std::size_t n_stored = 0;
    std::size_t max_stored_len = 0;
    std::vector<bool> final_flags;
};

inline InflateResult inflate_stored(const std::uint8_t* data, std::size_t n) {
    InflateResult r;
    auto fail = [&](const char* m) { r.err = m; return r; };
    std::size_t p = 0;
    bool last = false;
    while (!last) {
        if (p + 5 > n) return fail("stored header truncated");
        const std::uint8_t h = data[p++];
        if ((h & 0x06) != 0) return fail("block type is not stored");
        if ((h & 0xF8) != 0) return fail("padding bits of the stored header are not zero");
        last = (h & 1) != 0;
        r.final_flags.push_back(last);
        const std::size_t len = data[p] | (std::size_t(data[p + 1]) << 8);
        const std::size_t nlen = data[p + 2] | (std::size_t(data[p + 3]) << 8);
        p += 4;
        if ((len ^ 0xFFFFu) != nlen) return fail("stored LEN/NLEN mismatch");
        if (p + len > n) return fail("stored data truncated");
        r.out.insert(r.out.end(), data + p, data + p + len);
        p += len;
        ++r.n_stored;
        if (len > r.max_stored_len) r.max_stored_len = len;
    }
    r.end_pos = p;
    r.ok = true;
    return r;
}

struct PngChunk {
    std::string type;
    std::size_t offset = 0, length = 0;
    std::uint32_t crc = 0;
};

struct PngResult {
    bool ok = false;
    std::string err;
    std::uint32_t width = 0, height = 0;
    int bit_depth = 0, color_type = -1, compression = -1, filter = -1, interlace = -1;
    std::vector<PngChunk> chunks;
    Bytes rgba;
    InflateResult infl;
    Bytes zdata;
    std::size_t zlib_size = 0;
    std::vector<int> row_filters;
};

inline PngResult png_parse(const Bytes& in) {
    PngResult r;
    auto fail = [&](const std::string& m) { r.err = m; return r; };
    static const std::uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (in.size() < 8 || std::memcmp(in.data(), sig, 8) != 0) return fail("signature");
    auto be32 = [&](std::size_t o) { return (std::uint32_t(in[o]) << 24) | (std::uint32_t(in[o + 1]) << 16) | (std::uint32_t(in[o + 2]) << 8) | std::uint32_t(in[o + 3]); };
    std::size_t p = 8;
    while (p < in.size()) {
        if (p + 12 > in.size()) return fail("chunk header truncated");
        PngChunk c;
        c.length = be32(p);
        c.type.assign(reinterpret_cast<const char*>(&in[p + 4]), 4);
        c.offset = p + 8;
        if (c.offset + c.length + 4 > in.size()) return fail("chunk data truncated");
        c.crc = be32(c.offset + c.length);
        const std::uint32_t calc = crc32(&in[p + 4], 4 + c.length);
        if (calc != c.crc) return fail("CRC mismatch in chunk " + c.type);
        r.chunks.push_back(c);
        p = c.offset + c.length + 4;
    }
    if (r.chunks.size() < 3) return fail("fewer than three chunks");
    if (r.chunks.front().type != "IHDR" || r.chunks.front().length != 13) return fail("first chunk is not a 13-byte IHDR");
    if (r.chunks.back().type != "IEND" || r.chunks.back().length != 0) return fail("last chunk is not an empty IEND");
    {
        const std::size_t o = r.chunks.front().offset;
        r.width = be32(o);
        r.height = be32(o + 4);
        r.bit_depth = in[o + 8];
        r.color_type = in[o + 9];
        r.compression = in[o + 10];
        r.filter = in[o + 11];
        r.interlace = in[o + 12];
    }
    if (r.width == 0 || r.height == 0) return fail("zero size");
    if (r.bit_depth != 8 || r.color_type != 6 || r.compression != 0 || r.filter != 0 || r.interlace != 0) return fail("IHDR is not 8-bit RGBA, plain, not interlaced");
    Bytes z;
    for (std::size_t i = 1; i + 1 < r.chunks.size(); ++i) {
        if (r.chunks[i].type != "IDAT") return fail("chunk " + r.chunks[i].type + " between IHDR and IEND");
        z.insert(z.end(), in.begin() + long(r.chunks[i].offset), in.begin() + long(r.chunks[i].offset + r.chunks[i].length));
    }
    if (z.empty()) return fail("no IDAT data");
    r.zlib_size = z.size();
    r.zdata = z;
    if (z.size() < 2 + 4) return fail("zlib stream too short");
    if ((z[0] & 0x0F) != 8 || (z[0] >> 4) > 7) return fail("zlib CM/CINFO");
    if (((z[0] << 8) | z[1]) % 31 != 0) return fail("zlib FCHECK");
    if (z[1] & 0x20) return fail("zlib FDICT");
    r.ok = true;
    return r;
}

inline void png_unfilter(PngResult& r, const Bytes& raw) {
    r.ok = false;
    auto fail = [&](const std::string& m) { r.err = m; };
    r.infl.out = raw;
    const std::size_t stride = std::size_t(r.width) * 4;
    if (raw.size() != std::size_t(r.height) * (stride + 1)) { fail("raw size is not height * (1 + 4 * width)"); return; }
    r.rgba.assign(std::size_t(r.height) * stride, 0);
    for (std::size_t y = 0; y < r.height; ++y) {
        const std::uint8_t* row = &raw[y * (stride + 1)];
        const int ft = row[0];
        r.row_filters.push_back(ft);
        if (ft > 4) { fail("filter type above 4"); return; }
        std::uint8_t* cur = &r.rgba[y * stride];
        const std::uint8_t* up = y ? &r.rgba[(y - 1) * stride] : nullptr;
        for (std::size_t x = 0; x < stride; ++x) {
            const int left = x >= 4 ? cur[x - 4] : 0;
            const int above = up ? up[x] : 0;
            const int ul = (up && x >= 4) ? up[x - 4] : 0;
            int pred = 0;
            switch (ft) {
                case 1: pred = left; break;
                case 2: pred = above; break;
                case 3: pred = (left + above) / 2; break;
                case 4: {
                    const int pp = left + above - ul;
                    const int pa = std::abs(pp - left), pb = std::abs(pp - above), pc = std::abs(pp - ul);
                    pred = (pa <= pb && pa <= pc) ? left : (pb <= pc ? above : ul);
                    break;
                }
                default: break;
            }
            cur[x] = std::uint8_t(row[1 + x] + pred);
        }
    }
    r.ok = true;
}

inline PngResult png_decode_stored(const Bytes& in) {
    PngResult r = png_parse(in);
    if (!r.ok) return r;
    r.ok = false;
    const Bytes& z = r.zdata;
    r.infl = inflate_stored(z.data() + 2, z.size() - 2);
    if (!r.infl.ok) { r.err = "inflate: " + r.infl.err; return r; }
    if (2 + r.infl.end_pos + 4 != z.size()) { r.err = "bytes after the deflate stream other than the Adler-32"; return r; }
    const std::size_t a = 2 + r.infl.end_pos;
    const std::uint32_t want = (std::uint32_t(z[a]) << 24) | (std::uint32_t(z[a + 1]) << 16) | (std::uint32_t(z[a + 2]) << 8) | z[a + 3];
    if (adler32(r.infl.out.data(), r.infl.out.size()) != want) { r.err = "Adler-32 mismatch"; return r; }
    const Bytes raw = r.infl.out;
    png_unfilter(r, raw);
    return r;
}

}
