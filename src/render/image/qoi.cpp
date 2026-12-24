#include <cstddef>
#include <fstream>
#include <system_error>

#include "base/error.hpp"
#include "base/util.hpp"
#include "render/image/image.hpp"

namespace turbolbm::render {

std::vector<std::uint8_t> encode_qoi(std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba) {
    if (width == 0 || height == 0) throw Error(ErrorKind::InvalidArgument, "encode_qoi: width and height must be above 0");
    if (rgba == nullptr) throw Error(ErrorKind::InvalidArgument, "encode_qoi: null pixel pointer");
    const std::size_t npx = std::size_t(width) * height;
    std::vector<std::uint8_t> out;
    out.reserve(14 + npx * 2 + 8);
    auto put32 = [&](std::uint32_t v) { for (int s = 24; s >= 0; s -= 8) out.push_back(std::uint8_t(v >> s)); };
    out.push_back('q'); out.push_back('o'); out.push_back('i'); out.push_back('f');
    put32(width);
    put32(height);
    out.push_back(4);
    out.push_back(0);

    std::uint8_t idx[64][4] = {};
    std::uint8_t prev[4] = {0, 0, 0, 255};
    unsigned run = 0;
    for (std::size_t i = 0; i < npx; ++i) {
        const std::uint8_t* p = rgba + i * 4;
        const bool same = p[0] == prev[0] && p[1] == prev[1] && p[2] == prev[2] && p[3] == prev[3];
        if (same) {
            if (++run == 62) { out.push_back(std::uint8_t(0xC0 | (run - 1))); run = 0; }
            continue;
        }
        if (run > 0) { out.push_back(std::uint8_t(0xC0 | (run - 1))); run = 0; }
        const unsigned h = (p[0] * 3u + p[1] * 5u + p[2] * 7u + p[3] * 11u) % 64u;
        if (idx[h][0] == p[0] && idx[h][1] == p[1] && idx[h][2] == p[2] && idx[h][3] == p[3]) {
            out.push_back(std::uint8_t(h));
        } else {
            idx[h][0] = p[0]; idx[h][1] = p[1]; idx[h][2] = p[2]; idx[h][3] = p[3];
            if (p[3] == prev[3]) {
                const int dr = int(std::int8_t(std::uint8_t(p[0] - prev[0])));
                const int dg = int(std::int8_t(std::uint8_t(p[1] - prev[1])));
                const int db = int(std::int8_t(std::uint8_t(p[2] - prev[2])));
                const int drg = dr - dg, dbg = db - dg;
                if (dr >= -2 && dr <= 1 && dg >= -2 && dg <= 1 && db >= -2 && db <= 1) {
                    out.push_back(std::uint8_t(0x40 | ((dr + 2) << 4) | ((dg + 2) << 2) | (db + 2)));
                } else if (dg >= -32 && dg <= 31 && drg >= -8 && drg <= 7 && dbg >= -8 && dbg <= 7) {
                    out.push_back(std::uint8_t(0x80 | (dg + 32)));
                    out.push_back(std::uint8_t(((drg + 8) << 4) | (dbg + 8)));
                } else {
                    out.push_back(0xFE); out.push_back(p[0]); out.push_back(p[1]); out.push_back(p[2]);
                }
            } else {
                out.push_back(0xFF); out.push_back(p[0]); out.push_back(p[1]); out.push_back(p[2]); out.push_back(p[3]);
            }
        }
        prev[0] = p[0]; prev[1] = p[1]; prev[2] = p[2]; prev[3] = p[3];
    }
    if (run > 0) out.push_back(std::uint8_t(0xC0 | (run - 1)));
    for (int i = 0; i < 7; ++i) out.push_back(0);
    out.push_back(1);
    return out;
}

namespace detail {

void write_bytes(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw Error(ErrorKind::Io, "cannot open image file for writing: " + utf8(path));
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    f.close();
    if (!f) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw Error(ErrorKind::Io, "cannot write image file: " + utf8(path));
    }
}

}

void write_qoi(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height, const std::uint8_t* rgba) {
    const std::vector<std::uint8_t> bytes = encode_qoi(width, height, rgba);
    detail::write_bytes(path, bytes);
}

}
