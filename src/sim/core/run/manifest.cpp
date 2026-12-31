#include "sim/core/run/manifest.hpp"

#include <toml++/toml.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <system_error>
#include <thread>

#include "base/error.hpp"
#include "base/escape.hpp"
#include "base/util.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace turbolbm::sim::run {

namespace fs = std::filesystem;

namespace {

constexpr std::array<std::uint32_t, 64> kK = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

void compress(std::array<std::uint32_t, 8>& h, const unsigned char* p) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t i = 0; i < 16; ++i)
        w[i] = (std::uint32_t{p[4 * i]} << 24) | (std::uint32_t{p[4 * i + 1]} << 16) | (std::uint32_t{p[4 * i + 2]} << 8) | std::uint32_t{p[4 * i + 3]};
    for (std::size_t i = 16; i < 64; ++i) {
        const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const std::uint32_t ch = (e & f) ^ (~e & g);
        const std::uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
        const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

[[noreturn]] void refuse(const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "IO-25 run manifest: " + what); }
[[noreturn]] void io_fail(const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Io, "IO-25 run manifest: " + what); }

std::size_t utf8_len(const std::string& s, std::size_t i) {
    const auto b = [&](std::size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    const auto cont = [&](std::size_t k) { return k < s.size() && (b(k) & 0xC0u) == 0x80u; };
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) return cont(i + 1) ? 2 : 0;
    if (c >= 0xE0 && c <= 0xEF) {
        if (!cont(i + 1) || !cont(i + 2)) return 0;
        const unsigned char c1 = b(i + 1);
        if (c == 0xE0 && c1 < 0xA0) return 0;
        if (c == 0xED && c1 >= 0xA0) return 0;
        return 3;
    }
    if (c >= 0xF0 && c <= 0xF4) {
        if (!cont(i + 1) || !cont(i + 2) || !cont(i + 3)) return 0;
        const unsigned char c1 = b(i + 1);
        if (c == 0xF0 && c1 < 0x90) return 0;
        if (c == 0xF4 && c1 >= 0x90) return 0;
        return 4;
    }
    return 0;
}

std::string toml_string(const std::string& s) {
    std::string v;
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t n = static_cast<unsigned char>(s[i]) >= 0x80 ? utf8_len(s, i) : 1;
        if (n == 0) {
            v += "\xEF\xBF\xBD";
            ++i;
        } else {
            v.append(s, i, n);
            i += n;
        }
    }
    std::string o = escape_string(v);
    for (std::size_t k = o.find('\x7f'); k != std::string::npos; k = o.find('\x7f', k)) o.replace(k, 1, "\\u007f");
    return '"' + o + '"';
}

std::string toml_float(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
    char b[64];
    const auto r = std::to_chars(b, b + sizeof b, v);
    std::string s(b, r.ptr);
    if (s.find_first_of(".e") == std::string::npos) s += ".0";
    return s;
}

std::string toml_bool(bool v) { return v ? "true" : "false"; }

std::string toml_uint(std::uint64_t v, const char* member) {
    if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        refuse(std::string("member ") + member + " = " + std::to_string(v) + " exceeds the TOML integer range (INT64_MAX)");
    return std::to_string(v);
}

void append_body(std::string& out, const std::string& header, const std::string& body) {
    out += header;
    out += '\n';
    out += body;
    if (!body.empty() && body.back() != '\n') out += '\n';
    out += '\n';
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) io_fail("cannot read " + utf8(p));
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void flush_to_disk(const fs::path& p) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) io_fail("cannot reopen " + utf8(p) + " to flush it");
    const BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok) io_fail("cannot flush " + utf8(p));
#else
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) io_fail("cannot reopen " + utf8(p) + " to flush it");
    const int rc = ::fsync(fd);
    ::close(fd);
    if (rc != 0) io_fail("cannot flush " + utf8(p));
#endif
}

void write_file(const fs::path& p, const std::string& s) {
    {
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
        out.flush();
        if (!out) io_fail("cannot write " + utf8(p));
    }
    flush_to_disk(p);
}

void rename_retry(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    for (int attempt = 0; attempt < 10; ++attempt) {
        fs::rename(from, to, ec);
        if (!ec) return;
        if (attempt < 9) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const std::string msg = ec.message();
    std::error_code ignore;
    fs::remove(from, ignore);
    io_fail("cannot replace " + utf8(to) + ": " + msg);
}

std::string hex_of(const std::string& bytes) { return sha256_hex(std::as_bytes(std::span<const char>(bytes.data(), bytes.size()))); }

void check_body(const std::string& body, const char* which) {
    try {
        (void)toml::parse(body);
    } catch (const toml::parse_error& e) {
        refuse(std::string("the ") + which + " body is not valid TOML: " + std::string(e.description()));
    }
}

std::optional<std::string> existing_started_utc(const fs::path& file) {
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return std::nullopt;
    try {
        const toml::table t = toml::parse(read_file(file));
        const toml::table* r = t.get_as<toml::table>("run");
        const toml::value<std::string>* v = r ? r->get_as<std::string>("started_utc") : nullptr;
        if (v) return v->get();
    } catch (...) {
    }
    return std::nullopt;
}

}

std::string sha256_hex(std::span<const std::byte> data) {
    std::array<std::uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const auto* p = reinterpret_cast<const unsigned char*>(data.data());
    const std::size_t n = data.size();
    std::size_t full = n / 64;
    for (std::size_t i = 0; i < full; ++i) compress(h, p + 64 * i);
    unsigned char tail[128] = {};
    const std::size_t rest = n - full * 64;
    for (std::size_t i = 0; i < rest; ++i) tail[i] = p[full * 64 + i];
    tail[rest] = 0x80;
    const std::size_t tail_len = (rest < 56) ? 64 : 128;
    const std::uint64_t bits = static_cast<std::uint64_t>(n) * 8u;
    for (std::size_t i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    for (std::size_t i = 0; i < tail_len; i += 64) compress(h, tail + i);
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const std::uint32_t word : h)
        for (int s = 28; s >= 0; s -= 4) out += digits[(word >> s) & 0xfu];
    return out;
}

void write_manifest(const fs::path& dir, const Manifest& m) {
    if (m.status != "running" && m.status != "completed" && m.status != "stopped" && m.status != "failed")
        refuse("status '" + m.status + "' is none of running, completed, stopped, failed");
    check_body(m.model_table, "model");
    check_body(m.grid_table, "grid");
    check_body(m.blocks_table, "blocks");
    check_body(m.amr_table, "amr");

    const fs::path manifest_file = dir / "run_manifest.toml";

    std::string script_name, script_sha;
    std::optional<std::string> script_bytes;
    const fs::path case_dir = dir / "case";
    fs::path copy;
    if (m.case_script) {
        std::error_code ec;
        script_name = utf8(m.case_script->filename());
        copy = case_dir / m.case_script->filename();
        const std::optional<std::string> prev = existing_started_utc(manifest_file);
        const bool new_run = !prev || *prev != m.started_utc;
        if (new_run || !fs::is_regular_file(copy, ec)) {
            if (!fs::is_regular_file(*m.case_script, ec)) refuse("case script " + utf8(*m.case_script) + " does not exist");
            script_bytes = read_file(*m.case_script);
            script_sha = hex_of(*script_bytes);
        } else {
            script_sha = hex_of(read_file(copy));
        }
    }

    bool script_copy = true;
    if (!m.case_script && m.case_script_record) {
        script_name = m.case_script_record->first;
        script_sha = m.case_script_record->second;
        script_copy = false;
    }

    std::string t;
    t += "[run]\n";
    t += "code_version = " + toml_string(m.code_version) + "\n";
    t += "started_utc = " + toml_string(m.started_utc) + "\n";
    if (!m.ended_utc.empty()) t += "ended_utc = " + toml_string(m.ended_utc) + "\n";
    t += "status = " + toml_string(m.status) + "\n";
    t += "last_step = " + toml_uint(m.last_step, "last_step") + "\n";
    t += "message = " + toml_string(m.message) + "\n";
    if (!m.modules_dir.empty()) t += "modules_dir = " + toml_string(m.modules_dir) + "\n";
    if (m.body_moves) t += "body_moves = " + toml_uint(*m.body_moves, "body_moves") + "\n";
    if (m.body_move_seconds) t += "body_move_seconds = " + toml_float(*m.body_move_seconds) + "\n";
    if (m.empty_activation_count) t += "empty_activation_count = " + toml_uint(*m.empty_activation_count, "empty_activation_count") + "\n";
    t += "\n";
    append_body(t, "[model]", m.model_table);
    append_body(t, "[grid]", m.grid_table);
    if (!m.amr_table.empty()) append_body(t, "[amr]", m.amr_table);
    if (!m.blocks_table.empty()) {
        t += m.blocks_table;
        if (m.blocks_table.back() != '\n') t += '\n';
        t += '\n';
    }
    for (const DeviceRecord& d : m.devices) {
        t += "[[device]]\n";
        t += "platform_index = " + std::to_string(d.platform_index) + "\n";
        t += "device_index = " + std::to_string(d.device_index) + "\n";
        t += "name = " + toml_string(d.name) + "\n";
        t += "vendor = " + toml_string(d.vendor) + "\n";
        t += "driver = " + toml_string(d.driver) + "\n";
        t += "platform = " + toml_string(d.platform) + "\n";
        t += "is_cpu = " + toml_bool(d.is_cpu) + "\n";
        if (!d.blocks.empty()) {
            t += "blocks = [";
            for (std::size_t i = 0; i < d.blocks.size(); ++i) t += (i ? ", " : "") + std::to_string(d.blocks[i]);
            t += "]\n";
        }
        t += "\n";
    }
    t += "[floating_point]\n";
    t += "deterministic = " + toml_bool(m.deterministic) + "\n";
    t += std::string("contraction = ") + (m.deterministic ? "\"off\"" : "\"on\"") + "\n";
    t += "build_options = " + toml_string(m.build_options) + "\n";
    t += "correctly_rounded_divide_sqrt = " + toml_bool(m.correctly_rounded_divide_sqrt) + "\n";
    t += "storage_selftest = " + toml_string(m.storage_selftest) + "\n\n";
    t += "[health]\n";
    t += "enabled = " + toml_bool(m.health_enabled) + "\n";
    t += "interval = " + std::to_string(m.health_interval) + "\n";
    t += "velocity_limit = " + toml_float(m.velocity_limit) + "\n";
    if (m.health_stop) {
        const HealthReport& h = *m.health_stop;
        const std::array<std::uint32_t, 3> c = h.invalid > 0 && h.first_invalid ? *h.first_invalid : h.first_fast.value_or(h.first_invalid.value_or(std::array<std::uint32_t, 3>{0, 0, 0}));
        t += "step = " + toml_uint(h.step, "health.step") + "\n";
        t += "block = " + std::to_string(h.block) + "\n";
        t += "cell = [" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + "]\n";
    }
    t += '\n';
    if (m.units_m_kg_s) {
        t += "[units]\n";
        t += "m = " + toml_float((*m.units_m_kg_s)[0]) + "\n";
        t += "kg = " + toml_float((*m.units_m_kg_s)[1]) + "\n";
        t += "s = " + toml_float((*m.units_m_kg_s)[2]) + "\n\n";
    }
    if (m.images_png) {
        t += "[images]\npng = " + toml_string(*m.images_png) + "\n";
        if (m.images_writer) t += "writer = " + toml_string(*m.images_writer) + "\n";
        if (m.images_secondary_rays) t += "secondary_rays = " + toml_string(*m.images_secondary_rays) + "\n";
        t += "\n";
    }
    if (m.restore_repartition) t += "[restore]\nrepartition = " + toml_string(*m.restore_repartition) + "\n\n";
    for (const FrameTimeRecord& f : m.frame_times) {
        t += "[[frame_time]]\nmode = " + toml_string(f.mode) + "\nwidth = " + std::to_string(f.width) + "\nheight = " + std::to_string(f.height) + "\nlattice = " + toml_string(f.lattice) + "\n";
        if (f.depth) t += "depth = " + std::to_string(*f.depth) + "\n";
        t += "blocks = [" + std::to_string(f.blocks[0]) + ", " + std::to_string(f.blocks[1]) + ", " + std::to_string(f.blocks[2]) + "]\nframes = " + toml_uint(f.frames, "frame_time.frames") + "\nms_per_frame = " + toml_float(f.ms_per_frame) + "\nms_loop_per_frame = " + toml_float(f.ms_loop_per_frame) + "\nms_worker_per_frame = " + toml_float(f.ms_worker_per_frame) + "\n\n";
    }
    if (m.case_script || m.case_script_record) {
        t += "[case]\n";
        t += "script = " + toml_string(script_name) + "\n";
        t += "sha256 = " + toml_string(script_sha) + "\n";
        if (!script_copy) t += "copy = false\n";
    }

    try {
        const toml::table parsed = toml::parse(t);
        static constexpr std::string_view kAllowed[] = {"run", "model", "grid", "amr", "block", "device", "floating_point", "health", "units", "case", "images", "restore", "frame_time"};
        for (const auto& kv : parsed) {
            bool ok = false;
            for (const std::string_view a : kAllowed) ok = ok || kv.first.str() == a;
            if (!ok) refuse("a body created the table or key '" + std::string(kv.first.str()) + "', which a run manifest does not have");
        }
        if (!m.blocks_table.empty() && parsed.get_as<toml::array>("block") == nullptr) refuse("the blocks body produced no [[block]] array");
    } catch (const toml::parse_error& e) {
        refuse(std::string("the manifest is not valid TOML (a body redefines a table): ") + std::string(e.description()));
    }

    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) io_fail("cannot create " + utf8(dir) + ": " + ec.message());
    if (script_bytes) {
        fs::create_directories(case_dir, ec);
        if (ec) io_fail("cannot create " + utf8(case_dir) + ": " + ec.message());
        fs::path ctmp = copy;
        ctmp += ".tmp";
        try {
            write_file(ctmp, *script_bytes);
            rename_retry(ctmp, copy);
        } catch (...) {
            fs::remove(ctmp, ec);
            throw;
        }
    }
    fs::path tmp = manifest_file;
    tmp += ".tmp";
    try {
        write_file(tmp, t);
        rename_retry(tmp, manifest_file);
    } catch (...) {
        fs::remove(tmp, ec);
        throw;
    }
}

}
