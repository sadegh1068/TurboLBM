#include "sim/api/support.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "base/error.hpp"
#include "sim/core/run/manifest.hpp"
#include <fstream>
#include <iterator>
#include <span>

namespace turbolbm::sim::api {

namespace fs = std::filesystem;

namespace {

fs::path library_dir() {
#ifdef _WIN32
    HMODULE h = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&library_dir), &h)) return {};
    std::vector<wchar_t> buf(1024);
    for (;;) {
        const DWORD n = GetModuleFileNameW(h, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) return {};
        if (n < buf.size()) return fs::path(std::wstring(buf.data(), n)).parent_path();
        buf.resize(buf.size() * 2);
    }
#else
    std::error_code ec;
    const fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::path() : p.parent_path();
#endif
}

std::optional<fs::path> env_modules_dir() {
#ifdef _WIN32
    const DWORD n = GetEnvironmentVariableW(L"TURBOLBM_MODULES_DIR", nullptr, 0);
    if (n == 0) return std::nullopt;
    std::vector<wchar_t> buf(n);
    const DWORD m = GetEnvironmentVariableW(L"TURBOLBM_MODULES_DIR", buf.data(), n);
    if (m == 0 || m >= n) return std::nullopt;
    return fs::path(std::wstring(buf.data(), m));
#else
    const char* e = std::getenv("TURBOLBM_MODULES_DIR");
    if (e == nullptr || *e == '\0') return std::nullopt;
    return fs::path(e);
#endif
}

std::optional<fs::path> find_modules_above(fs::path start) {
    std::error_code ec;
    if (start.empty()) return std::nullopt;
    start = fs::absolute(start, ec);
    for (int depth = 0; depth < 12 && !start.empty(); ++depth) {
        const fs::path cand = start / "modules";
        if (fs::is_directory(cand / "lattice", ec)) return cand;
        const fs::path up = start.parent_path();
        if (up == start) break;
        start = up;
    }
    return std::nullopt;
}

fs::path resolve_modules_dir(const fs::path& given) {
    std::error_code ec;
    fs::path p;
    if (!given.empty()) p = given;
    else if (const std::optional<fs::path> e = env_modules_dir()) p = *e;
    else if (const std::optional<fs::path> f = find_modules_above(library_dir())) p = *f;
    else throw Error(ErrorKind::Configuration, "ARCH-27: the core module folder was not found above the library; set Options::modules_dir or TURBOLBM_MODULES_DIR");
    p = fs::absolute(p, ec).lexically_normal();
    if (!p.has_filename()) p = p.parent_path();
    if (!fs::is_directory(p / "lattice", ec))
        throw Error(ErrorKind::Configuration, "ARCH-27: the module folder " + path_to_utf8(p) + " has no `lattice` subfolder");
    return p;
}

struct ModuleHolder {
    model::ModuleRegistry reg;
    explicit ModuleHolder(const fs::path& dir) { reg.load_tree(dir); }
};

}

const model::ModuleRegistry& module_registry(const fs::path& given, fs::path* resolved) {
    static std::mutex mu;
    static std::map<fs::path, std::unique_ptr<ModuleHolder>> holders;
    const std::lock_guard<std::mutex> lock(mu);
    const fs::path dir = resolve_modules_dir(given);
    if (resolved != nullptr) *resolved = dir;
    std::unique_ptr<ModuleHolder>& h = holders[dir];
    if (!h) h = std::make_unique<ModuleHolder>(dir);
    return h->reg;
}

namespace {

std::shared_ptr<backend::Device> open_cached(const backend::DeviceInfo& info) {
    static std::mutex mu;
    /* never freed: Windows would release the devices while it unloads the Python module, and an old processor driver then aborts the program */
    static auto& cache = *new std::map<std::pair<std::uint32_t, std::uint32_t>, std::shared_ptr<backend::Device>>;
    const std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(info.platform_index, info.device_index);
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::shared_ptr<backend::Device> d = backend::Device::open(info);
    cache.emplace(key, d);
    return d;
}

}

std::shared_ptr<backend::Device> open_automatic(const std::vector<backend::DeviceInfo>& all, const std::function<std::shared_ptr<backend::Device>(const backend::DeviceInfo&)>& open, std::string* fallback) {
    std::string why;
    for (const backend::DeviceInfo& d : all) {
        if (d.is_cpu) continue;
        try {
            return open(d);
        } catch (const Error& e) {
            why += std::string(why.empty() ? "" : "; ") + d.name + ": " + e.what();
        }
    }
    for (const backend::DeviceInfo& d : all) {
        if (!d.is_cpu) continue;
        std::shared_ptr<backend::Device> device = open(d);
        if (fallback != nullptr)
            *fallback = "ARCH-49: the simulation runs on the processor " + d.name + ", which is much slower than a graphics card: " +
                        (why.empty() ? std::string("OpenCL lists no graphics card") : "no graphics card could be opened (" + why + ")") + ". Give devices=\"cpu\" if you want the processor";
        return device;
    }
    throw Error(ErrorKind::Device, "ARCH-49: no device could be opened" + (why.empty() ? std::string() : " (" + why + ")"));
}

std::shared_ptr<backend::Device> open_device(const std::string& spec_in, std::string* fallback) {
    std::string spec = spec_in.empty() ? std::string("auto") : spec_in;
    if (spec == "auto") {
        if (const std::string e = env_value("TURBOLBM_DEVICE"); !e.empty()) spec = e;
    }
    const std::vector<backend::DeviceInfo> all = backend::enumerate();
    if (all.empty()) throw Error(ErrorKind::Device, "ARCH-49: no OpenCL device found");
    if (spec == "auto") return open_automatic(all, open_cached, fallback);
    if (spec == "cpu" || spec == "gpu") {
        const bool want_cpu = spec == "cpu";
        std::string why;
        for (const backend::DeviceInfo& d : all) {
            if (d.is_cpu != want_cpu) continue;
            try {
                return open_cached(d);
            } catch (const Error& e) {
                why += std::string(why.empty() ? "" : "; ") + d.name + ": " + e.what();
            }
        }
        if (!why.empty()) throw Error(ErrorKind::Device, "ARCH-49: no " + spec + " device could be opened (" + why + ")");
        throw Error(ErrorKind::InvalidArgument, "ARCH-49: no " + spec + " device among the " + std::to_string(all.size()) + " enumerated");
    }
    const std::size_t colon = spec.find(':');
    if (colon != std::string::npos) {
        try {
            std::size_t used_p = 0, used_d = 0;
            const unsigned long p = std::stoul(spec.substr(0, colon), &used_p);
            const unsigned long d = std::stoul(spec.substr(colon + 1), &used_d);
            if (used_p == colon && used_d == spec.size() - colon - 1)
                for (const backend::DeviceInfo& info : all)
                    if (info.platform_index == p && info.device_index == d) return open_cached(info);
        } catch (const std::logic_error&) {
        }
    }
    throw Error(ErrorKind::InvalidArgument, "ARCH-49: devices = '" + spec + "' is none of auto, cpu, gpu, <platform>:<device> of an enumerated device");
}

std::vector<std::shared_ptr<backend::Device>> open_devices(const std::string& spec, std::string* fallback) {
    std::vector<std::shared_ptr<backend::Device>> out;
    if (spec.find(',') == std::string::npos) {
        out.push_back(open_device(spec, fallback));
        return out;
    }
    std::size_t at = 0;
    while (at <= spec.size()) {
        const std::size_t comma = spec.find(',', at);
        const std::string item = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        out.push_back(open_device(item));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return out;
}

std::string utc_now_iso() {
    using namespace std::chrono;
    const std::int64_t secs = duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    std::int64_t days = secs / 86400, rem = secs % 86400;
    if (rem < 0) {
        rem += 86400;
        --days;
    }
    days += 719468;
    const std::int64_t era = (days >= 0 ? days : days - 146096) / 146097;
    const std::int64_t doe = days - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const std::int64_t y = yoe + era * 400;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    const std::int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const std::int64_t m = mp < 10 ? mp + 3 : mp - 9;
    char buf[40];
    std::snprintf(buf, sizeof buf, "%04lld-%02lld-%02lldT%02lld:%02lld:%02lldZ", static_cast<long long>(m <= 2 ? y + 1 : y), static_cast<long long>(m), static_cast<long long>(d), static_cast<long long>(rem / 3600),
                  static_cast<long long>((rem % 3600) / 60), static_cast<long long>(rem % 60));
    return buf;
}

std::optional<std::string> file_sha256(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return std::nullopt;
    std::ifstream in(p, std::ios::binary);
    if (!in) return std::nullopt;
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return turbolbm::sim::run::sha256_hex(std::as_bytes(std::span<const char>(bytes.data(), bytes.size())));
}

std::string double_bits(double v) {
    std::uint64_t b = 0;
    static_assert(sizeof b == sizeof v);
    std::memcpy(&b, &v, sizeof b);
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(b));
    return buf;
}

double double_from_bits(std::string_view s) {
    if (s.size() != 16) throw Error(ErrorKind::InvalidArgument, "IO-19: a stored binary64 value must have 16 hex digits");
    std::uint64_t b = 0;
    for (const char c : s) {
        int dgt = -1;
        if (c >= '0' && c <= '9') dgt = c - '0';
        else if (c >= 'a' && c <= 'f') dgt = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') dgt = c - 'A' + 10;
        if (dgt < 0) throw Error(ErrorKind::InvalidArgument, "IO-19: a stored binary64 value must have 16 hex digits");
        b = (b << 4) | static_cast<std::uint64_t>(dgt);
    }
    double v = 0;
    std::memcpy(&v, &b, sizeof v);
    return v;
}

}
