#include "backend/cache.hpp"

#include <xxhash.h>

#include <string_view>

#include "base/util.hpp"

namespace turbolbm::backend {

namespace {

std::filesystem::path& dir_storage() {
    static std::filesystem::path dir;
    return dir;
}

std::filesystem::path default_cache_dir() {
    if (const std::filesystem::path local = env_path("LOCALAPPDATA"); !local.empty())
        return local / "turbolbm" / "kernels";
    if (const std::filesystem::path xdg = env_path("XDG_CACHE_HOME"); !xdg.empty())
        return xdg / "turbolbm" / "kernels";
    if (const std::filesystem::path home = env_path("HOME"); !home.empty())
        return home / ".cache" / "turbolbm" / "kernels";
    return std::filesystem::path("turbolbm-kernels");
}

}

std::string cache_key(const CacheKeyInput& in) {
    XXH3_state_t* state = XXH3_createState();
    XXH3_128bits_reset(state);
    const auto item = [&](std::string_view s) {
        XXH3_128bits_update(state, s.data(), s.size());
        const char zero = '\0';
        XXH3_128bits_update(state, &zero, 1);
    };
    item("turbolbm-cache-1");
    item("opencl");
    item(in.device);
    item(in.driver);
    item(in.platform);
    item(in.options);
    item(in.f16s_variant);
    item(in.source);
    const XXH128_hash_t h = XXH3_128bits_digest(state);
    XXH3_freeState(state);

    XXH128_canonical_t canon;
    XXH128_canonicalFromHash(&canon, h);
    static const char* digits = "0123456789abcdef";
    std::string hex;
    hex.reserve(32);
    for (unsigned char b : canon.digest) {
        hex += digits[b >> 4];
        hex += digits[b & 15];
    }
    return hex;
}

std::string build_option_string(const DeviceInfo& info, const BuildOptions& options) {
    std::string s = "-cl-std=CL1.2";
    if (info.cr_div_sqrt && options.deterministic) s += " -cl-fp32-correctly-rounded-divide-sqrt";
    if (!options.deterministic) s += " -cl-mad-enable -cl-fast-relaxed-math";
    return s;
}

void set_cache_dir(const std::filesystem::path& dir) { dir_storage() = dir; }

std::filesystem::path cache_dir() {
    if (dir_storage().empty()) dir_storage() = default_cache_dir();
    return dir_storage();
}

}
