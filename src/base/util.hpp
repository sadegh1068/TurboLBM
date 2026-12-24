#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace turbolbm {

inline std::string env_value(const char* name) {
    std::string out;
#ifdef _MSC_VER
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        out = buf;
        std::free(buf);
    }
#else
    if (const char* v = std::getenv(name)) out = v;
#endif
    return out;
}

inline std::string utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

inline std::string generic_utf8(const std::filesystem::path& p) {
    const std::u8string u = p.generic_u8string();
    return std::string(u.begin(), u.end());
}

inline std::filesystem::path path_from_utf8(const std::string& s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }

inline std::filesystem::path env_path(const char* name) {
#ifdef _MSC_VER
    std::filesystem::path out;
    wchar_t* buf = nullptr;
    std::size_t len = 0;
    if (_wdupenv_s(&buf, &len, std::filesystem::path(name).c_str()) == 0 && buf != nullptr) {
        out = buf;
        std::free(buf);
    }
    return out;
#else
    return env_value(name);
#endif
}

inline std::uint64_t round_up(std::uint64_t v, std::uint64_t m) { return (v + m - 1) / m * m; }

}
