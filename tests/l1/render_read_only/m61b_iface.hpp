#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "model/model.hpp"
#include "model/registry/registry.hpp"

#if __has_include("render/core/binding.hpp") && __has_include("render/core/program.hpp") && __has_include("render/core/block_renderer.hpp") && __has_include("render/core/frame.hpp")
#define M61B_HAVE_RENDER 1
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/frame.hpp"
#include "render/core/program.hpp"
#else
#define M61B_HAVE_RENDER 0
#endif

#if M61B_HAVE_RENDER && __has_include("sim/api/images.hpp") && __has_include("sim/api/images_test.hpp")
#define M61B_HAVE_IMAGES 1
#include "sim/api/images.hpp"
#include "sim/api/images_test.hpp"
#else
#define M61B_HAVE_IMAGES 0
#endif

#if M61B_HAVE_IMAGES
namespace turbolbm::sim::api { struct ImageOutputsTestAccess; }
#endif

#define M61B_NEED_RENDER() \
    do { if (!M61B_HAVE_RENDER) FAIL("interface missing: src/render/core/{binding,program,block_renderer,frame}.hpp"); } while (0)
#define M61B_NEED_IMAGES() \
    do { if (!M61B_HAVE_IMAGES) FAIL("interface missing: src/render/core/*.hpp and src/sim/api/{images,images_test}.hpp"); } while (0)

namespace turbolbm_m61b {

namespace md = turbolbm::model;

template <class Cfg>
bool request_component_halos(Cfg& c) {
    if constexpr (requires { c.component_halos; }) {
        using R = typename std::decay_t<decltype(c.component_halos)>::value_type;
        c.component_halos.push_back(R{"celltype", 2, md::HaloShape::full});
        c.component_halos.push_back(R{"iso", 2, md::HaloShape::full});
        return true;
    } else {
        return false;
    }
}
#define M61B_NEED_HALO_REQUESTS(cfg) \
    do { if (!::turbolbm_m61b::request_component_halos(cfg)) FAIL("interface missing: ModelConfig::component_halos"); } while (0)

inline const std::regex& cast_re() {
    static const std::regex re(R"(\(\s*(const\s+)?(volatile\s+)?(GLOBAL|__global)\b[^)]*\*\s*\))");
    return re;
}
inline const std::regex& cast_re_text() {
    static const std::regex re(R"(\(\s*(const\s+)?(volatile\s+)?(GLOBAL|__global|global)\b[^)]*\*\s*\))");
    return re;
}
inline bool has_global_cast(const std::string& text, bool opencl_text) { return std::regex_search(text, opencl_text ? cast_re_text() : cast_re()); }

struct KernelText {
    std::string name, header;
    std::vector<std::string> args;
};

inline std::string squeeze(const std::string& s) {
    std::string out;
    bool sp = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            sp = !out.empty();
            continue;
        }
        if (sp) out += ' ';
        sp = false;
        out += c;
    }
    return out;
}

inline std::vector<KernelText> kernels_of(const std::string& text) {
    std::vector<KernelText> out;
    static const std::regex head(R"((KERNEL|__kernel)\b[^;{}]*?\bvoid\s+(\w+)\s*\()");
    auto it = std::sregex_iterator(text.begin(), text.end(), head);
    for (; it != std::sregex_iterator(); ++it) {
        KernelText k;
        k.name = (*it)[2].str();
        const std::size_t open = static_cast<std::size_t>(it->position(0) + it->length(0)) - 1;
        const std::size_t cut = text.find_last_of("};", it->position(0) == 0 ? 0 : static_cast<std::size_t>(it->position(0)) - 1);
        const std::size_t from = cut == std::string::npos ? 0 : cut + 1;
        k.header = text.substr(from, open - from);
        int depth = 0;
        std::string cur;
        for (std::size_t i = open; i < text.size(); ++i) {
            const char c = text[i];
            if (c == '(') {
                if (depth++ == 0) continue;
            } else if (c == ')') {
                if (--depth == 0) {
                    if (!squeeze(cur).empty()) k.args.push_back(squeeze(cur));
                    break;
                }
            } else if (c == ',' && depth == 1) {
                k.args.push_back(squeeze(cur));
                cur.clear();
                continue;
            }
            cur += c;
        }
        out.push_back(std::move(k));
    }
    return out;
}

inline bool is_sim_arg(const std::string& arg) {
    static const std::regex re(R"(\b(fld|pop)_\w+_t\s*\*)");
    return std::regex_search(arg, re);
}
inline bool is_const_global_arg(const std::string& arg) {
    static const std::regex re(R"(^\s*(__attribute__\(\([^)]*\)\)\s*)?const\s+(GLOBAL|__global)\s+(fld|pop)_\w+_t\s*\*)");
    return std::regex_search(arg, re);
}
inline std::vector<std::string> binding_violations(const std::string& text) {
    std::vector<std::string> v;
    for (const KernelText& k : kernels_of(text))
        for (const std::string& a : k.args)
            if (is_sim_arg(a) && !is_const_global_arg(a)) v.push_back(k.name + "(" + a + ")");
    return v;
}
inline std::vector<std::string> unconst_sim_pointers(const std::string& text) {
    std::vector<std::string> v;
    static const std::regex re(R"((const\s+)?(volatile\s+)?\b(GLOBAL|__global|global)\s+(const\s+)?((fld|pop)_\w+_t)\s*\*)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it)
        if (!(*it)[1].matched && !(*it)[4].matched) {
            const std::size_t at = static_cast<std::size_t>(it->position(0));
            v.push_back(squeeze(it->str()) + "   (after: " + squeeze(text.substr(at >= 60 ? at - 60 : 0, at >= 60 ? 60 : at)) + ")");
        }
    return v;
}

inline bool has_tile_8x8(const KernelText& k) {
    static const std::regex re(R"(reqd_work_group_size\s*\(\s*8\s*,\s*8\s*,\s*1\s*\))");
    return std::regex_search(k.header, re);
}

inline std::vector<std::pair<std::string, std::string>> files_below(const std::filesystem::path& dir) {
    std::vector<std::pair<std::string, std::string>> out;
    if (!std::filesystem::exists(dir)) return out;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        std::ifstream in(e.path(), std::ios::binary);
        out.emplace_back(e.path().string(), std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
    }
    return out;
}

}
