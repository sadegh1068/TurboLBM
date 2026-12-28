#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "base/error.hpp"
#include "model/assembler/access.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

#ifndef TURBOLBM_SOURCE_DIR
#error "TURBOLBM_SOURCE_DIR must be defined by the build"
#endif

namespace turbolbm_m51c {

using namespace turbolbm_m17b;
using Files = std::vector<std::pair<std::string, std::string>>;

inline std::string mock_dir(const std::string& name) { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/l1/module_passes/modules/" + name; }

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline std::uint32_t line_of(const std::string& text, const std::string& needle) {
    std::uint32_t line = 1;
    std::size_t b = 0;
    while (b <= text.size()) {
        std::size_t e = text.find('\n', b);
        if (e == std::string::npos) e = text.size();
        if (text.substr(b, e - b).find(needle) != std::string::npos) return line;
        b = e + 1;
        ++line;
    }
    return 0;
}

struct Src {
    std::string toml;
    Files files;
    std::string text_of(const std::string& file) const {
        for (const auto& [n, t] : files)
            if (n == file) return t;
        FAIL("no file " << file);
        return {};
    }
    Src& set(const std::string& file, const std::string& text) {
        for (auto& [n, t] : files)
            if (n == file) {
                t = text;
                return *this;
            }
        files.emplace_back(file, text);
        return *this;
    }
    Src& sub(const std::string& from, const std::string& to) {
        const std::size_t p = toml.find(from);
        REQUIRE_MESSAGE(p != std::string::npos, "manifest has no '" << from << "'");
        toml.replace(p, from.size(), to);
        return *this;
    }
};

inline Src load(const std::string& dir) {
    Src s;
    s.toml = read_text_file(mock_dir(dir) + "/module.toml");
    for (const char* f : {"fill.clh", "gather.clh", "mix.clh", "frag.clh", "lgather.clh", "pre.clh", "post.clh", "mark.clh"}) {
        const std::string p = mock_dir(dir) + "/" + f;
        if (std::ifstream(p, std::ios::binary).good()) s.files.emplace_back(f, read_text_file(p));
    }
    return s;
}

struct Mods {
    std::vector<std::unique_ptr<ParsedModule>> parsed;
    const md::Module& add(const Src& s) {
        parsed.push_back(std::make_unique<ParsedModule>(s.toml, s.files));
        return parsed.back()->module;
    }
    md::ModuleRegistry registry() const {
        std::vector<const md::Module*> v;
        for (const auto& p : parsed) v.push_back(&p->module);
        return registry_with(v);
    }
};

inline md::ModelConfig mock_config(const std::vector<std::string>& extra, md::WallMode wall = md::WallMode::one_step, const std::vector<md::Flavour>& flavours = {md::Flavour::lean, md::Flavour::writing}) {
    md::ModelConfig c = config(kD3Q19, "streaming.inplace", wall, extra, flavours);
    if (std::find(extra.begin(), extra.end(), "m51c.gather") != extra.end()) c.params["scale"] = md::ParamValue{{2.0}, false};
    return c;
}

struct Outcome {
    bool accepted = false;
    std::optional<md::AssemblyError> error;
    std::string other;
    md::ProgramSource ps;
};

inline Outcome assemble_with_mocks(const std::vector<Src>& srcs, const std::vector<std::string>& enabled, md::WallMode wall = md::WallMode::one_step) {
    Mods mods;
    for (const Src& s : srcs) mods.add(s);
    const md::ModuleRegistry reg = mods.registry();
    Outcome o;
    try {
        o.ps = md::assemble(reg, mock_config(enabled, wall));
        o.accepted = true;
    } catch (const md::AssemblyError& e) {
        o.error = e;
    } catch (const turbolbm::Error& e) {
        o.other = e.what();
    }
    return o;
}

inline void check_refused(const Outcome& o, md::ErrorCode code, const std::string& module, const std::string& file, std::uint32_t line) {
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == code));
    CHECK(o.error->module() == module);
    CHECK(has(o.error->what(), "[" + o.error->requirement() + "] " + module + " ("));
    const std::string& f = o.error->pos().file;
    CHECK_MESSAGE((f.size() >= file.size() && f.compare(f.size() - file.size(), file.size(), file) == 0), "position file '" << f << "' does not end with '" << file << "'");
    CHECK(o.error->pos().line == line);
    CHECK(has(o.error->what(), file + ":" + std::to_string(line)));
}

inline std::string what_of(const Outcome& o) { return o.error ? std::string(o.error->what()) : o.other; }

using turbolbm::test::find_kernel;

inline std::size_t kernels_of_instance(const md::ProgramSource& ps, const std::string& instance, md::KernelRole role) {
    return static_cast<std::size_t>(std::count_if(ps.kernels.begin(), ps.kernels.end(), [&](const md::KernelInfo& k) { return k.instance == instance && k.role == role; }));
}

}
