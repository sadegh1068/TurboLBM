#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../modules/support.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/classes.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/front_end.hpp"
#include "model/program/program.hpp"

namespace turbolbm_m40 {

namespace md = turbolbm::model;
using turbolbm_m17b::has;
using turbolbm_m17b::ParsedModule;

using Files = std::vector<std::pair<std::string, std::string>>;

struct Refusal {
    bool refused = false;
    md::ErrorCode code = md::ErrorCode::E_MANIFEST;
    std::string module, what, file;
    std::uint32_t line = 0;
};

inline Refusal try_load(const std::string& toml, const Files& files = {}) {
    Refusal r;
    try {
        ParsedModule p(toml, files);
        md::ModuleRegistry reg;
        reg.add(p.module);
    } catch (const md::AssemblyError& e) {
        r.refused = true;
        r.code = e.code();
        r.module = e.module();
        r.what = e.what();
        r.file = e.pos().file;
        r.line = e.pos().line;
    }
    return r;
}

inline std::string mutate(const std::string& text, const std::string& from, const std::string& to) {
    const std::size_t p = text.find(from);
    REQUIRE_MESSAGE(p != std::string::npos, "mutation target not found: " << from);
    return text.substr(0, p) + to + text.substr(p + from.size());
}

inline void check_refused(const Refusal& r, const std::string& module, const std::vector<std::string>& words, bool allow_unknown_name = false) {
    CHECK(r.refused);
    if (!r.refused) return;
    CHECK((r.code == md::ErrorCode::E_MANIFEST || (allow_unknown_name && r.code == md::ErrorCode::E_UNKNOWN_NAME)));
    CHECK(r.module == module);
    for (const std::string& w : words) CHECK_MESSAGE(has(r.what, w), "message lacks '" << w << "': " << r.what);
}

}
