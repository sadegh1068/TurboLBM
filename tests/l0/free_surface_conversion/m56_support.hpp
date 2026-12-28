#pragma once

#include <regex>

#include "../free_surface_mass_exchange/m55_support.hpp"

namespace turbolbm_m56l0 {

using namespace turbolbm_m55l0;

inline md::ModelConfig one_block_config() {
    md::ModelConfig c = fs_config();
    c.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    return c;
}

inline Built build_schedule_of(const md::ModelConfig& cfg, const sm::ScheduleOptions& opt = {}) {
    const md::ModuleRegistry& reg = real_registry();
    Built b;
    b.ps = md::assemble(reg, cfg);
    b.schedule = sm::make_schedule(sm::program_graph(reg, cfg), opt);
    sm::bind_kernels(b.schedule, b.ps);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg), cfg);
    b.described = sm::describe(b.schedule, mreg, cfg);
    return b;
}

inline bool has_word(const std::string& s, const std::string& w) {
    const std::regex re("(^|[^A-Za-z0-9_])" + w + "([^A-Za-z0-9_]|$)");
    return std::regex_search(s, re);
}

inline bool is_exchange(const std::string& s) { return s.rfind("X{", 0) == 0; }

inline void insert_after(const Tree& t, const std::string& rel, const std::string& marker, const std::string& line) {
    std::vector<std::string> lines = split_lines(t.read(rel));
    std::size_t at = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (squeeze(lines[i]) == marker) {
            at = i;
            break;
        }
    REQUIRE_MESSAGE(at < lines.size(), "manifest " << rel << " has no line " << marker);
    lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(at) + 1, line);
    std::string out;
    for (const std::string& l : lines) out += l + "\n";
    t.write(rel, out);
}

inline void remove_key(const Tree& t, const std::string& rel, const std::string& marker, const std::string& key_prefix) {
    const std::vector<std::string> lines = split_lines(t.read(rel));
    std::size_t at = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (squeeze(lines[i]) == marker) {
            at = i;
            break;
        }
    REQUIRE_MESSAGE(at < lines.size(), "manifest " << rel << " has no line " << marker);
    std::size_t hit = lines.size();
    for (std::size_t i = at + 1; i < lines.size(); ++i) {
        const std::string s = squeeze(lines[i]);
        if (s.rfind("[", 0) == 0) break;
        if (s.rfind(key_prefix, 0) == 0) {
            hit = i;
            break;
        }
    }
    REQUIRE_MESSAGE(hit < lines.size(), "the table of " << marker << " has no key " << key_prefix);
    std::string out;
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (i != hit) out += lines[i] + '\n';
    t.write(rel, out);
}

}
