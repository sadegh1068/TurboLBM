#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "../module_passes/m51c_support.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "model/registry/registry.hpp"
#include "sim/scheduler/describe.hpp"
#include "../../common/text_util.hpp"

namespace turbolbm_m55l0 {

namespace fs = std::filesystem;
namespace sm = turbolbm::sim;
using namespace turbolbm_m17b;
using turbolbm_m51c::Outcome;
using turbolbm_m51c::what_of;

inline fs::path modules_dir() { return fs::path(TURBOLBM_SOURCE_DIR) / "modules"; }

inline std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline const md::ModuleRegistry& real_registry() {
    static const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(modules_dir());
        return r;
    }();
    return reg;
}

inline const md::Module& fs_module() {
    const md::Module* m = real_registry().find("free_surface");
    REQUIRE(m != nullptr);
    return *m;
}

inline const md::PassDecl* find_pass(const md::Module& m, const std::string& name) {
    for (const md::PassDecl& p : m.passes)
        if (p.name == name) return &p;
    return nullptr;
}
inline const md::FragmentDecl* find_fragment(const md::Module& m, const std::string& file) {
    for (const md::FragmentDecl& f : m.fragments)
        if (f.file && *f.file == file) return &f;
    return nullptr;
}

inline std::set<std::string> texts(const std::vector<md::Access>& v) {
    std::set<std::string> s;
    for (const md::Access& a : v) s.insert(a.text);
    return s;
}
inline bool contains_all(const std::set<std::string>& s, std::initializer_list<const char*> want) {
    for (const char* w : want)
        if (s.count(w) == 0) return false;
    return true;
}
inline std::string join(const std::set<std::string>& s) {
    std::string r;
    for (const std::string& x : s) r += (r.empty() ? "" : ", ") + x;
    return r;
}
inline std::string squeeze(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r'; }), s.end());
    return s;
}

inline std::vector<const md::UseDecl*> uses_by(const md::Module& m, const std::string& by) {
    std::vector<const md::UseDecl*> v;
    for (const md::UseDecl& u : m.uses)
        if (std::find(u.by.begin(), u.by.end(), by) != u.by.end()) v.push_back(&u);
    return v;
}
inline const md::UseDecl* use_of(const std::vector<const md::UseDecl*>& v, const std::string& field, const std::string& part) {
    for (const md::UseDecl* u : v)
        if (u->field == field && u->part == part) return u;
    return nullptr;
}

class Tree {
public:
    Tree() {
        std::random_device rd;
        root_ = fs::temp_directory_path() / ("turbolbm-m55-tree-" + std::to_string(rd()) + std::to_string(rd()));
        fs::create_directories(root_);
        fs::copy(modules_dir(), root_, fs::copy_options::recursive);
    }
    ~Tree() {
        std::error_code ec;
        fs::remove_all(root_, ec);
    }
    Tree(const Tree&) = delete;
    Tree& operator=(const Tree&) = delete;
    std::string read(const std::string& rel) const { return read_all(root_ / rel); }
    void write(const std::string& rel, const std::string& text) const { std::ofstream(root_ / rel, std::ios::binary) << text; }
    void append(const std::string& rel, const std::string& text) const {
        std::string t = read(rel);
        if (!t.empty() && t.back() != '\n') t += '\n';
        write(rel, t + text);
    }
    void toml_add(const std::string& rel, const std::string& marker, const std::string& key, const std::string& elem) const {
        const std::string t = read(rel);
        std::vector<std::string> lines = split_lines(t);
        std::size_t at = lines.size();
        for (std::size_t i = 0; i < lines.size(); ++i)
            if (squeeze(lines[i]) == marker) {
                at = i;
                break;
            }
        REQUIRE_MESSAGE(at < lines.size(), "manifest " << rel << " has no line " << marker);
        std::size_t lo = at, hi = at + 1;
        while (lo > 0 && squeeze(lines[lo]).rfind("[[", 0) != 0 && squeeze(lines[lo]).rfind("[", 0) != 0) --lo;
        while (hi < lines.size() && squeeze(lines[hi]).rfind("[", 0) != 0) ++hi;
        bool done = false;
        for (std::size_t i = lo; i < hi && !done; ++i) {
            const std::string s = squeeze(lines[i]);
            if (s.rfind(key + "=[", 0) == 0) {
                const std::size_t b = lines[i].find('[');
                const bool empty = squeeze(lines[i].substr(b)) == "[]";
                lines[i].insert(b + 1, elem + (empty ? "" : ", "));
                done = true;
            }
        }
        if (!done) lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(at) + 1, key + " = [" + elem + "]");
        std::string out;
        for (const std::string& l : lines) out += l + "\n";
        write(rel, out);
    }
    md::ModuleRegistry registry() const {
        md::ModuleRegistry r;
        r.load_tree(root_);
        return r;
    }

private:
    fs::path root_;
};

inline md::ModelConfig fs_config(const std::vector<md::Flavour>& flavours = {md::Flavour::lean, md::Flavour::writing}) {
    return config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, flavours);
}

inline Outcome assemble_reg(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) {
    Outcome o;
    try {
        o.ps = md::assemble(reg, cfg);
        o.accepted = true;
    } catch (const md::AssemblyError& e) {
        o.error = e;
    } catch (const turbolbm::Error& e) {
        o.other = e.what();
    }
    return o;
}

inline const md::KernelInfo* fused_kernel(const md::ProgramSource& ps, md::Flavour f) {
    for (const md::KernelInfo& k : ps.kernels)
        if (k.role == md::KernelRole::fused && k.flavour == f) return &k;
    return nullptr;
}

inline md::ModelConfig split_config() {
    md::ModelConfig c = fs_config();
    c.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, 1};
    return c;
}

struct Built {
    sm::Schedule schedule;
    md::ProgramSource ps;
    std::string described;
};

inline Built build_schedule(const sm::ScheduleOptions& opt = {}) {
    const md::ModelConfig cfg = split_config();
    const md::ModuleRegistry& reg = real_registry();
    Built b;
    b.ps = md::assemble(reg, cfg);
    b.schedule = sm::make_schedule(sm::program_graph(reg, cfg), opt);
    sm::bind_kernels(b.schedule, b.ps);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg), cfg);
    b.described = sm::describe(b.schedule, mreg, cfg);
    return b;
}

using turbolbm::test::index_of;

}
