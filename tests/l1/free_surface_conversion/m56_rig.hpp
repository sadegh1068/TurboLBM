#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/exact_sum.hpp"
#include "sim_core/m12b_rig.hpp"
#include "m55_rig.hpp"
#include "scatter_reference.hpp"

namespace turbolbm_m56 {

namespace sm = turbolbm::sim;
namespace md = turbolbm::model;
namespace be = turbolbm::backend;
using turbolbm_m55::Words;
using turbolbm_m55::run_pass;
using turbolbm_m54::Single;

struct MassSums {
    std::uint64_t n_f = 0, n_i = 0, n_g = 0, n_inv5 = 0;
    int s = 40;
    turbolbm::Fixed128 raw;
    double mass = 0.0, fluid_mass = 0.0;
};

template <class Dr>
MassSums mass_total_impl(Dr& d) {
    MassSums r;
    if constexpr (requires { d.fs_mass_total(); }) {
        const auto x = d.fs_mass_total();
        if constexpr (requires { x.n_f; x.n_i; x.n_g; x.s; x.mass_raw; x.mass; x.fluid_mass; }) {
            r.n_f = x.n_f;
            r.n_i = x.n_i;
            r.n_g = x.n_g;
            r.s = x.s;
            r.raw = x.mass_raw;
            r.mass = x.mass;
            r.fluid_mass = x.fluid_mass;
            if constexpr (requires { x.n_inv5; }) r.n_inv5 = x.n_inv5;
            else FAIL("FsMassSums has no member n_inv5 (FS-52: the count of interface cells next to prescribed-equilibrium cells with fill level 0)");
        } else {
            FAIL("FsMassSums lacks one of n_f, n_i, n_g, s, mass_raw, mass, fluid_mass");
        }
    } else {
        FAIL("Driver::fs_mass_total() does not exist: the exact mass total of (FS-34, FS-56)");
    }
    return r;
}
inline MassSums mass_total(sm::Driver& d) { return mass_total_impl(d); }

template <class Dr>
void run_in_order_impl(Dr& d, std::string_view pass, std::span<const std::uint32_t> cells) {
    if constexpr (requires { d.run_pass_in_order_for_test(pass, cells); }) d.run_pass_in_order_for_test(pass, cells);
    else FAIL("Driver::run_pass_in_order_for_test(std::string_view, std::span<const std::uint32_t>) does not exist: the test-only random-order launcher of (VAL-22)");
}
inline void run_in_order(sm::Driver& d, std::string_view pass, std::span<const std::uint32_t> cells) { run_in_order_impl(d, pass, cells); }

struct Snapshot {
    std::vector<std::byte> words;
    std::vector<float> mass, phi, mex, rho, u;
};

inline Snapshot snapshot(sm::Driver& d) {
    Snapshot s;
    s.words = d.read_field("celltype");
    s.mass = turbolbm_m54::f32_of_bytes(d.read_field("mass"));
    s.phi = turbolbm_m54::f32_of_bytes(d.read_field("fill_level"));
    s.mex = turbolbm_m54::f32_of_bytes(d.read_field("excess_mass"));
    s.rho = turbolbm_m54::f32_of_bytes(d.read_field("rho"));
    s.u = turbolbm_m54::f32_of_bytes(d.read_field("u"));
    return s;
}

inline void restore(sm::Driver& d, const Snapshot& s) {
    d.write_field("celltype", s.words);
    d.write_field("mass", turbolbm_m54::bytes_of_f32(s.mass));
    d.write_field("fill_level", turbolbm_m54::bytes_of_f32(s.phi));
    d.write_field("excess_mass", turbolbm_m54::bytes_of_f32(s.mex));
    d.write_field("rho", turbolbm_m54::bytes_of_f32(s.rho));
    d.write_field("u", turbolbm_m54::bytes_of_f32(s.u));
}

inline bool same_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0; }
inline bool same_floats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i])) return false;
    return true;
}
inline bool same_snapshot(const Snapshot& a, const Snapshot& b) { return same_bytes(a.words, b.words) && same_floats(a.mass, b.mass) && same_floats(a.phi, b.phi) && same_floats(a.mex, b.mex) && same_floats(a.rho, b.rho) && same_floats(a.u, b.u); }

inline std::uint32_t group_value(const Words& W, const std::vector<std::byte>& words, std::size_t n, const char* g) { return W.value(words, n, g); }

inline void put_group(const Words& W, std::vector<std::byte>& words, std::size_t n, const char* g, std::uint8_t idx) {
    static const char* const phase_names[4] = {"none", "F", "I", "G"};
    static const char* const mark_names[4] = {"none", "up", "down", "new"};
    W.put(words, n, g, std::string(g) == "phase" ? phase_names[idx] : mark_names[idx]);
}

struct TreeRigRef {
    sm::Driver* drv;
    const md::ModelRegistry* reg;
    std::function<void(const turbolbm_m54::Case&)> load;
};

class DevBox {
public:
    DevBox(int L, double sigma = 0.0, bool equilibrium = false, double eps = 0.0) : L_(L) {
        turbolbm_m55::Par p;
        p.sigma = sigma;
        p.equilibrium = equilibrium;
        p.eps = eps;
        Single* single = &turbolbm_m55::rig({static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L), static_cast<std::uint32_t>(L)}, p);
        drv_ = &single->drv;
        reg_ = &single->built.registry;
        load_ = [single](const turbolbm_m54::Case& c) { single->load(c); };
    }
    DevBox(int L, TreeRigRef tree) : L_(L), drv_(tree.drv), reg_(tree.reg), load_(tree.load) {}
    sm::Driver& drv() { return *drv_; }
    Words words() const { return Words(*reg_); }

    void start(const Box& b) {
        turbolbm_m54::Case c;
        c.dims = {static_cast<std::uint32_t>(L_), static_cast<std::uint32_t>(L_), static_cast<std::uint32_t>(L_)};
        const std::size_t N = b.N;
        c.kind.assign(N, turbolbm::test::m54::FsKind::managed);
        c.phi_in.assign(N, 0.0f);
        c.rho.assign(N, 1.0f);
        c.u.assign(3 * N, 0.0f);
        for (std::size_t n = 0; n < N; ++n) c.phi_in[n] = b.flag[n] == Fl::F ? 1.0f : (b.flag[n] == Fl::I ? 0.5f : 0.0f);
        load_(c);
        drv_->setup();
        const Words W = words();
        const std::vector<std::byte> w = drv_->read_field("celltype");
        std::size_t bad = 0;
        for (std::size_t n = 0; n < N; ++n) bad += (W.value(w, n, "phase") != phase_of(b.flag[n]) || W.value(w, n, "mark") != 0u) ? 1u : 0u;
        REQUIRE_MESSAGE(bad == 0, bad << " cells have another phase after setup() than the reference box (rig precondition)");
    }

    void write(const Box& b) {
        const Words W = words();
        std::vector<std::byte> w = drv_->read_field("celltype");
        for (std::size_t n = 0; n < b.N; ++n) {
            put_group(W, w, n, "phase", phase_of(b.flag[n]));
            put_group(W, w, n, "mark", mark_of(b.flag[n]));
        }
        drv_->write_field("celltype", w);
        drv_->write_field("mass", turbolbm_m54::bytes_of_f32(b.m));
        drv_->write_field("fill_level", turbolbm_m54::bytes_of_f32(b.phi));
        drv_->write_field("excess_mass", turbolbm_m54::bytes_of_f32(b.mex));
        drv_->write_field("rho", turbolbm_m54::bytes_of_f32(b.rho));
        drv_->write_field("u", turbolbm_m54::bytes_of_f32(b.u));
    }

    struct Diff {
        std::size_t flags = 0, mass = 0, phi = 0, mex = 0, rho = 0, u = 0, signed_zero = 0;
        std::size_t total() const { return flags + mass + phi + mex + rho + u; }
    };
    Diff diff(const Snapshot& s, const Box& b, bool compare_rho_u = true) const {
        const Words W = words();
        Diff d;
        const auto cmp = [&](const std::vector<float>& dev, const std::vector<float>& ref, std::size_t& count, std::size_t per) {
            for (std::size_t i = 0; i < dev.size(); ++i) {
                if (std::memcmp(&dev[i], &ref[i], 4) == 0) continue;
                if (dev[i] == ref[i]) {
                    ++d.signed_zero;
                    continue;
                }
                (void)per;
                ++count;
            }
        };
        for (std::size_t n = 0; n < b.N; ++n) {
            const std::uint32_t ph = W.value(s.words, n, "phase"), mk = W.value(s.words, n, "mark");
            d.flags += (ph != phase_of(b.flag[n]) || mk != mark_of(b.flag[n])) ? 1u : 0u;
        }
        cmp(s.mass, b.m, d.mass, 1);
        cmp(s.phi, b.phi, d.phi, 1);
        cmp(s.mex, b.mex, d.mex, 1);
        if (compare_rho_u) {
            cmp(s.rho, b.rho, d.rho, 1);
            cmp(s.u, b.u, d.u, 3);
        }
        return d;
    }

    std::vector<Fl> flags(const Snapshot& s) const {
        const Words W = words();
        std::vector<Fl> f(s.words.size() / md::elem_bytes(reg_->celltypes.elem()));
        for (std::size_t n = 0; n < f.size(); ++n) f[n] = fl_of(static_cast<std::uint8_t>(W.value(s.words, n, "phase")), static_cast<std::uint8_t>(W.value(s.words, n, "mark")));
        return f;
    }

private:
    int L_;
    sm::Driver* drv_ = nullptr;
    const md::ModelRegistry* reg_ = nullptr;
    std::function<void(const turbolbm_m54::Case&)> load_;
};

inline std::vector<std::uint32_t> permutation(std::size_t n, std::uint64_t seed) {
    std::vector<std::uint32_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint32_t>(i);
    Rng r(seed);
    for (std::size_t i = n; i > 1; --i) std::swap(v[i - 1], v[r.below(i)]);
    return v;
}

struct Census {
    std::uint64_t f = 0, i = 0, g = 0, none = 0;
};

inline std::vector<std::uint8_t> recount(const Box& topo, const std::vector<std::uint8_t>& phase, bool only_fluid_receivers = false) {
    std::vector<std::uint8_t> c(topo.N, 0);
    for (std::size_t n = 0; n < topo.N; ++n) {
        if (phase[n] == PH_NONE) continue;
        std::uint8_t k = 0;
        for (std::size_t q = 0; q < 18; ++q) {
            const std::uint8_t p = phase[topo.nb[n][q]];
            if (p == PH_F || (!only_fluid_receivers && p == PH_I)) ++k;
        }
        c[n] = k;
    }
    return c;
}

inline turbolbm::Fixed128 mass_total_host(const Snapshot& s, const std::vector<std::uint8_t>& c, int scale, bool with_excess = true) {
    turbolbm::Fixed128 sum;
    for (std::size_t n = 0; n < s.mass.size(); ++n) {
        const std::optional<std::int64_t> m = turbolbm::to_fixed(static_cast<double>(s.mass[n]), scale);
        const std::optional<std::int64_t> e = turbolbm::to_fixed(static_cast<double>(s.mex[n]), scale);
        REQUIRE_MESSAGE((m.has_value() && e.has_value()), "a value of m or m_ex is not finite or exceeds the bound at cell " << n);
        sum.add(*m);
        if (with_excess)
            for (std::uint8_t k = 0; k < c[n]; ++k) sum.add(*e);
    }
    return sum;
}

inline turbolbm::Fixed128 total_in_step(const Snapshot& s, const std::vector<std::uint8_t>& phase, int scale) {
    turbolbm::Fixed128 sum;
    for (std::size_t n = 0; n < s.mass.size(); ++n) {
        const std::optional<std::int64_t> m = turbolbm::to_fixed(static_cast<double>(s.mass[n]), scale);
        REQUIRE(m.has_value());
        sum.add(*m);
        if (phase[n] == PH_F) {
            const std::optional<std::int64_t> r = turbolbm::to_fixed(static_cast<double>(s.rho[n]), scale);
            REQUIRE(r.has_value());
            sum.add(*r);
        }
    }
    return sum;
}

inline std::vector<std::uint8_t> phase_codes(const Words& W, const std::vector<std::byte>& words) {
    const std::size_t n = words.size() / W.w;
    std::vector<std::uint8_t> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint8_t>(W.value(words, i, "phase"));
    return p;
}

inline turbolbm::Fixed128 fluid_mass_host(const Snapshot& s, const std::vector<std::uint8_t>& phase, int scale) {
    turbolbm::Fixed128 sum;
    for (std::size_t n = 0; n < s.mass.size(); ++n) {
        if (phase[n] != PH_F && phase[n] != PH_I) continue;
        volatile float prod = s.phi[n] * s.rho[n];
        const std::optional<std::int64_t> v = turbolbm::to_fixed(static_cast<double>(static_cast<float>(prod)), scale);
        REQUIRE(v.has_value());
        sum.add(*v);
    }
    return sum;
}

inline std::string squeeze_blanks(std::string x) {
    x.erase(std::remove_if(x.begin(), x.end(), [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r'; }), x.end());
    return x;
}

class TreeCopy {
public:
    TreeCopy() {
        std::random_device rd;
        root_ = std::filesystem::temp_directory_path() / ("turbolbm-m56-l1-tree-" + std::to_string(rd()) + std::to_string(rd()));
        std::filesystem::create_directories(root_);
        std::filesystem::copy(turbolbm_m08::modules_root(), root_, std::filesystem::copy_options::recursive);
    }
    ~TreeCopy() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }
    TreeCopy(const TreeCopy&) = delete;
    TreeCopy& operator=(const TreeCopy&) = delete;
    std::string read(const std::string& rel) const {
        std::ifstream in(root_ / rel, std::ios::binary);
        REQUIRE_MESSAGE(in.good(), "cannot open " << (root_ / rel).string());
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    void write(const std::string& rel, const std::string& text) const { std::ofstream(root_ / rel, std::ios::binary) << text; }
    void append(const std::string& rel, const std::string& text) const {
        std::string t = read(rel);
        if (!t.empty() && t.back() != '\n') t += '\n';
        write(rel, t + text);
    }
    void replace_once(const std::string& rel, const std::string& from, const std::string& to) const {
        std::string t = read(rel);
        const std::size_t at = t.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, rel << " does not contain the text to replace: " << from);
        t.replace(at, from.size(), to);
        write(rel, t);
    }
    void array_add(const std::string& rel, const std::string& name, const std::string& key, const std::string& elem) const {
        std::string t = read(rel);
        const std::string want = "name=\"" + name + "\"";
        std::size_t pos = 0, at = std::string::npos;
        while ((pos = t.find("name", pos)) != std::string::npos) {
            const std::size_t eol = t.find('\n', pos);
            if ((pos == 0 || t[pos - 1] == '\n') && squeeze_blanks(t.substr(pos, eol - pos)) == want) {
                at = pos;
                break;
            }
            pos += 4;
        }
        REQUIRE_MESSAGE(at != std::string::npos, "manifest " << rel << " has no line " << want);
        const std::size_t table_end = t.find("\n[", at);
        const std::size_t k = t.find(key, at);
        REQUIRE_MESSAGE((k != std::string::npos && k < table_end), "the table of " << name << " has no key " << key);
        const std::size_t close = t.find(']', k);
        t.insert(close, ", " + elem);
        write(rel, t);
    }
    void key_remove(const std::string& rel, const std::string& name, const std::string& key) const {
        std::vector<std::string> lines;
        const std::string t = read(rel);
        std::size_t b = 0;
        while (b <= t.size()) {
            const std::size_t e = t.find('\n', b);
            lines.push_back(t.substr(b, e == std::string::npos ? std::string::npos : e - b));
            if (e == std::string::npos) break;
            b = e + 1;
        }
        std::size_t at = lines.size();
        for (std::size_t i = 0; i < lines.size(); ++i)
            if (squeeze_blanks(lines[i]) == "name=\"" + name + "\"") {
                at = i;
                break;
            }
        REQUIRE_MESSAGE(at < lines.size(), "manifest " << rel << " has no line name = \"" << name << "\"");
        std::size_t hit = lines.size();
        for (std::size_t i = at + 1; i < lines.size() && squeeze_blanks(lines[i]).rfind("[", 0) != 0; ++i)
            if (squeeze_blanks(lines[i]).rfind(key, 0) == 0) hit = i;
        REQUIRE_MESSAGE(hit < lines.size(), "the table of " << name << " has no key " << key);
        std::string out;
        for (std::size_t i = 0; i < lines.size(); ++i)
            if (i != hit) out += lines[i] + "\n";
        write(rel, out);
    }
    md::ModuleRegistry registry() const {
        md::ModuleRegistry r;
        r.load_tree(root_);
        return r;
    }

private:
    std::filesystem::path root_;
};

struct TreeRig {
    md::ModuleRegistry reg;
    sm::BuiltModel built;
    sm::Driver drv;
    TreeRig(md::ModuleRegistry r, const md::ModelConfig& cfg)
        : reg(std::move(r)), built(sm::build_model(be::test_device(), reg, cfg)), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built)) {}
    TreeRigRef ref() { return {&drv, &built.registry, [this](const turbolbm_m54::Case& c) { load(c); }}; }
    void load(const turbolbm_m54::Case& c) {
        drv.write_field("celltype", turbolbm_m54::kind_words(built.registry, c.kind));
        drv.write_field("rho", turbolbm_m54::bytes_of_f32(c.rho));
        drv.write_field("u", turbolbm_m54::bytes_of_f32(c.u));
        drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(c.phi_in));
    }
};

inline void make_counting_p4(const TreeCopy& t) {
    t.append("free_surface/module.toml", "\n[[field]]\nname        = \"p4_count\"\nelement     = \"f32\"\nkind        = \"scalar\"\nmirror      = \"mirrored\"\nhalo        = \"none\"\npersistence = \"scratch\"\n");
    t.array_add("free_surface/module.toml", "p4", "writes", "\"p4_count\"");
    REQUIRE_MESSAGE(t.read("free_surface/fs_p4.clh").find("recv") != std::string::npos, "fs_p4.clh has no local `recv` (the receiver count of step 4): the counting copy cannot be made");
    t.append("free_surface/fs_p4.clh", "FIELD_WRITE(p4_count, n, (float)recv);");
}

inline std::filesystem::path results_dir() { return turbolbm_m08::output_dir("m5_6"); }

}
