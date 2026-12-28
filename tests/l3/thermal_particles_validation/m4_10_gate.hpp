#pragma once

#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "modules_core/m08_output.hpp"

namespace turbolbm_g4 {

namespace fs = std::filesystem;

struct RowSpec {
    const char* section;
    const char* key;
    const char* kind;
    double reference;
    double until_freeze;
    const char* what;
};

constexpr double kUlp24 = 5.9604644775390625e-8;

inline const std::vector<RowSpec>& rows() {
    static const std::vector<RowSpec> r = {
        {"thermal", "T1a_d3q7_tau0p6", "round-off", 1.57e-4, 1.57e-3, "T1 (a) D3Q7 tau_T 0.6, rel L2 of T"},
        {"thermal", "T1a_d3q7_tau1p0", "round-off", 3.25e-5, 3.25e-4, "T1 (a) D3Q7 tau_T 1.0, rel L2 of T"},
        {"thermal", "T1a_d3q7_tau1p5", "round-off", 1.02e-5, 1.02e-4, "T1 (a) D3Q7 tau_T 1.5, rel L2 of T"},
        {"thermal", "T1a_d2q5_tau0p6", "round-off", 1.02e-4, 1.02e-3, "T1 (a) D2Q5 tau_T 0.6, rel L2 of T"},
        {"thermal", "T1a_d2q5_tau1p0", "round-off", 2.33e-5, 2.33e-4, "T1 (a) D2Q5 tau_T 1.0, rel L2 of T"},
        {"thermal", "T1a_d2q5_tau1p5", "round-off", 7.33e-6, 7.33e-5, "T1 (a) D2Q5 tau_T 1.5, rel L2 of T"},
        {"thermal", "T1b", "round-off", kUlp24, 6.0e-7, "T1 (b) max |T - T_w| / T_w"},
        {"thermal", "T2", "disc.", 0.0097, 0.0144, "T2 |Ra_c - 1708| / 1708 (turbolbm_rayleigh_benard_l3)"},
        {"thermal", "T3_d3q7_v", "round-off", 5.2e-8, 5.2e-7, "T3 D3Q7 |v/U - 1|, maximum over four runs"},
        {"thermal", "T3_d3q7_dx", "round-off", 5.0e-7, 5.0e-6, "T3 D3Q7 D_x, maximum over four runs"},
        {"thermal", "T3_d3q7_dy", "round-off", 4.0e-7, 4.0e-6, "T3 D3Q7 D_y, maximum over four runs"},
        {"thermal", "T3_d2q5_v", "round-off", 2.5e-8, 2.5e-7, "T3 D2Q5 |v/U - 1|, maximum over four runs"},
        {"thermal", "T3_d2q5_dx", "round-off", 6.1e-7, 6.1e-6, "T3 D2Q5 D_x, maximum over four runs"},
        {"thermal", "T3_d2q5_dy", "round-off", 2.3e-7, 2.3e-6, "T3 D2Q5 D_y, maximum over four runs"},
        {"thermal", "T4a", "disc.", 2.30e-4, 3.45e-4, "T4 (a) front shape, L = 400, t = 2400"},
        {"thermal", "T4b1600", "disc.", 3.06e-2, 4.59e-2, "T4 (b) outlet influence at t = 1600"},
        {"thermal", "T4b3200", "disc.", 7.87e-5, 1.18e-4, "T4 (b) outlet influence at t = 3200"},
        {"thermal", "T4c", "round-off", 1.18e-4, 1.18e-3, "T4 (c) steady state, L = 64, t = 20000"},
        {"thermal", "T5abc", "round-off", kUlp24, 6.0e-7, "T5 (a), (b), (c) max |T - T_w| / T_w, maximum over the cases"},
        {"thermal", "T5d_slab", "disc.", 1.29e-3, 1.94e-3, "T5 (d) D2Q5 slab drift"},
        {"thermal", "T5d_block", "disc.", 3.31e-4, 4.97e-4, "T5 (d) D2Q5 block drift"},
        {"thermal", "T5d_cube", "disc.", 9.0e-4, 1.35e-3, "T5 (d) D3Q7 cube drift"},
        {"particles", "P1", "identity", 0.0, 0.0, "P1 differing bits over the four runs and 8 kernel-integrator rows"},
        {"particles", "P2b", "relative", 0.0, 1.0e-6, "P2 (b) |F_lost - F_exp| / |F_p|, maximum over the kernels"},
        {"particles", "P3_euler_phi2", "disc.", 9.92e-2, 1.49e-1, "P3 Euler phi2 end-to-start distance"},
        {"particles", "P3_euler_phi3", "disc.", 9.92e-2, 1.49e-1, "P3 Euler phi3 end-to-start distance"},
        {"particles", "P3_euler_phi4", "disc.", 9.92e-2, 1.49e-1, "P3 Euler phi4 end-to-start distance"},
        {"particles", "P3_euler_phi4p", "disc.", 9.91e-2, 1.49e-1, "P3 Euler phi4' end-to-start distance"},
        {"particles", "P3_ab_phi2", "disc.", 2.63e-4, 3.95e-4, "P3 Adams-Bashforth phi2 end-to-start distance"},
        {"particles", "P3_ab_phi3", "disc.", 2.62e-4, 3.93e-4, "P3 Adams-Bashforth phi3 end-to-start distance"},
        {"particles", "P3_ab_phi4", "disc.", 2.61e-4, 3.92e-4, "P3 Adams-Bashforth phi4 end-to-start distance"},
        {"particles", "P3_ab_phi4p", "disc.", 3.43e-3, 5.15e-3, "P3 Adams-Bashforth phi4' end-to-start distance"},
        {"particles", "P3_interp_phi2", "round-off", 1.30e-7, 1.30e-6, "P3 linear-field interpolation phi2"},
        {"particles", "P3_interp_phi3", "round-off", 3.12e-7, 3.12e-6, "P3 linear-field interpolation phi3"},
        {"particles", "P3_interp_phi4", "round-off", 2.24e-7, 2.24e-6, "P3 linear-field interpolation phi4"},
        {"particles", "P3_interp_phi4p", "disc.", 1.76e-3, 2.64e-3, "P3 linear-field interpolation phi4'"},
        {"particles", "P4a_phi2", "round-off", 4.4e-8, 4.4e-7, "P4 (a) phi2 per-step spread total"},
        {"particles", "P4a_phi3", "round-off", 1.4e-7, 1.4e-6, "P4 (a) phi3 per-step spread total"},
        {"particles", "P4a_phi4", "round-off", 1.4e-7, 1.4e-6, "P4 (a) phi4 per-step spread total"},
        {"particles", "P4a_phi4p", "round-off", 1.6e-7, 1.6e-6, "P4 (a) phi4' per-step spread total"},
        {"particles", "P4b_phi2", "round-off", 1.56e-6, 1.56e-5, "P4 (b) phi2 momentum after 300 steps"},
        {"particles", "P4b_phi3", "round-off", 1.52e-6, 1.52e-5, "P4 (b) phi3 momentum after 300 steps"},
        {"particles", "P4b_phi4", "round-off", 1.55e-6, 1.55e-5, "P4 (b) phi4 momentum after 300 steps"},
        {"particles", "P4b_phi4p", "round-off", 1.55e-6, 1.55e-5, "P4 (b) phi4' momentum after 300 steps"},
        {"particles", "P5", "round-off", 5.4e-5, 5.4e-4, "P5 |d - 1| after 10^4 steps"},
        {"particles", "P6a", "round-off", 4.3e-6, 4.3e-5, "P6 (a) gather against direct scatter, maximum over the kernels"},
        {"particles", "P6b", "round-off", 1.3e-8, 1.3e-7, "P6 (b) total force, maximum over the kernels"},
    };
    return r;
}

inline const RowSpec& spec_of(const std::string& key) {
    for (const RowSpec& r : rows())
        if (key == r.key) return r;
    throw std::runtime_error("m4_10_gate: no row " + key);
}

inline std::string env_text(const char* name) {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv(name)) v = env;
#endif
    return v;
}

inline bool freeze_mode() { return env_text("TURBOLBM_M4_FREEZE") == "1"; }
inline const char* streaming() { return freeze_mode() ? "streaming.two_array" : "streaming.inplace"; }

inline std::string device_name() { return turbolbm::backend::test_device().info().name; }
inline bool device_is_cpu() { return turbolbm::backend::test_device().info().is_cpu; }

inline fs::path root_dir() {
    const fs::path d = turbolbm_m08::output_dir("m4_10_l3");
    fs::create_directories(d);
    return d;
}
inline fs::path case_dir(const std::string& name) {
    const fs::path d = root_dir() / name;
    fs::create_directories(d);
    return d;
}

inline std::string frozen_file() {
    const std::string e = env_text("TURBOLBM_L3_FROZEN");
    if (!e.empty()) return e;
    return (fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "l3" / "data" / "frozen.toml").string();
}
inline const toml::table& frozen_root() {
    static const toml::table t = [] {
        std::ifstream in(frozen_file(), std::ios::binary);
        if (!in) throw std::runtime_error("frozen.toml: cannot open " + frozen_file());
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return toml::parse(text);
    }();
    return t;
}

struct Entry {
    double threshold = 0.0;
    std::optional<double> measured, reference_spec;
    std::string kind, source;
};
inline Entry entry_of(const std::string& key) {
    const RowSpec& r = spec_of(key);
    const toml::table* sec = frozen_root().get_as<toml::table>(r.section);
    if (sec == nullptr) throw std::runtime_error(std::string("frozen.toml: the section [") + r.section + "] is missing");
    const toml::table* t = sec->get_as<toml::table>(key);
    if (t == nullptr) throw std::runtime_error(std::string("frozen.toml: the key [") + r.section + "." + key + "] is missing");
    const auto num = [&](const char* f) -> std::optional<double> {
        const toml::node* n = t->get(f);
        return n == nullptr ? std::nullopt : n->value<double>();
    };
    const auto str = [&](const char* f) -> std::string {
        const toml::node* n = t->get(f);
        return n == nullptr ? std::string() : n->value<std::string>().value_or(std::string());
    };
    Entry e;
    const std::optional<double> thr = num("threshold");
    if (!thr) throw std::runtime_error("frozen.toml: [" + std::string(r.section) + "." + key + "] has no threshold");
    e.threshold = *thr;
    e.measured = num("measured");
    e.reference_spec = num("reference_spec");
    e.kind = str("kind");
    e.source = str("source");
    return e;
}

inline double ceil2(double x) {
    if (!(x > 0.0)) return x;
    int e = static_cast<int>(std::floor(std::log10(x)));
    double scale = std::pow(10.0, 1 - e);
    double v = x * scale;
    if (v >= 100.0) {
        ++e;
        scale = std::pow(10.0, 1 - e);
        v = x * scale;
    }
    return std::ceil(v * (1.0 - 1e-12)) / scale;
}

inline void append_summary(const std::string& test_case, const std::string& key, const std::string& what, double measured, double threshold, double reference, const std::string& verdict, double seconds,
                           const std::string& note) {
    const fs::path p = root_dir() / "summary.csv";
    const bool fresh = !fs::exists(p);
    std::ofstream f(p, std::ios::app);
    if (fresh) f << "case,key,norm,measured,threshold,reference,verdict,device,seconds,note\n";
    f << test_case << ',' << key << ",\"" << what << "\"," << std::setprecision(10) << measured << ',' << threshold << ',' << reference << ',' << verdict << ",\"" << device_name() << "\"," << std::fixed
      << std::setprecision(1) << seconds << ",\"" << note << "\"\n";
}

inline void append_candidate(const RowSpec& r, double measured) {
    const fs::path p = case_dir("freeze") / (std::string(r.key) + ".toml");
    std::ofstream f(p, std::ios::trunc);
    const bool roundoff = std::string(r.kind) == "round-off";
    const double R = roundoff ? std::max(measured, std::string(r.key) == "T1b" || std::string(r.key) == "T5abc" ? kUlp24 : 0.0) : r.reference;
    f << "[" << r.section << "." << r.key << "]\nkind = '" << r.kind << "'\nsource = 'device'\nfactor = 1.5\nmeasured = " << std::setprecision(17) << measured << "\nreference_spec = " << r.reference
      << "\nthreshold = " << std::setprecision(6) << (R > 0.0 ? ceil2(1.5 * R) : r.until_freeze) << "\n\n";
}

struct Clock {
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    double lap() {
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - last).count();
        last = now;
        return s;
    }
};

inline bool judge(const std::string& test_case, const std::string& key, double measured, Clock& clock, const std::string& note = "") {
    const RowSpec& r = spec_of(key);
    const Entry e = entry_of(key);
    const double seconds = clock.lap();
    const bool roundoff = std::string(r.kind) == "round-off";
    std::string flag;
    if (r.reference > 0.0 && std::string(r.kind) != "identity") {
        if (measured > 2.0 * r.reference) flag = " FINDING: more than twice the reference";
        else if (measured < 0.5 * r.reference && !(std::string(key) == "T1b" || std::string(key) == "T5abc")) flag = " (below half the reference)";
    }
    const bool pass = std::isfinite(measured) && measured <= e.threshold;
    if (freeze_mode() && roundoff) {
        append_candidate(r, measured);
        MESSAGE("[" << test_case << "/" << key << "] FREEZE measured " << std::setprecision(6) << measured << " (reference " << r.reference << ", candidate threshold " << ceil2(1.5 * measured) << ")" << flag);
        append_summary(test_case, key, r.what, measured, e.threshold, r.reference, "freeze", seconds, note + flag);
        return true;
    }
    MESSAGE("[" << test_case << "/" << key << "] " << std::string(r.what) << ": measured " << std::setprecision(6) << measured << ", threshold " << e.threshold << " (" << e.source << "), reference " << r.reference << ", "
                << (pass ? "PASS" : "FAIL") << flag);
    append_summary(test_case, key, r.what, measured, e.threshold, r.reference, pass ? "pass" : "FAIL", seconds, note + flag);
    if (freeze_mode()) append_candidate(r, measured);
    CHECK(std::isfinite(measured));
    CHECK(measured <= e.threshold);
    return pass;
}

inline bool exact(const std::string& test_case, const std::string& key, const std::string& what, double measured, double expected, Clock& clock, const std::string& note = "") {
    const bool pass = measured == expected;
    append_summary(test_case, key, what, measured, expected, expected, pass ? "pass" : "FAIL", clock.lap(), note);
    MESSAGE("[" << test_case << "/" << key << "] " << what << ": measured " << measured << ", expected " << expected << (pass ? ", PASS" : ", FAIL"));
    CHECK(measured == expected);
    return pass;
}

struct Fit {
    double slope = 0.0, intercept = 0.0;
};
inline Fit fit_line(const std::vector<double>& x, const std::vector<double>& y) {
    const double n = static_cast<double>(x.size());
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    Fit f;
    f.slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    f.intercept = (sy - f.slope * sx) / n;
    return f;
}

class Csv {
public:
    explicit Csv(std::vector<std::string> columns) : columns_(std::move(columns)) {}
    void row(const std::vector<double>& v) { rows_.push_back(v); }
    void write(const fs::path& path) const {
        std::ofstream out(path);
        for (std::size_t i = 0; i < columns_.size(); ++i) out << (i ? "," : "") << columns_[i];
        out << "\n";
        out.precision(17);
        for (const auto& r : rows_) {
            for (std::size_t i = 0; i < r.size(); ++i) out << (i ? "," : "") << r[i];
            out << "\n";
        }
    }

private:
    std::vector<std::string> columns_;
    std::vector<std::vector<double>> rows_;
};

}
