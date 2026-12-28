#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "backend/probe.hpp"
#include "property/val_rig.hpp"

namespace m114 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_l2::Lat;
using turbolbm_l2::Op;
using turbolbm_l2::PropRow;
using turbolbm_l2::Store;

inline const md::ModuleRegistry& registry() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() {
            reg.load_tree(turbolbm_m08::modules_root());
            reg.load_tree(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "l2" / "momentum_drift" / "modules");
        }
    };
    static Holder h;
    return h.reg;
}
inline sm::BuiltModel build(const md::ModelConfig& cfg) { return sm::build_model(be::test_device(), registry(), cfg); }
inline std::unique_ptr<sm::Driver> driver_prototype(sm::BuiltModel& built, const sm::DriverOptions& opt = {}) { return turbolbm_l2::make_driver(built, opt); }
inline std::unique_ptr<sm::Driver> driver_computed(sm::BuiltModel& built, const sm::DriverOptions& opt = {}) {
    sm::Schedule s = sm::make_schedule(sm::program_graph(registry(), built.config), sm::ScheduleOptions{});
    sm::bind_kernels(s, built.source);
    return std::make_unique<sm::Driver>(be::test_device(), built, std::move(s), opt);
}
inline md::ModelConfig with_collision(md::ModelConfig cfg, const std::string& module_name) {
    for (std::string& m : cfg.modules)
        if (m.rfind("collision.", 0) == 0) m = module_name;
    return cfg;
}

inline std::string device_slug() {
    std::string s;
    for (const char c : be::test_device().info().name) {
        if (std::isalnum(static_cast<unsigned char>(c))) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (!s.empty() && s.back() != '_') s += '_';
    }
    while (!s.empty() && s.back() == '_') s.pop_back();
    return s;
}
inline std::filesystem::path out_dir() {
    const std::filesystem::path d = turbolbm_m08::output_dir("m114c") / device_slug();
    std::filesystem::create_directories(d);
    return d;
}
inline void announce_device() {
    const be::DeviceInfo& i = be::test_device().info();
    MESSAGE("[m114] device " << i.name << " | driver " << i.driver << " | platform " << i.platform << " | is_cpu " << i.is_cpu << " | correctly rounded divide and sqrt (cr_div_sqrt) " << std::string(i.cr_div_sqrt ? "yes" : "NO"));
}

inline bool device_has_fp64() {
    static const bool has = [] {
        try {
            const std::string source = std::string(be::portability_prologue()) + "KERNEL void fp64_probe(GLOBAL double* out) { out[0] = 1.0; }\n";
            const std::vector<be::KernelSignature> sigs{{"fp64_probe", {{"out", turbolbm::ArgType::buffer}}}};
            auto program = be::test_device().build(source, sigs, be::BuildOptions{});
            return program != nullptr;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return has;
}
inline bool try_build(const std::string& what, const md::ModelConfig& cfg, std::optional<sm::BuiltModel>& out) {
    try {
        out.emplace(build(cfg));
        return true;
    } catch (const std::exception& e) {
        const std::string text = e.what();
        if (device_has_fp64()) {
            FAIL_CHECK("[m114 " << what << "] the test-only module copy did not build although the device accepts `double`: " << text);
            return false;
        }
        WARN_MESSAGE(false, "[m114 " << what << "] SKIPPED: this device has no 64-bit floats, the test-only module copy did not build (" << text << "); the port stands, run 2b carries the evidence");
        return false;
    }
}

inline std::string g17(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}
inline bool same_as(double v, const std::string& table) {
    if (!std::isfinite(v)) return false;
    return std::strtod(table.c_str(), nullptr) == v;
}
inline std::string to_decimal(const turbolbm::Fixed128& v) {
    const bool neg = v.hi() < 0;
    const turbolbm::Fixed128 m = neg ? -v : v;
    std::uint32_t limb[4] = {static_cast<std::uint32_t>(m.lo() & 0xffffffffu), static_cast<std::uint32_t>(m.lo() >> 32), static_cast<std::uint32_t>(static_cast<std::uint64_t>(m.hi()) & 0xffffffffu),
                             static_cast<std::uint32_t>(static_cast<std::uint64_t>(m.hi()) >> 32)};
    std::vector<std::uint32_t> chunks;
    const auto zero = [&] { return limb[0] == 0 && limb[1] == 0 && limb[2] == 0 && limb[3] == 0; };
    while (!zero()) {
        std::uint64_t rem = 0;
        for (int i = 3; i >= 0; --i) {
            const std::uint64_t cur = (rem << 32) | limb[i];
            limb[i] = static_cast<std::uint32_t>(cur / 1000000000u);
            rem = cur % 1000000000u;
        }
        chunks.push_back(static_cast<std::uint32_t>(rem));
    }
    if (chunks.empty()) return "0";
    std::string s = neg ? "-" : "";
    char buf[16];
    std::snprintf(buf, sizeof buf, "%u", chunks.back());
    s += buf;
    for (std::size_t i = chunks.size() - 1; i-- > 0;) {
        std::snprintf(buf, sizeof buf, "%09u", chunks[i]);
        s += buf;
    }
    return s;
}

struct ExpectedRow {
    std::uint64_t t = 0;
    std::string value;
};
class Expected {
public:
    static const Expected& get() {
        static const Expected e;
        return e;
    }
    const std::vector<ExpectedRow>& rows(const std::string& test, const std::string& cas, const std::string& quantity) const {
        static const std::vector<ExpectedRow> none;
        const auto it = map_.find(test + "|" + cas + "|" + quantity);
        return it == map_.end() ? none : it->second;
    }
    const std::string* at(const std::string& test, const std::string& cas, const std::string& quantity, std::uint64_t t) const {
        for (const ExpectedRow& r : rows(test, cas, quantity))
            if (r.t == t) return &r.value;
        return nullptr;
    }

private:
    Expected() {
        const std::filesystem::path p = std::filesystem::path(TURBOLBM_SOURCE_DIR) / "bench" / "reports" / "M1-14" / "S10_bias" / "c2_expected.csv";
        std::ifstream in(p);
        if (!in) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "m114: cannot open " + p.string());
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::vector<std::string> f;
            std::stringstream ss(line);
            std::string x;
            while (std::getline(ss, x, ',')) f.push_back(x);
            if (f.size() != 5) continue;
            map_[f[0] + "|" + f[1] + "|" + f[3]].push_back({static_cast<std::uint64_t>(std::stoull(f[2])), f[4]});
        }
    }
    std::map<std::string, std::vector<ExpectedRow>> map_;
};

class CaseCsv {
public:
    void row(const std::string& cas, std::uint64_t t, const std::string& quantity, const std::string& measured, const std::string& expected, const std::string& verdict) {
        lines_.push_back(cas + "," + std::to_string(t) + "," + quantity + "," + measured + "," + expected + "," + verdict);
    }
    void write(const std::string& file_stem) const {
        std::ofstream out(out_dir() / (file_stem + ".csv"));
        out << "case,t,quantity,measured,expected,verdict\n";
        for (const std::string& l : lines_) out << l << "\n";
    }

private:
    std::vector<std::string> lines_;
};

struct Series {
    std::vector<std::uint64_t> t;
    std::vector<double> value;
    double m0 = 0.0;
    double p0 = 0.0;
    std::size_t sums = 0;
    double at(std::uint64_t tt) const {
        for (std::size_t i = 0; i < t.size(); ++i)
            if (t[i] == tt) return value[i];
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "m114: series has no sample at t = " + std::to_string(tt));
    }
    double slope(std::uint64_t a, std::uint64_t b) const { return (at(b) - at(a)) / static_cast<double>(b - a); }
};

inline Series momentum_series(sm::BuiltModel& built, const PropRow& r, int seed, std::uint64_t dt, std::uint64_t t_end, const std::function<void(sm::Driver&)>& pre = {}) {
    const turbolbm::Lattice& lat = turbolbm_l2::lattice_of(r.lat);
    const turbolbm_geom::Box box = turbolbm_l2::box_of(r.lat);
    const turbolbm_l2::Setup su = turbolbm_l2::momentum_setup(lat, box, seed);
    auto drv = driver_prototype(built);
    turbolbm_m09b::load_state(*drv, built, turbolbm_l2::make_state(built, su.wall, su.rho, su.u));
    if (pre) pre(*drv);
    drv->setup();
    const sm::IncomingSums s0 = drv->sum_incoming("f");
    REQUIRE(s0.cells == su.fluid);
    Series out;
    out.sums = 1;
    out.m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
    double p2 = 0.0;
    for (int a = 0; a < lat.dim; ++a) {
        const double p = s0.momentum_raw[static_cast<std::size_t>(a)].to_double(62);
        p2 += p * p;
    }
    out.p0 = std::sqrt(p2);
    out.t.push_back(0);
    out.value.push_back(0.0);
    for (std::uint64_t t = dt; t <= t_end; t += dt) {
        drv->run(t - drv->step(), "lean");
        REQUIRE(drv->step() == t);
        const sm::IncomingSums st = drv->sum_incoming("f");
        ++out.sums;
        double norm2 = 0.0;
        for (int a = 0; a < lat.dim; ++a) {
            const double d = turbolbm_l2::minus(st.momentum_raw[static_cast<std::size_t>(a)], s0.momentum_raw[static_cast<std::size_t>(a)]);
            norm2 += d * d;
        }
        out.t.push_back(t);
        out.value.push_back(std::sqrt(norm2) / (out.m0 * 0.05));
    }
    return out;
}

inline Series mass_series(sm::BuiltModel& built, const PropRow& r, int seed, std::uint64_t dt, std::uint64_t t_end) {
    const turbolbm::Lattice& lat = turbolbm_l2::lattice_of(r.lat);
    const turbolbm_geom::Box box = turbolbm_l2::box_of(r.lat);
    const turbolbm_l2::Setup su = turbolbm_l2::mass_setup(lat, box, seed);
    auto drv = driver_prototype(built);
    turbolbm_m09b::load_state(*drv, built, turbolbm_l2::make_state(built, su.wall, su.rho, su.u));
    drv->setup();
    const sm::IncomingSums s0 = drv->sum_incoming("f");
    REQUIRE(s0.cells == su.fluid);
    Series out;
    out.sums = 1;
    out.m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
    out.t.push_back(0);
    out.value.push_back(0.0);
    for (std::uint64_t t = dt; t <= t_end; t += dt) {
        drv->run(t - drv->step(), "lean");
        const sm::IncomingSums st = drv->sum_incoming("f");
        ++out.sums;
        out.t.push_back(t);
        out.value.push_back(turbolbm_l2::minus(st.mass_raw, s0.mass_raw) / out.m0);
    }
    return out;
}

inline double float_omega() { return static_cast<double>(static_cast<float>(turbolbm_l2::kOmega)); }
inline double float_omega_minus(double lambda) {
    volatile float om = static_cast<float>(turbolbm_l2::kOmega), lam = static_cast<float>(lambda);
    volatile float inv = 1.0f / om;
    volatile float t1 = inv - 0.5f;
    volatile float t2 = lam / t1;
    volatile float t3 = t2 + 0.5f;
    volatile float r = 1.0f / t3;
    return static_cast<double>(r);
}
inline double closed_form_slope(double rate, const Series& s) { return rate * std::ldexp(1.0, -27) * s.p0 / (0.05 * s.m0); }

inline int compare_bit_identical(CaseCsv& csv, const Series& s, const std::string& test, const std::string& cas, const std::string& quantity) {
    const Expected& ex = Expected::get();
    REQUIRE_MESSAGE(!ex.rows(test, cas, quantity).empty(), "c2_expected has no rows for " << test << " / " << cas << " / " << quantity);
    int bad = 0;
    for (std::size_t i = 0; i < s.t.size(); ++i) {
        const std::string* e = ex.at(test, cas, quantity, s.t[i]);
        REQUIRE_MESSAGE(e != nullptr, "c2_expected has no row at t = " << s.t[i] << " for " << cas);
        const bool ok = same_as(s.value[i], *e);
        if (!ok) ++bad;
        csv.row(cas, s.t[i], quantity, g17(s.value[i]), *e, ok ? "identical" : "DIFFERENT");
        INFO(cas << " " << quantity << " at t = " << s.t[i] << ": measured " << g17(s.value[i]) << ", expected " << *e);
        CHECK(ok);
    }
    return bad;
}

inline double table_slope(const std::string& test, const std::string& cas, const std::string& quantity, std::uint64_t a, std::uint64_t b) {
    const Expected& ex = Expected::get();
    const std::string* ya = ex.at(test, cas, quantity, a);
    const std::string* yb = ex.at(test, cas, quantity, b);
    REQUIRE_MESSAGE((ya != nullptr && yb != nullptr), "c2_expected has no samples at " << a << " and " << b << " for " << cas);
    return (std::strtod(yb->c_str(), nullptr) - std::strtod(ya->c_str(), nullptr)) / static_cast<double>(b - a);
}

}
