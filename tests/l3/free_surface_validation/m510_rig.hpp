#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "m58_rig.hpp"
#include "model/free_surface/plic.hpp"

namespace turbolbm_m510 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace m54 = turbolbm_m54;
namespace m58 = turbolbm_m58;
namespace sfs = std::filesystem;
using turbolbm::test::m54::FsKind;
using turbolbm_m55::Dims;
using turbolbm_m55::Par;
using Vec3 = std::array<double, 3>;

inline std::string env_text(const char* name) {
    std::string v;
#ifdef _MSC_VER
    char* e = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&e, &len, name) == 0 && e != nullptr) {
        v = e;
        std::free(e);
    }
#else
    if (const char* e = std::getenv(name)) v = e;
#endif
    return v;
}
inline bool smoke() { return env_text("TURBOLBM_M510_SMOKE") == "1"; }
inline be::Device& dev() { return be::test_device(); }
inline bool on_cpu() { return dev().info().is_cpu; }
inline std::string device_name() { return dev().info().name; }
inline std::string slug() { return turbolbm_l3::device_slug(); }

inline sfs::path case_dir(const std::string& name) {
    const sfs::path d = turbolbm_m08::output_dir("m5_10") / (name + (smoke() ? "_smoke" : ""));
    sfs::create_directories(d);
    return d;
}
inline void require_gpu_unless_smoke(const std::string& what) {
    if (!smoke()) REQUIRE_MESSAGE(!on_cpu(), what << ": the judged protocol needs a GPU (device " << device_name() << " is the CPU runtime); set TURBOLBM_M510_SMOKE=1 for the smoke form");
}

inline double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline void write_csv(const sfs::path& path, const std::vector<std::string>& cols, const std::vector<std::vector<double>>& rows) {
    std::ofstream out(path);
    REQUIRE_MESSAGE(out.good(), "cannot write " << path.string());
    for (std::size_t i = 0; i < cols.size(); ++i) out << (i ? "," : "") << cols[i];
    out << "\n";
    out << std::setprecision(17);
    for (const auto& r : rows) {
        for (std::size_t i = 0; i < r.size(); ++i) out << (i ? "," : "") << r[i];
        out << "\n";
    }
}
inline void write_text(const sfs::path& path, const std::string& text) {
    std::ofstream out(path);
    REQUIRE_MESSAGE(out.good(), "cannot write " << path.string());
    out << text;
}

struct Result {
    std::string case_name, requirement, size, steps, value_name;
    double measured = 0.0;
    std::string threshold_text, verdict;
    double seconds = 0.0;
    std::string note;
};
inline void record(const Result& r) {
    const sfs::path p = turbolbm_m08::output_dir("m5_10") / ("results_" + slug() + (smoke() ? "_smoke" : "") + ".csv");
    const bool fresh = !sfs::exists(p);
    std::ofstream out(p, std::ios::app);
    out << std::setprecision(10);
    if (fresh) out << "case,requirement,size,steps,value,measured,threshold,verdict,device,seconds,note\n";
    const auto q = [](const std::string& s) {
        std::string t = "\"";
        for (const char c : s) t += (c == '"') ? std::string("\"\"") : std::string(1, c);
        return t + "\"";
    };
    out << q(r.case_name) << "," << q(r.requirement) << "," << q(r.size) << "," << q(r.steps) << "," << q(r.value_name) << "," << r.measured << "," << q(r.threshold_text) << "," << q(r.verdict) << "," << q(device_name()) << ","
        << r.seconds << "," << q(r.note) << "\n";
}

inline turbolbm_l3::Frozen fs_frozen(const std::string& key) {
    const toml::table* sec = turbolbm_l3::frozen_table().get_as<toml::table>("free_surface");
    if (sec == nullptr) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "frozen.toml: the section [free_surface] is missing (key \"" + key + "\")");
    return turbolbm_l3::frozen_from(*sec, key);
}

struct Freeze {
    std::string key, kind, note;
    double factor = 1.5, reference = 0.0, measured = 0.0;
    std::optional<double> published;
    std::uint64_t steps = 0;
    bool finding() const { return measured > 2.0 * reference; }
    double threshold() const { return turbolbm_l3::ceil2(factor * std::max(reference, finding() ? reference : measured)); }
};
inline void write_freeze(const sfs::path& dir, const Freeze& f) {
    std::ostringstream o;
    o << std::setprecision(17);
    o << "[free_surface." << f.key << "]\n";
    o << "kind = '" << f.kind << "'\n";
    o << "source = '" << (f.finding() ? "spec" : "device") << "'\n";
    if (f.finding()) o << "status = 'finding: the measurement is more than twice the stated reference, not frozen'\n";
    o << "factor = " << f.factor << "\n";
    o << "reference_spec = " << f.reference << "\n";
    o << "measured = " << f.measured << "\n";
    if (f.published) o << "published = " << *f.published << "\n";
    o << "threshold = " << f.threshold() << "\n";
    o << "steps_production = " << f.steps << "\n";
    if (!f.note.empty()) o << "note = '" << f.note << "'\n";
    write_text(dir / ("freeze_" + f.key + "_" + slug() + ".toml"), o.str());
}

inline bool judge_le(const std::string& label, const std::string& key, double measured) {
    const turbolbm_l3::Frozen f = fs_frozen(key);
    if (smoke()) {
        MESSAGE(label << ": measured " << measured << " (SMOKE, not judged; frozen threshold " << f.threshold << ")");
        return true;
    }
    const bool ok = measured <= f.threshold;
    CHECK_MESSAGE(ok, label << ": measured " << measured << " exceeds the threshold " << f.threshold << " of key " << key);
    return ok;
}
inline std::string verdict_of(bool ok) { return smoke() ? "smoke (not judged)" : (ok ? "pass" : "FAIL"); }

inline float fill_plane(double s, const Vec3& n) {
    const double S = std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2]);
    if (s >= 0.5 * S) return 0.0f;
    if (s <= -0.5 * S) return 1.0f;
    return static_cast<float>(turbolbm::model::fs::plic_volume(-s, n));
}

inline m54::Case sphere_case(const Dims& dims, const Vec3& centre, double R, bool bubble, const Vec3& vel = {0, 0, 0}, bool wall_z = false) {
    m54::Case c;
    c.dims = dims;
    const std::size_t N = c.N();
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < dims[2]; ++z)
        for (std::uint32_t y = 0; y < dims[1]; ++y)
            for (std::uint32_t x = 0; x < dims[0]; ++x) {
                const std::size_t n = m54::index_of(dims, x, y, z);
                if (wall_z && (z == 0 || z + 1 == dims[2])) {
                    c.kind[n] = FsKind::wall;
                    continue;
                }
                const double dx = x - centre[0], dy = y - centre[1], dz = z - centre[2];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                const double s = r - R;
                float phi;
                if (s <= -1.5) phi = 1.0f;
                else if (s >= 1.5) phi = 0.0f;
                else phi = fill_plane(s, r > 1e-12 ? Vec3{dx / r, dy / r, dz / r} : Vec3{0, 0, 1});
                if (bubble) phi = 1.0f - phi;
                c.phi_in[n] = phi;
                if (!bubble && phi > 0.0f)
                    for (std::size_t a = 0; a < 3; ++a) c.u[a * N + n] = static_cast<float>(vel[a]);
            }
    return c;
}

inline m54::Case faucet_case() {
    m54::Case c;
    c.dims = {96, 192, 128};
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                const std::size_t n = m54::index_of(d, x, y, z);
                const bool side = x == 0 || x == d[0] - 1 || y == 0 || y == d[1] - 1;
                const double rr = (x - 47.5) * (x - 47.5) + (y - 95.5) * (y - 95.5);
                const bool plate = z == 32 && !(rr < 16.0 * 16.0);
                if (side || plate) {
                    c.kind[n] = FsKind::wall;
                    continue;
                }
                if (z >= 32 && z <= 52) c.phi_in[n] = 1.0f;
            }
    return c;
}

inline md::ModelConfig config510(const Dims& d, double tau, double sigma, const Vec3& force, bool curvature_field = false, bool equilibrium = false, bool probes = false) {
    Par p;
    p.equilibrium = equilibrium;
    p.sigma = sigma;
    p.force = {force[0], force[1], force[2]};
    md::ModelConfig cfg = turbolbm_m57::config57(d, p, turbolbm_m57::Store::f32);
    cfg.params.erase("mark_epsilon");
    cfg.params["omega"] = md::ParamValue{{1.0 / tau}, false};
    if (probes) cfg.modules.insert(std::find(cfg.modules.begin(), cfg.modules.end(), std::string("free_surface")), "observe.probes");
    if (curvature_field) cfg.modules.push_back("free_surface.curvature");
    return cfg;
}

inline std::unique_ptr<m54::Single> make_single(const md::ModelConfig& cfg) { return std::make_unique<m54::Single>(cfg); }

inline std::unique_ptr<sm::BlockGroup> make_group(const md::ModelConfig& cfg, const Dims& dims, const m54::Cuts& cuts, const m58::Per& per) {
    std::vector<be::Device*> devs{&dev()};
    sm::BlockGroupConfig bc;
    bc.model = cfg;
    bc.partition.global = dims;
    bc.partition.cuts = {cuts.x, cuts.y, cuts.z};
    bc.partition.periodic = {per[0], per[1], per[2]};
    bc.partition.halo = 1;
    bc.partition.devices = 1;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
}

inline void load_and_setup(m54::Single& s, const m54::Case& c) {
    s.load(c);
    s.drv.setup();
}

struct MassPoint {
    std::uint64_t t = 0, n_f = 0, n_i = 0, n_g = 0, n_inv5 = 0;
    double mass = 0.0, fluid_mass = 0.0;
    turbolbm::Fixed128 raw;
};
inline MassPoint mass_point(sm::Driver& d) {
    if (env_text("TURBOLBM_M510_NOBRING") != "1") d.bring_current("rho");
    const sm::FsMassSums x = d.fs_mass_total();
    MassPoint p;
    p.t = d.step();
    p.n_f = x.n_f, p.n_i = x.n_i, p.n_g = x.n_g, p.n_inv5 = x.n_inv5;
    p.mass = x.mass, p.fluid_mass = x.fluid_mass, p.raw = x.mass_raw;
    return p;
}

constexpr std::size_t kBytesMassTotal = 112, kBytesCurvature = 64;

}
