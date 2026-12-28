#include <ostream>

#include <doctest/doctest.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "obc_2_rig.hpp"

using namespace turbolbm_obc2;

namespace {

constexpr int kSteps = 500;

std::uint64_t fnv1a(const void* data, std::size_t bytes) {
    std::uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

using Part = std::array<std::uint32_t, 3>;

struct Case {
    const char* name;
    std::vector<Part> parts;
    std::function<ol::Simulation(const char* device, const Part& blocks, double amplitude)> make;
};

const char* const kShear = "{a}*sin(2*pi*y/Ny), 0.5*{a}*sin(2*pi*z/Nz), 0.5*{a}*sin(2*pi*x/Nx)";

std::string with_amplitude(std::string e, double a) {
    const std::string v = std::to_string(a);
    for (std::size_t p = e.find("{a}"); p != std::string::npos; p = e.find("{a}", p)) e.replace(p, 3, v);
    return e;
}

ol::Options base(const char* device, const Part& blocks, const char* storage = "f32", const char* wall_mode = "one_step") {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = {23, 19, 17};
    o.lattice = "D3Q19";
    o.collision.kind = "SRT";
    o.collision.viscosity = 0.05;
    o.storage = storage;
    o.devices = device;
    o.wall_mode = wall_mode;
    o.blocks = blocks;
    return o;
}

ol::ShapeSpec sphere(std::array<double, 3> c, double r) {
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args = {{"center", {c[0], c[1], c[2]}}, {"radius", {r}}};
    return s;
}

ol::Simulation walls(const char* device, const Part& blocks, double a, const char* storage, const char* wall_mode) {
    ol::Simulation sim(base(device, blocks, storage, wall_mode));
    sim.boundary("x-", cond("Wall"));
    sim.boundary("x+", cond("Wall"));
    (void)sim.geometry_add(sphere({11.5, 9.0, 8.0}, 4.0), "wall");
    sim.add_body_force({0.0, 2e-5, 0.0});
    sim.init("u", with_amplitude("0, {a}*sin(pi*x/Nx), 0.5*{a}*sin(2*pi*y/Ny)", a));
    return sim;
}

std::vector<Case> cases() {
    const Part p211{2, 1, 1}, p221{2, 2, 1}, p222{2, 2, 2}, p321{3, 2, 1};
    std::vector<Case> v;
    v.push_back({"plain_f32_periodic", {p211, p221, p222, p321}, [](const char* d, const Part& b, double a) {
                     ol::Simulation sim(base(d, b));
                     sim.init("u", with_amplitude(kShear, a));
                     return sim;
                 }});
    v.push_back({"plain_f32_walls", {p211, p222, p321}, [](const char* d, const Part& b, double a) { return walls(d, b, a, "f32", "one_step"); }});
    v.push_back({"plain_f32_walls_implicit", {p221, p321}, [](const char* d, const Part& b, double a) { return walls(d, b, a, "f32", "implicit"); }});
    v.push_back({"plain_f16s_walls", {p222, p321}, [](const char* d, const Part& b, double a) { return walls(d, b, a, "f16s", "one_step"); }});
    v.push_back({"thermal", {p221, p321}, [](const char* d, const Part& b, double a) {
                     ol::Options o = base(d, b);
                     ol::Thermal t;
                     t.tau = 0.8;
                     t.beta = 0.01;
                     t.gravity = {0.0, 0.0, -1e-3};
                     o.thermal = t;
                     ol::Simulation sim(o);
                     ol::FaceCondition lo = cond("Wall"), hi = cond("Wall");
                     lo.temperature = 1.05;
                     hi.temperature = 0.95;
                     sim.boundary("z-", lo);
                     sim.boundary("z+", hi);
                     sim.init("u", with_amplitude(kShear, a));
                     sim.init("T", "1 + 0.02*sin(2*pi*x/Nx)*cos(2*pi*y/Ny)");
                     return sim;
                 }});
    v.push_back({"free_surface", {p211, p222, p321}, [](const char* d, const Part& b, double a) {
                     ol::Options o = base(d, b);
                     ol::FreeSurface f;
                     f.sigma = 0.01;
                     o.free_surface = f;
                     ol::Simulation sim(o);
                     sim.fill(sphere({11.0, 9.5, 8.5}, 6.0));
                     sim.init("u", with_amplitude("{a}, 0.6*{a}, 0.4*{a}", a));
                     return sim;
                 }});
    v.push_back({"tracers", {p221, p321}, [](const char* d, const Part& b, double a) {
                     ol::Options o = base(d, b);
                     ol::Particles p;
                     p.coupling = "two_way";
                     o.particles.push_back(p);
                     ol::Simulation sim(o);
                     sim.init("u", with_amplitude(kShear, a));
                     std::mt19937 rng(12345);
                     std::uniform_real_distribution<double> ux(0.5, 22.5), uy(0.5, 18.5), uz(0.5, 16.5);
                     std::vector<std::array<double, 3>> pos(400);
                     for (auto& q : pos) q = {ux(rng), uy(rng), uz(rng)};
                     sim.particles("particles").add(pos, "tracer");
                     return sim;
                 }});
    return v;
}

using Digests = std::map<std::string, std::string>;

std::string hex(std::uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016" PRIx64, v);
    return s;
}

Digests digests_of(ol::Simulation& sim, bool particles) {
    sim.finalize();
    auto& impl = ol::SimulationTestAccess::impl(sim);
    const std::vector<turbolbm::sim::RawState> states = impl.engine->raw_states();
    Digests d;
    for (std::size_t b = 0; b < states.size(); ++b) {
        const std::string k = "block" + std::to_string(b) + " ";
        d[k + "step"] = std::to_string(states[b].step);
        for (const auto& [set, p] : states[b].parity) d[k + "parity " + set] = std::to_string(p);
        for (const auto& [field, bytes] : states[b].fields) d[k + field] = hex(fnv1a(bytes.data(), bytes.size()));
    }
    if (particles) {
        const std::vector<std::array<double, 3>> pos = sim.particles("particles").positions();
        d["positions"] = hex(fnv1a(pos.data(), pos.size() * sizeof(pos[0])));
    }
    return d;
}

std::string label(const Case& c, const Part& p) { return std::string(c.name) + " " + std::to_string(p[0]) + "x" + std::to_string(p[1]) + "x" + std::to_string(p[2]); }

std::string device_name(const char* kind) {
    const bool want_cpu = std::string(kind) == "cpu";
    for (const turbolbm::backend::DeviceInfo& d : turbolbm::backend::enumerate())
        if (d.is_cpu == want_cpu) return d.name;
    return {};
}

std::map<std::string, Digests> recorded(const std::string& device) {
    std::map<std::string, Digests> out;
    std::ifstream in(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "perf_bx" / "state_digests.txt");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> p;
        std::stringstream ss(line);
        for (std::string f; std::getline(ss, f, '\t');) p.push_back(f);
        if (p.size() == 4 && p[0] == device) out[p[1]][p[2]] = p[3];
    }
    return out;
}

std::string record_path() {
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    std::string r;
    if (_dupenv_s(&env, &len, "TURBOLBM_PERF_BX_RECORD") == 0 && env != nullptr) r = env;
    std::free(env);
    return r;
#else
    const char* env = std::getenv("TURBOLBM_PERF_BX_RECORD");
    return env ? env : "";
#endif
}

}

TEST_CASE("merged exchange: every field of every block bit-identical to the build before the change after 500 steps (plain f32 and f16s, both wall modes, thermal, free surface, tracers; 2x1x1 to 3x2x1; CPU and GPU)") {
    const std::string rec_path = record_path();
    std::ofstream rec;
    if (!rec_path.empty()) rec.open(rec_path, std::ios::app);
    for (const char* kind : {"cpu", "gpu"}) {
        const std::string name = device_name(kind);
        if (name.empty()) {
            MESSAGE("no " << kind << " device: not judged");
            continue;
        }
        const std::map<std::string, Digests> ref = recorded(name);
        for (const Case& c : cases())
            for (const Part& p : c.parts) {
                const std::string lab = label(c, p);
                INFO(kind << " device '" << name << "', case " << lab);
                const bool particles = std::string(c.name) == "tracers";
                ol::Simulation sim = c.make(kind, p, 0.02);
                const Digests start = digests_of(sim, particles);
                sim.run(kSteps);
                const Digests d = digests_of(sim, particles);
                REQUIRE(d.at("block0 step") == std::to_string(kSteps));
                std::size_t moved = 0;
                for (const auto& [k, v] : d) moved += (start.count(k) == 1 && start.at(k) != v) ? 1u : 0u;
                CHECK_MESSAGE(moved > 0, "nothing changed in " << kSteps << " steps: the case is vacuous");
                if (rec.is_open()) {
                    for (const auto& [k, v] : d) rec << name << '\t' << lab << '\t' << k << '\t' << v << '\n';
                    continue;
                }
                const auto it = ref.find(lab);
                if (it == ref.end()) {
                    MESSAGE("no recorded digests for this device and case: not judged");
                    continue;
                }
                CHECK(d.size() == it->second.size());
                for (const auto& [k, v] : it->second) {
                    const auto f = d.find(k);
                    REQUIRE_MESSAGE(f != d.end(), "the state has no entry '" << k << "'");
                    CHECK_MESSAGE(f->second == v, "'" << k << "' differs from the build before the change: " << f->second << " against " << v);
                }
            }
    }
}

TEST_CASE("negative control: the plain periodic 2x1x1 case with another initial amplitude gives other population digests than the reference") {
    const std::string name = device_name("cpu");
    const std::map<std::string, Digests> ref = recorded(name);
    const Case c = cases()[0];
    const Part p{2, 1, 1};
    const auto it = ref.find(label(c, p));
    if (it == ref.end()) {
        MESSAGE("no recorded digests of " << label(c, p) << " for the CPU device '" << name << "': not judged");
        return;
    }
    ol::Simulation sim = c.make("cpu", p, 0.021);
    sim.run(kSteps);
    const Digests d = digests_of(sim, false);
    for (const char* k : {"block0 f", "block1 f"}) {
        REQUIRE(it->second.count(k) == 1u);
        CHECK_MESSAGE(d.at(k) != it->second.at(k), k << " equals the reference: the comparison cannot fail");
    }
}
