#include "m58_case.hpp"

#include <cstdlib>

using namespace turbolbm_m58;

namespace {

constexpr std::uint64_t kSteps = 500;

struct IdCase {
    std::string name;
    World w;
    Cuts cuts;
};

std::vector<float> static_force_field(const Dims& d) {
    const std::size_t N = static_cast<std::size_t>(d[0]) * d[1] * d[2];
    std::vector<float> f(3 * N);
    const double pi = 3.14159265358979323846;
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                const std::size_t n = turbolbm_m54::index_of(d, x, y, z);
                f[n] = static_cast<float>(2e-5 * std::sin(2.0 * pi * y / d[1]));
                f[N + n] = static_cast<float>(1e-5 * std::cos(2.0 * pi * x / d[0]));
                f[2 * N + n] = -3e-5f;
            }
    return f;
}

std::vector<IdCase> id_cases() {
    World a = world_a(), b = world_b(), bs = world_b(), a0 = world_a();
    a0.par.sigma = 0.0;
    bs.par.static_force = true;
    return {{"a 1 block", a, Cuts{{}, {}, {}}},
            {"a 2 blocks", a, Cuts{{13}, {}, {}}},
            {"b 1 block", b, Cuts{{}, {}, {}}},
            {"b 2 x 2 blocks", b, Cuts{{10}, {12}, {}}},
            {"bs 1 block", bs, Cuts{{}, {}, {}}},
            {"a0 1 block", a0, Cuts{{}, {}, {}}}};
}

std::uint64_t fnv1a(const std::vector<std::byte>& v) {
    std::uint64_t h = 1469598103934665603ull;
    for (const std::byte c : v) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex(std::uint64_t v) {
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", static_cast<unsigned long long>(v));
    return s;
}

struct IdRun {
    std::map<std::string, std::string> digests;
    std::size_t moved = 0;
};

IdRun run_on(sm::BlockGroup& g, const IdCase& c) {
    const md::ModelRegistry& reg = g.model(0).registry;
    if (c.w.par.static_force) g.write_field("force_static", turbolbm_m54::bytes_of_f32(static_force_field(c.w.c.dims)));
    load_group(g, c.w.c);
    const std::vector<std::uint8_t> ph0 = turbolbm_m54::group_codes(reg, g.read_field("celltype"), "phase");
    g.run(kSteps, "writing");
    REQUIRE(g.step() == kSteps);
    const std::vector<std::uint8_t> ph1 = turbolbm_m54::group_codes(reg, g.read_field("celltype"), "phase");
    IdRun r;
    for (std::size_t n = 0; n < ph0.size(); ++n) r.moved += ph0[n] != ph1[n] ? 1u : 0u;
    const std::vector<sm::RawState> raw = g.raw_states();
    for (std::size_t b = 0; b < raw.size(); ++b) {
        const std::string blk = "block" + std::to_string(b);
        r.digests[blk + " step"] = std::to_string(raw[b].step);
        for (const auto& [name, p] : raw[b].parity) r.digests[blk + " parity " + name] = std::to_string(p);
        for (const auto& [name, bytes] : raw[b].fields) r.digests[blk + " " + name] = hex(fnv1a(bytes));
    }
    return r;
}

IdRun run_case(const IdCase& c) { return run_on(group(c.w.c.dims, c.cuts, c.w.par, Store::f32, {}, "perf_fs", c.w.per), c); }

std::unique_ptr<sm::BlockGroup> group_with_work_group(const IdCase& c, std::uint32_t wg) {
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = config58(c.w.c.dims, c.w.par);
    bc.partition.global = c.w.c.dims;
    bc.partition.cuts = {c.cuts.x, c.cuts.y, c.cuts.z};
    bc.partition.periodic = {c.w.per[0], c.w.per[1], c.w.per[2]};
    bc.partition.halo = 1;
    bc.partition.devices = 1;
    bc.driver.work_group = wg;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
}

std::map<std::string, std::string> recorded(const std::string& device, const std::string& cname) {
    std::map<std::string, std::string> out;
    std::ifstream in(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "perf_fs" / "state_digests.txt");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> p;
        std::stringstream ss(line);
        for (std::string f; std::getline(ss, f, '\t');) p.push_back(f);
        if (p.size() == 4 && p[0] == device && p[1] == cname) out[p[2]] = p[3];
    }
    return out;
}

bool record_mode() {
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    const bool on = _dupenv_s(&env, &len, "TURBOLBM_PERF_FS_RECORD") == 0 && env != nullptr;
    std::free(env);
    return on;
#else
    return std::getenv("TURBOLBM_PERF_FS_RECORD") != nullptr;
#endif
}

}

TEST_CASE("every stored field of moving free-surface cases (sigma 0.01 and 0, 1 and several blocks, a wall case) is bit-identical after 500 steps to the build before the curvature left P0") {
    const be::DeviceInfo& dev = be::test_device().info();
    const bool record = record_mode();
    std::ofstream rec;
    if (record) rec.open(results_dir() / "perf_fs_digests.txt");
    std::map<std::string, std::string> a_digests, a0_digests, b_digests, bs_digests;
    for (const IdCase& c : id_cases()) {
        INFO("case " << c.name << ", device " << dev.name << " (driver " << dev.driver << ")");
        const IdRun r = run_case(c);
        CHECK_MESSAGE(r.moved > 0, "the interface did not move in 500 steps: the case is vacuous");
        if (c.name == "a 1 block") a_digests = r.digests;
        if (c.name == "a0 1 block") a0_digests = r.digests;
        if (c.name == "b 1 block") b_digests = r.digests;
        if (c.name == "bs 1 block") bs_digests = r.digests;
        if (record) {
            rec << "# driver " << dev.driver << "\n";
            for (const auto& [k, v] : r.digests) rec << dev.name << '\t' << c.name << '\t' << k << '\t' << v << '\n';
            continue;
        }
        const std::map<std::string, std::string> ref = recorded(dev.name, c.name);
        if (ref.empty()) {
            WARN_MESSAGE(false, "no recorded digests for this device: the bit-identity comparison did not run (record them on the build before the change, see the head of this file)");
            continue;
        }
        CHECK(r.digests.size() == ref.size());
        for (const auto& [k, v] : ref) {
            const auto it = r.digests.find(k);
            REQUIRE_MESSAGE(it != r.digests.end(), "the state has no entry '" << k << "'");
            CHECK_MESSAGE(it->second == v, "'" << k << "' differs from the build before the change: " << it->second << " against " << v);
        }
    }
    REQUIRE(a_digests.count("block0 f") == 1);
    CHECK_MESSAGE(a_digests.at("block0 f") != a0_digests.at("block0 f"), "sigma = 0.01 and sigma = 0 give the same populations: the curvature path is not exercised");
    REQUIRE(b_digests.count("block0 f") == 1);
    CHECK_MESSAGE(b_digests.at("block0 f") != bs_digests.at("block0 f"), "the static force field changes nothing: the row fs_p0_static.clh is not exercised");
}

TEST_CASE("the state does not depend on the work-group size of the launches (32 and 256 against the recorded 64): the tile loop of the pass kappa over several tiles, over idle groups and a partial last tile") {
    const be::DeviceInfo& dev = be::test_device().info();
    for (const IdCase& c : id_cases()) {
        if (c.name != "a 1 block" && c.name != "b 2 x 2 blocks") continue;
        const std::map<std::string, std::string> ref = recorded(dev.name, c.name);
        if (ref.empty()) {
            WARN_MESSAGE(false, "no recorded digests for " << dev.name << ": the comparison did not run");
            return;
        }
        for (const std::uint32_t wg : {32u, 256u}) {
            INFO("case " << c.name << ", work group " << wg << ", device " << dev.name);
            const std::unique_ptr<sm::BlockGroup> g = group_with_work_group(c, wg);
            const IdRun r = run_on(*g, c);
            CHECK(r.digests.size() == ref.size());
            for (const auto& [k, v] : ref) {
                const auto it = r.digests.find(k);
                REQUIRE_MESSAGE(it != r.digests.end(), "the state has no entry '" << k << "'");
                CHECK_MESSAGE(it->second == v, "'" << k << "' differs from the build before the change: " << it->second << " against " << v);
            }
        }
    }
}
