#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "front.hpp"
#include "particles_blocks/m49_rig.hpp"
#include "sim/geometry/expr/expr.hpp"

namespace {

using namespace m410;
namespace m49 = turbolbm::test::m49;
namespace m48 = turbolbm::test::m48;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace fs = std::filesystem;
namespace be = turbolbm::backend;
using Cuts = m49::Cuts;

constexpr std::array<std::uint32_t, 3> kBox{24, 12, 12};
constexpr double kBeta = 0.5, kT0 = 1.0, kTauT = 0.8, kHotWall = 1.4, kCutWall = 1.5;
constexpr V3 kGravity{0.0, 0.0, -0.005};
constexpr std::uint64_t kSteps = 40;
const char* const kRho = "1+0.005*sin(2*pi*x/Nx)";
const char* const kU = "0.03, 0.004*sin(2*pi*y/Ny), 0.004*cos(2*pi*x/Nx)";
const char* const kT = "1+0.3*sin(2*pi*x/Nx)*cos(2*pi*y/Ny)*sin(pi*z/Nz)";

std::size_t at(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + static_cast<std::size_t>(kBox[0]) * (y + static_cast<std::size_t>(kBox[1]) * z); }
bool cut_wall(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x >= 10 && x <= 13 && y >= 4 && y <= 7 && z >= 4 && z <= 7; }

std::vector<float> filled(const char* expr, std::size_t comp) {
    const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(expr, {}, true);
    std::vector<float> out(comp * static_cast<std::size_t>(kBox[0]) * kBox[1] * kBox[2]);
    turbolbm::sim::expr::fill(c, kBox, 0.0, out);
    return out;
}

struct Cloud {
    std::vector<V3> pos;
    std::size_t nf = 0;
    V3 F{0.0, 0.0, -1.0e-5};
};
Cloud make_cloud(std::uint64_t seed, std::size_t n, std::size_t nf) {
    std::mt19937_64 g(seed);
    std::uniform_int_distribution<int> kx(0, 24 * 64 - 1), ky(-160, 159), kz(2 * 64, 9 * 64);
    Cloud c;
    c.nf = nf;
    for (std::size_t q = 0; q < n; ++q) {
        const int y = ky(g);
        c.pos.push_back({kx(g) / 64.0, (y < 0 ? y + 12 * 64 : y) / 64.0, kz(g) / 64.0});
    }
    return c;
}

md::ModelConfig rig_config(double beta) {
    m48::TwoWayOptions o;
    o.box = kBox;
    o.tau = 0.8;
    o.capacity = 4096;
    o.thermal = 1;
    o.beta = static_cast<float>(beta);
    o.T0 = static_cast<float>(kT0);
    o.gravity = {static_cast<float>(kGravity[0]), static_cast<float>(kGravity[1]), static_cast<float>(kGravity[2])};
    return m48::two_way_config(o);
}

struct RigOut {
    m49::Snapshot snap;
    std::vector<float> T;
    std::vector<std::byte> g_raw;
    std::vector<m49::GhostRecord> ghosts_seen;
    std::size_t max_ghosts = 0, crossings = 0;
    std::vector<m49::ParticleRecord> final_owned;
};

RigOut run_rig(const Cuts& cuts, const Cloud& cl, sm::ExchangeFault fault = sm::ExchangeFault::none, double beta = kBeta) {
    sm::BlockGroupConfig bc;
    bc.model = rig_config(beta);
    bc.partition.global = kBox;
    bc.partition.cuts = cuts;
    bc.partition.periodic = {true, true, false};
    bc.partition.halo = 1;
    bc.driver.allow_lagrangian = true;
    bc.fault = fault;
    std::vector<be::Device*> devs{&be::test_device()};
    sm::BlockGroup g(std::span<be::Device* const>(devs.data(), devs.size()), m49::registry(), bc);
    const auto& reg = g.model(0).registry;
    const md::BitGroup* kind = reg.celltypes.find("kind");
    const md::BitGroup* tk = reg.celltypes.find("thermal_kind");
    REQUIRE(kind != nullptr);
    REQUIRE(tk != nullptr);
    const std::size_t N = static_cast<std::size_t>(kBox[0]) * kBox[1] * kBox[2], w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::byte> ct(N * w, std::byte{0});
    std::vector<float> rho = filled(kRho, 1), u = filled(kU, 3), T = filled(kT, 1);
    std::size_t cells_wall_cut = 0;
    for (std::uint32_t z = 0; z < kBox[2]; ++z)
        for (std::uint32_t y = 0; y < kBox[1]; ++y)
            for (std::uint32_t x = 0; x < kBox[0]; ++x) {
                const std::size_t n = at(x, y, z);
                std::uint32_t word = 0;
                if (z == 0) {
                    word = kind->code("wall") | tk->code("fixed");
                    T[n] = static_cast<float>(kHotWall);
                } else if (z == kBox[2] - 1) {
                    word = kind->code("wall") | tk->code("adiabatic");
                } else if (cut_wall(x, y, z)) {
                    word = kind->code("wall") | tk->code("fixed");
                    T[n] = static_cast<float>(kCutWall);
                    ++cells_wall_cut;
                }
                if (word != 0) {
                    rho[n] = 1.0f;
                    for (std::size_t a = 0; a < 3; ++a) u[a * N + n] = 0.0f;
                    std::memcpy(&ct[n * w], &word, w);
                }
            }
    REQUIRE(cells_wall_cut > 0);
    g.write_field("celltype", ct);
    g.write_field("rho", turbolbm_m09b::bytes_of(rho));
    g.write_field("u", turbolbm_m09b::bytes_of(u));
    g.write_field("T", turbolbm_m09b::bytes_of(T));
    g.setup();
    std::vector<m48::HP> ps;
    for (std::size_t q = 0; q < cl.pos.size(); ++q) {
        m48::HP p;
        p.id = q;
        for (int a = 0; a < 3; ++a) {
            p.i[static_cast<std::size_t>(a)] = static_cast<int>(std::floor(cl.pos[q][static_cast<std::size_t>(a)]));
            p.s[static_cast<std::size_t>(a)] = static_cast<float>(cl.pos[q][static_cast<std::size_t>(a)] - p.i[static_cast<std::size_t>(a)]);
        }
        p.force_carrying = q < cl.nf;
        p.F = p.force_carrying ? std::array<float, 3>{static_cast<float>(cl.F[0]), static_cast<float>(cl.F[1]), static_cast<float>(cl.F[2])} : std::array<float, 3>{0.0f, 0.0f, 0.0f};
        ps.push_back(p);
    }
    m49::Case c;
    c.box = kBox;
    c.periodic = {true, true, false};
    m49::seed_particles(g, c, ps);
    RigOut out;
    const std::vector<m49::ParticleRecord> first = g.driver(0).particle_set().read_owned();
    std::vector<std::uint32_t> owner0;
    for (const m48::HP& p : ps) owner0.push_back(static_cast<std::uint32_t>(g.partition().owner(m49::key_of(c, {p.i[0], p.i[1], p.i[2]}))));
    for (std::uint64_t s = 0; s < kSteps; s += 10) {
        g.run(10, m49::kStepClass);
        std::size_t gh = 0;
        for (std::size_t b = 0; b < g.size(); ++b) gh += g.driver(b).particle_set().ghost_count();
        out.max_ghosts = std::max(out.max_ghosts, gh);
    }
    if (g.size() > 1) g.run_record("moments");
    else (void)g.driver(0).read("u");
    out.snap = m49::snapshot(g);
    out.T = turbolbm_m09b::floats_of(g.read_field("T"));
    out.g_raw = g.raw_owned("g");
    out.final_owned = out.snap.image.owned;
    for (const m49::ParticleRecord& r : out.final_owned) {
        if (r.id >= ps.size()) continue;
        const std::uint32_t now = static_cast<std::uint32_t>(g.partition().owner(m49::key_of(c, r.index)));
        out.crossings += now != owner0[r.id];
    }
    (void)first;
    return out;
}

std::size_t rig_diff(const RigOut& a, const RigOut& b) {
    return m49::diff(a.snap, b.snap).total() + m49::float_bits_differing(a.T, b.T) + m49::differing_bytes(a.g_raw, b.g_raw);
}

Cuts two_x() { return Cuts{std::vector<std::uint32_t>{12}, {}, {}}; }

}

TEST_CASE("thermal set and two-way particles on a split group equal the single block bit for bit; controls g_limited_faces, ghosts_before_advection, beta = 0") {
    const Cloud cl = make_cloud(410, 300, 150);
    const RigOut one = run_rig({}, cl);
    const RigOut two = run_rig(two_x(), cl);
    CHECK_MESSAGE(rig_diff(one, two) == 0, "the group of 2 x 1 x 1 differs from the single block: " << m49::describe(m49::diff(one.snap, two.snap)) << ", T bits " << m49::float_bits_differing(one.T, two.T) << ", g bytes "
                                                                                                    << m49::differing_bytes(one.g_raw, two.g_raw));
    CHECK_MESSAGE(two.crossings >= 5, "only " << two.crossings << " particles changed their owning block in " << kSteps << " steps");
    CHECK_MESSAGE(two.max_ghosts > 0, "no ghost copies were held at any step boundary");
    CHECK_MESSAGE(one.snap.image.owned.size() == 300, "particles lost: " << one.snap.image.owned.size() << " of 300 are held after the run");
    const RigOut cold = run_rig({}, cl, sm::ExchangeFault::none, 0.0);
    CHECK_MESSAGE(m49::float_bits_differing(one.snap.u, cold.snap.u) > 0, "beta = 0 gives the same velocity: the buoyancy has no effect in this case");
    sm::ExchangeFault lim = sm::ExchangeFault::none;
    if constexpr (requires { sm::ExchangeFault::g_limited_faces; }) lim = sm::ExchangeFault::g_limited_faces;
    REQUIRE_MESSAGE(lim != sm::ExchangeFault::none, "ExchangeFault::g_limited_faces is missing");
    CHECK_MESSAGE(rig_diff(one, run_rig(two_x(), cl, lim)) > 0, "control g_limited_faces: the group still equals the single block (the g exchange is not tested)");
    sm::ExchangeFault gb = sm::ExchangeFault::none;
    if constexpr (requires { sm::ExchangeFault::ghosts_before_advection; }) gb = sm::ExchangeFault::ghosts_before_advection;
    REQUIRE_MESSAGE(gb != sm::ExchangeFault::none, "ExchangeFault::ghosts_before_advection is missing");
    CHECK_MESSAGE(rig_diff(one, run_rig(two_x(), cl, gb)) > 0, "control ghosts_before_advection: the group still equals the single block (the ghost copies are not tested)");
}

namespace {

ol::Simulation api_model(const std::array<std::uint32_t, 3>& blocks, double beta = kBeta) {
    ol::Options o = api::opts(kBox, "D3Q19", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    o.blocks = blocks;
    ThermalSpec t;
    t.tau = kTauT;
    t.beta = beta;
    t.T0 = kT0;
    t.gravity = kGravity;
    put_thermal(o, t);
    ParticlesSpec p;
    p.capacity = 4096;
    put_particles(o, p);
    ol::Simulation sim(std::move(o));
    sim.init("rho", kRho);
    sim.init("u", kU);
    sim.init("T", kT);
    ol::FaceCondition hot, cold;
    hot.kind = cold.kind = "Wall";
    put_temperature(hot, kHotWall);
    sim.boundary("z-", hot);
    sim.boundary("z+", cold);
    add_geometry(sim, api::box({9.5, 3.5, 3.5}, {13.5, 7.5, 7.5}), "wall", std::nullopt, kCutWall);
    return sim;
}

struct PartOut {
    std::vector<V3> pos;
    std::vector<std::uint64_t> ids, active;
    Counters counters;
    std::vector<float> rho, u, T;
};

PartOut run_api(const std::array<std::uint32_t, 3>& blocks, const Cloud& cl, double beta = kBeta) {
    ol::Simulation sim = api_model(blocks, beta);
    PHandle<ol::Simulation> h(sim);
    h.add(std::vector<V3>(cl.pos.begin(), cl.pos.begin() + static_cast<std::ptrdiff_t>(cl.nf)), "force", std::vector<V3>(cl.nf, cl.F));
    h.add(std::vector<V3>(cl.pos.begin() + static_cast<std::ptrdiff_t>(cl.nf), cl.pos.end()), "tracer");
    sim.run(kSteps);
    PartOut o;
    o.pos = h.positions();
    o.ids = h.ids();
    o.active = h.active();
    o.counters = h.counters();
    o.rho = floats_of(sim.field_host("rho"));
    o.u = floats_of(sim.field_host("u"));
    o.T = floats_of(sim.field_host("T"));
    return o;
}

std::size_t part_diff(const PartOut& a, const PartOut& b) {
    std::size_t d = 0;
    const auto fl = [&](const std::vector<float>& x, const std::vector<float>& y) {
        if (x.size() != y.size()) return std::max(x.size(), y.size());
        std::size_t k = 0;
        for (std::size_t i = 0; i < x.size(); ++i) k += std::memcmp(&x[i], &y[i], sizeof(float)) != 0;
        return k;
    };
    d += fl(a.rho, b.rho) + fl(a.u, b.u) + fl(a.T, b.T);
    d += a.ids != b.ids;
    d += a.active != b.active;
    d += !(a.counters == b.counters);
    if (a.pos.size() != b.pos.size()) return d + 1;
    for (std::size_t i = 0; i < a.pos.size(); ++i)
        for (std::size_t k = 0; k < 3; ++k) d += std::memcmp(&a.pos[i][k], &b.pos[i][k], sizeof(double)) != 0;
    return d;
}

}

TEST_CASE("thermal + two-way particles through the front end: 2 x 1 x 1 blocks equal one block and the rig; control: beta = 0 differs") {
    const Cloud cl = make_cloud(410, 300, 150);
    const PartOut one = run_api({1, 1, 1}, cl);
    const PartOut two = run_api({2, 1, 1}, cl);
    CHECK_MESSAGE(part_diff(one, two) == 0, "2 x 1 x 1 blocks differ from one block in " << part_diff(one, two) << " items");
    REQUIRE(one.pos.size() == 300);
    const RigOut ref = run_rig({}, cl);
    const std::size_t N = static_cast<std::size_t>(kBox[0]) * kBox[1] * kBox[2];
    std::size_t dT = 0, du = 0;
    for (std::uint32_t z = 1; z + 1 < kBox[2]; ++z)
        for (std::uint32_t y = 0; y < kBox[1]; ++y)
            for (std::uint32_t x = 0; x < kBox[0]; ++x) {
                if (cut_wall(x, y, z)) continue;
                const std::size_t n = at(x, y, z);
                dT += std::memcmp(&one.T[n], &ref.T[n], sizeof(float)) != 0;
                for (std::size_t a = 0; a < 3; ++a) du += std::memcmp(&one.u[a * N + n], &ref.snap.u[a * N + n], sizeof(float)) != 0;
            }
    CHECK_MESSAGE(dT == 0, "T differs from the rig in " << dT << " fluid cells");
    CHECK_MESSAGE(du == 0, "u differs from the rig in " << du << " entries of fluid cells");
    std::size_t dp = 0;
    for (const m49::ParticleRecord& r : ref.final_owned) {
        if (r.id >= one.pos.size()) continue;
        for (std::size_t k = 0; k < 3; ++k) {
            const double want = r.index[k] + static_cast<double>(r.offset[k]);
            const double got = one.pos[r.id][k];
            dp += !(got == want || got == static_cast<double>(static_cast<float>(want)));
        }
    }
    CHECK_MESSAGE(dp == 0, "positions differ from the rig in " << dp << " coordinates");
    std::size_t crossed = 0;
    const Cloud& c0 = cl;
    for (std::size_t q = 0; q < one.pos.size(); ++q) {
        const bool before = c0.pos[q][0] < 12.0, after = std::fmod(one.pos[q][0] + 24.0, 24.0) < 12.0;
        crossed += before != after;
    }
    CHECK_MESSAGE(crossed >= 5, "only " << crossed << " particles crossed the cut plane x = 12 (or x = 0 on the other side) in " << kSteps << " steps");
    const PartOut cold = run_api({1, 1, 1}, cl, 0.0);
    CHECK_MESSAGE(part_diff(one, cold) > 0, "beta = 0 gives the same result: the buoyancy has no effect");
}

TEST_CASE("particle ids are the same on a group as on one block, also after a restart on another partition; next_id is one value on every block") {
    const Cloud a = make_cloud(1, 40, 20), b = make_cloud(2, 25, 0), c = make_cloud(3, 10, 10);
    const auto drive = [&](const std::array<std::uint32_t, 3>& blocks, const fs::path& ckroot, const std::optional<std::array<std::uint32_t, 3>>& restart_on) {
        ol::Simulation sim = api_model(blocks);
        if (!ckroot.empty()) sim.checkpoint(ckroot, 1000000);
        PHandle<ol::Simulation> h(sim);
        h.add(std::vector<V3>(a.pos.begin(), a.pos.begin() + 20), "force", std::vector<V3>(20, a.F));
        h.add(std::vector<V3>(a.pos.begin() + 20, a.pos.end()), "tracer");
        sim.run(5);
        h.add(b.pos, "tracer");
        sim.run(5);
        std::vector<std::uint64_t> ids_mid = h.ids();
        if (restart_on) {
            sim.write_checkpoint();
            ol::RestartOptions ro;
            ro.blocks = restart_on;
            ol::Simulation again = ol::Simulation::restart(ckroot, {}, ro);
            PHandle<ol::Simulation> h2(again);
            h2.add(std::vector<V3>(c.pos.begin(), c.pos.end()), "force", std::vector<V3>(c.nf, c.F));
            again.run(1);
            return std::pair{ids_mid, h2.ids()};
        }
        h.add(std::vector<V3>(c.pos.begin(), c.pos.end()), "force", std::vector<V3>(c.nf, c.F));
        sim.run(1);
        return std::pair{ids_mid, h.ids()};
    };
    const auto one = drive({1, 1, 1}, {}, std::nullopt);
    REQUIRE(one.second.size() == 75);
    for (std::size_t i = 0; i < one.second.size(); ++i) REQUIRE_MESSAGE(one.second[i] == i, "on one block the id of particle " << i << " is " << one.second[i]);
    const auto two = drive({2, 1, 1}, {}, std::nullopt);
    CHECK_MESSAGE(two.first == one.first, "ids between steps on 2 x 1 x 1 blocks differ from one block");
    CHECK_MESSAGE(two.second == one.second, "ids at the end on 2 x 1 x 1 blocks differ from one block");
    const fs::path root = api::out_dir("m410_ids") / "ck";
    const auto moved = drive({2, 1, 1}, root, std::array<std::uint32_t, 3>{1, 1, 1});
    CHECK_MESSAGE(moved.first == one.first, "ids before the restart differ");
    CHECK_MESSAGE(moved.second == one.second, "after a restart of the 2 x 1 x 1 run on one block, new particles do not continue the ids of one block");
    const fs::path root2 = api::out_dir("m410_ids2") / "ck";
    const auto split = drive({1, 1, 1}, root2, std::array<std::uint32_t, 3>{2, 1, 1});
    CHECK_MESSAGE(split.second == one.second, "after a restart of the one-block run on 2 x 1 x 1 blocks, new particles do not continue the ids");
    ol::Simulation swapped = api_model({1, 1, 1});
    PHandle<ol::Simulation> hs(swapped);
    hs.add(std::vector<V3>(a.pos.begin() + 20, a.pos.end()), "tracer");
    hs.add(std::vector<V3>(a.pos.begin(), a.pos.begin() + 20), "force", std::vector<V3>(20, a.F));
    const std::vector<V3> pos = hs.positions();
    REQUIRE(pos.size() == 40);
    CHECK_MESSAGE(pos[0] == a.pos[20], "the particle of id 0 is not the first one created");
    CHECK_MESSAGE(pos[0] != a.pos[0], "control: the order of creation did not change the ids");
}

TEST_CASE("the modules a Simulation derives for Particles (one-way, two-way) and Thermal on D3Q19") {
    const auto modules = [](const std::string& coupling, bool thermal) {
        ol::Options o = api::opts({8, 8, 8}, "D3Q19", 0.1);
        o.health = false;
        ParticlesSpec p;
        p.coupling = coupling;
        p.capacity = 64;
        put_particles(o, p);
        if (thermal) {
            ThermalSpec t;
            t.tau = 0.8;
            put_thermal(o, t);
        }
        ol::Simulation sim(std::move(o));
        return module_set(sim);
    };
    const std::vector<std::string> two = modules("two_way", true), one = modules("one_way", false);
    CHECK(has_module(two, "particles"));
    CHECK_MESSAGE(has_module(two, "particles.two_way"), "coupling two_way does not enable particles.two_way (IO-29)");
    CHECK(has_module(two, "thermal.d3q7"));
    CHECK(has_module(one, "particles"));
    CHECK_MESSAGE(!has_module(one, "particles.two_way"), "coupling one_way enables particles.two_way");
    CHECK(!has_module(one, "thermal.d3q7"));
}
