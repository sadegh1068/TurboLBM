#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "front.hpp"
#include "particles_blocks/m49_rig.hpp"
#include "sim/api/support.hpp"

namespace {

using namespace m410;
namespace fs = std::filesystem;
namespace be = turbolbm::backend;

std::vector<V3> grid_positions(std::size_t n, double x0, double dx, double y0, double dy, std::size_t per_row) {
    std::vector<V3> v;
    for (std::size_t q = 0; q < n; ++q) v.push_back({x0 + dx * static_cast<double>(q % per_row), y0 + dy * static_cast<double>(q / per_row), 0.0});
    return v;
}

struct Traffic {
    std::uint64_t calls = 0, bytes = 0;
};
Traffic reads_of(ol::Simulation& sim, std::uint64_t steps, bool set_force_every_step, const std::vector<std::uint64_t>& ids, const std::vector<V3>& forces) {
    be::Device& dev = *turbolbm::sim::api::open_device(turbolbm_test::test_devices());
    sim.run(1);
    const be::TransferStats a = dev.transfer_stats();
    PHandle<ol::Simulation> h(sim);
    for (std::uint64_t s = 0; s < steps; ++s) {
        if (set_force_every_step) h.set_force(ids, forces);
        sim.run(1);
    }
    const be::TransferStats b = dev.transfer_stats();
    return {b.to_host_calls - a.to_host_calls, b.to_host_bytes - a.to_host_bytes};
}

ol::Simulation flow_model(const std::string& coupling, std::uint32_t capacity, const std::array<std::uint32_t, 3>& blocks = {1, 1, 1}, std::array<std::uint32_t, 3> shape = {16, 12, 1}) {
    ol::Options o = api::opts(shape, "D2Q9", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    o.blocks = blocks;
    ParticlesSpec p;
    p.coupling = coupling;
    p.capacity = capacity;
    put_particles(o, p);
    return ol::Simulation(std::move(o));
}

}

TEST_CASE("F1 creation overflow on a group is refused as a whole: no particle, no id used, the next add starts at id 0") {
    ol::Simulation sim = flow_model("one_way", 64, {2, 1, 1}, {32, 8, 1});
    sim.finalize();
    PHandle<ol::Simulation> h(sim);
    std::vector<V3> pos = grid_positions(40, 2.0, 0.3, 3.0, 0.0, 40);
    const std::vector<V3> right = grid_positions(80, 18.0, 0.15, 3.0, 0.0, 80);
    pos.insert(pos.end(), right.begin(), right.end());
    const api::Thrown t = refused([&] { h.add(pos, "tracer"); });
    REQUIRE_MESSAGE(t.thrown, "40 + 80 particles into two blocks of capacity 64 were accepted");
    CHECK_MESSAGE((api::has(t.message, "EXT-44") || api::has(t.message, "EXT-48")), t.message);
    CHECK_MESSAGE(h.ids().empty(), "the refused call left " << h.ids().size() << " particles");
    CHECK(h.positions().empty());
    const Counters c = h.counters();
    CHECK_MESSAGE(c.next_id == 0, "next_id = " << c.next_id << " after the refused call");
    CHECK(c.lost_count == std::array<std::uint64_t, 3>{});
    h.add(grid_positions(10, 2.0, 0.3, 3.0, 0.0, 10), "tracer");
    const std::vector<std::uint64_t> ids = h.ids();
    REQUIRE(ids.size() == 10);
    for (std::size_t i = 0; i < ids.size(); ++i) CHECK_MESSAGE(ids[i] == i, "id " << i << " is " << ids[i]);
    CHECK(h.counters().next_id == 10);
    ol::Simulation ok = flow_model("one_way", 64, {2, 1, 1}, {32, 8, 1});
    ok.finalize();
    PHandle<ol::Simulation> h2(ok);
    std::vector<V3> fit = grid_positions(40, 2.0, 0.3, 3.0, 0.0, 40);
    const std::vector<V3> r2 = grid_positions(60, 18.0, 0.2, 3.0, 0.0, 60);
    fit.insert(fit.end(), r2.begin(), r2.end());
    CHECK_NOTHROW(h2.add(fit, "tracer"));
    CHECK(h2.ids().size() == 100);
}

TEST_CASE("F2 set_force uploads forces only: no growth of the device-to-host reads with the steps, and the forces act") {
    const std::vector<V3> pos = grid_positions(20, 3.0, 0.5, 4.0, 1.0, 10);
    const V3 F{0.0, 2.0e-4, 0.0};
    const std::vector<V3> forces(20, F);
    std::vector<std::uint64_t> ids(20);
    for (std::size_t i = 0; i < 20; ++i) ids[i] = i;
    const auto build = [&](ol::Simulation& sim) {
        PHandle<ol::Simulation> h(sim);
        h.add(pos, "force", std::vector<V3>(20, V3{0.0, 0.0, 0.0}));
    };
    ol::Simulation base = flow_model("two_way", 128);
    build(base);
    const Traffic t0 = reads_of(base, 50, false, ids, forces);
    ol::Simulation with = flow_model("two_way", 128);
    build(with);
    const Traffic t1 = reads_of(with, 50, true, ids, forces);
    INFO("device-to-host reads of 50 steps: without set_force " << t0.calls << ", with a set_force per step " << t1.calls << " (" << t0.bytes << " and " << t1.bytes << " bytes)");
    CHECK_MESSAGE(t1.calls <= t0.calls + 2, "set_force costs " << t1.calls - t0.calls << " reads in 50 steps: the reads grow with the steps");
    CHECK_MESSAGE(t1.bytes <= t0.bytes + 4096, "set_force reads " << t1.bytes - t0.bytes << " bytes in 50 steps (the particle storage is read back)");
    ol::Simulation once = flow_model("two_way", 128);
    build(once);
    once.run(1);
    PHandle<ol::Simulation> ho(once);
    ho.set_force(ids, forces);
    once.run(50);
    CHECK_MESSAGE(api::same_bytes(once.field_host("u").bytes, with.field_host("u").bytes), "the velocity of a force set once before the run differs from that of a force set at every step");
    float umax = 0.0f;
    for (const float v : floats_of(base.field_host("u"))) umax = std::max(umax, std::fabs(v));
    float umax_f = 0.0f;
    for (const float v : floats_of(with.field_host("u"))) umax_f = std::max(umax_f, std::fabs(v));
    CHECK_MESSAGE(umax == 0.0f, "the control run without force has |u| = " << umax);
    CHECK_MESSAGE(umax_f > 0.0f, "the force had no effect on the fluid");
}

TEST_CASE("F5 a 2D tracer in uniform flow keeps z exactly and follows the analytic path in x and y") {
    ol::Simulation sim = flow_model("one_way", 64);
    sim.init("u", "0.03, 0.01");
    PHandle<ol::Simulation> h(sim);
    h.add({{2.5, 3.0, 0.25}, {3.5, 8.0, 0.5}, {6.25, 5.5, 0.0}}, "tracer");
    sim.run(50);
    const std::vector<V3> p = h.positions();
    REQUIRE(p.size() == 3);
    const double z0[3] = {0.25, 0.5, 0.0}, x0[3] = {2.5, 3.5, 6.25}, y0[3] = {3.0, 8.0, 5.5};
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK_MESSAGE(p[i][2] == z0[i], "particle " << i << ": z = " << p[i][2] << ", expected exactly " << z0[i]);
        CHECK_MESSAGE(std::fabs(p[i][0] - (x0[i] + 50 * 0.03)) < 1e-4, "particle " << i << ": x = " << p[i][0]);
        CHECK_MESSAGE(std::fabs(p[i][1] - (y0[i] + 50 * 0.01)) < 1e-4, "particle " << i << ": y = " << p[i][1]);
    }
}

TEST_CASE("F5 the program text of a 3D particle model has no guard of the third velocity component; particle text hash") {
    turbolbm::test::m48::TwoWayOptions o;
    o.box = {8, 8, 8};
    const turbolbm::sim::BuiltModel built = turbolbm::sim::build_model(be::test_device(), turbolbm::test::m49::registry(), turbolbm::test::m48::two_way_config(o));
    const std::string& text = built.source.text;
    const std::size_t at = text.find("ps_u_of(");
    REQUIRE_MESSAGE(at != std::string::npos, "the program of the particle model has no ps_u_of");
    const std::size_t end = text.find('\n', text.find("static inline float ps_u_of"));
    const std::string line = text.substr(text.find("static inline float ps_u_of"), end - text.find("static inline float ps_u_of"));
    CHECK_MESSAGE(line.find("comp >=") == std::string::npos, "the 3D particle pass guards the velocity component: " << line);
    CHECK_MESSAGE(text.find("comp >= 3u") == std::string::npos, "the 3D program text holds a `comp >= 3u` branch");
    std::uint64_t h = 1469598103934665603ull;
    for (const char c : text) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    const fs::path d = fs::current_path() / "test-output" / "m4_10";
    fs::create_directories(d);
    std::ofstream(d / "particle_text_hash.txt") << std::hex << h << " " << std::dec << text.size() << "\n";
}

namespace {

struct Sample {
    std::vector<float> pts, ids;
};
std::map<std::uint64_t, Sample> read_samples(const fs::path& dir) {
    std::map<std::uint64_t, Sample> m;
    for (const auto& [step, path] : api::vtkhdf_files(dir)) {
        const api::H5 f(path);
        m[step] = {f.floats("/VTKHDF/Points"), f.floats("/VTKHDF/PointData/id")};
    }
    return m;
}

ol::Simulation wall_run(const std::array<std::uint32_t, 3>& blocks, const std::optional<fs::path>& out) {
    ol::Simulation sim = flow_model("one_way", 512, blocks, {32, 10, 1});
    sim.init("u", "0.03, -0.02");
    ol::FaceCondition w;
    w.kind = "Wall";
    sim.boundary("y-", w);
    sim.boundary("y+", w);
    if constexpr (requires { sim.output_particles(std::string(), std::string(), std::vector<std::string>{}, std::uint64_t(1), std::uint32_t(100)); }) {
        if (out) sim.output_particles(out->string(), "particles", std::vector<std::string>{"id"}, 1, 100);
    } else {
        FAIL("Simulation::output_particles is missing");
    }
    PHandle<ol::Simulation> h(sim);
    std::vector<V3> pos;
    for (std::size_t q = 0; q < 64; ++q) pos.push_back({10.0 + 0.1 * static_cast<double>(q % 60), 1.0 + static_cast<double>(q) / 8.0, 0.0});
    h.add(pos, "tracer");
    return sim;
}

bool sample_matches(const Sample& s, const std::vector<V3>& pos, const std::vector<std::uint64_t>& ids, const std::vector<std::uint64_t>& active) {
    const auto test = [&](const std::vector<std::size_t>& keep) {
        if (s.ids.size() != keep.size() || s.pts.size() != 3 * keep.size()) return false;
        for (std::size_t i = 0; i < keep.size(); ++i) {
            if (static_cast<std::uint64_t>(s.ids[i]) != ids[keep[i]]) return false;
            for (std::size_t a = 0; a < 3; ++a)
                if (s.pts[3 * i + a] != static_cast<float>(pos[keep[i]][a])) return false;
        }
        return true;
    };
    std::vector<std::size_t> all, act;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        all.push_back(i);
        if (active[i] != 0) act.push_back(i);
    }
    return test(all) || test(act);
}

}

TEST_CASE("particle output on a 2 x 1 x 1 group with crossings and wall losses: every sample equals the handle at that step and the one-block run") {
    constexpr std::uint64_t steps = 150;
    const fs::path dir = api::out_dir("m410_group_output");
    ol::Simulation grp = wall_run({2, 1, 1}, dir / "grp");
    grp.run(steps);
    ol::Simulation one = wall_run({1, 1, 1}, dir / "one");
    one.run(steps);
    const std::map<std::uint64_t, Sample> sg = read_samples(dir / "grp"), so = read_samples(dir / "one");
    REQUIRE_MESSAGE(sg.size() == steps, "the group wrote " << sg.size() << " sample files for " << steps << " steps (every = 1)");
    REQUIRE(so.size() == steps);
    ol::Simulation ref = wall_run({2, 1, 1}, std::nullopt);
    PHandle<ol::Simulation> h(ref);
    std::size_t bad_handle = 0, bad_one = 0, last_count = 64, crossed = 0;
    std::vector<V3> first = h.positions();
    for (std::uint64_t s = 1; s <= steps; ++s) {
        ref.run(1);
        const std::vector<V3> pos = h.positions();
        const std::vector<std::uint64_t> ids = h.ids(), act = h.active();
        REQUIRE_MESSAGE(sg.count(s) == 1, "no sample of step " << s);
        if (!sample_matches(sg.at(s), pos, ids, act)) ++bad_handle;
        if (sg.at(s).pts != so.at(s).pts || sg.at(s).ids != so.at(s).ids) ++bad_one;
        last_count = sg.at(s).ids.size();
    }
    CHECK_MESSAGE(bad_handle == 0, bad_handle << " of " << steps << " samples differ from the handle's positions and ids at their step");
    CHECK_MESSAGE(bad_one == 0, bad_one << " of " << steps << " samples differ from the one-block run");
    const std::vector<V3> end = h.positions();
    const Counters c = h.counters();
    for (std::size_t i = 0; i < first.size() && i < end.size(); ++i) crossed += (first[i][0] < 16.0) != (std::fmod(end[i][0] + 32.0, 32.0) < 16.0);
    CHECK_MESSAGE(crossed >= 5, "only " << crossed << " particles crossed the cut x = 16");
    CHECK_MESSAGE(c.lost_count[0] > 0, "no particle was lost at a wall (lost at walls = " << c.lost_count[0] << ")");
    (void)last_count;
    CHECK(sg.at(1).pts != sg.at(steps).pts);
}

namespace {

struct Final {
    std::vector<float> rho, u, T;
    std::vector<V3> pos;
    std::vector<std::uint64_t> ids;
    Counters counters;
    std::map<std::uint64_t, Sample> samples;
    std::vector<std::uint64_t> series_steps;
};

ol::Simulation thermal_particle_run(const std::array<std::uint32_t, 3>& blocks, const fs::path& out, const fs::path& ck) {
    ol::Options o = api::opts({24, 12, 1}, "D2Q9", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    o.blocks = blocks;
    ThermalSpec t;
    t.tau = 0.8;
    t.beta = 0.5;
    t.gravity = {0.0, -0.005, 0.0};
    put_thermal(o, t);
    ParticlesSpec p;
    p.capacity = 512;
    put_particles(o, p);
    ol::Simulation sim(std::move(o));
    sim.init("u", "0.03, 0.004*sin(2*pi*x/Nx)");
    sim.init("T", "1+0.3*sin(2*pi*x/Nx)*sin(pi*y/Ny)");
    ol::FaceCondition hot, cold;
    hot.kind = cold.kind = "Wall";
    put_temperature(hot, 1.4);
    sim.boundary("y-", hot);
    sim.boundary("y+", cold);
    if constexpr (requires { sim.output_particles(std::string(), std::string(), std::vector<std::string>{}, std::uint64_t(1), std::uint32_t(100)); }) {
        sim.output_particles(out.string(), "particles", std::vector<std::string>{"id"}, 5, 100);
    } else {
        FAIL("Simulation::output_particles is missing");
    }
    sim.checkpoint(ck, 1000000);
    PHandle<ol::Simulation> h(sim);
    std::vector<V3> pos;
    for (std::size_t q = 0; q < 60; ++q) pos.push_back({1.0 + 0.37 * static_cast<double>(q % 60), 2.0 + 0.125 * static_cast<double>(q % 64), 0.0});
    h.add(std::vector<V3>(pos.begin(), pos.begin() + 30), "force", std::vector<V3>(30, V3{0.0, -1e-5, 0.0}));
    h.add(std::vector<V3>(pos.begin() + 30, pos.end()), "tracer");
    return sim;
}

Final finish(ol::Simulation& sim, const fs::path& out) {
    PHandle<ol::Simulation> h(sim);
    Final f;
    f.rho = floats_of(sim.field_host("rho"));
    f.u = floats_of(sim.field_host("u"));
    f.T = floats_of(sim.field_host("T"));
    f.pos = h.positions();
    f.ids = h.ids();
    f.counters = h.counters();
    f.samples = read_samples(out);
    for (const auto& s : f.samples) f.series_steps.push_back(s.first);
    return f;
}

std::size_t differences(const Final& a, const Final& b) {
    std::size_t d = 0;
    d += !api::same_bytes(api::bytes(a.rho), api::bytes(b.rho)) + !api::same_bytes(api::bytes(a.u), api::bytes(b.u)) + !api::same_bytes(api::bytes(a.T), api::bytes(b.T));
    d += a.pos != b.pos;
    d += a.ids != b.ids;
    d += !(a.counters == b.counters);
    return d;
}

}

TEST_CASE("restart of a Thermal + two-way particle run with the output, on the same and on another partition, equals the uninterrupted run; the series is complete") {
    const fs::path dir = api::out_dir("m410_restart");
    ol::Simulation straight = thermal_particle_run({2, 1, 1}, dir / "a_out", dir / "a_ck");
    straight.run(60);
    const Final ref = finish(straight, dir / "a_out");
    REQUIRE(ref.ids.size() == 60);
    const std::vector<std::uint64_t> want = {5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60};
    CHECK_MESSAGE(ref.series_steps == want, "the uninterrupted run wrote the steps " << ref.series_steps.size() << " (expected 12)");

    const auto restarted = [&](const char* tag, const std::optional<std::array<std::uint32_t, 3>>& on) {
        const fs::path out = dir / (std::string(tag) + "_out"), ck = dir / (std::string(tag) + "_ck");
        {
            ol::Simulation first = thermal_particle_run({2, 1, 1}, out, ck);
            first.run(30);
            first.write_checkpoint();
        }
        ol::RestartOptions ro;
        ro.blocks = on;
        ol::Simulation again = ol::Simulation::restart(ck, {}, ro);
        REQUIRE(again.time() == 30);
        again.run(30);
        return finish(again, out);
    };
    for (const auto& [tag, on] : std::vector<std::pair<const char*, std::optional<std::array<std::uint32_t, 3>>>>{{"b", std::nullopt}, {"c", std::array<std::uint32_t, 3>{1, 1, 1}}}) {
        const Final r = restarted(tag, on);
        CHECK_MESSAGE(differences(ref, r) == 0, "restart '" << tag << "' differs from the uninterrupted run in " << differences(ref, r) << " items (fields, positions, ids, counters)");
        CHECK_MESSAGE(r.series_steps == want, "restart '" << tag << "': the output series has " << r.series_steps.size() << " files, expected steps 5 to 60 once each");
        bool same = r.samples.size() == ref.samples.size();
        for (const auto& [step, s] : ref.samples) same = same && r.samples.count(step) == 1 && r.samples.at(step).pts == s.pts && r.samples.at(step).ids == s.ids;
        CHECK_MESSAGE(same, "restart '" << tag << "': a sample file differs from the uninterrupted run");
        const auto series = api::series_files(dir / (std::string(tag) + "_out"));
        for (const fs::path& sf : series) {
            const std::vector<double> times = api::series_times(sf);
            CHECK_MESSAGE((std::is_sorted(times.begin(), times.end()) && std::adjacent_find(times.begin(), times.end()) == times.end()), "the series file " << sf.string() << " has a duplicate or unordered time");
            CHECK_MESSAGE(times.size() == want.size(), "the series file holds " << times.size() << " times, expected 12");
        }
    }
    const Final half = [&] {
        ol::Simulation s = thermal_particle_run({2, 1, 1}, dir / "d_out", dir / "d_ck");
        s.run(30);
        return finish(s, dir / "d_out");
    }();
    CHECK(half.series_steps.size() == 6);
    CHECK(differences(ref, half) > 0);
}

namespace {
ol::Simulation relax_sim() {
    ol::Options o = api::opts({16, 12, 1}, "D2Q9", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    ThermalSpec t;
    t.tau = 0.8;
    t.beta = 0.2;
    t.gravity = {0.0, -0.01, 0.0};
    put_thermal(o, t);
    ol::Simulation sim(std::move(o));
    sim.init("T", "1+0.2*sin(2*pi*x/Nx)*sin(pi*y/Ny)");
    ol::FaceCondition hot, cold;
    hot.kind = cold.kind = "Wall";
    put_temperature(hot, 1.5);
    sim.boundary("y-", hot);
    sim.boundary("y+", cold);
    return sim;
}
std::vector<float> after_parameter(const std::string& name, double value, bool change) {
    ol::Simulation sim = relax_sim();
    sim.run(10);
    if (change) sim.set_parameter(name, {value});
    sim.run(10);
    return floats_of(sim.field_host("T"));
}
}

TEST_CASE("F9 set_parameter alpha and tau after finalisation change the thermal relaxation like tau_T; control: no change") {
    const double tau1 = 0.65, cs2 = turbolbm::lattice("d2q5").cs2, alpha1 = (tau1 - 0.5) * cs2;
    const std::vector<float> oracle = after_parameter("tau_T", tau1, true), unchanged = after_parameter("tau_T", tau1, false);
    REQUIRE_MESSAGE(!api::same_bytes(api::bytes(oracle), api::bytes(unchanged)), "the oracle does not see tau_T: the case is vacuous");
    const std::vector<float> by_tau = after_parameter("tau", tau1, true);
    CHECK_MESSAGE(api::same_bytes(api::bytes(by_tau), api::bytes(oracle)), "set_parameter('tau', " << tau1 << ") does not give the run with tau_T = " << tau1);
    const std::vector<float> by_alpha = after_parameter("alpha", alpha1, true);
    CHECK_MESSAGE(api::same_bytes(api::bytes(by_alpha), api::bytes(oracle)), "set_parameter('alpha', " << alpha1 << ") does not give the run with tau_T = alpha / cs^2 + 1/2 = " << tau1);
    ol::Simulation sim = relax_sim();
    sim.run(1);
    const api::Thrown t = refused([&] { sim.set_parameter("tau", {0.5}); });
    REQUIRE_MESSAGE(t.thrown, "set_parameter('tau', 0.5) was accepted");
    CHECK_MESSAGE(api::has(t.message, "EXT-18"), t.message);
}
