#include <string>
#include <vector>

#include "front.hpp"
#include "sim/api/support.hpp"

namespace {

using namespace m410;
namespace fs = std::filesystem;

template <class S>
void declare_output(S& sim, const fs::path& dir, std::uint64_t every, std::uint32_t flush) {
    if constexpr (requires { sim.output_particles(dir.string(), std::string("particles"), std::vector<std::string>{"id"}, every, flush); }) {
        sim.output_particles(dir.string(), "particles", std::vector<std::string>{"id"}, every, flush);
    } else {
        FAIL("Simulation::output_particles(path, set, attributes, every, flush) is missing (interface F8 of tests/l1/thermal_particles_api/test_m410_output.cpp)");
    }
}

ol::Simulation model(bool with_particles = true) {
    ol::Options o = api::opts({16, 12, 1}, "D2Q9", 0.1);
    o.collision.kind = "SRT";
    o.health = false;
    if (with_particles) {
        ParticlesSpec p;
        p.coupling = "one_way";
        p.capacity = 512;
        put_particles(o, p);
    }
    ol::Simulation sim(std::move(o));
    sim.init("u", "0.03, 0.01*sin(2*pi*x/Nx)");
    return sim;
}

std::vector<V3> cloud(std::size_t n) {
    std::vector<V3> v;
    for (std::size_t q = 0; q < n; ++q) v.push_back({2.0 + 0.25 * static_cast<double>(q % 40), 2.0 + 0.5 * static_cast<double>(q / 40 % 16), 0.0});
    return v;
}

struct Traffic {
    std::uint64_t calls = 0, bytes = 0;
};
Traffic window(ol::Simulation& sim, std::uint64_t steps) {
    turbolbm::backend::Device& dev = *turbolbm::sim::api::open_device(turbolbm_test::test_devices());
    sim.run(1);
    const turbolbm::backend::TransferStats a = dev.transfer_stats();
    sim.run(steps);
    const turbolbm::backend::TransferStats b = dev.transfer_stats();
    return {b.to_host_calls - a.to_host_calls, b.to_host_bytes - a.to_host_bytes};
}

}

TEST_CASE("ParticlesOutput flush range 100 to 1000, default 1000") {
    const fs::path dir = api::out_dir("m410_flush_range");
    for (const std::uint32_t f : {100u, 1000u}) {
        ol::Simulation sim = model();
        declare_output(sim, dir / ("ok" + std::to_string(f)), 1, f);
        CHECK_NOTHROW(sim.finalize());
    }
    for (const std::uint32_t f : {0u, 99u, 1001u, 5000u}) {
        const api::Thrown t = refused([&] {
            ol::Simulation sim = model();
            declare_output(sim, dir / ("bad" + std::to_string(f)), 1, f);
            sim.finalize();
        });
        REQUIRE_MESSAGE(t.thrown, "flush = " << f << " was accepted");
        CHECK_MESSAGE((api::has(t.message, "IO-26") || api::has(t.message, "flush")), t.message);
    }
}

TEST_CASE("ParticlesOutput: samples are batched on the device, host transfers are per flush and not per sample; control: no output has no extra transfers") {
    constexpr std::uint64_t steps = 350;
    const fs::path dir = api::out_dir("m410_output_traffic");
    ol::Simulation plain = model();
    PHandle<ol::Simulation> hp(plain);
    hp.add(cloud(120));
    const Traffic base = window(plain, steps);

    ol::Simulation f100 = model();
    declare_output(f100, dir / "f100", 1, 100);
    PHandle<ol::Simulation> h1(f100);
    h1.add(cloud(120));
    const Traffic t100 = window(f100, steps);

    ol::Simulation f1000 = model();
    declare_output(f1000, dir / "f1000", 1, 1000);
    PHandle<ol::Simulation> h2(f1000);
    h2.add(cloud(120));
    const Traffic t1000 = window(f1000, steps);

    const std::uint64_t extra100 = t100.calls - base.calls, extra1000 = t1000.calls - base.calls;
    INFO("reads: no output " << base.calls << ", flush 100 " << t100.calls << ", flush 1000 " << t1000.calls);
    CHECK_MESSAGE((t100.calls >= base.calls && t1000.calls >= base.calls), "the output removed transfers");
    CHECK_MESSAGE(extra1000 >= 1, "no flush read in the window of the run with flush 1000 (the output is vacuous or flushes only after the window)");
    CHECK_MESSAGE(extra100 >= 3, "flush 100 over 350 samples did not flush at least 3 times (extra reads " << extra100 << ")");
    CHECK_MESSAGE(extra100 <= 12 * std::max<std::uint64_t>(extra1000, 1), "the reads grow faster than the number of flushes: " << extra100 << " with flush 100 against " << extra1000 << " with flush 1000");
    CHECK_MESSAGE(extra100 < steps / 2, "reads per sample: " << extra100 << " extra reads for " << steps << " samples");
    const auto files = api::vtkhdf_files(dir / "f100");
    CHECK_MESSAGE(files.size() >= steps, "files of the output: " << files.size() << ", expected one per sample (" << steps << ")");
}

TEST_CASE("ParticlesOutput: a sample holds the positions and the ids of the handle at its step") {
    const fs::path dir = api::out_dir("m410_output_content");
    ol::Simulation sim = model();
    declare_output(sim, dir, 5, 100);
    PHandle<ol::Simulation> h(sim);
    h.add(cloud(60));
    sim.run(50);
    const std::vector<V3> pos = h.positions();
    const std::vector<std::uint64_t> ids = h.ids();
    const auto files = api::vtkhdf_files(dir);
    REQUIRE_MESSAGE(files.count(50) == 1, "no sample file of step 50 (" << files.size() << " files)");
    const api::H5 f(files.at(50));
    const std::vector<float> pts = f.floats("/VTKHDF/Points");
    REQUIRE(pts.size() == 3 * pos.size());
    std::size_t bad = 0;
    for (std::size_t i = 0; i < pos.size(); ++i)
        for (std::size_t a = 0; a < 3; ++a) bad += pts[3 * i + a] != static_cast<float>(pos[i][a]);
    CHECK_MESSAGE(bad == 0, bad << " coordinates of the sample differ from the handle's positions");
    const std::vector<float> idf = f.floats("/VTKHDF/PointData/id");
    REQUIRE(idf.size() == ids.size());
    std::size_t badid = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) badid += static_cast<std::uint64_t>(idf[i]) != ids[i];
    CHECK_MESSAGE(badid == 0, badid << " ids of the sample differ from the handle's ids");
    const api::H5 f5(files.at(5));
    const std::vector<float> pts5 = f5.floats("/VTKHDF/Points");
    CHECK_MESSAGE(pts5 != pts, "the samples of step 5 and step 50 are equal: the particles did not move or the sample is stale");
}
