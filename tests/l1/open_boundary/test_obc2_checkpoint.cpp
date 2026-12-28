#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>

#include "obc_2_rig.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

struct State {
    std::vector<std::byte> f;
    Field rho, u;
    std::vector<std::byte> celltype;
    std::uint64_t step = 0;
};

State capture(ol::Simulation& sim, const std::string& storage) {
    State s;
    const Raw raw = read_raw(sim, storage);
    s.f = raw.f;
    s.step = raw.step;
    s.rho = read_field(sim, "rho");
    s.u = read_field(sim, "u");
    s.celltype = sim.field_host("celltype").bytes;
    return s;
}

std::size_t differing_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
std::size_t differing_floats(const Field& a, const Field& b) {
    if (a.v.size() != b.v.size()) return a.v.size() + b.v.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.v.size(); ++i) d += bits(a.v[i]) != bits(b.v[i]) ? 1u : 0u;
    return d;
}
struct Diff {
    std::size_t slots, rho, u, celltype;
    std::size_t total() const { return slots + rho + u + celltype; }
};
Diff diff(const State& a, const State& b) { return {differing_bytes(a.f, b.f), differing_floats(a.rho, b.rho), differing_floats(a.u, b.u), differing_bytes(a.celltype, b.celltype)}; }

}

TEST_CASE("checkpoint round trip: a restart is bit-identical, a changed face parameter after the restore is not") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        const fs::path root = out_dir("obc2_checkpoint") / storage;
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::create_directories(root);

        Box b;
        b.shape = {24, 16, 8};
        b.storage = storage;
        b.faces = twin_jet_faces(open_face(0.4, 24.0));
        b.rho = kWavesRho;
        b.u = kWavesU;
        b.extra = [&](ol::Simulation& sim) { sim.checkpoint(root, 1000000); };
        State a;
        {
            ol::Simulation sim = make(b);
            sim.run(100);
            sim.write_checkpoint();
            sim.run(100);
            a = capture(sim, storage);
        }
        REQUIRE(a.step == 200u);

        {
            ol::Simulation r = ol::Simulation::restart(root);
            REQUIRE(r.time() == 100u);
            r.run(100);
            const State s = capture(r, storage);
            const Diff d = diff(a, s);
            CHECK_MESSAGE(d.total() == 0u, "slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", cell types " << d.celltype << " differ after the restart");
        }
        {
            ol::Simulation r = ol::Simulation::restart(root);
            ob::FaceParams p;
            p.sigma = 0.4;
            p.length = 24.0;
            const double k1 = ob::k1(p, 24.0);
            r.set_parameter("open_k1", {k1, k1, k1, 4.0 * k1, k1, k1});
            r.run(100);
            const State s = capture(r, storage);
            const Diff d = diff(a, s);
            CHECK_MESSAGE(d.slots + d.rho + d.u > 0u, "a four times larger open_k1 on y+ changed nothing: the comparison cannot fail");
            CHECK_MESSAGE(d.celltype == 0u, "the cell types changed");
        }
    }
}

TEST_CASE("checkpoint round trip, odd step: a checkpoint after 101 steps restarts bit-identically, a flipped parity of the population set does not") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        const fs::path root = out_dir("obc2_checkpoint_odd") / storage;
        const fs::path flipped_root = out_dir("obc2_checkpoint_odd") / (std::string(storage) + "_flipped");
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::remove_all(flipped_root, ec);
        fs::create_directories(root);

        Box b;
        b.shape = {24, 16, 8};
        b.storage = storage;
        b.faces = twin_jet_faces(open_face(0.4, 24.0));
        b.rho = kWavesRho;
        b.u = kWavesU;
        b.extra = [&](ol::Simulation& sim) { sim.checkpoint(root, 1000000); };
        State a;
        {
            ol::Simulation sim = make(b);
            sim.run(101);
            sim.write_checkpoint();
            sim.run(100);
            a = capture(sim, storage);
            namespace ck = turbolbm::sim::ckpt;
            ck::Loaded l = ck::read(root);
            REQUIRE(l.states.size() == 1u);
            REQUIRE(l.meta.step == 101u);
            bool flipped = false;
            for (auto& p : l.states[0].parity)
                if (p.first == "f") {
                    p.second = static_cast<std::uint8_t>(p.second ^ 1u);
                    flipped = true;
                }
            REQUIRE(flipped);
            ck::write(flipped_root, l.meta, std::span<const turbolbm::sim::RawState>(l.states.data(), 1), ol::SimulationTestAccess::impl(sim).engine->registry(), 2);
        }
        REQUIRE(a.step == 201u);

        {
            ol::Simulation r = ol::Simulation::restart(root);
            REQUIRE(r.time() == 101u);
            r.run(100);
            const State s = capture(r, storage);
            const Diff d = diff(a, s);
            CHECK_MESSAGE(d.total() == 0u, "slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", cell types " << d.celltype << " differ after the restart from an odd step");
        }
        {
            ol::Simulation r = ol::Simulation::restart(flipped_root);
            r.run(100);
            const State s = capture(r, storage);
            const Diff d = diff(a, s);
            CHECK_MESSAGE(d.slots + d.rho + d.u > 0u, "a flipped parity of the population set changed nothing: the comparison cannot fail");
        }
    }
}

TEST_SUITE_END();
