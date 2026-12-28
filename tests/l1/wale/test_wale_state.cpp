#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

using namespace turbolbm_sgw2;

namespace {

struct State {
    std::vector<std::byte> f;
    Field rho, u;
    std::vector<float> nu;
    std::uint64_t step = 0;
};

State capture(ol::Simulation& sim, const std::string& storage) {
    State s;
    const Raw raw = read_raw(sim, storage);
    s.f = raw.f;
    s.step = raw.step;
    s.rho = read_field(sim, "rho");
    s.u = read_field(sim, "u");
    s.nu = read_nu(sim);
    return s;
}

struct Diff {
    std::size_t slots, rho, u, nu;
    std::size_t total() const { return slots + rho + u + nu; }
};
Diff diff(const State& a, const State& b) { return {differing_bytes(a.f, b.f), differing_floats(a.rho.v, b.rho.v), differing_floats(a.u.v, b.u.v), differing_floats(a.nu, b.nu)}; }

void upload_nu(ol::Simulation& sim, const std::vector<float>& values) {
    const ol::FieldArray base = sim.field_host("wale_nu_t");
    ol::FieldArray edited = base;
    REQUIRE(edited.bytes.size() == values.size() * sizeof(float));
    std::memcpy(edited.bytes.data(), values.data(), edited.bytes.size());
    sim.field_upload("wale_nu_t", base, edited);
}

std::size_t nonzero(const std::vector<float>& v) {
    std::size_t n = 0;
    for (const float x : v) n += bits(x) != 0u ? 1u : 0u;
    return n;
}

}

TEST_CASE("determinism: run(100) equals run(50), reads, run(50) bit for bit; two runs are bit-identical; zeroing wale_nu_t between the halves differs") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        const Setup s = box_of_test_2(storage);
        State a, a2;
        {
            ol::Simulation sim = make(s);
            sim.run(100);
            a = capture(sim, storage);
        }
        REQUIRE(a.step == 100u);
        REQUIRE_MESSAGE(nonzero(a.nu) > 0u, "wale_nu_t is zero after 100 steps: the comparison cannot fail");
        {
            ol::Simulation sim = make(s);
            sim.run(100);
            a2 = capture(sim, storage);
            const Diff d = diff(a, a2);
            CHECK_MESSAGE(d.total() == 0u, "two runs differ: slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", wale_nu_t " << d.nu);
        }
        {
            ol::Simulation sim = make(s);
            sim.run(50);
            (void)read_field(sim, "rho");
            (void)read_field(sim, "u");
            (void)read_nu(sim);
            sim.run(50);
            const State b = capture(sim, storage);
            const Diff d = diff(a, b);
            CHECK_MESSAGE(d.total() == 0u, "a read in the middle changes the run: slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", wale_nu_t " << d.nu);
        }
        {
            ol::Simulation sim = make(s);
            sim.run(50);
            const std::vector<float> before = read_nu(sim);
            REQUIRE_MESSAGE(nonzero(before) > 0u, "wale_nu_t is zero at step 50");
            upload_nu(sim, std::vector<float>(before.size(), 0.0f));
            sim.run(50);
            const State c = capture(sim, storage);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.total() > 0u, "zeroing wale_nu_t between the halves changed nothing: wale_nu_t is not state, or the comparison cannot fail");
        }
    }
}

TEST_CASE("checkpoint round trip: a restart from an odd step is bit-identical, recomputing wale_nu_t at the restore or flipping the parity is not") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        const fs::path root = out_dir("wale_checkpoint") / storage;
        const fs::path flipped_root = out_dir("wale_checkpoint") / (std::string(storage) + "_flipped");
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::remove_all(flipped_root, ec);
        fs::create_directories(root);
        Setup s = box_of_test_2(storage);
        s.extra = [&](ol::Simulation& sim) { sim.checkpoint(root, 1000000); };
        State a;
        {
            ol::Simulation sim = make(s);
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
        REQUIRE(nonzero(a.nu) > 0u);

        {
            ol::Simulation r = ol::Simulation::restart(root);
            REQUIRE(r.time() == 101u);
            r.run(100);
            const State b = capture(r, storage);
            const Diff d = diff(a, b);
            CHECK_MESSAGE(d.total() == 0u, "slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", wale_nu_t " << d.nu << " differ after the restart from the odd step");
        }
        {
            ol::Simulation r = ol::Simulation::restart(root);
            const Cells ct = read_cells(r);
            const Field u = read_field(r, "u");
            const std::vector<double> host = host_nu(u, ct, periodic_of(s.faces), 3, 0.5);
            const std::vector<float> restored = read_nu(r);
            std::vector<float> recomputed(host.size());
            for (std::size_t n = 0; n < host.size(); ++n) recomputed[n] = static_cast<float>(host[n]);
            REQUIRE_MESSAGE(differing_floats(restored, recomputed) > 0u, "the recomputed wale_nu_t equals the restored one: the control cannot fail");
            upload_nu(r, recomputed);
            r.run(100);
            const State c = capture(r, storage);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.total() > 0u, "recomputing wale_nu_t from the restored velocity changed nothing: the field is not needed in the checkpoint, or the comparison cannot fail");
        }
        {
            ol::Simulation r = ol::Simulation::restart(flipped_root);
            r.run(100);
            const State c = capture(r, storage);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.slots + d.rho + d.u + d.nu > 0u, "a flipped parity of the population set changed nothing: the comparison cannot fail");
        }
    }
}
