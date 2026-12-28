#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

using namespace turbolbm_rgl2;

namespace {

Setup hrr_box(const char* storage) { return reg_box(storage); }

}

TEST_CASE("determinism: run(100) equals run(50), reads, run(50) bit for bit; two runs are bit-identical; zeroing reg_s between the halves differs") {
    for (const char* storage : {"f32"}) {
        INFO(std::string(storage));
        const Setup s = hrr_box(storage);
        State a, a2;
        {
            ol::Simulation sim = make_reg(s, "HRR", 0.9);
            sim.run(100);
            a = capture(sim, storage, true);
        }
        REQUIRE(a.step == 100u);
        REQUIRE_MESSAGE(nonzero_bits(a.reg_s) > 0u, "reg_s is zero after 100 steps: the comparison cannot fail");
        {
            ol::Simulation sim = make_reg(s, "HRR", 0.9);
            sim.run(100);
            a2 = capture(sim, storage, true);
            const Diff d = diff(a, a2);
            CHECK_MESSAGE(d.total() == 0u, "two runs differ: slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", reg_s " << d.reg_s);
        }
        {
            ol::Simulation sim = make_reg(s, "HRR", 0.9);
            sim.run(50);
            (void)read_field(sim, "rho");
            (void)read_field(sim, "u");
            (void)read_reg_s(sim);
            sim.run(50);
            const State b = capture(sim, storage, true);
            const Diff d = diff(a, b);
            CHECK_MESSAGE(d.total() == 0u, "a read in the middle changes the run: slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", reg_s " << d.reg_s);
        }
        {
            ol::Simulation sim = make_reg(s, "HRR", 0.9);
            sim.run(50);
            REQUIRE_MESSAGE(nonzero_bits(read_reg_s(sim)) > 0u, "reg_s is zero at step 50");
            upload_zero_reg_s(sim);
            sim.run(50);
            const State c = capture(sim, storage, true);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.total() > 0u, "zeroing reg_s between the halves changed nothing: reg_s is not state, or the comparison cannot fail");
        }
    }
}

TEST_CASE("checkpoint round trip: a restart from an odd step is bit-identical, zeroing reg_s after the restore or flipping the parity is not") {
    for (const char* storage : {"f32"}) {
        INFO(std::string(storage));
        const fs::path root = out_dir("reg_checkpoint") / storage;
        const fs::path flipped_root = out_dir("reg_checkpoint") / (std::string(storage) + "_flipped");
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::remove_all(flipped_root, ec);
        fs::create_directories(root);
        Setup s = hrr_box(storage);
        s.extra = [&](ol::Simulation& sim) { sim.checkpoint(root, 1000000); };
        State a;
        {
            ol::Simulation sim = make_reg(s, "HRR", 0.9);
            sim.run(101);
            sim.write_checkpoint();
            sim.run(100);
            a = capture(sim, storage, true);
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
        REQUIRE(nonzero_bits(a.reg_s) > 0u);

        {
            ol::Simulation r = ol::Simulation::restart(root);
            REQUIRE(r.time() == 101u);
            r.run(100);
            const State b = capture(r, storage, true);
            const Diff d = diff(a, b);
            CHECK_MESSAGE(d.total() == 0u, "slots " << d.slots << " bytes, rho " << d.rho << ", u " << d.u << ", reg_s " << d.reg_s << " differ after the restart from the odd step");
        }
        {
            ol::Simulation r = ol::Simulation::restart(root);
            REQUIRE_MESSAGE(nonzero_bits(read_reg_s(r)) > 0u, "the restored reg_s is zero: the control cannot fail");
            upload_zero_reg_s(r);
            r.run(100);
            const State c = capture(r, storage, true);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.total() > 0u, "zeroing reg_s after the restore changed nothing: reg_s is not needed in the checkpoint, or the comparison cannot fail");
        }
        {
            ol::Simulation r = ol::Simulation::restart(flipped_root);
            r.run(100);
            const State c = capture(r, storage, true);
            const Diff d = diff(a, c);
            CHECK_MESSAGE(d.total() > 0u, "a flipped parity of the population set changed nothing: the comparison cannot fail");
        }
    }
}
