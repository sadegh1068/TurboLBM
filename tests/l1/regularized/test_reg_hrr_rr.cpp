#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

TEST_CASE("b HRR at sigma = 1 equals RR bit for bit (f32, with and without force); sigma = 0.999 does not") {
    for (const char* storage : {"f32"})
        for (const bool force : {false, true}) {
            INFO(std::string(storage) << (force ? " with force" : " without force"));
            Setup s = reg_box(storage);
            if (force) s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
            State rr, hrr1, hrr_off;
            {
                ol::Simulation sim = make_reg(s, "RR");
                sim.run(300);
                rr = capture(sim, storage, false);
            }
            {
                ol::Simulation sim = make_reg(s, "HRR", 1.0);
                sim.run(300);
                hrr1 = capture(sim, storage, true);
                CHECK_MESSAGE(nonzero_bits(hrr1.reg_s) > 0u, "reg_s is zero after 300 steps: the strain pass did not run, the comparison is not the one of REG-9 b");
            }
            {
                ol::Simulation sim = make_reg(s, "HRR", 0.999);
                sim.run(300);
                hrr_off = capture(sim, storage, true);
            }
            REQUIRE(rr.step == 300u);
            const std::size_t slots = differing_bytes(rr.f, hrr1.f);
            CHECK_MESSAGE(slots == 0u, slots << " bytes of the raw slots differ between HRR at sigma = 1 and RR");
            CHECK(differing_floats(rr.rho.v, hrr1.rho.v) == 0u);
            CHECK(differing_floats(rr.u.v, hrr1.u.v) == 0u);
            double umax = 0.0;
            for (const float v : rr.u.v) umax = std::max(umax, static_cast<double>(std::fabs(v)));
            CHECK(umax > 1e-3);
            const std::size_t off = differing_bytes(rr.f, hrr_off.f);
            CHECK_MESSAGE(off > 0u, "HRR at sigma = 0.999 equals RR in every slot: the bit-identity check cannot fail");
        }
}
