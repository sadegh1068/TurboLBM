#include <ostream>

#include <doctest/doctest.h>

#include <cmath>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

TEST_CASE("rig: moments of the decoded incoming view equal the fields the device writes (periodic box, no open face)") {
    struct Row {
        const char* storage;
        const char* streaming;
        double tol;
    };
    const Row rows[] = {{"f32", "", 2e-6}, {"f32", "streaming.two_array", 2e-6}, {"f16s", "", 2e-6}, {"f16c", "", 2e-6}};
    for (const Row& row : rows) {
        INFO(row.storage << " " << row.streaming);
        Box b;
        b.shape = {8, 6, 4};
        b.storage = row.storage;
        b.streaming = row.streaming;
        b.rho = "1 + 0.02*sin(2*pi*x/8)*cos(2*pi*y/6)";
        b.u = "0.03*sin(2*pi*y/6), 0.02*cos(2*pi*x/8), 0.01*sin(2*pi*z/4)";
        ol::Simulation sim = make(b);
        sim.run(3);
        const Raw raw = read_raw(sim, row.storage, std::string(row.streaming) == "streaming.two_array");
        REQUIRE(raw.step == 3u);
        const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
        double worst = 0.0;
        for (std::uint32_t k = 0; k < 4; ++k)
            for (std::uint32_t j = 0; j < 6; ++j)
                for (std::uint32_t i = 0; i < 8; ++i) {
                    const Mom m = moments_in(raw, cell_index(b.shape, i, j, k));
                    worst = std::max(worst, std::fabs(m.rho - rho(0, i, j, k)));
                    for (std::uint32_t a = 0; a < 3; ++a) worst = std::max(worst, std::fabs(m.u[a] - u(a, i, j, k)));
                }
        CHECK_MESSAGE(worst <= row.tol, "largest difference " << worst);
        CHECK(nonzero_slots(raw) > 0u);
    }
}

TEST_SUITE_END();
