#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "sim/refine/regrid_plan.hpp"

using turbolbm::sim::refine::default_capacity;
using turbolbm::sim::refine::memory_advice;
using turbolbm::sim::refine::tile_budget;
using turbolbm::sim::refine::TileDemand;
using turbolbm::sim::refine::TileMemory;

TEST_CASE("amr default capacity: all candidates that fit, else one share for every level") {
    const std::vector<TileDemand> d = {{100, 400, 1000, 500}, {400, 400, 1000, 500}};   // 500 000 bytes
    using V = std::vector<std::uint32_t>;
    const auto with = [&](std::uint64_t root, std::uint64_t device, std::uint64_t max_alloc, bool cpu) { return default_capacity(d, TileMemory{root, device, max_alloc, cpu}); };
    CHECK(with(0, 1000000, 0, false) == V{100, 400});
    CHECK(with(0, 999998, 0, false) == V{99, 399});
    CHECK(with(0, 1000000, 0, true) == V{50, 200});            // a quarter
    CHECK(with(250000, 1000000, 0, false) == V{50, 200});      // the root counts
    CHECK(with(0, 10000, 0, false) == V{4, 4});
    CHECK(with(500000, 1000000, 0, false) == V{4, 4});         // the root uses the whole budget, and more than it: the check of the engine refuses what does not fit
    CHECK(with(900000, 1000000, 0, false) == V{4, 4});
    CHECK(tile_budget(TileMemory{900000, 1000000, 0, false}) == 0);
    CHECK(with(0, 1000000, 100000, false) == V{100, 200});     // 200 tiles of 500 bytes in one buffer
    CHECK(default_capacity(std::vector<TileDemand>{{3, 400, 1000, 500}}, TileMemory{}) == V{3});
    // Sums above 2^32: 4096 and 32768 tiles of 4 MiB are 144 GiB; 36 GiB for the tiles are a quarter of it.
    const std::vector<TileDemand> big = {{4096, 46656, 4ull << 20, 3ull << 20}, {32768, 46656, 4ull << 20, 3ull << 20}};
    CHECK(default_capacity(big, TileMemory{4ull << 30, 80ull << 30, 0, false}) == V{1024, 8192});
    CHECK(default_capacity(big, TileMemory{4ull << 30, 80ull << 30, 6ull << 30, false}) == V{1024, 2048});
    CHECK(default_capacity(std::vector<TileDemand>{{1u << 20, 46656, 1, 1}}, TileMemory{0, 1ull << 40, 0, false}) == V{0xfffffffeu / 46656u});   // 32-bit cell indices
    CHECK(default_capacity(std::vector<TileDemand>{{1u << 20, 144, 1, 1}}, TileMemory{0, 1ull << 40, 0, false}) == V{1u << 19});                          // the number of a slot has 19 bits
}

TEST_CASE("amr memory advice: an error for lack of device memory names the ways to need less, every other error stays as it is") {
    for (const char* e : {"clCreateBuffer failed: CL_MEM_OBJECT_ALLOCATION_FAILURE (-4)", "clEnqueueNDRangeKernel failed: CL_OUT_OF_RESOURCES (-5)", "clFinish failed: CL_OUT_OF_HOST_MEMORY (-6)",
                          "refined model needs 9 bytes across all patches and couplers, exceeding device VRAM of 8 bytes"}) {
        CAPTURE(e);
        const std::string more = memory_advice(e);
        for (const char* way : {"`max_tiles`", "fewer levels", "`region`"}) CHECK(more.find(way) != std::string::npos);
    }
    for (const char* e : {"", "clBuildProgram failed: CL_BUILD_PROGRAM_FAILURE (-11)", "the state is not finite"}) CHECK(memory_advice(e).empty());
}
