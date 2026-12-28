#include "m6_1a_rig.hpp"

#include "sim/core/blocks.hpp"

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

std::unique_ptr<sm::BlockGroup> group(std::uint32_t nx, bool request) {
    be::Device* devs[1] = {&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = plain_config();
    bc.partition.global = {nx, 8, 8};
    bc.partition.cuts = {std::vector<std::uint32_t>{2}, std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{}};
    bc.partition.periodic = {true, true, true};
    bc.partition.devices = 1;
    if (request) REQUIRE_MESSAGE(request_halos(bc.model, {{"celltype", 2, md::HaloShape::full}}), kNoHalos);
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs, 1), modules(), bc);
}

}

TEST_CASE("thin split axis: 3 x 8 x 8 split 2 x 1 x 1 is refused with the request naming their requirement codes, accepted without it") {
    {
        std::unique_ptr<sm::BlockGroup> g;
        CHECK_NOTHROW(g = group(3, false));
        REQUIRE(g != nullptr);
        CHECK(g->size() == 2);
    }
    {
        std::unique_ptr<sm::BlockGroup> g;
        CHECK_NOTHROW(g = group(4, true));
    }
    std::unique_ptr<sm::BlockGroup> g;
    const Thrown t = catch_error([&] { g = group(3, true); });
    CHECK_MESSAGE(t.thrown, "the thin partition was accepted with a halo width of 2");
    CHECK(g == nullptr);
    CHECK_MESSAGE(has(t.what, "DEV-15"), t.what);
    CHECK_MESSAGE(has(t.what, "GFX-14"), t.what);
}
