#include "m6_1a_rig.hpp"

#include "sim/core/blocks.hpp"

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

Thrown build(std::array<std::uint32_t, 3> global, std::vector<std::uint32_t> cut_x, std::vector<std::uint32_t> device_of_block, bool request) {
    be::Device* devs[1] = {&be::test_device()};
    sm::BlockGroupConfig bc;
    bc.model = plain_config();
    bc.partition.global = global;
    bc.partition.cuts = {cut_x, std::vector<std::uint32_t>{}, std::vector<std::uint32_t>{}};
    bc.partition.periodic = {true, true, true};
    bc.partition.devices = 1;
    bc.partition.device_of_block = std::move(device_of_block);
    if (request) REQUIRE_MESSAGE(request_halos(bc.model, {{"celltype", 2, md::HaloShape::full}}), kNoHalos);
    return catch_error([&] { sm::BlockGroup g(std::span<be::Device* const>(devs, 1), modules(), bc); });
}

}

TEST_CASE("refusal scope: other partition errors keep their original message with a request; the thin axis names their requirement codes") {
    struct Row {
        const char* what;
        std::array<std::uint32_t, 3> global;
        std::vector<std::uint32_t> cut_x, device_of_block;
    };
    const Row rows[] = {{"device_of_block with 3 entries for 2 blocks", {8, 8, 8}, {4}, {0, 0, 0}}, {"cut 0 is not inside the axis", {8, 8, 8}, {0}, {}}};
    for (const Row& r : rows) {
        INFO(r.what);
        const Thrown plain = build(r.global, r.cut_x, r.device_of_block, false);
        const Thrown with = build(r.global, r.cut_x, r.device_of_block, true);
        REQUIRE_MESSAGE(plain.thrown, "the control partition was accepted");
        REQUIRE(with.thrown);
        CHECK_MESSAGE(with.what == plain.what, "with the request: " << with.what << " | without: " << plain.what);
        CHECK_MESSAGE(!has(with.what, "raised by graphics"), with.what);
        CHECK_MESSAGE(!has(with.what, "by graphics"), with.what);
        CHECK_MESSAGE(!has(with.what, "GFX-14"), with.what);
        CHECK_MESSAGE(!has(with.what, "GFX-26"), with.what);
    }
    const Thrown thin = build({3, 8, 8}, {2}, {}, true);
    REQUIRE(thin.thrown);
    CHECK_MESSAGE(has(thin.what, "DEV-15"), thin.what);
    CHECK_MESSAGE(has(thin.what, "GFX-14"), thin.what);
    CHECK_MESSAGE(has(thin.what, "GFX-26"), thin.what);
}
