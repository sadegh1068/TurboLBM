#include <doctest/doctest.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "m57_rig.hpp"
#include "model/gen_storage/selftest.hpp"

namespace om = turbolbm::model;
namespace be = turbolbm::backend;

namespace {

template <class F>
std::optional<F> rt_fault() {
    if constexpr (requires { F::storage_round_trip_truncates; }) return F::storage_round_trip_truncates;
    else return std::nullopt;
}

bool any_has(const std::vector<std::string>& v, const char* needle) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.find(needle) != std::string::npos; });
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : "; ") + x;
    return s;
}

void check_alone(const std::vector<std::string>& failures, const char* what) {
    CHECK_MESSAGE(any_has(failures, "ROUND"), what << ": no failure names ROUND: " << join(failures));
    CHECK_MESSAGE(!any_has(failures, "(stored)"), what << ": a stored-pattern vector fails (the accessor is not intact): " << join(failures));
    CHECK_MESSAGE(!any_has(failures, "(decoded)"), what << ": a decoded vector fails: " << join(failures));
    CHECK_MESSAGE(!any_has(failures, "round trip ("), what << ": the accessor's own round trip fails: " << join(failures));
}

}

TEST_CASE("T5 f16s: the self-test checks f_ROUND against store-then-load; a fault in the round-trip function alone is detected and named (software variant throws, hardware variant falls back)") {
    be::Device& dev = be::test_device();
    const std::optional<om::F16sFault> fault = rt_fault<om::F16sFault>();
    REQUIRE_MESSAGE(fault.has_value(), "om::F16sFault has no enumerator storage_round_trip_truncates (fails until the self-test of <s>_ROUND exists)");
    const om::F16sSelfTest clean = om::select_f16s_variant(dev, om::F16sFault::none, om::F16sVariant::software);
    CHECK(clean.variant == om::F16sVariant::software);
    CHECK(clean.hardware_failures.empty());
    try {
        (void)om::select_f16s_variant(dev, *fault, om::F16sVariant::software);
        FAIL("the software variant with a faulty round-trip function passed the self-test");
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        CHECK_MESSAGE(what.find("ROUND") != std::string::npos, "the failure does not name ROUND: " << what);
        CHECK_MESSAGE((what.find("(stored)") == std::string::npos && what.find("(decoded)") == std::string::npos), "the accessor vectors fail too: " << what);
    }
    if (!dev.info().half_storage) {
        MESSAGE("hardware half SKIPPED on '" << dev.info().name << "': the device has no half storage");
    } else {
        const om::F16sSelfTest hw = om::select_f16s_variant(dev, om::F16sFault::none, om::F16sVariant::hardware);
        if (hw.variant != om::F16sVariant::hardware) {
            MESSAGE("hardware half SKIPPED on '" << dev.info().name << "': the clean hardware accessor does not pass its own self-test: " << join(hw.hardware_failures));
        } else {
            const om::F16sSelfTest f = om::select_f16s_variant(dev, *fault, om::F16sVariant::hardware);
            CHECK(f.variant == om::F16sVariant::software);
            CHECK(f.hardware_tried);
            check_alone(f.hardware_failures, "f16s hardware");
        }
    }
}

TEST_CASE("T5 f16c: the self-test checks f_ROUND against store-then-load; a fault in the round-trip function alone is detected and named") {
    be::Device& dev = be::test_device();
    const std::optional<om::F16cFault> fault = rt_fault<om::F16cFault>();
    REQUIRE_MESSAGE(fault.has_value(), "om::F16cFault has no enumerator storage_round_trip_truncates (fails until the self-test of <s>_ROUND exists)");
    CHECK_MESSAGE(om::f16c_self_test_failures(dev, om::F16cFault::none).empty(), "control: the clean f16c accessor fails its self-test");
    check_alone(om::f16c_self_test_failures(dev, *fault), "f16c");
    try {
        om::check_f16c(dev, *fault);
        FAIL("check_f16c passed with a faulty round-trip function");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        CHECK_MESSAGE(std::string(e.what()).find("ROUND") != std::string::npos, e.what());
    }
}
