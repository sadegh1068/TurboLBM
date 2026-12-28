#include <doctest/doctest.h>

#include <cmath>

#include "m4_10_gate.hpp"

TEST_CASE("frozen thresholds: every threshold row is in the file and follows the freeze rule") {
    bool any_device = false;
    for (const turbolbm_g4::RowSpec& r : turbolbm_g4::rows()) {
        INFO("row " << r.section << "." << r.key);
        const turbolbm_g4::Entry e = turbolbm_g4::entry_of(r.key);
        CHECK(e.threshold >= 0.0);
        CHECK(!e.kind.empty());
        CHECK((e.source == "spec" || e.source == "device"));
        CHECK(e.kind == r.kind);
        const std::string kind = r.kind;
        if (kind == "identity") {
            CHECK(e.threshold == 0.0);
            continue;
        }
        if (kind == "relative") {
            CHECK(e.threshold == doctest::Approx(r.until_freeze).epsilon(1e-9));
            continue;
        }
        if (kind == "disc.") {
            CHECK(e.threshold >= 1.5 * r.reference * 0.985);
            CHECK(e.threshold <= 1.5 * r.reference * 1.02);
            CHECK(e.threshold == doctest::Approx(r.until_freeze).epsilon(1e-9));
            continue;
        }
        if (e.source == "spec") {
            CHECK(e.threshold == doctest::Approx(r.until_freeze).epsilon(1e-9));
            CHECK(e.threshold >= 10.0 * r.reference * 0.998);
            CHECK(e.threshold <= 10.0 * r.reference * 1.02);
        } else {
            any_device = true;
            REQUIRE(e.measured.has_value());
            const bool floor_row = std::string(r.key) == "T1b" || std::string(r.key) == "T5abc";
            const double R = std::max(*e.measured, floor_row ? turbolbm_g4::kUlp24 : 0.0);
            CHECK(e.threshold == doctest::Approx(turbolbm_g4::ceil2(1.5 * R)).epsilon(1e-9));
            CHECK(*e.measured <= 2.0 * r.reference);
            CHECK(e.threshold > 0.0);
        }
    }
    if (any_device) CHECK(turbolbm_g4::frozen_root().get_as<toml::table>("m4_provenance") != nullptr);
}
