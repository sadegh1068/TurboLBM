#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define M65_FAIL_MISSING(what) FAIL("interface missing: (" what ")")

namespace turbolbm_m65 {

struct TracerCfg {
    float range_min = 0.0f, range_max = 1.0f;
    std::array<float, 3> colour{1.0f, 1.0f, 1.0f};
    bool count_points = false;
};

template <class Opt>
bool set_tracers(Opt& o, const TracerCfg& c) {
    if constexpr (requires { o.tracers; }) {
        typename std::decay_t<decltype(o.tracers)>::value_type s;
        s.range_min = c.range_min;
        s.range_max = c.range_max;
        s.colour = c.colour;
        s.count_points = c.count_points;
        o.tracers = s;
        return true;
    } else {
        return false;
    }
}
#define M65_SET_TRACERS(opt, cfg) \
    do { if (!::turbolbm_m65::set_tracers(opt, cfg)) M65_FAIL_MISSING("ProbeFrameOptions::tracers, std::optional<render::TracerScene>, src/render/tracers/tracers.hpp"); } while (0)

template <class Out>
std::vector<std::uint32_t> tracer_counts(const Out& out) {
    if constexpr (requires { last_tracer_counts(out); }) {
        return last_tracer_counts(out);
    } else {
        M65_FAIL_MISSING("sim::api::last_tracer_counts(const ImageOutputs&) in images_test.hpp");
        return {};
    }
}

template <class Settings>
bool set_tracer_settings(Settings& s, bool tracers, bool count_points) {
    if constexpr (requires { s.tracers; s.count_points; }) {
        s.tracers = tracers;
        s.count_points = count_points;
        return true;
    } else {
        return false;
    }
}

}
