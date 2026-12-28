#pragma once

#include <ostream>

#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"

namespace turbolbm_m6_1a {

namespace md = turbolbm::model;

struct Req {
    std::string field;
    std::uint32_t width = 1;
    md::HaloShape shape = md::HaloShape::faces;
};

inline constexpr const char* kNoHalos = "ModelConfig::component_halos (std::vector<HaloRequest>, src/model/model.hpp) does not exist";
inline constexpr const char* kNoBringUp = "Consumer::bring_up and Consumer::on_frame (src/sim/core/consumers.hpp) do not exist";

template <class Cfg>
bool request_halos(Cfg& cfg, const std::vector<Req>& reqs) {
    if constexpr (requires { cfg.component_halos; }) {
        using R = typename std::remove_reference_t<decltype(cfg.component_halos)>::value_type;
        for (const Req& r : reqs) cfg.component_halos.push_back(R{r.field, r.width, r.shape});
        return true;
    } else {
        (void)cfg;
        (void)reqs;
        return false;
    }
}

template <class C>
bool set_bring_up(C& c, std::function<void(std::uint64_t)> on_frame) {
    if constexpr (requires { c.bring_up; c.on_frame; }) {
        c.bring_up = true;
        c.on_frame = std::move(on_frame);
        return true;
    } else {
        (void)c;
        (void)on_frame;
        return false;
    }
}
template <class C>
bool set_bring_up_flag(C& c, bool v) {
    if constexpr (requires { c.bring_up; }) {
        c.bring_up = v;
        return true;
    } else {
        (void)c;
        (void)v;
        return false;
    }
}
template <class C>
bool set_on_frame(C& c, std::function<void(std::uint64_t)> on_frame) {
    if constexpr (requires { c.on_frame; }) {
        c.on_frame = std::move(on_frame);
        return true;
    } else {
        (void)c;
        (void)on_frame;
        return false;
    }
}

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
    }
    return t;
}
inline bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}
