#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../../common/test_devices.hpp"
#include "base/error.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm_obc1 {

namespace ol = turbolbm;

template <class C>
inline bool set_open_members(C& c, double sigma, std::optional<double> length, double mach, std::optional<double> tangential_rate) {
    if constexpr (requires { c.sigma; c.length; c.mach; c.tangential_rate; }) {
        c.sigma = sigma;
        c.length = length;
        c.mach = mach;
        c.tangential_rate = tangential_rate;
        return true;
    } else {
        return false;
    }
}

inline ol::FaceCondition open_face(double sigma = 0.25, std::optional<double> length = std::nullopt, double mach = 0.0, double density = 1.0, std::optional<double> tangential_rate = std::nullopt) {
    ol::FaceCondition c;
    c.kind = "CharacteristicBoundary";
    c.density = density;
    if (!set_open_members(c, sigma, length, mach, tangential_rate))
        FAIL("interface missing: turbolbm::FaceCondition::sigma, length, mach, tangential_rate (include/turbolbm/turbolbm.hpp, OPEN-17)");
    return c;
}

inline ol::FaceCondition cond(const char* kind, std::array<double, 3> velocity = {0, 0, 0}, double density = 1.0) {
    ol::FaceCondition c;
    c.kind = kind;
    c.velocity = velocity;
    c.density = density;
    return c;
}

inline ol::Options options(std::array<std::uint32_t, 3> shape, const char* lattice = "D3Q19") {
    ol::Options o;
    o.shape = shape;
    o.lattice = lattice;
    o.collision.kind = "SRT";
    o.collision.viscosity = 0.05;
    o.devices = turbolbm_test::test_devices();
    return o;
}

struct Outcome {
    bool thrown = false;
    std::string message;
};

inline Outcome attempt(const std::function<void()>& f) {
    Outcome r;
    try {
        f();
    } catch (const std::exception& e) {
        r.thrown = true;
        r.message = e.what();
    }
    return r;
}

inline Outcome build(const ol::Options& options, const std::function<void(ol::Simulation&)>& declare) {
    return attempt([&] {
        ol::Simulation sim(options);
        declare(sim);
        sim.finalize();
    });
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

inline void check_refused(const Outcome& r, const std::string& id, const std::string& what) {
    INFO(what);
    CHECK_MESSAGE(r.thrown, "accepted, a refusal naming " << id << " was expected");
    if (r.thrown) CHECK_MESSAGE(contains(r.message, id), "the message does not name " << id << ": " << r.message);
}
inline void check_accepted(const Outcome& r, const std::string& what) {
    INFO(what);
    CHECK_MESSAGE(!r.thrown, "refused: " << r.message);
}

struct Cells {
    std::array<std::uint32_t, 3> shape{};
    std::vector<std::uint32_t> word;
    std::uint32_t open_mask = 0, kind_mask = 0, kind_fluid = 0, kind_wall = 0;
    bool has_open = false;
    std::uint32_t bits_used = 0;
    std::string elem;

    std::size_t index(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return i + static_cast<std::size_t>(shape[0]) * (j + static_cast<std::size_t>(shape[1]) * k); }
    bool open(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return has_open && (word[index(i, j, k)] & open_mask) != 0u; }
    std::uint32_t kind(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return word[index(i, j, k)] & kind_mask; }
    bool fluid(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return kind(i, j, k) == kind_fluid; }
    bool wall(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return kind(i, j, k) == kind_wall; }
};

inline Cells read_cells(ol::Simulation& sim) {
    Cells c;
    const ol::FieldArray ct = sim.field_host("celltype");
    c.shape = ct.shape;
    const turbolbm::model::CelltypeLayout& lay = ol::SimulationTestAccess::impl(sim).engine->celltypes();
    std::size_t eb = 4;
    if (lay.elem() == turbolbm::model::Elem::u8) eb = 1;
    else if (lay.elem() == turbolbm::model::Elem::u16) eb = 2;
    c.elem = eb == 1 ? "u8" : eb == 2 ? "u16" : "u32";
    c.bits_used = lay.bits_used();
    const std::size_t n = static_cast<std::size_t>(ct.shape[0]) * ct.shape[1] * ct.shape[2];
    REQUIRE(ct.bytes.size() == n * eb);
    c.word.assign(n, 0u);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(&c.word[i], ct.bytes.data() + i * eb, eb);
    if (const turbolbm::model::BitGroup* g = lay.find("open")) {
        c.has_open = true;
        c.open_mask = g->mask();
    }
    const turbolbm::model::BitGroup* kind = lay.find("kind");
    REQUIRE(kind != nullptr);
    c.kind_mask = kind->mask();
    c.kind_fluid = kind->code("fluid");
    c.kind_wall = kind->code("wall");
    return c;
}

inline int roles(const Cells& c, std::uint32_t i, std::uint32_t j, std::uint32_t k, const std::array<std::array<bool, 2>, 3>& planes) {
    const std::array<std::uint32_t, 3> p{i, j, k};
    int n = 0;
    for (std::size_t a = 0; a < 3; ++a) {
        if (planes[a][0] && p[a] == 0u) ++n;
        if (planes[a][1] && p[a] + 1u == c.shape[a]) ++n;
    }
    return n;
}

}
