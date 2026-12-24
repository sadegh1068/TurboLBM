#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "sim/geometry/faces.hpp"

namespace turbolbm::sim::geo::detail {

struct Resolved {
    FaceSpec spec;
    std::size_t pos;
};
inline std::array<std::optional<Resolved>, 6> effective_faces_pos(std::span<const FaceSpec> specs) {
    std::array<std::optional<Resolved>, 6> last;
    for (std::size_t p = 0; p < specs.size(); ++p) {
        auto& slot = last[static_cast<std::size_t>(specs[p].face)];
        if (!slot || specs[p].order >= slot->spec.order) slot = Resolved{specs[p], p};
    }
    return last;
}

inline int rank_of(Condition c) { return c == Condition::wall ? 3 : c == Condition::moving_wall ? 2 : c == Condition::outflow ? 0 : 1; }

inline bool wet_vp(Condition c) { return c == Condition::wet_velocity || c == Condition::wet_pressure; }
inline bool wet(Condition c) { return wet_vp(c) || c == Condition::slip; }

inline const FaceSpec* resolve_cell(const std::array<std::optional<Resolved>, 6>& eff, unsigned on) {
    const Resolved* best = nullptr;
    for (unsigned f = 0; f < 6; ++f) {
        if (!(on & (1u << f)) || !eff[f] || eff[f]->spec.cond == Condition::periodic) continue;
        const Resolved& c = *eff[f];
        if (!best) { best = &c; continue; }
        const int rc = rank_of(c.spec.cond), rb = rank_of(best->spec.cond);
        if (rc == rb && wet_vp(c.spec.cond) && best->spec.cond == Condition::slip) { best = &c; continue; }
        if (rc == rb && c.spec.cond == Condition::slip && wet_vp(best->spec.cond)) continue;
        if (rc == rb && wet(c.spec.cond) && (best->spec.cond == Condition::equilibrium || best->spec.cond == Condition::pressure)) continue;
        if (rc == rb && wet(best->spec.cond) && (c.spec.cond == Condition::equilibrium || c.spec.cond == Condition::pressure)) { best = &c; continue; }
        if (rc > rb || (rc == rb && (c.spec.order > best->spec.order || (c.spec.order == best->spec.order && c.pos > best->pos)))) best = &c;
    }
    return best ? &best->spec : nullptr;
}

inline bool moving_walls_tangential(const std::array<std::optional<Resolved>, 6>& eff, unsigned on) {
    bool any = false;
    for (unsigned f = 0; f < 6; ++f) {
        if (!(on & (1u << f)) || !eff[f] || eff[f]->spec.cond != Condition::moving_wall) continue;
        const auto& v = eff[f]->spec.velocity;
        if (std::abs(v[f / 2]) > 1e-6 * std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])})) return false;
        any = true;
    }
    return any;
}

inline bool moving_walls_differ(const std::array<std::optional<Resolved>, 6>& eff, unsigned on) {
    const FaceSpec* first = nullptr;
    for (unsigned f = 0; f < 6; ++f) {
        if (!(on & (1u << f)) || !eff[f] || eff[f]->spec.cond != Condition::moving_wall) continue;
        if (first == nullptr) { first = &eff[f]->spec; continue; }
        for (std::size_t a = 0; a < 3; ++a)
            if (static_cast<float>(eff[f]->spec.velocity[a]) != static_cast<float>(first->velocity[a])) return true;
    }
    return false;
}

template <class Fn>
void for_each_layer_cell(const std::array<std::uint32_t, 3>& s, Fn&& fn) {
    const std::size_t nx = s[0], ny = s[1], nz = s[2];
    for (std::size_t k = 0; k < nz; ++k)
        for (std::size_t j = 0; j < ny; ++j) {
            const std::size_t row = nx * (j + ny * k);
            if (k == 0 || k + 1 == nz || j == 0 || j + 1 == ny) {
                for (std::size_t i = 0; i < nx; ++i) fn(static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(k), row + i);
            } else {
                fn(0u, static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(k), row);
                if (nx > 1) fn(static_cast<std::uint32_t>(nx - 1), static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(k), row + nx - 1);
            }
        }
}

inline unsigned faces_at(const std::array<std::uint32_t, 3>& s, std::uint32_t i, std::uint32_t j, std::uint32_t k) {
    const std::array<std::uint32_t, 3> idx = {i, j, k};
    unsigned m = 0;
    for (unsigned a = 0; a < 3; ++a) {
        if (idx[a] == 0) m |= 1u << (2 * a);
        if (idx[a] + 1 == s[a]) m |= 1u << (2 * a + 1);
    }
    return m;
}

}
