#include "sim/geometry/faces.hpp"

#include <string>

#include "base/error.hpp"
#include "sim/geometry/faces_detail.hpp"

namespace turbolbm::sim::geo {

namespace {

constexpr std::uint8_t kWall = 1, kMoving = 2, kEquil = 3, kPressure = 4;

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "IO-8: " + msg); }

std::uint8_t code_of(Condition c) {
    switch (c) {
        case Condition::wall: return kWall;
        case Condition::moving_wall: return kMoving;
        case Condition::equilibrium: return kEquil;
        case Condition::pressure: return kPressure;
        case Condition::open:
        case Condition::wet_velocity:
        case Condition::wet_pressure:
        case Condition::slip:
        case Condition::outflow:
        case Condition::periodic: break;
    }
    return 0;
}

const char* kind_name(std::uint8_t k) {
    static const char* const names[] = {"fluid", "wall", "moving_wall", "equilibrium", "pressure"};
    return k < 5 ? names[k] : "unknown";
}

const char* face_name(unsigned f) {
    static const char* const names[] = {"x-", "x+", "y-", "y+", "z-", "z+"};
    return names[f];
}

}

Face parse_face(std::string_view s) {
    if (s == "x-") return Face::xm;
    if (s == "x+") return Face::xp;
    if (s == "y-") return Face::ym;
    if (s == "y+") return Face::yp;
    if (s == "z-") return Face::zm;
    if (s == "z+") return Face::zp;
    bad("unknown face '" + std::string(s) + "' (expected one of x-, x+, y-, y+, z-, z+)");
}

void apply_faces(Grid& g, std::span<const FaceSpec> specs) {
    const std::size_t n = static_cast<std::size_t>(g.shape[0]) * g.shape[1] * g.shape[2];
    if (g.dim != 2 && g.dim != 3) bad("dim must be 2 or 3");
    if (g.dim == 2 && g.shape[2] != 1) bad("a 2D grid has Nz = 1");
    if (g.kind.size() != n) bad("kind array has the wrong size");
    const auto eff = detail::effective_faces_pos(specs);
    if (g.dim == 2)
        for (std::size_t f = 4; f < 6; ++f)
            if (eff[f] && eff[f]->spec.cond != Condition::periodic) bad(std::string("in 2D the face ") + face_name(static_cast<unsigned>(f)) + " must be periodic");
    bool any = false;
    for (const auto& e : eff) any = any || (e && e->spec.cond != Condition::periodic);
    if (!any) return;
    const bool writes_rho = !g.rho.empty(), writes_u = !g.u.empty();
    if (!g.open.empty() && g.open.size() != n) bad("open array has the wrong size");
    if (!g.wet.empty() && g.wet.size() != n) bad("wet array has the wrong size");
    if (!g.outflow.empty() && g.outflow.size() != n) bad("outflow array has the wrong size");
    if (writes_rho && g.rho.size() != n) bad("rho array has the wrong size");
    if (writes_u && g.u.size() != n * g.dim) bad("u array has the wrong size");

    detail::for_each_layer_cell(g.shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
        const unsigned on = detail::faces_at(g.shape, i, j, k);
        const FaceSpec* best = detail::resolve_cell(eff, on);
        if (!best) return;
        const std::uint8_t code = code_of(best->cond);
        g.kind[c] = code;
        if (!g.open.empty()) g.open[c] = best->cond == Condition::open ? 1 : 0;
        if (!g.wet.empty()) g.wet[c] = best->cond == Condition::wet_velocity ? 1 : best->cond == Condition::wet_pressure ? 2 : best->cond == Condition::slip ? 3 : 0;
        if (!g.outflow.empty()) g.outflow[c] = best->cond == Condition::outflow ? 1 : 0;
        const bool at_rest = code == kMoving && detail::moving_walls_tangential(eff, on) && detail::moving_walls_differ(eff, on);
        if ((code == kMoving || code == kEquil || best->cond == Condition::wet_velocity) && writes_u)
            for (std::uint32_t a = 0; a < g.dim; ++a) g.u[a * n + c] = at_rest ? 0.0f : static_cast<float>(best->velocity[a]);
        if ((code == kEquil || code == kPressure || best->cond == Condition::wet_pressure) && writes_rho) g.rho[c] = static_cast<float>(best->density);
    });
}

std::string describe_faces(std::span<const FaceSpec> specs, std::array<std::uint32_t, 3> shape, std::uint32_t dim) {
    const auto eff = detail::effective_faces_pos(specs);
    auto kind_at = [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) -> std::uint8_t {
        const FaceSpec* w = detail::resolve_cell(eff, detail::faces_at(shape, i, j, k));
        return w ? code_of(w->cond) : 0;
    };
    auto corner_idx = [&](unsigned axis, bool plus) { return plus ? shape[axis] - 1 : 0u; };
    std::string out;
    if (dim == 2) {
        for (unsigned a = 0; a < 2; ++a)
            for (unsigned b = 2; b < 4; ++b) {
                const std::uint8_t k = kind_at(corner_idx(0, a == 1), corner_idx(1, b == 3), 0);
                if (k != 0) out += std::string("corner ") + face_name(a) + "/" + face_name(b) + ": " + kind_name(k) + '\n';
            }
        return out;
    }
    for (unsigned a = 0; a < 6; ++a)
        for (unsigned b = a + 1; b < 6; ++b) {
            if (a / 2 == b / 2) continue;
            const unsigned c = 3 - a / 2 - b / 2;
            std::array<std::uint32_t, 3> p{};
            p[a / 2] = corner_idx(a / 2, a % 2 == 1);
            p[b / 2] = corner_idx(b / 2, b % 2 == 1);
            std::string kinds;
            unsigned seen = 0;
            for (std::uint32_t t = 0; t < shape[c]; ++t) {
                p[c] = t;
                const std::uint8_t k = kind_at(p[0], p[1], p[2]);
                if (k == 0 || (seen & (1u << k))) continue;
                seen |= 1u << k;
                kinds += (kinds.empty() ? "" : ", ") + std::string(kind_name(k));
            }
            if (!kinds.empty()) out += std::string("edge ") + face_name(a) + "/" + face_name(b) + ": " + kinds + '\n';
        }
    for (unsigned sx = 0; sx < 2; ++sx)
        for (unsigned sy = 0; sy < 2; ++sy)
            for (unsigned sz = 0; sz < 2; ++sz) {
                const std::uint8_t k = kind_at(corner_idx(0, sx == 1), corner_idx(1, sy == 1), corner_idx(2, sz == 1));
                if (k != 0) out += std::string("corner ") + face_name(sx) + "/" + face_name(2 + sy) + "/" + face_name(4 + sz) + ": " + kind_name(k) + '\n';
            }
    return out;
}

namespace {

const char* cond_name(Condition c) {
    switch (c) {
        case Condition::periodic: return "periodic";
        case Condition::wall: return "Wall";
        case Condition::moving_wall: return "MovingWall/VelocityInlet";
        case Condition::equilibrium: return "EquilibriumBoundary";
        case Condition::pressure: return "PressureOutlet";
        case Condition::open: return "CharacteristicBoundary";
        case Condition::wet_velocity: return "RegularisedInlet";
        case Condition::wet_pressure: return "RegularisedOutlet";
        case Condition::slip: return "FreeSlip";
        case Condition::outflow: return "Outflow";
    }
    return "?";
}

[[noreturn]] void refuse(const std::string& msg) { throw Error(ErrorKind::Configuration, msg); }

}

void check_open_faces(std::span<const FaceSpec> specs, std::array<std::uint32_t, 3> shape, std::uint32_t dim) {
    const auto eff = detail::effective_faces_pos(specs);
    const auto is = [&](unsigned f, Condition c) { return eff[f] && eff[f]->spec.cond == c; };
    const auto non_periodic = [&](unsigned f) { return eff[f] && eff[f]->spec.cond != Condition::periodic; };
    for (unsigned f = 0; f < 6; ++f) {
        if (!is(f, Condition::open)) continue;
        const unsigned axis = f / 2, opp = f ^ 1u;
        if (axis >= dim) refuse(std::string("OPEN-2: the face ") + face_name(f) + " of a two-dimensional lattice cannot be open (the faces x-, x+, y-, y+ can)");
        for (unsigned g = 0; g < 6; ++g) {
            if (g / 2 == axis || !eff[g]) continue;
            const Condition c = eff[g]->spec.cond;
            if (c == Condition::moving_wall || c == Condition::equilibrium || c == Condition::pressure)
                refuse(std::string("OPEN-12: the open face ") + face_name(f) + " meets the " + cond_name(c) + " face " + face_name(g) + " (an open face meets walls and open faces only)");
        }
        if (!eff[opp] || eff[opp]->spec.cond == Condition::periodic || eff[opp]->spec.cond == Condition::moving_wall || eff[opp]->spec.cond == Condition::pressure)
            refuse(std::string("OPEN-12: the face ") + face_name(opp) + " opposite the open face " + face_name(f) + " is " + (eff[opp] ? cond_name(eff[opp]->spec.cond) : "periodic (not declared)") +
                   "; it shall be open, Wall or EquilibriumBoundary");
        if (shape[axis] < 4)
            refuse(std::string("OPEN-3: the axis ") + "xyz"[axis] + " has " + std::to_string(shape[axis]) + " cell(s) normal to the open face " + face_name(f) + "; at least 4 are needed (the face, layers 1 and 2 and the opposite layer)");
        for (unsigned t = 0; t < 3; ++t) {
            if (t == axis || shape[t] == 1) continue;
            const unsigned lo = 2 * t, hi = 2 * t + 1;
            if (!non_periodic(lo) && !non_periodic(hi)) continue;
            const std::uint32_t span = shape[t] - (non_periodic(lo) ? 1u : 0u) - (non_periodic(hi) ? 1u : 0u);
            if (span < 3)
                refuse(std::string("OPEN-3: the open face ") + face_name(f) + " spans " + std::to_string(span) + " cell(s) along the non-periodic axis " + "xyz"[t] + " (" + std::to_string(shape[t]) + " cells); at least 3 are needed");
        }
    }
}

void check_wet_faces(std::span<const FaceSpec> specs, std::array<std::uint32_t, 3> shape, std::uint32_t dim) {
    const auto eff = detail::effective_faces_pos(specs);
    const auto cond = [&](unsigned f) { return eff[f] ? eff[f]->spec.cond : Condition::periodic; };
    const auto wet = [](Condition c) { return detail::wet_vp(c) || c == Condition::slip; };
    for (unsigned f = 0; f < 6; ++f) {
        const Condition c = cond(f);
        if (!wet(c)) continue;
        const unsigned axis = f / 2, opp = f ^ 1u;
        const std::string me = std::string("the ") + cond_name(c) + " face " + face_name(f);
        if (axis >= dim) refuse("BND-8: " + me + " of a two-dimensional lattice is refused (the faces x-, x+, y-, y+ can be wet faces)");
        if (shape[axis] < 3) refuse("BND-8: " + me + " has " + std::to_string(shape[axis]) + " cell(s) along its normal; at least 3 are needed");
        for (unsigned g = 0; g < 6; ++g) {
            if (g / 2 == axis || g / 2 >= dim || !eff[g]) continue;
            const Condition o = cond(g);
            const bool bad = detail::wet_vp(c) ? (detail::wet_vp(o) || o == Condition::equilibrium || o == Condition::open) : (o == Condition::slip || o == Condition::open);
            if (bad) refuse("BND-8: " + me + " meets the " + cond_name(o) + " face " + face_name(g) + " (refused junction, version 1)");
        }
        const Condition o = cond(opp);
        if (!eff[opp] || o == Condition::periodic || o == Condition::wall || o == Condition::moving_wall)
            refuse("BND-8: the face " + std::string(face_name(opp)) + " opposite " + me + " is " + (eff[opp] ? cond_name(o) : "periodic (not declared)") +
                   "; it shall be a wet face, an equilibrium, pressure or open face");
    }
}

std::array<std::uint64_t, 3> count_wet_cells(std::span<const FaceSpec> specs, std::array<std::uint32_t, 3> shape) {
    std::array<std::uint64_t, 3> n{};
    const auto eff = detail::effective_faces_pos(specs);
    detail::for_each_layer_cell(shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t) {
        const FaceSpec* best = detail::resolve_cell(eff, detail::faces_at(shape, i, j, k));
        if (best == nullptr) return;
        if (best->cond == Condition::wet_velocity) ++n[0];
        else if (best->cond == Condition::wet_pressure) ++n[1];
        else if (best->cond == Condition::slip) ++n[2];
    });
    return n;
}

OpenCounts count_open_cells(std::span<const FaceSpec> specs, std::array<std::uint32_t, 3> shape) {
    OpenCounts n;
    const auto eff = detail::effective_faces_pos(specs);
    unsigned open_mask = 0;
    for (unsigned f = 0; f < 6; ++f)
        if (eff[f] && eff[f]->spec.cond == Condition::open) open_mask |= 1u << f;
    if (open_mask == 0) return n;
    detail::for_each_layer_cell(shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t) {
        const unsigned on = detail::faces_at(shape, i, j, k);
        const FaceSpec* best = detail::resolve_cell(eff, on);
        if (best == nullptr || best->cond != Condition::open) return;
        unsigned role = 0;
        for (unsigned f = 0; f < 6; ++f)
            if ((open_mask & (1u << f)) && (on & (1u << f))) ++role;
        if (role == 1) ++n.face;
        else if (role == 2) ++n.edge;
        else ++n.corner;
    });
    return n;
}

}
