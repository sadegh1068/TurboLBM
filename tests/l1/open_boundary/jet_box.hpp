#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include "obc_2_rig.hpp"

namespace turbolbm_obc2 {

inline constexpr std::array<std::uint32_t, 3> kJetShape{96, 64, 4};
inline constexpr double kJetU = 0.08, kJetNu = 2.4e-4;
inline constexpr std::uint32_t kJetX0 = 18, kJetX1 = 48, kJetCapX = 17, kJetY0 = 29, kJetY1 = 34, kPlateLo = 28, kPlateHi = 35;
inline constexpr std::uint64_t kJetRamp = 1500;

inline ol::ShapeSpec box_shape(std::array<double, 3> lo, std::array<double, 3> hi) {
    ol::ShapeSpec s;
    s.type = "Box";
    s.args = {{"lo", {lo[0], lo[1], lo[2]}}, {"hi", {hi[0], hi[1], hi[2]}}};
    return s;
}

inline bool jet_solid(std::uint32_t i, std::uint32_t j) {
    if (i >= kJetX0 && i <= kJetX1 && (j == kPlateLo || j == kPlateHi)) return true;
    return (i == kJetX0 || i == kJetCapX) && j >= kJetY0 && j <= kJetY1;
}

inline void jet_geometry(ol::Simulation& sim) {
    sim.geometry_add(box_shape({kJetX0 - 0.5, kPlateLo - 0.5, -0.5}, {kJetX1 + 0.5, kPlateLo + 0.5, 3.5}), "wall");
    sim.geometry_add(box_shape({kJetX0 - 0.5, kPlateHi - 0.5, -0.5}, {kJetX1 + 0.5, kPlateHi + 0.5, 3.5}), "wall");
    sim.geometry_add(box_shape({kJetCapX - 0.5, kJetY0 - 0.5, -0.5}, {kJetCapX + 0.5, kJetY1 + 0.5, 3.5}), "wall");
    sim.geometry_add(box_shape({kJetX0 - 0.5, kJetY0 - 0.5, -0.5}, {kJetX0 + 0.5, kJetY1 + 0.5, 3.5}), "moving_wall", std::array<double, 3>{0.0, 0.0, 0.0});
}

inline Box jet_box(const char* storage) {
    Box b;
    b.shape = kJetShape;
    b.viscosity = kJetNu;
    b.smagorinsky = 0.1;
    b.storage = storage;
    b.faces = twin_jet_faces(open_face(0.4, 64.0));
    b.extra = jet_geometry;
    return b;
}

inline double jet_ramp(std::uint64_t t) { return 0.5 * (1.0 - std::cos(std::acos(-1.0) * std::min(static_cast<double>(t) / static_cast<double>(kJetRamp), 1.0))); }

inline void set_inlet(ol::Simulation& sim, double ux) {
    const ol::FieldArray base = sim.field_host("u");
    ol::FieldArray edited = base;
    const float v = static_cast<float>(ux);
    for (std::uint32_t k = 0; k < base.shape[2]; ++k)
        for (std::uint32_t j = kJetY0; j <= kJetY1; ++j) {
            const std::size_t idx = kJetX0 + static_cast<std::size_t>(base.shape[0]) * (j + static_cast<std::size_t>(base.shape[1]) * k);
            std::memcpy(edited.bytes.data() + idx * sizeof(float), &v, sizeof(float));
        }
    sim.field_upload("u", base, edited);
}

}
