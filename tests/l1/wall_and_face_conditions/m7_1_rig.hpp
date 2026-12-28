#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "model/boundary15/wf_ref.hpp"
#include "../../common/test_devices.hpp"
#include "obc_2_rig.hpp"

namespace turbolbm_m71 {

using namespace turbolbm_obc2;
namespace bn = turbolbm::model::bnd15;

inline fs::path out() { return out_dir("m7_1"); }

inline ol::FaceCondition inlet(std::array<double, 3> u = {0, 0, 0}) { return cond("RegularisedInlet", u); }
inline ol::FaceCondition outlet(double rho = 1.0) { return cond("RegularisedOutlet", {0, 0, 0}, rho); }
inline ol::FaceCondition slip() { return cond("FreeSlip"); }

inline ol::Options opts(std::array<std::uint32_t, 3> shape, const std::string& lattice, double nu, const std::string& storage = "f32") {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = shape;
    o.lattice = lattice;
    o.collision.kind = "SRT";
    o.collision.viscosity = nu;
    o.storage = storage;
    o.devices = turbolbm_test::test_devices();
    return o;
}

inline ol::ShapeSpec box(std::array<double, 3> lo, std::array<double, 3> hi) {
    ol::ShapeSpec s;
    s.type = "Box";
    s.args["lo"] = {lo[0], lo[1], lo[2]};
    s.args["hi"] = {hi[0], hi[1], hi[2]};
    return s;
}
inline ol::ShapeSpec half_space(std::array<double, 3> p, std::array<double, 3> n, bool interpolated) {
    ol::ShapeSpec s;
    s.type = "HalfSpace";
    s.args["point"] = {p[0], p[1], p[2]};
    s.args["normal"] = {n[0], n[1], n[2]};
    s.interpolated = interpolated;
    return s;
}

template <class Pick, class Value>
inline void edit(ol::Simulation& sim, const std::string& name, std::uint32_t c, Pick pick, Value value) {
    const ol::FieldArray base = sim.field_host(name);
    ol::FieldArray ed = base;
    const auto S = base.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                if (!pick(i, j, k)) continue;
                const float v = static_cast<float>(value(i, j, k));
                std::memcpy(ed.bytes.data() + (c * N + i + static_cast<std::size_t>(S[0]) * (j + static_cast<std::size_t>(S[1]) * k)) * 4, &v, 4);
            }
    sim.field_upload(name, base, ed);
}

struct AllBox {
    std::string lattice = "D2Q9";
    bool waves = true;
    bool ibb_only() const { return lattice == "D3Q27"; }
    std::array<std::uint32_t, 3> shape() const { return {24, 16, lattice == "D2Q9" ? 1u : 6u}; }
};
inline const double kCyl[3] = {12.3, 8.6, 3.4};
inline ol::ShapeSpec all_cylinder() {
    ol::ShapeSpec s;
    s.type = "Cylinder";
    s.args["center"] = {kCyl[0], kCyl[1], 0};
    s.args["radius"] = {kCyl[2]};
    s.args["axis"] = {2};
    s.interpolated = true;
    return s;
}
inline ol::Options all_options(const AllBox& b) {
    ol::Options o = opts(b.shape(), b.lattice, 0.05);
    if (b.ibb_only()) return o;
    ol::Sponge sp;
    sp.faces = {"y+"};
    sp.thickness = 4;
    sp.strength = 1.2;
    sp.density = 1.0;
    sp.velocity = {b.waves ? 0.01 : 0.0, 0, 0};
    o.sponge = sp;
    return o;
}
inline void all_declare(ol::Simulation& sim, const AllBox& b) {
    if (!b.ibb_only()) {
        sim.boundary("x-", inlet({b.waves ? 0.03 : 0.0, 0, 0}));
        sim.boundary("x+", outlet(b.waves ? 1.002 : 1.0));
        sim.boundary("y-", slip());
        sim.boundary("y+", slip());
    }
    sim.geometry_add(all_cylinder(), "wall");
    if (b.waves) {
        sim.init("rho", "1 + 0.004*sin(2*pi*x/8)*cos(2*pi*y/8)");
        sim.init("u", b.lattice == "D2Q9" ? "0.03 + 0.02*cos(2*pi*y/8), 0.02*sin(2*pi*x/8)" : "0.03 + 0.02*cos(2*pi*y/8), 0.02*sin(2*pi*x/8), 0.01*sin(2*pi*z/6)");
    }
}

}
