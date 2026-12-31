#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/program/pf_checks.hpp"
#include "sim/api/impl.hpp"
#include "sim/geometry/faces_detail.hpp"

namespace turbolbm {

using turbolbm::Error;
using turbolbm::ErrorKind;

void Simulation::Impl::pf_check_declarations() const {
    const auto refuse = [](const std::string& what) { throw Error(ErrorKind::Configuration, "PF-13: the phase-field model (PhaseField) " + what + " (version 1)"); };
    if (!pf_on()) {
        for (const InitDecl& d : inits)
            if (d.field == "phi") throw Error(ErrorKind::InvalidArgument, "PF-15: init of the field phi needs the phase-field declaration (Options::phase_field, lb.PhaseField)");
        if (needs().outflow)
            throw Error(ErrorKind::Configuration, "PF-13: an Outflow face needs the phase-field model (PhaseField); use PressureOutlet or CharacteristicBoundary without it");
        return;
    }
    if (opt.lattice != "d2q9" && opt.lattice != "d3q19") refuse("needs the lattice D2Q9 or D3Q19, got '" + opt.lattice + "'");
    if (opt.storage != "f32") refuse("stores its populations in f32, storage is '" + opt.storage + "'");
    if (opt.wall_mode != "one_step") refuse("needs the wall mode one_step, wall_mode is '" + opt.wall_mode + "'");
    if (thermal_on()) refuse("cannot be used with the thermal model (Thermal)");
    if (!opt.particles.empty()) refuse("cannot be used with particles");
    if (fs_on()) refuse("cannot be used with the free-surface model (FreeSurface)");
    if (body_force) refuse("has its own gravity: a BodyForce (module force.uniform) is refused, give PhaseField(gravity=...)");
    if (subgrid_cs) refuse("cannot be used with a subgrid model");
    if (stg_force || stg_velocity) refuse("cannot be used with synthetic turbulence");
    if (!moving.empty()) refuse("cannot be used with moving bodies");
    if (n_force > 0) refuse("cannot be used with force diagnostics (module observe.force)");
    if (!refinements.empty()) refuse("cannot be used with refinement patches");
    if (amr_state) refuse("cannot be used with adaptive refinement");
    const Collision c0;
    if (opt.collision.kind != c0.kind || opt.collision.viscosity != c0.viscosity || opt.collision.magic || opt.collision.preset != c0.preset || opt.collision.bulk_viscosity || opt.collision.sigma)
        refuse("has its own collision and viscosities nu_light, nu_heavy: a collision declaration (Options::collision) is refused");
    for (const InitDecl& d : inits)
        if (d.field == "rho") refuse("sets the density from phi: init of the field rho is refused, init phi");
    const Needs need = needs();
    if (need.moving) refuse("supports stationary walls only (a moving wall face or body)");
    if (need.pressure) refuse("supports walls, periodic faces, EquilibriumBoundary and Outflow only: a PressureOutlet is refused");
    if (need.open) refuse("supports walls, periodic faces, EquilibriumBoundary and Outflow only: a CharacteristicBoundary is refused");
    std::vector<turbolbm::sim::geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    const auto last = turbolbm::sim::geo::detail::effective_faces_pos(specs);
    for (const auto& f : last)
        if (f && f->spec.cond == turbolbm::sim::geo::Condition::equilibrium && f->spec.density != 1.0)
            refuse("sets the density from phi: an EquilibriumBoundary needs the density 1 (phi and u are the inputs of an equilibrium cell, p* = 0), face " + faces[f->pos].face);
    if (need.outflow) {
        if (need.outflow_faces > 1) refuse("supports one Outflow face, " + std::to_string(need.outflow_faces) + " are declared");
        if (opt.blocks[0] * opt.blocks[1] * opt.blocks[2] != 1) refuse("supports an Outflow face on one block only");
        const std::size_t opp = static_cast<std::size_t>(need.outflow_face ^ 1);
        const auto oc = last[opp] ? last[opp]->spec.cond : turbolbm::sim::geo::Condition::periodic;
        if (oc != turbolbm::sim::geo::Condition::wall && oc != turbolbm::sim::geo::Condition::equilibrium)
            refuse("needs a Wall or an EquilibriumBoundary opposite the Outflow face (its outward populations reach that layer)");
    }
}

// The rules of the start, for the values that a run would have after set_parameter.
void Simulation::Impl::pf_check_parameter(const std::string& name, const std::vector<double>& value) const {
    turbolbm::model::ModelConfig cfg = build_config();
    for (const auto& [set, v] : params) cfg.params[set] = turbolbm::model::ParamValue{v, false};
    cfg.params[name] = turbolbm::model::ParamValue{value, false};
    turbolbm::model::check_pf_model(cfg);
}

}
