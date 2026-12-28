#include "m55_support.hpp"

using namespace turbolbm_m55l0;

namespace {

std::vector<const md::KernelInfo*> p0_kernels(const md::ProgramSource& ps) {
    std::vector<const md::KernelInfo*> v;
    for (const md::KernelInfo& k : ps.kernels)
        if (k.role == md::KernelRole::pass && k.name.rfind("mp_free_surface_p0", 0) == 0) v.push_back(&k);
    return v;
}

bool reads_static_force(const md::KernelInfo& k) {
    for (const md::KernelArg& a : k.args)
        if (a.src.kind == md::ArgSource::Kind::field && a.src.name == "force_static") return true;
    return false;
}

}

TEST_CASE("table: with force.static the pass p0 reads the static force field at the own cell; without the module it does not; both models assemble") {
    const md::ModelConfig without = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"free_surface"}, {md::Flavour::lean, md::Flavour::writing});
    const md::ModelConfig with = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"force.static", "free_surface"}, {md::Flavour::lean, md::Flavour::writing});
    const Outcome a = assemble_reg(real_registry(), without);
    const Outcome b = assemble_reg(real_registry(), with);
    REQUIRE_MESSAGE(a.accepted, "without force.static: " << what_of(a));
    REQUIRE_MESSAGE(b.accepted, "with force.static: " << what_of(b));
    const auto ka = p0_kernels(a.ps);
    const auto kb = p0_kernels(b.ps);
    REQUIRE(ka.size() == 1u);
    REQUIRE(kb.size() == 1u);
    CHECK_MESSAGE(!reads_static_force(*ka[0]), "without force.static the kernel " << ka[0]->name << " has an argument for force_static");
    CHECK_MESSAGE(reads_static_force(*kb[0]), "with force.static the kernel " << kb[0]->name << " does not read force_static (F(x) = F_body + F_static(x) when the field is allocated)");
    for (const md::UseDecl& u : fs_module().uses) CHECK_MESSAGE(u.field != "force_static", "free_surface declares a neighbour read of force_static");
}
