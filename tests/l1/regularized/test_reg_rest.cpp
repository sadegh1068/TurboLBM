#include <ostream>

#include <doctest/doctest.h>

#include "rgl_2_rig.hpp"

using namespace turbolbm_rgl2;

namespace {

struct Row {
    const char* name;
    std::array<std::uint32_t, 3> shape;
    const char* lattice;
    std::array<int, 3> perturbed;
};

std::vector<Row> rows() {
    return {
        {"D3Q19 24x16x8", {24, 16, 8}, "D3Q19", {12, 8, 4}},
        {"D2Q9 32x24", {32, 24, 1}, "D2Q9", {16, 12, 0}},
    };
}

std::string perturbation(const Row& r) {
    const bool d2 = std::string(r.lattice) == "D2Q9";
    std::string cell = "abs(x-" + std::to_string(r.perturbed[0]) + ") + abs(y-" + std::to_string(r.perturbed[1]) + ")";
    if (!d2) cell += " + abs(z-" + std::to_string(r.perturbed[2]) + ")";
    return "where(" + cell + " < 0.5, 1e-3, 0), 0" + (d2 ? "" : ", 0");
}

Setup setup_of(const Row& r, const char* storage, bool force) {
    Setup s;
    s.shape = r.shape;
    s.lattice = r.lattice;
    s.storage = storage;
    s.tau0 = 0.6;
    s.wale = std::nullopt;
    s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
    if (force) s.body_force = std::array<double, 3>{0.0, 0.0, 0.0};
    return s;
}

struct Outcome {
    std::size_t slot_bytes_changed = 0, s_nonzero = 0, rho_not_one = 0, u_not_zero = 0;
};

Outcome rest_run(const Setup& s, const char* kind, bool hrr) {
    ol::Simulation sim = make_reg(s, kind, hrr ? std::optional<double>(0.9) : std::nullopt);
    const Raw r0 = read_raw(sim, s.storage);
    REQUIRE(r0.step == 0u);
    if (hrr) REQUIRE_MESSAGE(nonzero_bits(read_reg_s(sim)) == 0u, "reg_s is not +0.0 after set-up");
    sim.run(200);
    const Raw r1 = read_raw(sim, s.storage);
    REQUIRE(r1.step == 200u);
    REQUIRE(r1.parity == r0.parity);
    Outcome o;
    o.slot_bytes_changed = differing_bytes(r0.f, r1.f);
    if (hrr) o.s_nonzero = nonzero_bits(read_reg_s(sim));
    for (const float v : read_field(sim, "rho").v) o.rho_not_one += v != 1.0f ? 1u : 0u;
    for (const float v : read_field(sim, "u").v) o.u_not_zero += v != 0.0f ? 1u : 0u;
    return o;
}

}

TEST_CASE("rest state: slots unchanged bit for bit, reg_s = +0.0 in every cell, rho = 1, u = 0; RR and HRR, f32, with and without a zero body force") {
    for (const Row& row : rows())
        for (const char* kind : {"RR", "HRR"})
            for (const char* storage : {"f32"})
                for (const bool force : {false, true}) {
                    INFO(std::string(row.name) << " " << std::string(kind) << " " << std::string(storage) << (force ? " with BodyForce(0)" : " without force"));
                    const Setup s = setup_of(row, storage, force);
                    const Outcome o = rest_run(s, kind, std::string(kind) == "HRR");
                    CHECK_MESSAGE(o.slot_bytes_changed == 0u, o.slot_bytes_changed << " bytes of the raw slots changed");
                    CHECK_MESSAGE(o.s_nonzero == 0u, o.s_nonzero << " components of reg_s with a bit pattern that is not +0.0");
                    CHECK(o.rho_not_one == 0u);
                    CHECK(o.u_not_zero == 0u);
                }
}

TEST_CASE("rest state negative control: u_x = 1e-3 in one cell changes the slots and makes reg_s non-zero") {
    for (const Row& row : rows())
        for (const char* kind : {"RR", "HRR"}) {
            INFO(std::string(row.name) << " " << std::string(kind));
            Setup s = setup_of(row, "f32", false);
            s.u = perturbation(row);
            const bool hrr = std::string(kind) == "HRR";
            const Outcome o = rest_run(s, kind, hrr);
            CHECK_MESSAGE(o.slot_bytes_changed > 0u, "the perturbation changed no slot: the rest-state comparison cannot fail");
            if (hrr) CHECK_MESSAGE(o.s_nonzero > 0u, "the perturbation gave no non-zero reg_s: the zero check cannot fail");
        }
}
