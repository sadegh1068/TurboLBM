#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"

using namespace turbolbm_sgw2;

namespace {

struct Row {
    const char* name;
    std::array<std::uint32_t, 3> shape;
    const char* lattice;
    Faces faces;
    std::array<int, 3> perturbed;
};

std::vector<Row> rows() {
    Faces six;
    for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) six.emplace_back(f, cond("Wall"));
    return {
        {"D3Q19 24x16x8", {24, 16, 8}, "D3Q19", {{"y-", cond("Wall")}, {"y+", cond("Wall")}}, {12, 8, 4}},
        {"D3Q27 16^3", {16, 16, 16}, "D3Q27", six, {8, 8, 8}},
        {"D2Q9 32x24", {32, 24, 1}, "D2Q9", {{"y-", cond("Wall")}, {"y+", cond("Wall")}}, {16, 12, 0}},
    };
}

std::string perturbation(const Row& r) {
    const bool d2 = std::string(r.lattice) == "D2Q9";
    std::string cell = "abs(x-" + std::to_string(r.perturbed[0]) + ") + abs(y-" + std::to_string(r.perturbed[1]) + ")";
    if (!d2) cell += " + abs(z-" + std::to_string(r.perturbed[2]) + ")";
    return "where(" + cell + " < 0.5, 1e-3, 0), 0" + (d2 ? "" : ", 0");
}

Setup setup_of(const Row& r, const char* storage, const char* collision) {
    Setup s;
    s.shape = r.shape;
    s.lattice = r.lattice;
    s.storage = storage;
    s.collision = collision;
    s.tau0 = 0.6;
    s.faces = r.faces;
    return s;
}

struct Outcome {
    std::size_t slot_bytes_changed = 0, nu_nonzero = 0, rho_not_one = 0, u_not_zero = 0;
};

Outcome rest_run(const Setup& s) {
    ol::Simulation sim = make(s);
    const Raw r0 = read_raw(sim, s.storage);
    REQUIRE(r0.step == 0u);
    sim.run(200);
    const Raw r1 = read_raw(sim, s.storage);
    REQUIRE(r1.step == 200u);
    REQUIRE(r1.parity == r0.parity);
    Outcome o;
    o.slot_bytes_changed = differing_bytes(r0.f, r1.f);
    for (const float v : read_nu(sim)) o.nu_nonzero += bits(v) != 0u ? 1u : 0u;
    for (const float v : read_field(sim, "rho").v) o.rho_not_one += v != 1.0f ? 1u : 0u;
    for (const float v : read_field(sim, "u").v) o.u_not_zero += v != 0.0f ? 1u : 0u;
    return o;
}

}

TEST_CASE("rest state: slots unchanged bit for bit, wale_nu_t = +0.0 in every cell, rho = 1, u = 0; the perturbed cell changes both") {
    for (const Row& row : rows())
        for (const char* storage : {"f32", "f16s", "f16c"}) {
            INFO(row.name << " " << storage);
            const Setup s = setup_of(row, storage, "SRT");
            const Outcome o = rest_run(s);
            CHECK_MESSAGE(o.slot_bytes_changed == 0u, o.slot_bytes_changed << " bytes of the raw slots changed");
            CHECK_MESSAGE(o.nu_nonzero == 0u, o.nu_nonzero << " cells with a wale_nu_t bit pattern that is not +0.0");
            CHECK(o.rho_not_one == 0u);
            CHECK(o.u_not_zero == 0u);
        }
}

TEST_CASE("rest state negative control: u_x = 1e-3 in one cell changes the slots and gives a non-zero wale_nu_t") {
    for (const Row& row : rows()) {
        INFO(row.name);
        Setup s = setup_of(row, "f32", "SRT");
        s.u = perturbation(row);
        const Outcome o = rest_run(s);
        CHECK_MESSAGE(o.slot_bytes_changed > 0u, "the perturbation changed no slot: the rest-state comparison cannot fail");
        CHECK_MESSAGE(o.nu_nonzero > 0u, "the perturbation gave no non-zero wale_nu_t: the zero check cannot fail");
    }
}

TEST_CASE("TRT rest state: slots unchanged bit for bit, wale_nu_t = +0.0, Lambda = 3/16, three lattices in f32") {
    for (const Row& row : rows()) {
        INFO(row.name << " TRT");
        const Setup s = setup_of(row, "f32", "TRT");
        const Outcome o = rest_run(s);
        CHECK(o.slot_bytes_changed == 0u);
        CHECK(o.nu_nonzero == 0u);
        CHECK(o.rho_not_one == 0u);
        CHECK(o.u_not_zero == 0u);
        Setup p = s;
        p.u = perturbation(row);
        const Outcome q = rest_run(p);
        CHECK_MESSAGE((q.slot_bytes_changed > 0u && q.nu_nonzero > 0u), "TRT negative control: the perturbation changed " << q.slot_bytes_changed << " bytes and gave " << q.nu_nonzero << " non-zero cells");
    }
}
