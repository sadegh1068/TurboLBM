#include <ostream>

#include <doctest/doctest.h>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

struct Row {
    const char* name;
    std::array<std::uint32_t, 3> shape;
    const char* lattice;
    bool six;
};

const Row kRows[] = {{"D2Q9 32x24 four faces", {32, 24, 1}, "D2Q9", false},
                     {"D3Q19 24x16x8 twin-jet-like", {24, 16, 8}, "D3Q19", false},
                     {"D3Q19 16^3 six faces", {16, 16, 16}, "D3Q19", true},
                     {"D3Q27 16^3 six faces", {16, 16, 16}, "D3Q27", true}};

Box make_box(const Row& r, const char* storage) {
    Box b;
    b.shape = r.shape;
    b.lattice = r.lattice;
    b.storage = storage;
    b.faces = r.six ? six_faces(open_face(0.25)) : twin_jet_faces(open_face(0.25));
    return b;
}

}

TEST_CASE("rest state on the device: 200 steps from rho = 1, u = 0 leave every slot at zero and the fields at (1, 0) exactly, in f32, f16s and f16c") {
    for (const Row& row : kRows)
        for (const char* storage : {"f32", "f16s", "f16c"}) {
            INFO(row.name << ", " << storage);
            const Box b = make_box(row, storage);
            ol::Simulation sim = make(b);
            sim.run(200);
            const Raw raw = read_raw(sim, storage);
            REQUIRE(raw.step == 200u);
            CHECK_MESSAGE(nonzero_slots(raw) == 0u, nonzero_slots(raw) << " raw slots are not numerically zero");
            const Field rho = read_field(sim, "rho"), u = read_field(sim, "u");
            std::size_t bad_rho = 0, bad_u = 0;
            for (const float v : rho.v)
                if (v != 1.0f) ++bad_rho;
            for (const float v : u.v)
                if (v != 0.0f) ++bad_u;
            CHECK_MESSAGE(bad_rho == 0u, bad_rho << " cells with rho != 1");
            CHECK_MESSAGE(bad_u == 0u, bad_u << " components of u != 0");
        }
}

TEST_CASE("rest state on the device, negative control: rho = 1 + 1e-3 in one cell changes slots (the zero test can fail)") {
    for (const char* storage : {"f32", "f16s", "f16c"}) {
        INFO(storage);
        Box b = make_box(kRows[1], storage);
        b.rho = "1 + 0.001*(x==12)*(y==8)*(z==4)";
        ol::Simulation sim = make(b);
        sim.run(5);
        const Raw raw = read_raw(sim, storage);
        CHECK_MESSAGE(nonzero_slots(raw) > 100u, "only " << nonzero_slots(raw) << " slots differ from zero after the pulse");
    }
}

TEST_SUITE_END();
