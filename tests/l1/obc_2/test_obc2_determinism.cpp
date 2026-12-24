#include <ostream>

#include <doctest/doctest.h>

#include <cstring>

#include "obc_2_rig.hpp"

TEST_SUITE_BEGIN("open boundaries on the CPU runtime" * doctest::skip(turbolbm_test::no_cpu()));

using namespace turbolbm_obc2;

namespace {

Box waves_box(const char* storage, const char* streaming = "") {
    Box b;
    b.shape = {24, 16, 8};
    b.storage = storage;
    b.streaming = streaming;
    b.faces = twin_jet_faces(open_face(0.4, 24.0));
    b.rho = kWavesRho;
    b.u = kWavesU;
    return b;
}

std::size_t differing_floats(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += bits(a[i]) != bits(b[i]) ? 1u : 0u;
    return d;
}
std::size_t differing_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}

struct Views {
    std::vector<float> incoming, rho, u;
};
Views views_of(ol::Simulation& sim, const std::string& storage, bool two_array) {
    const Raw raw = read_raw(sim, storage, two_array);
    return {raw.incoming, read_field(sim, "rho").v, read_field(sim, "u").v};
}
std::size_t views_diff(const Views& a, const Views& b) { return differing_floats(a.incoming, b.incoming) + differing_floats(a.rho, b.rho) + differing_floats(a.u, b.u); }

}

TEST_CASE("run(100) equals run(50), a read of the fields, run(50): bit for bit") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        ol::Simulation one = make(waves_box(storage));
        one.run(100);
        const Raw ra = read_raw(one, storage);
        const Field rho_a = read_field(one, "rho"), u_a = read_field(one, "u");

        ol::Simulation two = make(waves_box(storage));
        two.run(50);
        (void)read_field(two, "rho");
        (void)read_field(two, "u");
        two.run(50);
        const Raw rb = read_raw(two, storage);
        const Field rho_b = read_field(two, "rho"), u_b = read_field(two, "u");
        CHECK_MESSAGE(differing_bytes(ra.f, rb.f) == 0u, differing_bytes(ra.f, rb.f) << " raw bytes differ");
        CHECK(differing_floats(rho_a.v, rho_b.v) == 0u);
        CHECK(differing_floats(u_a.v, u_b.v) == 0u);

        ol::Simulation three = make(waves_box(storage));
        three.run(100);
        const Raw rc = read_raw(three, storage);
        CHECK(differing_bytes(ra.f, rc.f) == 0u);
    }
}

TEST_CASE("reference variant: streaming.two_array gives bit-identical incoming views and fields to streaming.inplace (60 steps), a changed face does not") {
    for (const char* storage : {"f32", "f16s"}) {
        INFO(storage);
        ol::Simulation a = make(waves_box(storage, ""));
        ol::Simulation b = make(waves_box(storage, "streaming.two_array"));
        a.run(60);
        b.run(60);
        const Views va = views_of(a, storage, false), vb = views_of(b, storage, true);
        CHECK_MESSAGE(views_diff(va, vb) == 0u, differing_floats(va.incoming, vb.incoming) << " incoming values, " << differing_floats(va.rho, vb.rho) << " rho, " << differing_floats(va.u, vb.u) << " u differ");
    }
    {
        const auto box = [](const char* streaming, bool second_open) {
            Box b = waves_box("f32", streaming);
            b.faces = {{"x-", open_face(0.4, 24.0)}, {"x+", second_open ? open_face(0.4, 24.0) : cond("EquilibriumBoundary", {0.05, 0.0, 0.0}, 1.0)}};
            return b;
        };
        ol::Simulation a = make(box("", true));
        ol::Simulation b = make(box("streaming.two_array", false));
        ol::Simulation same = make(box("streaming.two_array", true));
        a.run(60);
        b.run(60);
        same.run(60);
        const Views va = views_of(a, "f32", false), vb = views_of(b, "f32", true), vs = views_of(same, "f32", true);
        CHECK_MESSAGE(views_diff(va, vs) == 0u, "the control box with two open faces differs between the layouts: " << views_diff(va, vs));
        CHECK_MESSAGE(views_diff(va, vb) > 0u, "with an equilibrium face instead of the open face the views are still bit-identical: the comparison cannot fail");
    }
}

TEST_SUITE_END();
