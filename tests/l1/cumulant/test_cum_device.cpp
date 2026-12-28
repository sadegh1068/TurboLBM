#include <ostream>

#include <doctest/doctest.h>

#include "cum_2_rig.hpp"
#include "obc_2_rig.hpp"

using namespace turbolbm_cum2;

namespace {

Setup rest_box(const char* storage, bool force, const char* lattice = "D3Q27") {
    Setup s;
    s.shape = {24, 16, 8};
    s.lattice = lattice;
    s.storage = storage;
    s.tau0 = 0.6;
    s.wale = std::nullopt;
    s.faces = {{"y-", cond("Wall")}, {"y+", cond("Wall")}};
    if (force) s.body_force = std::array<double, 3>{0.0, 0.0, 0.0};
    return s;
}

}

TEST_CASE("rest state: 200 steps from rho = 1, u = 0, every raw slot unchanged bit for bit, rho = 1, u = 0; f32 and f16s_sr, with and without a zero body force, omega_2 = 1 and 1.5") {
    for (const char* lattice : {"D3Q27", "D3Q19"})
    for (const char* storage : {"f32", "f16s_sr"})
        for (const bool force : {false, true})
            for (const double bulk : {1.0, 1.5}) {
                INFO(std::string(lattice) << " " << std::string(storage) << (force ? " with BodyForce(0)" : " without force") << " omega_2 " << bulk);
                const Setup s = rest_box(storage, force, lattice);
                ol::Simulation sim = make_cum(s, bulk);
                const Raw r0 = read_raw(sim, elem_of(storage));
                sim.run(200);
                const Raw r1 = read_raw(sim, elem_of(storage));
                REQUIRE(r1.parity == r0.parity);
                CHECK_MESSAGE(differing_bytes(r0.f, r1.f) == 0u, differing_bytes(r0.f, r1.f) << " bytes of the raw slots changed");
                std::size_t nonzero = 0;
                for (std::size_t b = 0; b < r1.f.size(); ++b) nonzero += r1.f[b] != std::byte{0} ? 1u : 0u;
                CHECK_MESSAGE(nonzero == 0u, nonzero << " bytes of the slots are not +0");
                std::size_t bad = 0;
                for (const float v : read_field(sim, "rho").v) bad += v != 1.0f ? 1u : 0u;
                for (const float v : read_field(sim, "u").v) bad += v != 0.0f ? 1u : 0u;
                CHECK(bad == 0u);
            }
    {
        Setup s = rest_box("f32", false);
        s.u = "where(abs(x-12) + abs(y-8) + abs(z-4) < 0.5, 1e-3, 0), 0, 0";
        ol::Simulation sim = make_cum(s);
        const Raw r0 = read_raw(sim, "f32");
        sim.run(200);
        CHECK(differing_bytes(r0.f, read_raw(sim, "f32").f) > 0u);
    }
}

TEST_CASE("test 6 (a): rest state with an open face (D3Q27 and D3Q19, CharacteristicBoundary on x- and x+): every shifted population stays +0 for 100 steps") {
    for (const char* lattice : {"D3Q27", "D3Q19"}) {
    Setup s;
    s.shape = {24, 8, 4};
    s.lattice = lattice;
    s.tau0 = 0.6;
    s.wale = std::nullopt;
    s.faces = {{"x-", turbolbm_obc2::open_face(0.0)}, {"x+", turbolbm_obc2::open_face(0.0)}};
    ol::Simulation sim = make_cum(s);
    sim.run(100);
    const Raw r = read_raw(sim, "f32");
    std::size_t nonzero = 0;
    for (std::size_t b = 0; b < r.f.size(); ++b) nonzero += r.f[b] != std::byte{0} ? 1u : 0u;
    CHECK_MESSAGE(nonzero == 0u, nonzero << " bytes of the slots are not +0 after 100 steps");
    }
}

TEST_CASE("device against the float twin, bit for bit, one step from the state at step 5 of a walled box: without and with a force, omega_2 = 1 and 1.5") {
    struct Row {
        const char* name;
        bool force;
        double bulk;
    };
    for (const char* lattice : {"D3Q27", "D3Q19"})
    for (const Row& row : {Row{"noforce", false, 1.0}, Row{"force", true, 1.0}, Row{"noforce_bulk1.5", false, 1.5}, Row{"force_bulk1.5", true, 1.5}}) {
        INFO(std::string(lattice) << " " << std::string(row.name));
        Setup s = cum_box("f32", lattice);
        if (row.force) s.body_force = std::array<double, 3>{1e-5, 2e-6, 0.0};
        const CumStep r = cum_step_check(s, row.bulk);
        MESSAGE(std::string(lattice) << " " << std::string(row.name) << ": " << r.cells << " cells, max |dev - twin| " << r.max_diff << ", bit-identical " << r.identical << " of " << r.values << ", max|f| " << r.max_f << ", max |f* - f| " << r.max_change);
        REQUIRE(r.cells > 0u);
        CHECK(r.max_change > 1e-6);
        CHECK_MESSAGE(r.identical == r.values, (r.values - r.identical) << " values differ from the twin bit for bit (largest difference " << r.max_diff << ", " << r.outside << " outside 4e-7 max|f| + 1e-9)");
    }
}

TEST_CASE("D3Q19: run(50); run(50) equals run(100); two blocks equal one; describe() names the operator") {
    Setup s = cum_box("f32", "D3Q19");
    s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
    ol::Simulation a = make_cum(s, 1.5), c = make_cum(s, 1.5);
    a.run(100);
    c.run(50);
    c.run(50);
    CHECK(differing_bytes(read_raw(a, "f32").f, read_raw(c, "f32").f) == 0u);
    CHECK_MESSAGE(txt_has(a.describe(), "collision.cumulant_d3q19: cumulant collision on D3Q19"), a.describe());
    CHECK_MESSAGE(txt_has(a.describe(), "omega_2 1.5 (run parameter cum_omega_bulk)"), a.describe());
    ol::Options o = options_of(s);
    o.collision.kind = "CUMULANT";
    o.collision.bulk_rate = 1.5;
    o.blocks = {2, 1, 1};
    ol::Simulation b(o);
    declare(b, s);
    b.run(100);
    const std::vector<float> ua = read_field(a, "u").v, ub = read_field(b, "u").v;
    REQUIRE(ua.size() == ub.size());
    std::size_t diff = 0;
    for (std::size_t n = 0; n < ua.size(); ++n) diff += bits(ua[n]) != bits(ub[n]) ? 1u : 0u;
    CHECK(diff == 0u);
}

TEST_CASE("determinism: two runs are bit-identical, run(50); read; run(50) equals run(100); describe() states the operator, omega_2 and zeta") {
    Setup s = cum_box();
    s.body_force = std::array<double, 3>{1e-5, 0.0, 0.0};
    ol::Simulation a = make_cum(s, 1.5), b = make_cum(s, 1.5), c = make_cum(s, 1.5);
    a.run(100);
    b.run(100);
    c.run(50);
    (void)read_field(c, "u");
    c.run(50);
    const Raw ra = read_raw(a, "f32"), rb = read_raw(b, "f32"), rc = read_raw(c, "f32");
    CHECK(differing_bytes(ra.f, rb.f) == 0u);
    CHECK(differing_bytes(ra.f, rc.f) == 0u);
    const std::string d = a.describe();
    CHECK_MESSAGE(txt_has(d, "collision.cumulant: cumulant collision on D3Q27"), d);
    CHECK_MESSAGE(txt_has(d, "rates 3 to 10 fixed at 1"), d);
    CHECK_MESSAGE(txt_has(d, "omega_2 1.5 (run parameter cum_omega_bulk)"), d);
    CHECK_MESSAGE(txt_has(d, "= 0.037037 lattice units"), d);
    CHECK_MESSAGE(txt_has(d, "Galilean correction of [GSPK eqs. (58)-(63)] on"), d);
    a.set_parameter("cum_omega_bulk", {1.0});
    CHECK_MESSAGE(txt_has(a.describe(), "omega_2 1 (run parameter cum_omega_bulk)"), a.describe());
    Setup t = cum_box();
    ol::Options o = options_of(t);
    ol::Simulation srt(o);
    declare(srt, t);
    srt.run(1);
    CHECK_FALSE(txt_has(srt.describe(), "collision.cumulant"));
}
