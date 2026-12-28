#include <fstream>

#include "backend/backend.hpp"
#include "m59_rig.hpp"

using namespace turbolbm_m59;

namespace {

const char* kTypes = "1 + 2*(z>=5) - (z==5)*(x>=8)";
const char* kTypesWitness = "1 + 2*(z>=5) - (z==5)*(x>=8) + (x==11)*(y==6)*(z==2)";

World pool(Shape blocks = {1, 1, 1}) {
    World w;
    w.declare_fill = false;
    w.blocks = blocks;
    return w;
}

ol::Simulation make_pool(const World& w, bool path_b, bool fills = true, const char* types = kTypes) {
    turbolbm::backend::test_cache_root();
    ol::Options o = options_of(w);
    o.devices = turbolbm_test::test_devices();
    ol::Simulation s(o);
    declare(s, w);
    if (fills) fill_shape(s, turbolbm_api::box({-0.5, -0.5, 0.5}, {7.5, 11.5, 4.5}));
    if (fills) fill_shape(s, turbolbm_api::box({7.5, -0.5, 0.5}, {15.5, 11.5, 5.25}));
    if (path_b) s.init("phase", types);
    return s;
}

struct Full {
    std::vector<std::byte> fill, mass, excess, rho, u;
    std::vector<std::uint8_t> phase;
};
Full full(ol::Simulation& s) {
    Full f;
    f.fill = s.field_host("fill_level").bytes;
    f.mass = s.field_host("mass").bytes;
    f.excess = s.field_host("excess_mass").bytes;
    f.rho = s.field_host("rho").bytes;
    f.u = s.field_host("u").bytes;
    f.phase = phase_of(s);
    return f;
}
void check_same(const Full& a, const Full& b) {
    CHECK(turbolbm_api::same_bytes(a.fill, b.fill));
    CHECK(turbolbm_api::same_bytes(a.mass, b.mass));
    CHECK(turbolbm_api::same_bytes(a.excess, b.excess));
    CHECK(turbolbm_api::same_bytes(a.rho, b.rho));
    CHECK(turbolbm_api::same_bytes(a.u, b.u));
    CHECK(a.phase == b.phase);
}

void write_slice(const Shape& sh, std::uint64_t t, const Full& a, const Full& b) {
    try {
        const fs::path dir = fs::current_path() / "test-output" / "fs_pathb";
        fs::create_directories(dir);
        std::ofstream out(dir / ("pool_y6_t" + std::to_string(t) + ".csv"));
        out << "x,z,phase_a,phase_b,fill_a,fill_b,mass_a,mass_b,uz_a,uz_b\n";
        const auto fa = floats(a.fill), fb = floats(b.fill), ma = floats(a.mass), mb = floats(b.mass), ua = floats(a.u), ub = floats(b.u);
        const std::size_t N = static_cast<std::size_t>(sh[0]) * sh[1] * sh[2];
        for (std::uint32_t k = 0; k < sh[2]; ++k)
            for (std::uint32_t i = 0; i < sh[0]; ++i) {
                const std::size_t n = lin(sh, i, 6, k);
                out << i << ',' << k << ',' << int(a.phase[n]) << ',' << int(b.phase[n]) << ',' << fa[n] << ',' << fb[n] << ',' << ma[n] << ',' << mb[n] << ',' << ua[2 * N + n] << ',' << ub[2 * N + n] << '\n';
            }
    } catch (...) {
    }
}

}

TEST_CASE("path B: path B given the S1 types that path A derives for the pool with a step equals path A bit for bit at time 0 and after 40 steps") {
    const World w = pool();
    ol::Simulation a = make_pool(w, false);
    ol::Simulation b = make_pool(w, true);
    const Full a0 = full(a), b0 = full(b);
    check_same(a0, b0);
    const auto f0 = floats(a0.fill);
    CHECK(a0.phase[lin(w.shape, 3, 6, 4)] == 2);
    CHECK(f0[lin(w.shape, 3, 6, 4)] == 1.0f);
    CHECK(a0.phase[lin(w.shape, 11, 6, 5)] == 2);
    CHECK(f0[lin(w.shape, 11, 6, 5)] == 0.75f);
    CHECK(a0.phase[lin(w.shape, 11, 6, 3)] == 1);
    CHECK(a0.phase[lin(w.shape, 3, 6, 5)] == 3);
    write_slice(w.shape, 0, a0, b0);
    a.run(40);
    b.run(40);
    const Full a1 = full(a), b1 = full(b);
    check_same(a1, b1);
    CHECK_FALSE(turbolbm_api::same_bytes(a0.fill, a1.fill));
    write_slice(w.shape, 40, a1, b1);
    ol::Simulation c = make_pool(w, true, true, kTypesWitness);
    const Full c0 = full(c);
    const std::size_t at = lin(w.shape, 11, 6, 2);
    CHECK(a0.phase[at] == 1);
    CHECK(c0.phase[at] == 2);
    CHECK(floats(c0.fill)[at] == 0.5f);
    std::size_t other = 0;
    for (std::size_t n = 0; n < c0.phase.size(); ++n) other += n != at && c0.phase[n] != a0.phase[n];
    CHECK(other == 0);
}

TEST_CASE("path B on a split group (2 x 1 x 1 blocks) equals path B on one block at time 0 and after 20 steps (witness layout: the cell (11, 6, 2) is I with phi = 1/2 only if path B ran)") {
    const World w = pool();
    ol::Simulation one = make_pool(w, true, true, kTypesWitness);
    ol::Simulation two = make_pool(pool({2, 1, 1}), true, true, kTypesWitness);
    const Full o0 = full(one), t0 = full(two);
    check_same(o0, t0);
    for (const Full* f : {&o0, &t0}) {
        CHECK(f->phase[lin(w.shape, 11, 6, 2)] == 2);
        CHECK(floats(f->fill)[lin(w.shape, 11, 6, 2)] == 0.5f);
    }
    one.run(20);
    two.run(20);
    check_same(full(one), full(two));
}

TEST_CASE("path B without fill(): the types alone give liquid where path A gives none (F cells, I cells at 1/2, the demoted row), on one block and on a split group alike") {
    for (const Shape& blocks : {Shape{1, 1, 1}, Shape{2, 1, 1}}) {
        INFO("blocks " << blocks[0] << " x " << blocks[1] << " x " << blocks[2]);
        const World w = pool(blocks);
        ol::Simulation s = make_pool(w, true, false);
        const Full f = full(s);
        const auto phi = floats(f.fill);
        CHECK(popcount_cells(f.phase, 1) > 0);
        CHECK(f.phase[lin(w.shape, 11, 6, 5)] == 2);
        CHECK(phi[lin(w.shape, 11, 6, 5)] == 0.5f);
        CHECK(f.phase[lin(w.shape, 3, 6, 4)] == 2);
        CHECK(phi[lin(w.shape, 3, 6, 4)] == 1.0f);
        CHECK(f.phase[lin(w.shape, 11, 6, 3)] == 1);
        if (blocks[0] == 2) {
            ol::Simulation one = make_pool(pool(), true, false);
            check_same(full(one), f);
        }
    }
}

TEST_CASE("path B: a declaration selects it, and an unset cell is gas; init(\"phase\", \"0\") with fill(Box) gives no liquid") {
    const World w = pool();
    turbolbm::backend::test_cache_root();
    ol::Options o = options_of(w);
    o.devices = turbolbm_test::test_devices();
    ol::Simulation s(o);
    declare(s, w);
    fill_shape(s, turbolbm_api::box({-0.5, -0.5, 0.5}, {15.5, 11.5, 4.5}));
    s.init("phase", "0");
    const auto p = phase_of(s);
    CHECK(popcount_cells(p, 1) == 0);
    CHECK(popcount_cells(p, 2) == 0);
    CHECK(popcount_cells(p, 3) == static_cast<std::uint64_t>(w.shape[0]) * w.shape[1] * (w.shape[2] - 2));
    double vol = 0.0;
    for (float f : floats(s.field_host("fill_level").bytes)) vol += f;
    CHECK(vol == 0.0);
}

TEST_CASE("path B validation: a code that is not 0, 1, 2 or 3 is refused naming its requirement code and the first cell; init(\"phase\") without the free surface is refused naming its requirement code") {
    const World w = pool();
    for (const char* expr : {"1.5", "4", "-1", "1 + (x==3)*(y==2)*(z==1)*0.25"}) {
        INFO("expression " << expr);
        turbolbm::backend::test_cache_root();
        ol::Options o = options_of(w);
        o.devices = turbolbm_test::test_devices();
        ol::Simulation s(o);
        declare(s, w);
        s.init("phase", expr);
        const auto t = turbolbm_api::catch_error([&] { (void)s.field_host("fill_level"); });
        CHECK(t.thrown);
        CHECK(has(t.message, "FS-4"));
        CHECK(has(t.message, "phase"));
        if (std::string(expr).find("x==3") != std::string::npos) CHECK(has(t.message, "(3, 2, 1)"));
        else CHECK(has(t.message, "(0, 0, 0)"));
    }
    ol::Options o = turbolbm_api::opts(w.shape, w.lattice, 0.1);
    o.devices = turbolbm_test::test_devices();
    ol::Simulation s(o);
    s.init("phase", "1");
    const auto t = turbolbm_api::catch_error([&] { (void)s.field_host("rho"); });
    CHECK(t.thrown);
    CHECK(has(t.message, "FS-4"));
    CHECK(has(t.message, "phase"));
}
