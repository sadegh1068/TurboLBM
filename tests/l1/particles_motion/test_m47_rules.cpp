#include "m47_rig.hpp"

#include "../../common/m46_particles.hpp"

using namespace turbolbm::test::m47;
namespace m46 = turbolbm::test::m46;

namespace {

turbolbm::backend::Device& dev() { return device("m47_rules"); }

struct Coord {
    int i;
    float s;
};

}

TEST_CASE("creation tests at the boundary values: face (i < -1, i = -1 with s < 1/2, i = L-1 with s >= 1/2, i >= L), outlet (index cell pressure) and wall (nearest node a wall cell), counted once under the first rule, no motion afterwards") {
    CellField f(Domain{{16, 16, 12}, {false, true, false}});
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    f.set_class_where([](int x, int, int z) { return x == 15 && z >= 1 && z <= 10; }, CellClass::pressure);
    const std::vector<Coord> xs{{-2, 0.9f}, {-1, 0.49f}, {-1, 0.5f}, {0, 0.0f}, {7, 0.3f}, {14, 0.49f}, {14, 0.5f}, {15, 0.0f}, {15, 0.49f}, {15, 0.5f}, {16, 0.0f}};
    const std::vector<Coord> zs{{-1, 0.49f}, {-1, 0.5f}, {0, 0.49f}, {0, 0.5f}, {1, 0.2f}, {5, 0.5f}, {10, 0.49f}, {10, 0.5f}, {11, 0.0f}, {11, 0.49f}, {11, 0.5f}, {12, 0.0f}};
    std::vector<ParticleRecord> recs;
    for (const Coord& z : zs)
        for (const Coord& x : xs) recs.push_back(record_io({x.i, 8, z.i}, {x.s, 0.3f, z.s}, (recs.size() % 2) ? kKindForceCarrying : kKindTracer));
    REQUIRE(recs.size() == 132);
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler);
        r.set.create(recs);
        const std::vector<ParticleRecord> before = r.set.read_slots();
        r.pass.step();
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == before.size());
        std::array<std::uint64_t, 3> expect{0, 0, 0};
        std::array<std::uint64_t, 3> expect_no_wall_test{0, 0, 0};
        int survivors = 0;
        for (std::size_t n = 0; n < before.size(); ++n) {
            Tracer t;
            for (int a = 0; a < 3; ++a) {
                t.i[a] = before[n].index[a];
                t.s[a] = before[n].offset[a];
            }
            const Reason creation = deactivation_reason(f, t);
            Rules no_wall;
            no_wall.nearest_ignored = true;
            const Reason cw = deactivation_reason(f, t, no_wall);
            host_pass(f, k, Integrator::euler, t);
            const Reason why = t.why;
            INFO("particle " << n << " index " << before[n].index[0] << "," << before[n].index[2] << " offset " << before[n].offset[0] << "," << before[n].offset[2]);
            CHECK(after[n].active == (t.active ? 1 : 0));
            if (why == Reason::wall) ++expect[0];
            if (why == Reason::face) ++expect[1];
            if (why == Reason::outlet) ++expect[2];
            if (cw == Reason::wall) ++expect_no_wall_test[0];
            if (cw == Reason::face) ++expect_no_wall_test[1];
            if (cw == Reason::outlet) ++expect_no_wall_test[2];
            if (creation != Reason::none) {
                CHECK(after[n].index == before[n].index);
                CHECK(m46::bits_equal(after[n].offset, before[n].offset));
            } else {
                ++survivors;
            }
        }
        CHECK(survivors == 22);
        CHECK(expect == std::array<std::uint64_t, 3>{33, 69, 8});
        CHECK(r.set.counters() == expect);
        CHECK(expect != expect_no_wall_test);
        r.run(3);
        CHECK(r.set.counters() == expect);
        const std::vector<ParticleRecord> later = r.set.read_slots();
        for (std::size_t n = 0; n < before.size(); ++n)
            if (after[n].active == 0) CHECK(m46::same(later[n], after[n]));
    }
}

TEST_CASE("the creation tests are those of a particle's first pass: a particle created after three passes inside a wall is deactivated at its first pass and counted once; the earlier ones are not counted again") {
    CellField f = p2b_field();
    Rig r(dev(), f, InterpKernel::phi2, Integrator::euler);
    r.set.create(std::vector<ParticleRecord>{record_io({3, 3, 0}, {0.2f, 0.2f, 0.1f})});
    CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
    CHECK(r.first().u_prev_valid == 0);
    r.run(1);
    CHECK(r.set.counters() == std::array<std::uint64_t, 3>{1, 0, 0});
    r.run(3);
    CHECK(r.set.counters() == std::array<std::uint64_t, 3>{1, 0, 0});
    r.set.create(std::vector<ParticleRecord>{record_io({5, 5, 0}, {0.2f, 0.2f, 0.1f}), record_io({6, 6, 5}, {0.2f, 0.2f, 0.1f})});
    r.run(1);
    CHECK(r.set.counters() == std::array<std::uint64_t, 3>{2, 0, 0});
    const std::vector<ParticleRecord> s = r.set.read_slots();
    REQUIRE(s.size() == 3);
    CHECK(s[1].active == 0);
    CHECK(s[2].active == 1);
    CHECK(s[2].u_prev_valid == 1);
    CHECK(s[0].id == 0);
    CHECK(s[1].id == 1);
    CHECK(s[2].id == 2);
}

TEST_CASE("carry rule on the device: s' = 0, a tiny negative s', s' = 1 keep the offset in [0, 1) with the index of the oracle; tracers and force-carrying particles move identically") {
    struct Case { int i; float s; float ux; int i_end; float s_end; };
    const Case cases[] = {{5, 0.5f, -0.5f, 5, 0.0f}, {5, 0.0f, -1e-9f, 5, 0.0f}, {5, 0.5f, 0.5f, 6, 0.0f}, {5, 0.25f, 0.5f, 5, 0.75f}, {5, 0.75f, 0.5f, 6, 0.25f}};
    for (const Case& c : cases) {
        INFO("i " << c.i << " s " << c.s << " ux " << c.ux);
        CellField f(Domain{{16, 8, 8}, {true, true, true}});
        f.fill_u({c.ux, 0.0f, 0.0f});
        Rig r(dev(), f, InterpKernel::phi2, Integrator::euler);
        r.set.create(std::vector<ParticleRecord>{record_io({c.i, 3, 3}, {c.s, 0.0f, 0.0f}, kKindTracer), record_io({c.i, 3, 3}, {c.s, 0.0f, 0.0f}, kKindForceCarrying)});
        r.run(1);
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == 2);
        for (const ParticleRecord& a : after) {
            CHECK(a.index[0] == c.i_end);
            CHECK(bits_equal(a.offset[0], c.s_end));
            CHECK(a.offset[0] >= 0.0f);
            CHECK(a.offset[0] < 1.0f);
        }
        CHECK(m46::bits_equal(after[0].offset, after[1].offset));
        CHECK(after[0].index == after[1].index);
    }
}

TEST_CASE("offsets stay in [0, 1) and indices inside 0..L-1 over 200 passes of 500 particles in a random periodic field (the index wraps, the carry never leaves the interval)") {
    const int n = 16;
    CellField f(Domain{{n, n, n}, {true, true, true}});
    std::mt19937_64 g(47201);
    std::uniform_real_distribution<float> uf(-0.45f, 0.45f);
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
    std::uniform_real_distribution<double> ur(0.0, 16.0);
    std::vector<ParticleRecord> recs;
    for (int i = 0; i < 500; ++i) recs.push_back(record_at({ur(g), ur(g), ur(g)}));
    Rig r(dev(), f, InterpKernel::phi3, Integrator::adams_bashforth, 1024);
    r.set.create(recs);
    for (int pass = 1; pass <= 200; ++pass) {
        r.pass.step();
        if (pass % 20 == 0) {
            for (const ParticleRecord& p : r.set.read_slots()) {
                for (int a = 0; a < 3; ++a) {
                    REQUIRE(p.offset[a] >= 0.0f);
                    REQUIRE(p.offset[a] < 1.0f);
                    REQUIRE(p.index[a] >= 0);
                    REQUIRE(p.index[a] < n);
                }
                REQUIRE(p.active == 1);
            }
        }
    }
}

TEST_CASE("position type: a tracer at xi = 4000.25 in a frozen uniform field u = 1e-4 moves 1 within 5.4e-4 in 10^4 Euler passes (a single FP32 coordinate gives 0)") {
    CellField f(Domain{{4100, 4, 4}, {false, true, true}});
    f.fill_u({1e-4f, 0.0f, 0.0f});
    Rig r(dev(), f, InterpKernel::phi2, Integrator::euler);
    r.set.create(std::vector<ParticleRecord>{record_at({4000.25, 1.5, 1.5})});
    const double x0 = pos_of(r.first())[0];
    r.run(10000);
    const ParticleRecord p = r.first();
    const double d = pos_of(p)[0] - x0;
    CHECK(std::fabs(d - 1.0) < 5.4e-4);
    CHECK(p.index[0] == 4001);
    CHECK(p.active == 1);
    float x = 4000.25f;
    for (int i = 0; i < 10000; ++i) x += 1e-4f;
    CHECK(static_cast<double>(x) - 4000.25 == 0.0);
    CHECK(std::fabs((static_cast<double>(x) - 4000.25) - 1.0) > 0.5);
}

TEST_CASE("Adams-Bashforth: the first pass is Euler, afterwards 1.5 v - 0.5 v_prev with u_prev stored and u_prev_valid set; a restored particle with u_prev_valid = 1 uses its u_prev, with 0 it ignores it") {
    const Rotation rot;
    const CellField f = rot.field();
    {
        Rig r(dev(), f, InterpKernel::phi2, Integrator::adams_bashforth);
        r.set.create(std::vector<ParticleRecord>{record_at(rot.start())});
        Tracer ab = make_tracer(rot.start()), eu = make_tracer(rot.start());
        for (int pass = 1; pass <= 6; ++pass) {
            r.pass.step();
            host_pass(f, InterpKernel::phi2, Integrator::adams_bashforth, ab);
            host_pass(f, InterpKernel::phi2, Integrator::euler, eu);
            const ParticleRecord rec = r.first();
            INFO("pass " << pass);
            CHECK(rec.u_prev_valid == 1);
            for (int a = 0; a < 3; ++a) {
                CHECK(std::fabs(pos_of(rec)[a] - pos_of(ab)[a]) < 3e-7);
                CHECK(std::fabs(static_cast<double>(rec.u_prev[a]) - static_cast<double>(ab.last_v[a])) < 2e-7);
            }
            if (pass >= 2) {
                double gap = 0.0;
                for (int a = 0; a < 3; ++a) gap = std::max(gap, std::fabs(pos_of(ab)[a] - pos_of(eu)[a]));
                CHECK(gap > 1e-5);
                CHECK(std::fabs(pos_of(rec)[0] - pos_of(eu)[0]) + std::fabs(pos_of(rec)[1] - pos_of(eu)[1]) > 5e-6);
            }
        }
    }
    {
        CellField u(Domain{{16, 16, 16}, {true, true, true}});
        u.fill_u({0.03f, 0.01f, 0.0f});
        Rig r(dev(), u, InterpKernel::phi2, Integrator::adams_bashforth);
        ParticleRecord valid = record_io({4, 4, 4}, {0.0f, 0.0f, 0.0f});
        valid.u_prev = {0.01f, -0.02f, 0.005f};
        valid.u_prev_valid = 1;
        valid.id = 5;
        ParticleRecord invalid = valid;
        invalid.id = 6;
        invalid.u_prev = {0.5f, 0.5f, 0.5f};
        invalid.u_prev_valid = 0;
        r.set.add(std::vector<ParticleRecord>{valid, invalid});
        r.run(1);
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == 2);
        CHECK(pos_of(after[0])[0] - 4.0 == doctest::Approx(1.5 * 0.03 - 0.5 * 0.01).epsilon(1e-5));
        CHECK(pos_of(after[0])[1] - 4.0 == doctest::Approx(1.5 * 0.01 + 0.5 * 0.02).epsilon(1e-5));
        CHECK(pos_of(after[0])[2] - 4.0 == doctest::Approx(-0.5 * 0.005).epsilon(1e-5));
        CHECK(pos_of(after[1])[0] - 4.0 == doctest::Approx(0.03).epsilon(1e-5));
        CHECK(pos_of(after[1])[1] - 4.0 == doctest::Approx(0.01).epsilon(1e-5));
        CHECK(after[0].u_prev_valid == 1);
        CHECK(after[1].u_prev_valid == 1);
        CHECK(after[1].u_prev[0] == doctest::Approx(0.03).epsilon(1e-6));
    }
}

TEST_CASE("health: a displacement of one cell on an axis raises a Numerical error naming its requirement code, the particle id and the step; 0.99999994 does not; the poll leaves the object usable") {
    const int n = 24;
    auto make_field = [&](float ux) {
        CellField f(Domain{{n, 8, 8}, {false, true, true}});
        f.fill_u({0.01f, 0.0f, 0.0f});
        for (int z = 0; z < 8; ++z)
            for (int y = 0; y < 8; ++y)
                for (int x = 18; x < n; ++x) f.set_u(x, y, z, {ux, 0.0f, 0.0f});
        return f;
    };
    std::vector<ParticleRecord> recs;
    std::mt19937_64 g(47202);
    std::uniform_real_distribution<double> ux(2.0, 10.0), uy(0.5, 7.0);
    for (int i = 0; i < 4242; ++i) recs.push_back(record_at({ux(g), uy(g), uy(g)}));
    recs.push_back(record_io({20, 3, 3}, {0.0f, 0.0f, 0.0f}));
    SUBCASE("exactly 1.0: the flag is raised at the pass in which it occurs, with id and step") {
        Rig r(dev(), make_field(0.0f), InterpKernel::phi2, Integrator::euler, 8192);
        const std::vector<std::uint64_t> ids = r.set.create(recs);
        REQUIRE(ids.back() == 4242);
        r.run(36);
        CHECK_NOTHROW(r.pass.check_health());
        CHECK(r.pass.steps_done() == 36);
        r.pass.set_fields(make_field(1.0f).u, make_field(1.0f).cls);
        r.pass.step();
        CHECK(r.pass.steps_done() == 37);
        turbolbm::ErrorKind kind{};
        const std::string text = m46::error_text([&] { r.pass.check_health(); }, &kind);
        REQUIRE_FALSE(text.empty());
        CHECK(kind == turbolbm::ErrorKind::Numerical);
        CHECK(m46::contains(text, "ARCH-30: particle 4242 moved "));
        CHECK(m46::contains(text, " on axis x in the pass with step number 36 "));
        CHECK_FALSE(m46::contains(text, "step number 37"));
        CHECK(m46::contains(text, "EXT-32 allows less than 1"));
        const ParticleRecord p = r.set.read_slots().back();
        CHECK(p.id == 4242);
        CHECK(p.index[0] == 20);
        CHECK(bits_equal(p.offset[0], 0.0f));
    }
    SUBCASE("-1.0 on an axis raises as well; 0.99999994 does not (the control: the threshold is |d| >= 1, not about 1)") {
        {
            Rig r(dev(), make_field(-1.0f), InterpKernel::phi2, Integrator::euler, 8192);
            r.set.create(recs);
            r.pass.step();
            CHECK_FALSE(m46::error_text([&] { r.pass.check_health(); }).empty());
        }
        {
            Rig r(dev(), make_field(0.99999994f), InterpKernel::phi2, Integrator::euler, 8192);
            r.set.create(recs);
            r.run(2);
            CHECK(m46::error_text([&] { r.pass.check_health(); }).empty());
        }
    }
}
