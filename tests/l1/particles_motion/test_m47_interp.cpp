#include "m47_rig.hpp"

using namespace turbolbm::test::m47;

namespace {

turbolbm::backend::Device& dev() { return device("m47_interp"); }

struct OnePass {
    std::vector<ParticleRecord> before, after;
    std::vector<std::array<double, 3>> d;
};

OnePass one_pass(const CellField& f, InterpKernel k, const std::vector<ParticleRecord>& recs, std::uint32_t capacity = 4096) {
    Rig r(dev(), f, k, Integrator::euler, capacity);
    r.set.create(recs);
    OnePass o;
    o.before = r.set.read_slots();
    r.pass.step();
    o.after = r.set.read_slots();
    REQUIRE(o.after.size() == o.before.size());
    for (std::size_t i = 0; i < o.after.size(); ++i) {
        const std::array<double, 3> a = pos_of(o.before[i]), b = pos_of(o.after[i]);
        o.d.push_back({b[0] - a[0], b[1] - a[1], b[2] - a[2]});
    }
    return o;
}

std::vector<ParticleRecord> random_particles(std::uint64_t seed, int n, const std::array<double, 3>& lo, const std::array<double, 3>& hi, std::uint8_t kind = kKindTracer) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<ParticleRecord> v;
    for (int i = 0; i < n; ++i) {
        std::array<double, 3> xi{};
        for (int a = 0; a < 3; ++a) xi[a] = lo[a] + (hi[a] - lo[a]) * uni(g);
        v.push_back(record_at(xi, kind));
    }
    return v;
}

CellField open_box(int n) { return CellField(Domain{{n, n, n}, {false, false, false}}); }

}

TEST_CASE("(2.9 (b)) interpolation of uniform, linear and quadratic fields: uniform and linear exact for phi2, phi3, phi4 (not for phi4'), quadratic equal to the double oracle and not exact for phi2") {
    const int n = 24;
    const std::array<double, 3> lo{4, 4, 4}, hi{19, 19, 19};
    const auto particles = random_particles(47101, 300, lo, hi);
    const std::array<float, 3> uni_v{0.2f, -0.1f, 0.05f};
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        {
            CellField f = open_box(n);
            f.fill_u(uni_v);
            const OnePass o = one_pass(f, k, particles);
            double err = 0.0;
            for (const auto& d : o.d)
                for (int a = 0; a < 3; ++a) err = std::max(err, std::fabs(d[a] - uni_v[a]));
            CHECK(err < 5e-7);
        }
        {
            CellField f = open_box(n);
            f.fill_u([](int x, int y, int z) { return std::array<float, 3>{0.02f * (x - 12), -0.01f * (y - 12) + 0.005f * (x - 12), 0.015f * (z - 12)}; });
            const OnePass o = one_pass(f, k, particles);
            double err = 0.0;
            for (std::size_t i = 0; i < o.d.size(); ++i) {
                const std::array<double, 3> p = pos_of(o.before[i]);
                const std::array<double, 3> exact{0.02 * (p[0] - 12), -0.01 * (p[1] - 12) + 0.005 * (p[0] - 12), 0.015 * (p[2] - 12)};
                for (int a = 0; a < 3; ++a) err = std::max(err, std::fabs(o.d[i][a] - exact[a]));
            }
            if (k == InterpKernel::phi4p)
                CHECK(err > 1e-5);
            else
                CHECK(err < 1e-6);
        }
        {
            CellField f = open_box(n);
            f.fill_u([](int x, int y, int z) { return std::array<float, 3>{0.001f * (x - 12) * (x - 12), 0.0005f * (y - 12) * (z - 12), 0.0007f * (z - 12) * (z - 12)}; });
            const OnePass o = one_pass(f, k, particles);
            double err = 0.0, err_exact = 0.0;
            for (std::size_t i = 0; i < o.d.size(); ++i) {
                const ParticleRecord& r = o.before[i];
                const std::array<double, 3> ref = interp_d(f, k, {r.index[0], r.index[1], r.index[2]}, r.offset);
                const std::array<double, 3> p = pos_of(r);
                const std::array<double, 3> exact{0.001 * (p[0] - 12) * (p[0] - 12), 0.0005 * (p[1] - 12) * (p[2] - 12), 0.0007 * (p[2] - 12) * (p[2] - 12)};
                for (int a = 0; a < 3; ++a) {
                    err = std::max(err, std::fabs(o.d[i][a] - ref[a]));
                    err_exact = std::max(err_exact, std::fabs(o.d[i][a] - exact[a]));
                }
            }
            CHECK(err < 1e-6);
            if (k == InterpKernel::phi2) CHECK(err_exact > 1e-4);
        }
    }
}

TEST_CASE("phi2 is the eight-term trilinear sum with the base node taken by floor: the device equals an independent eight-term formula on a random field") {
    const int n = 16;
    CellField f = open_box(n);
    std::mt19937_64 g(47102);
    std::uniform_real_distribution<float> uf(-0.3f, 0.3f);
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
    const auto particles = random_particles(47103, 500, {1, 1, 1}, {14, 14, 14});
    const OnePass o = one_pass(f, InterpKernel::phi2, particles);
    double err = 0.0;
    for (std::size_t i = 0; i < o.d.size(); ++i) {
        const ParticleRecord& r = o.before[i];
        std::array<double, 3> v{0, 0, 0};
        for (int dz = 0; dz < 2; ++dz)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const double w = (dx ? r.offset[0] : 1.0 - r.offset[0]) * (dy ? r.offset[1] : 1.0 - r.offset[1]) * (dz ? r.offset[2] : 1.0 - r.offset[2]);
                    const std::array<float, 3> u = f.u_at(r.index[0] + dx, r.index[1] + dy, r.index[2] + dz);
                    for (int a = 0; a < 3; ++a) v[a] += w * u[a];
                }
        for (int a = 0; a < 3; ++a) err = std::max(err, std::fabs(o.d[i][a] - v[a]));
    }
    CHECK(err < 5e-7);
}

TEST_CASE("wrap-around on periodic axes only: random field, fully periodic, particles anywhere including the faces, device against the double oracle with wrapped nodes; the same positions on a non-periodic box differ (control)") {
    const int n = 16;
    std::mt19937_64 g(47104);
    std::uniform_real_distribution<float> uf(-0.3f, 0.3f);
    std::vector<std::array<float, 3>> vals(static_cast<std::size_t>(n) * n * n);
    for (auto& v : vals) v = {uf(g), uf(g), uf(g)};
    auto fill = [&](CellField& f) { f.fill_u([&](int x, int y, int z) { return vals[static_cast<std::size_t>(x + n * (y + n * z))]; }); };
    CellField fp(Domain{{n, n, n}, {true, true, true}});
    fill(fp);
    CellField fo = open_box(n);
    fill(fo);
    const auto particles = random_particles(47105, 600, {0, 0, 0}, {16, 16, 16});
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const OnePass o = one_pass(fp, k, particles);
        double err = 0.0;
        for (std::size_t i = 0; i < o.d.size(); ++i) {
            const ParticleRecord& r = o.before[i];
            const std::array<double, 3> ref = interp_d(fp, k, {r.index[0], r.index[1], r.index[2]}, r.offset);
            std::array<double, 3> d = o.d[i];
            for (int a = 0; a < 3; ++a) {
                d[a] -= n * std::round(d[a] / n);
                err = std::max(err, std::fabs(d[a] - ref[a]));
            }
            CHECK(o.after[i].active == 1);
            for (int a = 0; a < 3; ++a) {
                CHECK(o.after[i].index[a] >= 0);
                CHECK(o.after[i].index[a] < n);
            }
        }
        CHECK(err < 2e-6);
        double diff = 0.0;
        for (std::size_t i = 0; i < particles.size(); ++i) {
            const ParticleRecord& r = particles[i];
            const std::array<double, 3> a = interp_d(fp, k, {r.index[0], r.index[1], r.index[2]}, r.offset), b = interp_d(fo, k, {r.index[0], r.index[1], r.index[2]}, r.offset);
            for (int c = 0; c < 3; ++c) diff = std::max(diff, std::fabs(a[c] - b[c]));
        }
        CHECK(diff > 1e-2);
    }
}

TEST_CASE("node rules (2.2B): walls, moving walls, prescribed-equilibrium and pressure cells (NaN velocity) and nodes beyond non-periodic faces, 2000 random particles, device against the FP32 host oracle, positions, active flags and counters") {
    const Domain dom{{20, 16, 14}, {false, true, false}};
    CellField f(dom);
    std::mt19937_64 g(47106);
    std::uniform_real_distribution<float> uf(-0.2f, 0.2f);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
    for (int z = 0; z < dom.L[2]; ++z)
        for (int y = 0; y < dom.L[1]; ++y)
            for (int x = 0; x < dom.L[0]; ++x) {
                const double r = ur(g);
                CellClass c = CellClass::fluid;
                if (r < 0.04) c = CellClass::wall;
                else if (r < 0.07) c = CellClass::moving_wall;
                else if (r < 0.10) c = CellClass::equilibrium;
                else if (r < 0.13) c = CellClass::pressure;
                f.cls[f.at(x, y, z)] = c;
            }
    for (int y = 0; y < dom.L[1]; ++y)
        for (int x = 0; x < dom.L[0]; ++x) f.cls[f.at(x, y, 0)] = CellClass::wall;
    for (int z = 1; z < dom.L[2]; ++z)
        for (int y = 0; y < dom.L[1]; ++y) f.cls[f.at(0, y, z)] = CellClass::equilibrium;
    for (int z = 0; z < dom.L[2]; ++z)
        for (int y = 0; y < dom.L[1]; ++y)
            for (int x = 0; x < dom.L[0]; ++x) {
                const CellClass c = f.cls[f.at(x, y, z)];
                if (c == CellClass::pressure) f.set_u(x, y, z, {nan, nan, nan});
                if (c == CellClass::wall) f.set_u(x, y, z, {5.0f, 5.0f, 5.0f});
            }
    auto particles = random_particles(47107, 2000, {-0.9, 0, -0.9}, {20.9, 16, 14.9});
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler, 4096);
        r.set.create(particles);
        const std::vector<ParticleRecord> before = r.set.read_slots();
        r.pass.step();
        const std::vector<ParticleRecord> after = r.set.read_slots();
        REQUIRE(after.size() == before.size());
        std::array<std::uint64_t, 3> expect_counts{0, 0, 0};
        int compared = 0, mismatched_active = 0;
        double max_pos = 0.0;
        for (std::size_t i = 0; i < before.size(); ++i) {
            Tracer t;
            for (int a = 0; a < 3; ++a) {
                t.i[a] = before[i].index[a];
                t.s[a] = before[i].offset[a];
            }
            host_pass(f, k, Integrator::euler, t);
            if (t.why == Reason::wall) ++expect_counts[0];
            if (t.why == Reason::face) ++expect_counts[1];
            if (t.why == Reason::outlet) ++expect_counts[2];
            if (static_cast<int>(after[i].active) != (t.active ? 1 : 0)) ++mismatched_active;
            if (t.active) {
                const std::array<double, 3> a = pos_of(after[i]), b = pos_of(t);
                for (int c = 0; c < 3; ++c) max_pos = std::max(max_pos, std::fabs(a[c] - b[c]));
                ++compared;
                for (int c = 0; c < 3; ++c) CHECK(std::isfinite(after[i].offset[c]));
            }
        }
        CHECK(compared > 800);
        CHECK(mismatched_active == 0);
        CHECK(max_pos < 2e-6);
        CHECK(r.set.counters() == expect_counts);
        CHECK(expect_counts[0] > 20);
        CHECK(expect_counts[1] > 20);
        CHECK(expect_counts[2] > 5);
    }
}

TEST_CASE("a fluid cell reached by clamping beyond a non-periodic face contributes zero velocity (2.2B): phi4 at xi_x = 0.3 in a uniform field loses the weight of the node at -1") {
    CellField f(Domain{{16, 16, 12}, {false, true, true}});
    f.fill_u({0.1f, 0.0f, 0.0f});
    const std::vector<ParticleRecord> p{record_at({0.3, 8.5, 6.5})};
    for (const InterpKernel k : {InterpKernel::phi3, InterpKernel::phi4, InterpKernel::phi4p}) {
        INFO("kernel " << kernel_name(k));
        const OnePass o = one_pass(f, k, p);
        const ParticleRecord& r = o.before[0];
        const std::array<double, 3> ref = interp_d(f, k, {r.index[0], r.index[1], r.index[2]}, r.offset);
        CHECK(o.d[0][0] == doctest::Approx(ref[0]).epsilon(1e-5));
        CHECK(o.d[0][0] < 0.1 - 1e-3);
        const AxisNodes ax = axis_nodes(k, 0, r.offset[0]);
        CHECK(ax.node[0] == -1);
        CHECK(o.d[0][0] == doctest::Approx(0.1f * (1.0 - ax.wd[0])).epsilon(1e-5));
    }
}

TEST_CASE("adjointness (2.9 (e)): sum_j f_j . u_p,j equals sum_x F(x) . u(x) for random u and f_j with the host scatter of the same kernel; with a different scatter kernel it does not (control)") {
    const int n = 16;
    CellField f(Domain{{n, n, n}, {true, true, true}});
    std::mt19937_64 g(47108);
    std::uniform_real_distribution<float> uf(-0.3f, 0.3f);
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<ParticleRecord> particles = random_particles(47109, 200, {0, 0, 0}, {16, 16, 16}, kKindForceCarrying);
    for (ParticleRecord& r : particles) r.force = {nd(g), nd(g), nd(g)};
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const OnePass o = one_pass(f, k, particles);
        double lhs = 0.0;
        for (std::size_t i = 0; i < particles.size(); ++i)
            for (int a = 0; a < 3; ++a) {
                double d = o.d[i][a];
                d -= n * std::round(d / n);
                lhs += static_cast<double>(particles[i].force[a]) * d;
            }
        auto rhs_with = [&](InterpKernel kk) {
            std::vector<double> F(3 * f.n(), 0.0);
            for (const ParticleRecord& r : particles)
                for (const Scatter& s : scatter_nodes(f, kk, {r.index[0], r.index[1], r.index[2]}, r.offset))
                    for (int a = 0; a < 3; ++a) F[static_cast<std::size_t>(a) * f.n() + f.at(s.cell[0], s.cell[1], s.cell[2])] += s.w * static_cast<double>(r.force[a]);
            double rhs = 0.0;
            for (std::size_t c = 0; c < f.n(); ++c)
                for (int a = 0; a < 3; ++a) rhs += F[static_cast<std::size_t>(a) * f.n() + c] * static_cast<double>(f.u[static_cast<std::size_t>(a) * f.n() + c]);
            return rhs;
        };
        CHECK(std::fabs(lhs - rhs_with(k)) < 2e-5);
        const InterpKernel other = k == InterpKernel::phi2 ? InterpKernel::phi4 : InterpKernel::phi2;
        CHECK(std::fabs(lhs - rhs_with(other)) > 1e-2);
    }
}

TEST_CASE("normalisation (2.9 (c)) with losses: for held force-carrying particles at random positions the lost force plus the host spread over the kept nodes equals sum F_p, and the lost force equals the double oracle within 1e-6 sum|F_p|") {
    CellField f(Domain{{16, 16, 12}, {false, true, false}});
    f.set_class_where([](int x, int, int) { return x == 0 || x == 15; }, CellClass::equilibrium);
    f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
    std::mt19937_64 g(47110);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<ParticleRecord> particles = random_particles(47111, 300, {0.6, 0, 0.6}, {14.4, 16, 10.4}, kKindForceCarrying);
    double sum_abs = 0.0;
    for (ParticleRecord& r : particles) {
        for (int a = 0; a < 3; ++a) {
            r.force[a] = static_cast<float>(1e-4 * nd(g));
            sum_abs += std::fabs(static_cast<double>(r.force[a]));
        }
    }
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        Rig r(dev(), f, k, Integrator::euler, 4096);
        r.set.create(particles);
        r.pass.step();
        const std::vector<ParticleRecord> after = r.set.read_slots();
        for (const ParticleRecord& a : after) CHECK(a.active == 1);
        std::array<double, 3> expect_lost{0, 0, 0}, kept{0, 0, 0}, total{0, 0, 0};
        for (const ParticleRecord& p : particles) {
            const std::array<int, 3> idx{p.index[0], p.index[1], p.index[2]};
            const double share = lost_share_d(f, k, idx, p.offset);
            double kept_w = 0.0;
            for (const Scatter& s : scatter_nodes(f, k, idx, p.offset)) kept_w += s.w;
            CHECK(kept_w + share == doctest::Approx(1.0).epsilon(1e-13));
            for (int a = 0; a < 3; ++a) {
                expect_lost[a] += share * static_cast<double>(p.force[a]);
                kept[a] += kept_w * static_cast<double>(p.force[a]);
                total[a] += static_cast<double>(p.force[a]);
            }
        }
        const std::array<double, 3> lost = lost_force(r.set.state());
        for (int a = 0; a < 3; ++a) {
            CHECK(std::fabs(lost[a] - expect_lost[a]) <= 1.6e-6 * sum_abs);
            CHECK(std::fabs(lost[a] + kept[a] - total[a]) <= 1.6e-6 * sum_abs);
        }
        CHECK(norm3(expect_lost) > 1e-3 * sum_abs);
        CHECK(r.set.counters() == std::array<std::uint64_t, 3>{0, 0, 0});
    }
}
