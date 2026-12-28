#include "m59_rig.hpp"

using namespace turbolbm_m59;

namespace {

constexpr double kTwoM40 = 9.094947017729282e-13;

long double host_fluid_mass(ol::Simulation& s, const Shape& sh) {
    const auto fill = floats(s.field_host("fill_level").bytes);
    const auto rho = floats(s.field_host("rho").bytes);
    const auto phase = phase_of(s);
    long double m = 0.0L;
    for (std::size_t n = 0; n < phase.size(); ++n)
        if (phase[n] == 1 || phase[n] == 2) m += static_cast<long double>(fill[n] * rho[n]);
    (void)sh;
    return m;
}
long double host_sum(const std::vector<std::byte>& b) {
    long double m = 0.0L;
    for (float v : floats(b)) m += static_cast<long double>(v);
    return m;
}

}

TEST_CASE("H2 mass reader at time 0: exact sum of the fill levels, census, equal on 1 and 2 blocks") {
    World w1;
    World w2 = w1;
    w2.blocks = {2, 1, 1};
    ol::Simulation a = make(w1), b = make(w2);
    const Mass ma = mass_of(a), mb = mass_of(b);
    const auto phase = phase_of(a);
    CHECK(ma.n_f + ma.n_i + ma.n_g == w1.shape[0] * w1.shape[1] * (w1.shape[2] - 2));
    CHECK(ma.n_f == popcount_cells(phase, 1));
    CHECK(ma.n_i == popcount_cells(phase, 2));
    CHECK(ma.n_g == popcount_cells(phase, 3));
    CHECK_MESSAGE(((ma.n_f > 0 && ma.n_i > 0 && ma.n_g > 0)), "the world has all three phases");
    CHECK(ma.n_inv5 == 0);
    const long double sum_phi = host_sum(a.field_host("fill_level").bytes);
    CHECK_MESSAGE(std::fabs(static_cast<double>(ma.mass - sum_phi)) <= static_cast<double>(ma.n_f + ma.n_i) * kTwoM40, "M_tot(0) = sum of phi: " << ma.mass << " vs " << static_cast<double>(sum_phi));
    {
        const long double hm = host_fluid_mass(a, w1.shape);
        CHECK_MESSAGE(std::fabs(static_cast<double>(ma.fluid_mass - hm)) <= static_cast<double>(ma.n_f + ma.n_i) * kTwoM40, "fluid mass equals the host sum of phi rho: " << ma.fluid_mass << " vs " << static_cast<double>(hm));
        World w0;
        w0.sigma = 0.0;
        ol::Simulation z = make(w0);
        const Mass mz = mass_of(z);
        const long double sp = host_sum(z.field_host("fill_level").bytes);
        CHECK_MESSAGE(std::fabs(static_cast<double>(mz.fluid_mass - sp)) <= static_cast<double>(mz.n_f + mz.n_i) * 5.9604644775390625e-08,
                   "sigma = 0: fluid mass at time 0 is the sum of phi: " << mz.fluid_mass << " vs " << static_cast<double>(sp));
    }
    CHECK(bits(ma.mass) == bits(mb.mass));
    CHECK(bits(ma.fluid_mass) == bits(mb.fluid_mass));
    CHECK(ma.n_f == mb.n_f);
    CHECK(ma.n_i == mb.n_i);
    CHECK(ma.n_g == mb.n_g);
}

TEST_CASE("H2 mass reader during a run: equal on 1 and 2 blocks, drift within the documented bound") {
    World w1;
    World w2 = w1;
    w2.blocks = {2, 1, 1};
    ol::Simulation a = make(w1), b = make(w2);
    const double m0 = mass_of(a).mass;
    std::uint64_t t = 0;
    bool census_moved = false;
    std::uint64_t ni0 = mass_of(a).n_i;
    for (std::uint64_t to : {7, 8, 25}) {
        a.run(to - t);
        b.run(to - t);
        t = to;
        const Mass ma = mass_of(a), mb = mass_of(b);
        CHECK_MESSAGE(bits(ma.mass) == bits(mb.mass), "t = " << t << ": " << ma.mass << " vs " << mb.mass);
        CHECK_MESSAGE(bits(ma.fluid_mass) == bits(mb.fluid_mass), "t = " << t << " fluid mass (read after the bring-up of rho)");
        CHECK(ma.n_f == mb.n_f);
        CHECK(ma.n_i == mb.n_i);
        CHECK(ma.n_g == mb.n_g);
        CHECK(ma.n_inv5 == mb.n_inv5);
        census_moved = census_moved || ma.n_i != ni0;
        const double D = std::fabs(ma.mass - m0) / (std::ldexp(1.0, -24) * std::sqrt(std::fmax(static_cast<double>(t), 100.0) * static_cast<double>(ma.n_f + ma.n_i)));
        CHECK_MESSAGE(D <= 150.0, "t = " << t << ": D = " << D << " (D(t) <= 150)");
    }
    CHECK_MESSAGE(census_moved, "the census of the interface changed during the run (the case converts cells)");
    CHECK_MESSAGE(max_abs(snap(a).excess) > 0.0, "excess mass is parked at step 25 (the reader's c m_ex term is exercised)");
    CHECK_MESSAGE(turbolbm_api::same_bytes(snap(a).excess, snap(b).excess), "excess_mass equal on 1 and 2 blocks");
}

TEST_CASE("H2 fluid_mass is read after the bring-up of rho") {
    World w;
    ol::Simulation a = make(w), b = make(w);
    a.run(7);
    b.run(7);
    const double fa1 = mass_of(a).fluid_mass;
    (void)a.field_host("rho");
    const double fa2 = mass_of(a).fluid_mass;
    (void)b.field_host("rho");
    const double fb = mass_of(b).fluid_mass;
    CHECK_MESSAGE(bits(fa1) == bits(fa2), "two reads at one step: " << fa1 << " vs " << fa2);
    CHECK_MESSAGE(bits(fa1) == bits(fb), "read order does not matter: " << fa1 << " vs " << fb);
    const long double host = host_fluid_mass(a, w.shape);
    const Mass m = mass_of(a);
    CHECK_MESSAGE(std::fabs(static_cast<double>(m.fluid_mass - host)) <= static_cast<double>(m.n_f + m.n_i) * kTwoM40, "fluid mass equals the host sum: " << m.fluid_mass << " vs " << static_cast<double>(host));
    CHECK_MESSAGE(((max_abs(snap(a).excess) > 0.0 ? m.mass != m.fluid_mass : true)), "M_tot and the fluid mass are different quantities when excess mass is parked");
}

TEST_CASE("H3 host read of u and rho: one bring-up, same values, no change of the state") {
    World w;
    ol::Simulation a = make(w), b = make(w);
    a.run(7);
    b.run(7);
    const Snap before = snap(a);
    const ol::FieldArray u1 = a.field_host("u");
    REQUIRE(u1.valid_time.has_value());
    CHECK(*u1.valid_time == a.time());
    const ol::FieldArray u2 = a.field_host("u");
    CHECK(turbolbm_api::same_bytes(u1.bytes, u2.bytes));
    CHECK(u2.valid_time == u1.valid_time);
    const ol::FieldArray r1 = a.field_host("rho");
    CHECK(r1.valid_time == u1.valid_time);
    CHECK_MESSAGE(same(before, snap(a)), "the three free-surface fields are unchanged by the reads");
    a.run(5);
    b.run(5);
    CHECK_MESSAGE(same(snap(a), snap(b)), "a run with reads equals a run without (negative control: the state is not trivially the same, excess is parked)");
    CHECK(max_abs(snap(b).excess) > 0.0);
    CHECK(turbolbm_api::same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
    CHECK(turbolbm_api::same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
}

TEST_CASE("H3 reading fill_level, mass and excess_mass needs no bring-up (strict policy)") {
    World w;
    ol::Options o = options_of(w);
    o.policy = "strict";
    ol::Simulation s(std::move(o));
    declare(s, w);
    s.run(6);
    CHECK_NOTHROW((void)s.field_host("fill_level"));
    CHECK_NOTHROW((void)s.field_host("mass"));
    CHECK_NOTHROW((void)s.field_host("excess_mass"));
    const auto t = catch_error([&] { (void)s.field_host("u"); });
    CHECK_MESSAGE(t.thrown, "strict: u is derived and stale after run(): refused (ARCH-9), proves the read of fill_level above ran no bring-up that made it current");
    CHECK_MESSAGE(((has(t.message, "ARCH-9") || has(t.message, "valid"))), t.message);
}

TEST_CASE("H3 bring-up equals the values of P0 plus the fused pass of the next step") {
    World w;
    const std::uint64_t t = 7;
    ol::Simulation a = make(w);
    a.run(t);
    const std::vector<float> ua = floats(a.field_host("u").bytes), ra = floats(a.field_host("rho").bytes);
    const std::vector<std::uint8_t> pa = phase_of(a);

    ol::Simulation c = make(w);
    const fs::path dir = out_dir("m59_h3_fused");
    c.output_fields(dir.string(), {"rho", "u"}, 1);
    c.run(t);
    const std::vector<std::uint8_t> p7 = phase_of(c);
    c.run(1);
    const std::vector<std::uint8_t> p8 = phase_of(c);
    REQUIRE(turbolbm_api::vtkhdf_files(dir).count(t) == 1);
    turbolbm_api::H5 h(turbolbm_api::vtkhdf_files(dir).at(t));
    const std::vector<float> rc = h.floats("/VTKHDF/PointData/rho"), uc = h.floats("/VTKHDF/PointData/u");
    const std::size_t N = pa.size();
    REQUIRE(rc.size() == N);
    REQUIRE(uc.size() == 3 * N);
    CHECK(pa == p7);
    std::size_t compared = 0, bad = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!(p7[n] == 1 || p7[n] == 2) || p7[n] != p8[n]) continue;
        ++compared;
        bool ok = bits(ra[n]) == bits(rc[n]);
        for (std::size_t k = 0; k < 3; ++k) ok = ok && bits(ua[k * N + n]) == bits(uc[3 * n + k]);
        bad += !ok;
    }
    CHECK_MESSAGE(compared > N / 10, "cells compared: " << compared);
    CHECK_MESSAGE(bad == 0, bad << " of " << compared << " cells differ between the bring-up and the sample of the fused pass");
}

namespace {
void check_host_write_refused(ol::Simulation& s, const std::string& what, const std::function<void()>& write) {
    const Snap before = snap(s);
    const Mass m_before = mass_of(s);
    const auto t = catch_error(write);
    REQUIRE_MESSAGE(t.thrown, what << ": the write was accepted");
    CHECK_MESSAGE(has(t.message, "FS-4"), what << ": " << t.message);
    CHECK_MESSAGE(has(t.message, "after finalisation is refused"), what << ": " << t.message);
    CHECK_MESSAGE(same(before, snap(s)), what << ": a refusal leaves the state as it was");
    CHECK(bits(mass_of(s).mass) == bits(m_before.mass));
}
}

TEST_CASE("H4 host write of fill_level between steps is refused") {
    World w;
    ol::Simulation s = make(w);
    s.run(5);
    const ol::FieldArray base = s.field_host("fill_level");
    ol::FieldArray edited = base;
    std::vector<float> f = floats(base.bytes);
    const std::size_t hole = lin(w.shape, 7, 5, 4);
    REQUIRE(f[hole] == 1.0f);
    f[hole] = 0.0f;
    edited.bytes = bytes(f);
    check_host_write_refused(s, "fill_level", [&] { s.field_upload("fill_level", base, edited); });
}

TEST_CASE("H4 host write of the cell type between steps is refused") {
    World w;
    ol::Simulation s = make(w);
    s.run(5);
    const ol::FieldArray base = s.field_host("celltype");
    ol::FieldArray edited = base;
    const std::size_t wall_cell = lin(w.shape, 3, 3, 0), target = lin(w.shape, 12, 9, 8);
    const std::size_t es = base.bytes.size() / (static_cast<std::size_t>(w.shape[0]) * w.shape[1] * w.shape[2]);
    std::memcpy(edited.bytes.data() + target * es, base.bytes.data() + wall_cell * es, es);
    check_host_write_refused(s, "celltype", [&] { s.field_upload("celltype", base, edited); });
}

TEST_CASE("H4 host write of mass, excess_mass and phase between steps is refused") {
    World w;
    ol::Simulation s = make(w);
    s.run(5);
    for (const char* name : {"mass", "excess_mass", "phase"}) {
        const ol::FieldArray base = s.field_host(name);
        ol::FieldArray edited = base;
        edited.bytes[lin(w.shape, 7, 5, 4) * (base.bytes.size() / (static_cast<std::size_t>(w.shape[0]) * w.shape[1] * w.shape[2]))] ^= std::byte{1};
        check_host_write_refused(s, name, [&] { s.field_upload(name, base, edited); });
    }
}

TEST_CASE("H4 control: at time 0 the sum of the mass field equals the reader") {
    World w;
    ol::Simulation s = make(w);
    const Mass m = mass_of(s);
    CHECK(std::fabs(static_cast<double>(host_sum(s.field_host("mass").bytes) - m.mass)) <= static_cast<double>(m.n_f + m.n_i) * kTwoM40);
    CHECK(max_abs(snap(s).excess) == 0.0);
}
