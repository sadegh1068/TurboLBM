#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "m57_rig.hpp"

using namespace turbolbm_m57;

namespace {

void check_store(Store st) {
    const Oracle o = load_oracle("drop");
    const std::vector<std::size_t> gl = gas_link_cells(o);
    REQUIRE_MESSAGE(gl.size() > 100, "the state has only " << gl.size() << " interface cells with a gas link");
    turbolbm_m54::Single& s = rig57(o.d, par_of_drop(o), st);
    if (!hardware_obtained(s, st)) {
        MESSAGE("SKIPPED (" << store_name(st) << "): the device did not select the hardware f16s accessor (its start-up self-test fell back to software): " << s.built.storage.line());
        return;
    }
    const sm::ParamTable tab = default_table();
    for (const std::uint64_t t : {0ull, 1ull, 3ull}) {
        INFO("storage " << store_name(st) << ", time " << t);
        const Bring b = bringup_at(s, o, tab, t);
        CHECK_MESSAGE(b.moments_passes == 1, "the on-demand sequence ran " << b.moments_passes << " times");
        CHECK(b.step == t);
        REQUIRE(b.valid_rho.has_value());
        REQUIRE(b.valid_u.has_value());
        CHECK(*b.valid_rho == t);
        CHECK(*b.valid_u == t);
        std::optional<std::uint64_t> vw;
        const Moments w = written_at(s, o, tab, t, nullptr, &vw);
        REQUIRE(vw.has_value());
        CHECK_MESSAGE(*vw == t, "the writing step number " << t << " wrote valid_time " << *vw);
        const std::size_t dr = cells_differing(b.m.rho, w.rho, 1), du = cells_differing(b.m.u, w.u, 3);
        CHECK_MESSAGE(dr == 0, dr << " cells differ in rho between the bring-up at time " << t << " and the writing step number " << t << " (" << store_name(st) << ")");
        CHECK_MESSAGE(du == 0, du << " cells differ in u between the bring-up at time " << t << " and the writing step number " << t << " (" << store_name(st) << ")");
        std::size_t moving = 0;
        for (const std::size_t n : gl) moving += (float_at(b.m.u, n) != 0.0f || float_at(b.m.u, o.N() + n) != 0.0f || float_at(b.m.u, 2 * o.N() + n) != 0.0f) ? 1u : 0u;
        CHECK_MESSAGE(moving > gl.size() / 2, "only " << moving << " of " << gl.size() << " interface cells with a gas link have a velocity");
        const std::vector<std::string> d = raw_differences(b.before, b.after);
        CHECK_MESSAGE(d.empty(), "the bring-up changed the raw state: " << (d.empty() ? "" : d[0]) << (d.size() > 1 ? " and others" : ""));
        for (const char* name : {"f", "celltype", "mass", "fill_level", "excess_mass"}) CHECK_MESSAGE(has_field(b.before, name), "the raw state has no field " << name << " (the comparison would be vacuous)");
        const Moments c = t > 0 ? written_at(s, o, tab, t - 1) : written_at(s, o, tab, 1);
        const std::size_t cr = cells_differing(b.m.rho, c.rho, 1), cu = cells_differing(b.m.u, c.u, 3);
        CHECK_MESSAGE(cr > gl.size() / 2, "control: the bring-up equals the moments of the " << (t > 0 ? "previous" : "next") << " time in rho in all but " << cr << " cells");
        CHECK_MESSAGE(cu > gl.size() / 2, "control: the bring-up equals the moments of the " << (t > 0 ? "previous" : "next") << " time in u in all but " << cu << " cells");
    }
}

}

TEST_CASE("bring-up equals the writing step, f32, time-varying body force table, times 0, 1, 3; raw state unchanged; negative control: the neighbouring time differs") { check_store(Store::f32); }

TEST_CASE("bring-up equals the writing step, f16s (software), time-varying body force table, times 0, 1, 3; raw state unchanged; negative control: the neighbouring time differs") { check_store(Store::f16s); }

TEST_CASE("bring-up equals the writing step, f16c, time-varying body force table, times 0, 1, 3; raw state unchanged; negative control: the neighbouring time differs") { check_store(Store::f16c); }

TEST_CASE("bring-up equals the writing step, f16s with the HARDWARE accessor requested (skipped with the reason when the device falls back to software), times 0, 1, 3; raw state unchanged; negative control: the neighbouring time differs") { check_store(Store::f16s_hw); }

TEST_CASE("negative control of the raw-state comparison: one writing step changes the raw state (populations, mass, cell types), so that 'unchanged by the bring-up' can fail") {
    const Oracle o = load_oracle("drop");
    turbolbm_m54::Single& s = rig57(o.d, par_of_drop(o), Store::f32);
    const Bring b = bringup_at(s, o, default_table(), 2);
    s.drv.run(1, "writing");
    const sm::RawState next = s.drv.raw_state();
    const std::vector<std::string> d = raw_differences(b.after, next);
    CHECK_MESSAGE(!d.empty(), "a writing step changed nothing in the raw state");
    const auto has = [&](const char* n) { return std::find(d.begin(), d.end(), std::string(n)) != d.end(); };
    CHECK_MESSAGE(has("f"), "a writing step did not change the populations");
    CHECK_MESSAGE(has("mass"), "a writing step did not change the mass");
    CHECK_MESSAGE(has("celltype"), "the writing step did not change the cell types (the marking of fs_mark)");
}

TEST_CASE("the bring-up is repeatable: two bring-ups at the same time give the same bits, and a bring-up in the middle changes nothing of what the run computes afterwards (form)") {
    const Oracle o = load_oracle("drop");
    turbolbm_m54::Single& s = rig57(o.d, par_of_drop(o), Store::f16s);
    const sm::ParamTable tab = default_table();
    prepare(s, o, tab);
    s.drv.run(3, "writing");
    s.drv.invalidate_derived();
    const Bytes r1 = s.drv.read("rho");
    s.drv.invalidate_derived();
    const Bytes r2 = s.drv.read("rho");
    CHECK_MESSAGE(cells_differing(r1, r2, 1) == 0, "two bring-ups at the same time differ");
    s.drv.run(2, "writing");
    const sm::RawState a = s.drv.raw_state();
    const Bytes rho_a = s.drv.read_field("rho"), u_a = s.drv.read_field("u");
    prepare(s, o, tab);
    s.drv.run(5, "writing");
    const sm::RawState b = s.drv.raw_state();
    const std::vector<std::string> d = raw_differences(a, b);
    CHECK_MESSAGE(d.empty(), "a bring-up in the middle changed the run: " << (d.empty() ? "" : d[0]));
    CHECK(cells_differing(rho_a, s.drv.read_field("rho"), 1) == 0);
    CHECK(cells_differing(u_a, s.drv.read_field("u"), 3) == 0);
    prepare(s, o, tab);
    s.drv.run(4, "writing");
    CHECK_MESSAGE(!raw_differences(a, s.drv.raw_state()).empty(), "control: the run of four steps has the state of five");
}

TEST_CASE("a plain host read of rho after n writing steps (no invalidate_derived) runs exactly one moments pass, valid_time == n, equals the next writing step; a second read runs none; negative control: the previous time differs") {
    const Oracle o = load_oracle("drop");
    const sm::ParamTable tab = default_table();
    for (const Store st : {Store::f32, Store::f16s}) {
        turbolbm_m54::Single& s = rig57(o.d, par_of_drop(o), st);
        for (const std::uint64_t n : {1ull, 3ull}) {
            INFO("storage " << store_name(st) << ", " << n << " writing steps");
            prepare(s, o, tab);
            s.drv.run(n, "writing");
            s.drv.finish();
            const std::optional<std::uint64_t> before = s.drv.valid_time("rho");
            REQUIRE(before.has_value());
            CHECK_MESSAGE(*before == n - 1, "the writing step n - 1 left valid_time " << *before);
            const Bytes rho = s.drv.read("rho");
            const Bytes u = s.drv.read("u");
            CHECK_MESSAGE(s.drv.finish().moments_passes == 1, "the first read(s) did not run exactly one moments pass");
            CHECK(s.drv.valid_time("rho") == std::optional<std::uint64_t>(n));
            CHECK(s.drv.valid_time("u") == std::optional<std::uint64_t>(n));
            const Bytes rho2 = s.drv.read("rho");
            CHECK_MESSAGE(s.drv.finish().moments_passes == 0, "a second read of a valid field ran a moments pass");
            CHECK(cells_differing(rho, rho2, 1) == 0);
            const Moments w = written_at(s, o, tab, n);
            CHECK_MESSAGE(cells_differing(rho, w.rho, 1) == 0, "rho of the plain read differs from the next writing step");
            CHECK_MESSAGE(cells_differing(u, w.u, 3) == 0, "u of the plain read differs from the next writing step");
            const Moments c = written_at(s, o, tab, n - 1);
            CHECK_MESSAGE(cells_differing(rho, c.rho, 1) > 100, "control: the read equals the moments of the previous time");
        }
    }
}
