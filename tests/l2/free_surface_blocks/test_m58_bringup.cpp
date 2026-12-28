#include "m58_case.hpp"

using namespace turbolbm_m58;

namespace {

sm::ParamTable force_table() {
    return sm::ParamTable{{0.0, 80.0}, {{3e-4, -2e-4, -1.5e-3}, {-2e-4, 4e-4, -9e-4}}};
}

struct TableGuard {
    Single* s;
    sm::BlockGroup* g;
    TableGuard(Single& single_, sm::BlockGroup& group_) : s(&single_), g(&group_) {
        s->drv.set_parameter("body_force", force_table());
        for (std::size_t b = 0; b < g->size(); ++b) g->driver(b).set_parameter("body_force", force_table());
    }
    ~TableGuard() {
        const Par p = dynamic_par();
        try {
            s->drv.set_parameter("body_force", std::vector<double>{p.force[0], p.force[1], p.force[2]});
            for (std::size_t b = 0; b < g->size(); ++b) g->driver(b).set_parameter("body_force", std::vector<double>{p.force[0], p.force[1], p.force[2]});
        } catch (...) {
        }
    }
};

struct Choice {
    std::uint64_t t = 0;
    Conv whole, cut;
    std::vector<std::uint8_t> before, after;
};

Choice choose_step(const Trace& tr, const Dims& d, const Cuts& cuts) {
    Choice best;
    int best_score = -1;
    for (std::uint64_t t = 1; t < tr.phase.size(); ++t) {
        const Conv whole = conversions(tr.phase[t - 1], tr.phase[t], d, cuts, false);
        const Conv cut = conversions(tr.phase[t - 1], tr.phase[t], d, cuts, true);
        const int kinds = (whole.gi > 0) + (whole.i_f > 0) + (whole.ig > 0) + (whole.fi > 0);
        const int score = 1000 * kinds + static_cast<int>(cut.gi) * 10 + static_cast<int>(cut.all());
        if (score > best_score) {
            best_score = score;
            best.t = t;
            best.whole = whole;
            best.cut = cut;
            best.before = tr.phase[t - 1];
            best.after = tr.phase[t];
        }
    }
    return best;
}

std::size_t differing_in(const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t ncomp, const std::vector<bool>& mask) {
    REQUIRE(a.size() == b.size());
    const std::size_t N = a.size() / (4 * ncomp);
    std::size_t cnt = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (!mask.empty() && !mask[n]) continue;
        bool dif = false;
        for (std::size_t k = 0; k < ncomp; ++k) dif = dif || std::memcmp(&a[4 * (k * N + n)], &b[4 * (k * N + n)], 4) != 0;
        cnt += dif ? 1u : 0u;
    }
    return cnt;
}

std::size_t count_of(const std::vector<bool>& m) {
    std::size_t c = 0;
    for (const bool b : m) c += b ? 1u : 0u;
    return c;
}

struct Values {
    std::vector<std::byte> rho, u;
};

void bring_single(Single& s, const Choice& ch, const Case& c, Values& out, Values& stale, sm::RawState& raw_t) {
    load_single(s, c);
    s.drv.run(ch.t, "writing");
    s.drv.finish();
    const std::optional<std::uint64_t> vt0 = s.drv.valid_time("rho");
    REQUIRE_MESSAGE(vt0.has_value(), "valid_time of rho never written");
    CHECK_MESSAGE(*vt0 == ch.t - 1, "after the step with number " << ch.t - 1 << " the valid time of rho is " << *vt0 << ", gives " << ch.t - 1 << " (P3' and P4' must not make rho valid at the new time)");
    raw_t = s.drv.raw_state();
    stale.rho = s.drv.read_field("rho");
    stale.u = s.drv.read_field("u");
    s.drv.finish();
    out.rho = s.drv.read("rho");
    out.u = s.drv.read("u");
    const sm::RunStats st = s.drv.finish();
    CHECK_MESSAGE(st.moments_passes == 1, "the host read of rho and u ran the moments-only sequence " << st.moments_passes << " times (once expected)");
    CHECK(s.drv.valid_time("rho") == std::optional<std::uint64_t>(ch.t));
    CHECK(s.drv.valid_time("u") == std::optional<std::uint64_t>(ch.t));
    CHECK(s.drv.step() == ch.t);
    const std::vector<std::string> diff = turbolbm_m57::raw_differences(raw_t, s.drv.raw_state());
    std::string names;
    for (const std::string& n : diff) names += n + " ";
    CHECK_MESSAGE(diff.empty(), "the bring-up changed the raw state: " << names);
}

}

TEST_CASE("the bring-up of rho and u after a writing step on the single block and on 2 blocks, f32 and f16s, no forced invalidation") {
    const Case c = dynamic_case();
    const Par par = dynamic_par();
    for (const Store st : {Store::f32, Store::f16s}) {
        SUBCASE(turbolbm_m57::store_name(st)) {
            Single& s = single(c.dims, par, st);
            sm::BlockGroup& g = group(c.dims, part_two().cuts, par, st);
            try {
                const TableGuard guard(s, g);
                const Trace tr = run_trace(s, c, kSteps, false);
                const Choice ch = choose_step(tr, c.dims, part_two().cuts);
                REQUIRE(ch.t > 0);
                MESSAGE(std::string(turbolbm_m57::store_name(st)) << ": last step t = " << ch.t << ": conversions over the grid " << ch.whole.str() << "; in the cut layers of the 2-block cut " << ch.cut.str());
                CHECK_MESSAGE(ch.whole.every_kind(), "no step of the run converts cells of every kind: " << ch.whole.str());
                CHECK_MESSAGE(ch.cut.gi > 0, "no G->I conversion in the cut layers in the last step");

                std::vector<bool> gi(c.N(), false), cutlayer(c.N(), false), gi_cut(c.N(), false);
                for (std::size_t n = 0; n < c.N(); ++n) {
                    gi[n] = ch.before[n] == kPhaseG && ch.after[n] == kPhaseI;
                    cutlayer[n] = in_cut_layer(c.dims, n, part_two().cuts);
                    gi_cut[n] = gi[n] && cutlayer[n];
                }
                MESSAGE("cells: G->I in the last step " << count_of(gi) << ", cut-layer cells " << count_of(cutlayer) << ", G->I in the cut layers " << count_of(gi_cut));

                Values bs, stale_s, ws;
                sm::RawState raw_s;
                bring_single(s, ch, c, bs, stale_s, raw_s);
                s.drv.restore(raw_s);
                turbolbm_m55::step_p0_fused(s.drv);
                ws.rho = s.drv.read_field("rho");
                ws.u = s.drv.read_field("u");
                CHECK(s.drv.valid_time("rho") == std::optional<std::uint64_t>(ch.t));
                CHECK_MESSAGE(differing_in(bs.rho, ws.rho, 1, {}) == 0, "single block: rho of the bring-up differs from the writing step in " << differing_in(bs.rho, ws.rho, 1, {}) << " cells");
                CHECK_MESSAGE(differing_in(bs.u, ws.u, 3, {}) == 0, "single block: u of the bring-up differs from the writing step in " << differing_in(bs.u, ws.u, 3, {}) << " cells");
                CHECK_MESSAGE(differing_in(bs.rho, ws.rho, 1, gi) == 0, "single block: rho in the G->I cells differs");
                CHECK_MESSAGE(differing_in(bs.u, ws.u, 3, gi) == 0, "single block: u in the G->I cells differs");
                CHECK_MESSAGE(differing_in(stale_s.rho, bs.rho, 1, {}) > 0, "the bring-up changed no value of rho: the comparison is vacuous");
                CHECK_MESSAGE(differing_in(stale_s.u, bs.u, 3, {}) > 0, "the bring-up changed no value of u: the comparison is vacuous");

                load_group(g, c);
                g.run(ch.t, "writing");
                for (std::size_t b = 0; b < g.size(); ++b) CHECK(g.driver(b).valid_time("rho") == std::optional<std::uint64_t>(ch.t - 1));
                const std::vector<sm::RawState> before = g.raw_states();
                const Values stale_g{g.read_field("rho"), g.read_field("u")};
                g.run_record("moments");
                for (std::size_t b = 0; b < g.size(); ++b) {
                    CHECK(g.driver(b).valid_time("rho") == std::optional<std::uint64_t>(ch.t));
                    CHECK(g.driver(b).valid_time("u") == std::optional<std::uint64_t>(ch.t));
                }
                CHECK(g.step() == ch.t);
                const Values bg{g.read_field("rho"), g.read_field("u")};
                const std::vector<sm::RawState> after = g.raw_states();
                for (std::size_t b = 0; b < g.size(); ++b) {
                    const std::vector<std::string> diff = turbolbm_m57::raw_differences(before[b], after[b]);
                    std::string names;
                    for (const std::string& n : diff) names += n + " ";
                    CHECK_MESSAGE(diff.empty(), "block " << b << ": the bring-up changed the raw state: " << names);
                }
                CHECK_MESSAGE(differing_in(stale_g.rho, bg.rho, 1, {}) > 0, "the group's bring-up changed no value of rho");
                CHECK_MESSAGE(differing_in(bs.rho, bg.rho, 1, {}) == 0, "group rho of the bring-up differs from the single block in " << differing_in(bs.rho, bg.rho, 1, {}) << " cells");
                CHECK_MESSAGE(differing_in(bs.u, bg.u, 3, {}) == 0, "group u of the bring-up differs from the single block in " << differing_in(bs.u, bg.u, 3, {}) << " cells");
                g.restore(before);
                for (std::size_t b = 0; b < g.size(); ++b) {
                    g.driver(b).run_pass_for_test("kappa");
                    g.driver(b).run_pass_for_test("p0");
                    g.driver(b).run_pass_for_test("main");
                }
                const Values wg{g.read_field("rho"), g.read_field("u")};
                for (std::size_t b = 0; b < g.size(); ++b) CHECK(g.driver(b).valid_time("rho") == std::optional<std::uint64_t>(ch.t));
                CHECK_MESSAGE(differing_in(bg.rho, wg.rho, 1, {}) == 0, "group: rho of the bring-up differs from P0 plus the fused pass in " << differing_in(bg.rho, wg.rho, 1, {}) << " cells (all cells)");
                CHECK_MESSAGE(differing_in(bg.u, wg.u, 3, {}) == 0, "group: u of the bring-up differs from P0 plus the fused pass in " << differing_in(bg.u, wg.u, 3, {}) << " cells (all cells)");
                CHECK_MESSAGE(differing_in(bg.rho, wg.rho, 1, gi) == 0, "group: rho in the G->I cells of the last step differs");
                CHECK_MESSAGE(differing_in(bg.u, wg.u, 3, gi) == 0, "group: u in the G->I cells of the last step differs");
                CHECK_MESSAGE(differing_in(bg.rho, wg.rho, 1, cutlayer) == 0, "group: rho in the cut layers differs");
                CHECK_MESSAGE(differing_in(bg.u, wg.u, 3, cutlayer) == 0, "group: u in the cut layers differs");
                CHECK_MESSAGE(count_of(gi_cut) > 0, "no G->I cell of the cut layers in the last step");
                CHECK_MESSAGE(differing_in(bg.rho, wg.rho, 1, gi_cut) == 0, "group: rho in the G->I cells of the cut layers differs");
                CHECK_MESSAGE(differing_in(bg.u, wg.u, 3, gi_cut) == 0, "group: u in the G->I cells of the cut layers differs");
                CHECK_MESSAGE(differing_in(ws.rho, wg.rho, 1, {}) == 0, "group P0 plus fused differs from the single block's");

                constexpr std::uint64_t more = 10;
                load_group(g, c);
                g.run(ch.t, "writing");
                g.run_record("moments");
                (void)g.read_field("rho");
                g.run(more, "writing");
                const std::vector<sm::RawState> with_bringup = g.raw_states();
                load_group(g, c);
                g.run(ch.t + more, "writing");
                const std::vector<sm::RawState> without = g.raw_states();
                REQUIRE(with_bringup.size() == without.size());
                for (std::size_t b = 0; b < without.size(); ++b) {
                    CHECK_MESSAGE((with_bringup[b].fields == without[b].fields), "block " << b << ": a bring-up at time " << ch.t << " changed the raw fields " << more << " steps later");
                    CHECK(with_bringup[b].step == without[b].step);
                    CHECK(with_bringup[b].parity == without[b].parity);
                    CHECK((with_bringup[b].valid == without[b].valid));
                }
                load_single(s, c);
                s.drv.run(ch.t, "writing");
                (void)s.drv.read("rho");
                s.drv.run(more, "writing");
                const sm::RawState sw = s.drv.raw_state();
                load_single(s, c);
                s.drv.run(ch.t + more, "writing");
                const sm::RawState sn = s.drv.raw_state();
                CHECK_MESSAGE((sw.fields == sn.fields), "single block: a bring-up at time " << ch.t << " changed the raw fields " << more << " steps later");
            } catch (const std::exception& e) {
                const std::string msg = std::string(turbolbm_m57::store_name(st)) + ": " + e.what();
                FAIL(msg);
            }
        }
    }
}
