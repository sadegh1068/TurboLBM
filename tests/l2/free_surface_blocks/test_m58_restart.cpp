#include "m58_restart_lib.hpp"

using namespace turbolbm_m58;

TEST_CASE("checkpoint after n steps with parked excess mass, restart on the same partition (2 x 2 x 2: every raw slot) and on another partition (1 -> 2 x 2, 2 x 2 x 2 -> 2), n more steps, bit-identical to 2 n steps on one block") {
    const Case c = dynamic_case();
    const Par par = dynamic_par();
    const md::ModelConfig cfg = config58(c.dims, par);
    const Trace& tr = shared_trace(c);
    const md::ModelRegistry& reg = dyn_registry();
    const std::uint64_t n = checkpoint_step(tr);
    REQUIRE(2 * n <= kSteps);
    std::size_t parked = 0;
    for (const float v : turbolbm_m54::f32_of_bytes(tr.snaps[n].mex)) parked += v != 0.0f ? 1u : 0u;
    MESSAGE("checkpoint at n = " << n << " (2 n = " << 2 * n << "): " << parked << " cells hold parked excess mass, " << count_marks(reg, tr.snaps[n]) << " cells carry a mark (P4' clears every mark: none can be present at a step boundary)");
    REQUIRE_MESSAGE(parked > 0, "no excess mass is parked at the checkpoint step: the case does not test its restart");
    CHECK_MESSAGE(count_marks(reg, tr.snaps[n]) == 0, "marks present at a step boundary");

    Single& s = single(c.dims, par);
    load_single(s, c);
    s.drv.run(n, "writing");
    const MassView mass_n = mass_view(s.drv);
    s.drv.run(n, "writing");
    const Final ref = finalise(s);
    const auto mass_after_restore = [&](sm::BlockGroup& g, const char* what) {
        try {
            const MassView v = mass_view(g);
            CHECK_MESSAGE((v.raw == mass_n.raw), what << ": M_tot right after restore() differs from the single block at step " << n);
            CHECK_MESSAGE((v.fluid_raw == mass_n.fluid_raw), what << ": the fluid mass right after restore() differs from the single block");
            CHECK_MESSAGE((v.n_f == mass_n.n_f && v.n_i == mass_n.n_i && v.n_g == mass_n.n_g), what << ": the census right after restore() differs from the single block");
        } catch (const std::exception& e) {
            FAIL_CHECK(what << ": " << std::string(e.what()));
        }
    };

    SUBCASE("same partition 2 x 2 x 2: continuous run and restored run of the same partition, every owned raw slot") {
        const Part p = part_eight();
        try {
            sm::BlockGroup& gc = group(c.dims, p.cuts, par, Store::f32, {}, "cont");
            sm::BlockGroup& gr = group(c.dims, p.cuts, par, Store::f32, {}, "rest");
            load_group(gc, c);
            gc.run(n, "writing");
            const std::vector<sm::RawState> states = gc.raw_states();
            gc.run(n, "writing");
            const std::vector<sm::RawState> cont_states = gc.raw_states();
            const std::vector<std::byte> cont_f = gc.raw_owned("f");
            const Final cont = finalise(gc);
            gr.restore(states);
            mass_after_restore(gr, "same partition 2 x 2 x 2");
            CHECK(gr.step() == n);
            gr.run(n, "writing");
            CHECK(gr.step() == 2 * n);
            const std::vector<sm::RawState> rest_states = gr.raw_states();
            CHECK_MESSAGE((gr.raw_owned("f") == cont_f), "an owned raw population slot of the restored run differs from the continuous run of the same partition (VAL-5 first form)");
            for (std::size_t b = 0; b < rest_states.size(); ++b) {
                std::string first;
                bool same = rest_states[b].fields.size() == cont_states[b].fields.size();
                for (std::size_t i = 0; same && i < rest_states[b].fields.size(); ++i)
                    if (rest_states[b].fields[i] != cont_states[b].fields[i]) {
                        same = false;
                        first = rest_states[b].fields[i].first;
                    }
                CHECK_MESSAGE(same, "block " << b << ": the raw state of the restored run differs from the continuous run in the field " << first);
            }
            const Final rest = finalise(gr);
            std::string text;
            CHECK_MESSAGE(compare_final(reg, c.dims, cont, rest, text) == 0, "restored run against the continuous run of the same partition: " << text);
            CHECK_MESSAGE(compare_final(reg, c.dims, ref, rest, text) == 0, "restored run against the single block of 2 n steps: " << text);

            std::vector<sm::RawState> zeroed = states;
            const std::size_t z = zero_excess(zeroed);
            REQUIRE_MESSAGE(z > 0, "the checkpoint holds no excess mass to zero");
            gr.restore(zeroed);
            gr.run(n, "writing");
            const Snap zs = take(gr);
            const Diff d = compare(reg, c.dims, take(gc), zs);
            CHECK_MESSAGE(d.total() > 0, "a restart with the parked excess mass zeroed gives the same run: the control does not bite");
            MESSAGE("control: excess_mass zeroed in " << z << " bytes: " << describe_diff(d));
        } catch (const std::exception& e) {
            FAIL(std::string(e.what()));
        }
    }

    SUBCASE("another partition: 1 block -> 2 x 2 blocks (x, y)") {
        try {
            sm::BlockGroup& src = group(c.dims, part_one().cuts, par, Store::f32, {}, "src");
            sm::BlockGroup& dst = group(c.dims, part_four().cuts, par, Store::f32, {}, "rest");
            load_group(src, c);
            src.run(n, "writing");
            const std::vector<sm::RawState> states = src.raw_states();
            const std::vector<sm::RawState> moved = repartitioned(src, states, dst, cfg, c.dims, "1_to_4");
            REQUIRE(moved.size() == dst.size());
            dst.restore(moved);
            mass_after_restore(dst, "1 -> 2 x 2");
            CHECK(dst.step() == n);
            dst.run(n, "writing");
            const Final got = finalise(dst);
            std::string text;
            CHECK_MESSAGE(compare_final(reg, c.dims, ref, got, text) == 0, "1 -> 2 x 2 restart against the single block of 2 n steps: " << text);
            std::vector<sm::RawState> zeroed = moved;
            REQUIRE(zero_excess(zeroed) > 0);
            dst.restore(zeroed);
            dst.run(n, "writing");
            const Diff d = compare(reg, c.dims, ref.snap, take(dst));
            CHECK_MESSAGE(d.total() > 0, "control: the restart with excess_mass zeroed equals the reference");
        } catch (const std::exception& e) {
            FAIL(std::string(e.what()));
        }
    }

    SUBCASE("another partition: 2 x 2 x 2 blocks -> 2 blocks (x)") {
        try {
            sm::BlockGroup& src = group(c.dims, part_eight().cuts, par, Store::f32, {}, "cont");
            sm::BlockGroup& dst = group(c.dims, part_two().cuts, par, Store::f32, {}, "rest");
            load_group(src, c);
            src.run(n, "writing");
            const std::vector<sm::RawState> states = src.raw_states();
            const std::vector<sm::RawState> moved = repartitioned(src, states, dst, cfg, c.dims, "8_to_2");
            REQUIRE(moved.size() == dst.size());
            dst.restore(moved);
            mass_after_restore(dst, "8 -> 2");
            dst.run(n, "writing");
            const Final got = finalise(dst);
            std::string text;
            CHECK_MESSAGE(compare_final(reg, c.dims, ref, got, text) == 0, "8 -> 2 restart against the single block of 2 n steps: " << text);
        } catch (const std::exception& e) {
            FAIL(std::string(e.what()));
        }
    }

    for (const Part& from : {part_two(), part_four(), part_one()}) {
        SUBCASE((from.name + " -> 2 x 2 x 2 blocks").c_str()) {
            try {
                sm::BlockGroup& src = group(c.dims, from.cuts, par, Store::f32, {}, "src8");
                sm::BlockGroup& dst = group(c.dims, part_eight().cuts, par, Store::f32, {}, "rest");
                load_group(src, c);
                src.run(n, "writing");
                const std::vector<sm::RawState> states = src.raw_states();
                const std::vector<sm::RawState> moved = repartitioned(src, states, dst, cfg, c.dims, "to_8_" + std::to_string(from.blocks()));
                REQUIRE(moved.size() == 8);
                dst.restore(moved);
                mass_after_restore(dst, (from.name + " -> 2 x 2 x 2").c_str());
                dst.run(n, "writing");
                const Final got = finalise(dst);
                std::string text;
                CHECK_MESSAGE(compare_final(reg, c.dims, ref, got, text) == 0, from.name << " -> 2 x 2 x 2 restart against the single block of 2 n steps: " << text);
            } catch (const std::exception& e) {
                FAIL(std::string(e.what()));
            }
        }
    }
}
