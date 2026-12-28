#include "m58_case.hpp"

using namespace turbolbm_m58;

namespace {

const std::vector<std::vector<std::string>>& controls_list() {
    static const std::vector<std::vector<std::string>> v = {
        {"f", "celltype:phase", "fill_level", "excess_mass"},
        {"celltype:phase"},
        {"f"},
        {"celltype:phase", "fill_level", "excess_mass"},
        {"fill_level"},
        {"excess_mass"},
        {"celltype:mark"},
        {"rho", "u"},
    };
    return v;
}

std::string join(const std::vector<std::string>& v) {
    std::string s = "{";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
    return s + "}";
}

}

TEST_CASE("1 block against 2, 2 x 2 and 2 x 2 x 2 blocks, every field and both population views bit-identical after every one of 60 steps") {
    const Case c = dynamic_case();
    const Trace& ref = shared_trace(c);
    const md::ModelRegistry& reg = dyn_registry();
    REQUIRE(ref.snaps.size() == kSteps + 1);
    for (const Part& p : split_parts()) {
        SUBCASE(p.name.c_str()) {
            const Conv conv = conversions_over(ref, c.dims, p.cuts);
            INFO(p.name << ": conversions in the layers next to the cuts: " << conv.str());
            REQUIRE_MESSAGE(conv.every_kind(), "the case is vacuous for this partition: " << conv.str());
            sm::BlockGroup& g = group(c.dims, p.cuts, dynamic_par());
            REQUIRE(g.size() == p.blocks());
            const Run r = run_against(g, c, ref, reg, kSteps);
            CHECK_MESSAGE(r.error.empty(), "the group refused or failed: " << r.error);
            if (r.error.empty()) {
                CHECK_MESSAGE(r.total == 0, "first difference at step " << (r.first_diff ? *r.first_diff : 0) << ": " << describe_diff(r.at_first) << "; " << r.total << " differing values summed over the steps");
            }
        }
    }
}

TEST_CASE("negative controls: each exchange record dropped through ScheduleOptions::test_drop makes the 2-block run differ from the single block (the cut is exercised by the case)") {
    const Case c = dynamic_case();
    const Trace& ref = shared_trace(c);
    const md::ModelRegistry& reg = dyn_registry();
    const Part p = part_two();
    constexpr std::uint64_t steps = 30;
    for (const std::vector<std::string>& drop : controls_list()) {
        SUBCASE(join(drop).c_str()) {
            sm::BlockGroup& g = group(c.dims, p.cuts, dynamic_par(), Store::f32, drop);
            const Run r = run_against(g, c, ref, reg, steps);
            CHECK_MESSAGE(r.error.empty(), "the group refused or failed: " << r.error);
            if (r.error.empty()) {
                CHECK_MESSAGE(r.first_diff.has_value(), "dropping " << join(drop) << " from the exchange records changes nothing in " << steps << " steps: the case does not depend on it (a control that does not bite)");
                if (r.first_diff) MESSAGE("dropping " << join(drop) << ": first difference at step " << *r.first_diff << ": " << describe_diff(r.at_first));
            }
        }
    }
}

TEST_CASE("P0 and P1 on 1 block, 2 blocks and 2 x 2 blocks: the earlier case, 3 steps, fields and views bit-identical") {
    const Case c = turbolbm_m54::make_case();
    const Par par = dynamic_par();
    Single& s = single(c.dims, par);
    load_single(s, c);
    s.drv.run(3, "writing");
    const Snap ref = take(s.drv);
    const md::ModelRegistry& reg = s.built.registry;
    CHECK(bytes_differing(ref.mass, turbolbm_m54::bytes_of_f32(std::vector<float>(c.N(), 0.0f))) > 0u);
    for (const Part& p : {part_two(), part_four()}) {
        SUBCASE(p.name.c_str()) {
            sm::BlockGroup& g = group(c.dims, p.cuts, par);
            try {
                load_group(g, c);
                g.run(3, "writing");
                const Snap x = take(g);
                const Diff d = compare(reg, c.dims, ref, x);
                CHECK_MESSAGE(d.total() == 0, p.name << " differ from 1 block: " << describe_diff(d));
            } catch (const std::exception& e) {
                FAIL(p.name << ": the group refused or failed: " << std::string(e.what()));
            }
        }
    }
    SUBCASE("negative control: test_drop {\"f\"} removes the population payload of E1 from the exchange records of the step") {
        sm::BlockGroup& g = group(c.dims, part_two().cuts, par, Store::f32, {"f"});
        try {
            load_group(g, c);
            g.run(3, "writing");
            const Diff d = compare(reg, c.dims, ref, take(g));
            CHECK_MESSAGE(d.total() > 0, "the result does not depend on the population payload of E1 in 3 steps: the cut is not exercised");
        } catch (const std::exception& e) {
            FAIL("the group refused or failed: " << std::string(e.what()));
        }
    }
}

TEST_CASE("test_drop: an entry that matches no exchange record of the schedule is an error") {
    const Case c = turbolbm_m54::make_case();
    CHECK_THROWS_AS(build_group(c.dims, part_two().cuts, dynamic_par(), Store::f32, {"no_such_field"}), turbolbm::Error);
}
