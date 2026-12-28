#include "m58_case.hpp"

using namespace turbolbm_m58;

namespace {

bool same_raw(const sm::RawState& a, const sm::RawState& b, std::string* first = nullptr) {
    if (a.fields.size() != b.fields.size()) {
        if (first) *first = "field count";
        return false;
    }
    for (std::size_t i = 0; i < a.fields.size(); ++i) {
        if (a.fields[i].first != b.fields[i].first || a.fields[i].second != b.fields[i].second) {
            if (first) *first = a.fields[i].first;
            return false;
        }
    }
    return a.step == b.step && a.parity == b.parity;
}

std::string g_stage;

void prepare(sm::Driver& d, const sm::RawState& s, std::string_view pass) {
    g_stage = "restore";
    d.restore(s);
    g_stage = "run_pass_for_test kappa";
    d.run_pass_for_test("kappa");
    g_stage = "run_pass_for_test p0";
    d.run_pass_for_test("p0");
    g_stage = "run_pass_for_test main";
    d.run_pass_for_test("main");
    if (pass == "p4") {
        g_stage = "run_pass_for_test p2";
        d.run_pass_for_test("p2");
        g_stage = "run_pass_for_test p3";
        d.run_pass_for_test("p3");
    }
    g_stage = "";
}

std::vector<std::uint32_t> every_second(std::size_t n) {
    std::vector<std::uint32_t> v;
    for (std::size_t i = 0; i < n; i += 2) v.push_back(static_cast<std::uint32_t>(i));
    return v;
}

}

TEST_CASE("two blocks: P2' and P4' in 5 random cell orders per block give the state of the natural order; negative control: a launch list without every second cell differs") {
    const Case c = dynamic_case();
    sm::BlockGroup& g = group(c.dims, part_two().cuts, dynamic_par());
    std::size_t changed[2] = {0, 0};
    std::size_t control_differs = 0, control_pairs = 0, orders_checked = 0;
    try {
        load_group(g, c);
        g.run(8, "writing");
        for (std::size_t b = 0; b < g.size(); ++b) {
            sm::Driver& d = g.driver(b);
            const dm::Block& blk = g.partition().blocks()[b];
            const std::size_t cells = static_cast<std::size_t>(blk.owned[0]) * blk.owned[1] * blk.owned[2];
            const sm::RawState s = d.raw_state();
            for (const char* pass : {"p2", "p4"}) {
                prepare(d, s, pass);
                const sm::RawState before = d.raw_state();
                g_stage = std::string("run_pass_for_test ") + pass;
                d.run_pass_for_test(pass);
                g_stage = "raw_state";
                const sm::RawState natural = d.raw_state();
                if (!same_raw(before, natural)) ++changed[std::string(pass) == "p2" ? 0 : 1];
                for (std::uint64_t seed = 1; seed <= 5; ++seed) {
                    prepare(d, s, pass);
                    const std::vector<std::uint32_t> perm = turbolbm_m56::permutation(cells, 1000 * b + seed + (std::string(pass) == "p4" ? 77 : 0));
                    g_stage = std::string("run_pass_in_order_for_test ") + pass;
                    d.run_pass_in_order_for_test(pass, std::span<const std::uint32_t>(perm.data(), perm.size()));
                    std::string first;
                    CHECK_MESSAGE(same_raw(natural, d.raw_state(), &first), "block " << b << " pass " << pass << " random order " << seed << ": the state differs from the natural order (first differing field: " << first << ")");
                    ++orders_checked;
                }
                prepare(d, s, pass);
                const std::vector<std::uint32_t> half = every_second(cells);
                d.run_pass_in_order_for_test(pass, std::span<const std::uint32_t>(half.data(), half.size()));
                ++control_pairs;
                if (!same_raw(natural, d.raw_state())) ++control_differs;
            }
            d.restore(s);
        }
    } catch (const std::exception& e) {
        FAIL("a driver of the split group refused or failed in `" << g_stage << "`: " << std::string(e.what()));
    }
    CHECK(orders_checked == 20);
    CHECK_MESSAGE(changed[0] > 0, "P2' changed nothing in either block: the order test is vacuous for P2'");
    CHECK_MESSAGE(changed[1] > 0, "P4' changed nothing in either block: the order test is vacuous for P4'");
    CHECK(control_pairs == 4);
    CHECK_MESSAGE(control_differs > 0, "a launch list without every second cell gives the natural state in every (block, pass): the comparison does not see an incomplete pass");
}
