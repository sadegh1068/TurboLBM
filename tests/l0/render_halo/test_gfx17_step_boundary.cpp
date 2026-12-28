#include <algorithm>
#include <string>
#include <vector>

#include "../sim_scheduler/fixture_m12a.hpp"

namespace {

using namespace turbolbm_test_m12a;

sm::ProgramGraph graph(bool component_read) {
    sm::PassNode w = step_pass("W");
    writes_own(w, "a");
    sm::ProgramGraph g = mock_graph({w});
    if (component_read) g.component_reads.push_back({"a", "", sm::Reach::neighbours});
    return g;
}

std::pair<int, int> exchanges_of_a(const std::vector<sm::ScheduledPass>& v) {
    int n = 0, last = -1;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i].role != sm::PassRole::exchange) continue;
        for (const sm::ExchangePart& e : v[i].exchange)
            if (e.field == "a") {
                ++n;
                last = static_cast<int>(i);
                break;
            }
    }
    return {n, last};
}

}

TEST_CASE("step boundary: a scalar written inside the step is exchanged once at the end of each step class with the component read, never without it") {
    const sm::Schedule without = sm::make_schedule(graph(false), sm::ScheduleOptions{{"rho", "u"}});
    const sm::Schedule with = sm::make_schedule(graph(true), sm::ScheduleOptions{{"rho", "u"}});
    REQUIRE(without.steps.size() >= 2);
    REQUIRE(with.steps.size() == without.steps.size());

    for (const sm::StepClass& c : without.steps) {
        INFO("control, class " << c.name);
        CHECK(exchanges_of_a(c.passes).first == 0);
    }
    for (const sm::StepClass& c : with.steps) {
        INFO("class " << c.name);
        const std::pair<int, int> r = exchanges_of_a(c.passes);
        CHECK(r.first == 1);
        const auto w = std::find_if(c.passes.begin(), c.passes.end(), [](const sm::ScheduledPass& p) { return p.name == "mod.W" || p.name == "W"; });
        REQUIRE(w != c.passes.end());
        CHECK(r.second > static_cast<int>(w - c.passes.begin()));
    }
}
