#include "m6_1a_rig.hpp"

#include <regex>
#include <string>

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

std::unique_ptr<sa::Engine> engine(bool request, bool consumer) {
    be::Device* devs[1] = {&be::test_device()};
    md::ModelConfig cfg = plain_config();
    if (request) REQUIRE_MESSAGE(request_halos(cfg, {{"celltype", 2, md::HaloShape::full}}), kNoHalos);
    std::unique_ptr<sa::Engine> e = sa::make_engine({2, 2, 2}, {true, true, true}, std::span<be::Device* const>(devs, 1), modules(), cfg, sm::DriverOptions{});
    if (consumer) {
        sm::Consumer c;
        c.name = "frame";
        c.fields = {"u", "rho"};
        c.start = 1;
        c.every = 1;
        REQUIRE_MESSAGE(set_bring_up(c, [](std::uint64_t) {}), kNoBringUp);
        (void)e->add_consumer(c);
    }
    return e;
}

std::string line_with(const std::string& text, const std::string& a, const std::string& b) {
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t e = text.find('\n', at);
        if (e == std::string::npos) e = text.size();
        const std::string line = text.substr(at, e - at);
        if (has(line, a) && has(line, b)) return line;
        at = e + 1;
    }
    return {};
}

}

TEST_CASE("describe: the raised width of celltype with both payloads, and the bring-up of the consumer") {
    {
        const std::string d = engine(false, false)->describe();
        CHECK_MESSAGE(!has(d, "raised by graphics"), d);
        CHECK_MESSAGE(!has(d, "bring-up:"), d);
    }
    const std::string d = engine(true, true)->describe();
    const std::string raised = line_with(d, "celltype", "raised by graphics");
    REQUIRE_MESSAGE(!raised.empty(), "no line names celltype and 'raised by graphics':\n" << d);
    CHECK_MESSAGE(has(raised, "halo width 2 full"), raised);
    CHECK_MESSAGE(has(raised, "GFX-26"), raised);
    const std::regex re("payload per exchange ([0-9]+) bytes at width 1, ([0-9]+) bytes at width 2");
    std::smatch m;
    REQUIRE_MESSAGE(std::regex_search(raised, m, re), raised);
    const unsigned long long a = std::stoull(m[1].str()), b = std::stoull(m[2].str());
    CHECK(a > 0);
    CHECK(b > a);
    CHECK_MESSAGE(has(d, "bring-up: moments-only before the frame when a field is stale"), d);
}
