#include <regex>

#include "m58_case.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m58;

namespace {

using turbolbm::test::lines_of;

std::vector<std::string> class_section(const std::string& described, const std::string& name) {
    std::vector<std::string> out;
    bool in = false;
    for (const std::string& l : lines_of(described)) {
        if (l.rfind("step class " + name + " ", 0) == 0) {
            in = true;
            continue;
        }
        if (in && (l.empty() || l[0] != ' ')) break;
        if (in) out.push_back(l);
    }
    return out;
}

std::set<std::string> parts_of(const std::string& line) {
    std::set<std::string> s;
    const std::string body = line.substr(line.find(':') + 1);
    std::stringstream ss(body);
    for (std::string item; std::getline(ss, item, ',');) {
        item.erase(0, item.find_first_not_of(' '));
        if (item.rfind("parity", 0) == 0 || item.empty()) continue;
        s.insert(item.substr(0, item.find(' ')));
    }
    return s;
}

std::string str(const std::set<std::string>& s) {
    std::string r = "{";
    for (const std::string& x : s) r += (r.size() > 1 ? ", " : "") + x;
    return r + "}";
}

struct Section {
    std::vector<std::size_t> exchange_at;
    std::vector<std::set<std::string>> payload;
    std::map<std::string, std::size_t> pass_at;
};

Section parse(const std::vector<std::string>& sec) {
    Section r;
    for (std::size_t i = 0; i < sec.size(); ++i) {
        const std::string& l = sec[i];
        if (l.rfind("  exchange:", 0) == 0) {
            r.exchange_at.push_back(i);
            r.payload.push_back(parts_of(l));
        } else if (l.rfind("  pass ", 0) == 0) {
            const std::string nm = l.substr(7, l.find(':') - 7);
            r.pass_at[nm] = i;
        } else if (l.rfind("  fused main", 0) == 0) {
            r.pass_at["fused"] = i;
        }
    }
    return r;
}

}

TEST_CASE("describe() of a split free-surface group: exactly three exchange points per step, E2 {mark}, E3 {mark, rho, u}, E1 {f, phase, fill_level, excess_mass}, in the order of the passes") {
    const Case c = dynamic_case();
    for (const Part& p : split_parts()) {
        SUBCASE(p.name.c_str()) {
            sm::BlockGroup& g = group(c.dims, p.cuts, dynamic_par());
            const std::string d = g.describe();
            INFO(d);
            CHECK(d.find("exchange points per step: writing 3\n") != std::string::npos);
            const std::vector<std::string> sec = class_section(d, "writing");
            REQUIRE_MESSAGE(!sec.empty(), "describe() has no step class writing");
            const Section s = parse(sec);
            REQUIRE_MESSAGE(s.exchange_at.size() == 3, "step class writing lists " << s.exchange_at.size() << " exchange points, FS-41 requires exactly 3");
            REQUIRE(s.pass_at.count("p0") == 1);
            REQUIRE(s.pass_at.count("p2") == 1);
            REQUIRE(s.pass_at.count("p3") == 1);
            REQUIRE(s.pass_at.count("p4") == 1);
            REQUIRE(s.pass_at.count("fused") == 1);
            const std::size_t e2 = s.exchange_at[0], e3 = s.exchange_at[1], e1 = s.exchange_at[2];
            CHECK_MESSAGE((s.pass_at.at("p0") < s.pass_at.at("fused") && s.pass_at.at("fused") < e2 && e2 < s.pass_at.at("p2") && s.pass_at.at("p2") < e3 && e3 < s.pass_at.at("p3") && s.pass_at.at("p3") < s.pass_at.at("p4") && s.pass_at.at("p4") < e1),
                          "the order is not p0, fused, E2, p2, E3, p3, p4, E1");
            CHECK_MESSAGE(s.pass_at.at("p0") + 1 == s.pass_at.at("fused"), "something between P0 and the fused pass (a population exchange there is wrong)");
            CHECK_MESSAGE(s.pass_at.at("p3") + 1 == s.pass_at.at("p4"), "something between P3' and P4'");
            CHECK_MESSAGE(s.payload[0] == (std::set<std::string>{"celltype:mark"}), "E2 carries " << str(s.payload[0]));
            CHECK_MESSAGE(s.payload[1] == (std::set<std::string>{"celltype:mark", "rho", "u"}), "E3 carries " << str(s.payload[1]));
            CHECK_MESSAGE(s.payload[2] == (std::set<std::string>{"f", "celltype:phase", "fill_level", "excess_mass"}), "E1 carries " << str(s.payload[2]));
            const std::size_t od = d.find("on demand:");
            REQUIRE(od != std::string::npos);
            const std::size_t od_end = d.find("snapshots and statistics", od);
            const std::string ondemand = d.substr(od, od_end - od);
            CHECK_MESSAGE(ondemand.find("exchange:") == std::string::npos, "the on-demand moments sequence has an exchange: " << ondemand);
        }
    }
}

TEST_CASE("one block: describe() records the same three points with the same payloads and the model executes none; a split group executes exactly three per step per block") {
    const Case c = dynamic_case();
    sm::BlockGroup& one = group(c.dims, part_one().cuts, dynamic_par());
    sm::BlockGroup& two = group(c.dims, part_two().cuts, dynamic_par());
    const std::string d1 = one.describe(), d2 = two.describe();
    const Section s1 = parse(class_section(d1, "writing")), s2 = parse(class_section(d2, "writing"));
    CHECK(d1.find("exchange points per step: writing 3\n") != std::string::npos);
    REQUIRE(s1.payload.size() == 3);
    REQUIRE(s2.payload.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK_MESSAGE(s1.payload[i] == s2.payload[i], "point " << i << ": one block " << str(s1.payload[i]) << ", two blocks " << str(s2.payload[i]));
    const std::string dd = single(c.dims, dynamic_par()).drv.describe();
    const Section sd = parse(class_section(dd, "writing"));
    CHECK(sd.payload.size() == 3);

    constexpr std::uint64_t n = 5;
    load_group(one, c);
    load_group(two, c);
    const std::vector<sm::ExchangeCounters> a1 = one.counters(), a2 = two.counters();
    one.run(n, "writing");
    two.run(n, "writing");
    const std::vector<sm::ExchangeCounters> b1 = one.counters(), b2 = two.counters();
    REQUIRE(b1.size() == 1);
    CHECK_MESSAGE(b1[0].points == a1[0].points, "the one-block model executed " << (b1[0].points - a1[0].points) << " exchange points in " << n << " steps (it must execute none)");
    CHECK(b1[0].bytes == a1[0].bytes);
    REQUIRE(b2.size() == 2);
    for (std::size_t b = 0; b < 2; ++b) {
        CHECK_MESSAGE(b2[b].points - a2[b].points == 3 * n, "block " << b << " executed " << (b2[b].points - a2[b].points) << " exchange points in " << n << " steps, FS-41 gives " << 3 * n);
        CHECK_MESSAGE(b2[b].bytes > a2[b].bytes, "block " << b << " sent no bytes");
    }
}
