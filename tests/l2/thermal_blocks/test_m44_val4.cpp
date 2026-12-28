#include <ostream>

#include <doctest/doctest.h>

#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/api/engine.hpp"
#include "thermal_blocks_rig.hpp"

using namespace turbolbm_m44;

namespace {

const std::vector<std::uint64_t> kTimes{1, 2, 3, 8, 25};

Cuts cuts(std::vector<std::uint32_t> x, std::vector<std::uint32_t> y = {}, std::vector<std::uint32_t> z = {}) { return Cuts{std::move(x), std::move(y), std::move(z)}; }

struct Part {
    Cuts c;
    bool inlet_on_cut = false, pressure_on_cut = false;
};

}

TEST_CASE("the cell-type word with the thermal module: 8 bits and u8 for T1 (a) and T4, 9 bits and u16 for T5 (b) (moving_adjacent)") {
    struct Row {
        Geometry g;
        std::uint32_t bits;
        std::size_t bytes;
    };
    for (const Row& row : {Row{t1a_geometry(), 8, 1}, Row{t4_geometry(64), 8, 1}, Row{t5b_geometry(), 9, 2}}) {
        INFO(row.g.name);
        const Ref ref(be::test_device(), config_of(row.g.w.s, row.g.x));
        const md::CelltypeLayout& layout = ref.built.registry.celltypes;
        CHECK(layout.bits_used() == row.bits);
        CHECK(md::elem_bytes(layout.elem()) == row.bytes);
        const md::BitGroup* tk = layout.find("thermal_kind");
        REQUIRE(tk != nullptr);
        CHECK(tk->width == 2);
    }
}

TEST_CASE("thermal: fixed walls on cuts, 1, 2 and 8 blocks, both population sets and T bit-identical to one block") {
    const Geometry g = t1a_geometry();
    for (const Cuts& c : {Cuts{}, cuts({}, {1}), cuts({}, {33}), cuts({2}), cuts({2}, {1, 17, 33})}) {
        INFO(g.name << ", " << cuts_label(c));
        Pair p(g, c);
        p.start();
        check_equal(p, kTimes);
        if (p.group->size() > 1) {
            REQUIRE(cut_links(g.w, p.group->partition(), turbolbm::lattice("d3q7")).wall_like > 0);
        }
    }
}

TEST_CASE("thermal (design test): inlet plane and pressure plane on cuts, 1, 2 and 8 blocks, f, g, T and the outlet payload bit-identical to one block") {
    const Geometry g = t4_geometry(64);
    const std::vector<Part> parts{{Cuts{}, false, false}, {cuts({1}), true, false}, {cuts({65}), false, true}, {cuts({1, 33, 65}, {2}), true, true}};
    const turbolbm::Lattice& lg = turbolbm::lattice("d3q7");
    for (const Part& part : parts) {
        INFO(g.name << ", " << cuts_label(part.c));
        Pair p(g, part.c);
        p.start();
        if (p.group->size() > 1) {
            const CutLinks cl = cut_links(g.w, p.group->partition(), lg);
            CHECK((cl.equilibrium_fluid > 0) == part.inlet_on_cut);
            CHECK((cl.pressure_fluid > 0) == part.pressure_on_cut);
            if (part.pressure_on_cut) {
                const std::vector<std::size_t> list = outlet_cells(g.w, lg);
                CHECK(entries_with_halo_pressure(g.w, p.group->partition(), list, lg) > 0);
            }
        }
        check_equal(p, kTimes);
    }
}

TEST_CASE("thermal: the moving adiabatic body on cut layers, D2Q9 + D2Q5, 1, 2 and 8 blocks, bit-identical to one block") {
    const Geometry g = t5b_geometry();
    for (const Cuts& c : {Cuts{}, cuts({16}), cuts({}, {32}), cuts({16, 40, 72}, {24})}) {
        INFO(g.name << ", " << cuts_label(c));
        Pair p(g, c);
        p.start();
        check_equal(p, kTimes);
    }
}

TEST_CASE("thermal control: the g exchange limited to the D3Q19 face sets of one face fails the comparison (T1 (a) and T4 on 8 blocks)") {
    const sm::ExchangeFault fault = fault_g_limited();
    {
        const Geometry g = t1a_geometry();
        const Cuts c = cuts({2}, {1, 17, 33});
        CHECK(total_diff(g, c, kTimes, sm::ExchangeFault::none) == 0);
        const std::size_t d = total_diff(g, c, kTimes, fault, true);
        INFO("T1 (a), " << cuts_label(c) << ": " << d << " differing values of g");
        CHECK(d > 0);
    }
    {
        const Geometry g = t4_geometry(64);
        const Cuts c = cuts({1, 33, 65}, {2});
        CHECK(total_diff(g, c, kTimes, sm::ExchangeFault::none) == 0);
        const std::size_t d = total_diff(g, c, kTimes, fault, true);
        INFO("T4, " << cuts_label(c) << ": " << d << " differing values of g");
        CHECK(d > 0);
    }
    {
        const Geometry g = t5b_geometry();
        for (const Cuts& c : {cuts({}, {32}), cuts({16, 40, 72}, {24})}) {
            CHECK(total_diff(g, c, kTimes, sm::ExchangeFault::none) == 0);
            const std::size_t d = total_diff(g, c, kTimes, fault, true);
            INFO("T5 (b), " << cuts_label(c) << ": " << d << " differing values of g");
            CHECK(d > 0);
        }
    }
}

TEST_CASE("thermal control: the outlet payload comparison by global cell sees a changed entry (T4 on x{65} and on 8 blocks)") {
    const Geometry g = t4_geometry(64);
    for (const Cuts& c : {cuts({65}), cuts({1, 33, 65}, {2})}) {
        INFO(cuts_label(c));
        Pair p(g, c);
        p.start();
        p.advance(25);
        p.writing_step();
        REQUIRE(p.outlet_diff() == 0);
        const std::vector<std::size_t> list = outlet_cells(g.w, turbolbm::lattice("d3q7"));
        REQUIRE(list.size() >= 2);
        const std::uint32_t b = p.group->partition().owner(coords_of(g.w, list.front()));
        std::vector<float> payload = turbolbm_m09b::floats_of(p.group->driver(b).read_field("thermal_outlet_T"));
        REQUIRE(payload.size() >= 2);
        REQUIRE(turbolbm_m09b::bits_of(payload[0]) != turbolbm_m09b::bits_of(payload[1]));
        std::swap(payload[0], payload[1]);
        p.group->driver(b).write_field("thermal_outlet_T", turbolbm_m09b::bytes_of(payload));
        CHECK(p.outlet_diff() >= 2);
    }
}

namespace {

World corner_world(bool d3, const std::vector<std::array<std::uint32_t, 3>>& corners, double v) {
    Setup s;
    s.d3 = d3;
    s.box = {8, 8, d3 ? 8u : 1u};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    World w(s, 1.0f);
    for (const auto& c : corners) {
        std::vector<std::array<std::uint32_t, 3>> walls{{c[0] - 1, c[1], c[2]}, {c[0], c[1] - 1, c[2]}};
        if (d3) walls.push_back({c[0], c[1], c[2] - 1});
        for (const auto& wc : walls) {
            const std::size_t n = turbolbm_m41::index_of(s, wc[0], wc[1], wc[2]);
            w.kind[n] = "moving_wall";
            w.tkind[n] = "adiabatic";
            w.set_u(n, {v, v, v});
        }
    }
    return w;
}

struct Stop {
    std::string text;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::optional<sm::HealthReport> report;
};
Stop run_engine(const World& w, const Cuts& c) {
    Extras x;
    x.moving = true;
    x.health = true;
    sm::BlockGroupConfig bc;
    bc.model = config_of(w.s, x);
    bc.partition = partition_of(w, c);
    bc.driver.health_interval = 1;
    bc.driver.health_velocity = std::numeric_limits<double>::infinity();
    be::Device* dev = &be::test_device();
    std::unique_ptr<sm::api::Engine> eng = sm::api::make_group_engine(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
    eng->upload_initial("celltype", celltype_words(eng->celltypes(), w));
    eng->upload_initial("rho", turbolbm_m09b::bytes_of(w.rho));
    eng->upload_initial("u", turbolbm_m09b::bytes_of(w.u));
    eng->upload_initial("T", turbolbm_m09b::bytes_of(w.T));
    Stop r;
    try {
        eng->setup();
        eng->run(3);
        eng->finish();
    } catch (const turbolbm::Error& e) {
        r.text = e.what();
        r.kind = e.kind();
    }
    r.report = eng->health_failure();
    return r;
}

std::string ruled(std::uint32_t block, const std::string& cell) {
    return "ARCH-30: numerical failure at step 1, block " + std::to_string(block) + ", cell " + cell +
           ": non-finite thermal population (EXT-21: moving adiabatic rule with a >= 1/2, or another non-finite value)";
}

}

TEST_CASE("a non-finite thermal population on a block of a split group stops the run with the ruled text, the block and the global cell") {
    struct Row {
        bool d3;
        Cuts c;
        std::uint32_t block;
        const char* label;
    };
    for (const Row& row : {Row{true, cuts({4}), 1, "2 blocks x{4}"}, Row{true, cuts({4}, {4}, {4}), 7, "8 blocks"}, Row{false, cuts({4}), 1, "2 blocks x{4}"}, Row{false, cuts({4}, {4}), 3, "4 blocks"}}) {
        INFO((row.d3 ? "D3Q19 + D3Q7 " : "D2Q9 + D2Q5 ") << row.label);
        const World w = corner_world(row.d3, {{4, 4, row.d3 ? 4u : 0u}}, row.d3 ? 0.2 : 0.3);
        const Stop r = run_engine(w, row.c);
        INFO("message: " << r.text);
        CHECK((r.kind == turbolbm::ErrorKind::Numerical));
        CHECK(r.text == ruled(row.block, row.d3 ? "(4, 4, 4)" : "(4, 4, 0)"));
        REQUIRE(r.report.has_value());
        CHECK(r.report->block == row.block);
        CHECK(r.report->first_invalid_thermal);
        REQUIRE(r.report->first_invalid.has_value());
        CHECK((*r.report->first_invalid == (row.d3 ? std::array<std::uint32_t, 3>{4, 4, 4} : std::array<std::uint32_t, 3>{4, 4, 0})));
    }
}

TEST_CASE("on a group the lowest thermal cell is named, ahead of a flow cell with a lower index") {
    World w = corner_world(true, {{2, 5, 5}, {6, 2, 2}}, 0.2);
    w.set_u(turbolbm_m41::index_of(w.s, 1, 1, 1), {3.0, 0.0, 0.0});
    const Stop r = run_engine(w, cuts({4}));
    INFO("message: " << r.text);
    CHECK((r.kind == turbolbm::ErrorKind::Numerical));
    CHECK(r.text == ruled(1, "(6, 2, 2)"));
    {
        World flow = corner_world(true, {}, 0.0);
        flow.set_u(turbolbm_m41::index_of(flow.s, 1, 1, 1), {3.0, 0.0, 0.0});
        const Stop f = run_engine(flow, cuts({4}));
        INFO("flow-only message: " << f.text);
        CHECK((f.kind == turbolbm::ErrorKind::Numerical));
        CHECK(f.text.find("thermal") == std::string::npos);
        CHECK(f.text.find("ARCH-30") != std::string::npos);
    }
}

TEST_CASE("a thermal model on 2 blocks builds and runs; the two-array variant on a split block is still refused and names the reason") {
    const Geometry g = t1a_geometry();
    {
        INFO("thermal on 2 blocks, streaming.inplace");
        std::string text;
        try {
            Pair p(g, cuts({2}));
            p.start();
            p.advance(3);
            CHECK(p.diff().total() == 0);
        } catch (const std::exception& e) {
            text = e.what();
        }
        INFO("message: " << text);
        CHECK(text.empty());
        CHECK(text.find("not built yet") == std::string::npos);
    }
    {
        Geometry two = g;
        two.w.s.streaming = "streaming.two_array";
        std::string text;
        turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
        try {
            sm::BlockGroupConfig bc;
            bc.model = config_of(two.w.s, two.x);
            bc.partition = partition_of(two.w, cuts({2}));
            be::Device* dev = &be::test_device();
            sm::BlockGroup grp(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
        } catch (const turbolbm::Error& e) {
            text = e.what();
            kind = e.kind();
        }
        INFO("message: " << text);
        CHECK((kind == turbolbm::ErrorKind::Configuration));
        CHECK(text.find("streaming.two_array") != std::string::npos);
        CHECK(text.find("split axis") != std::string::npos);
        CHECK(text.find("not built yet") == std::string::npos);
        Pair one(two, Cuts{});
        one.start();
        one.advance(2);
        CHECK(one.diff().total() == 0);
    }
}

TEST_CASE("describe() of a split thermal group: the pass init_g has a domain, reads (T, u) and a write (g)") {
    const Geometry g = t1a_geometry();
    Pair p(g, cuts({2}));
    const std::string text = p.group->driver(0).describe();
    const std::size_t at = text.find("finalisation:");
    REQUIRE(at != std::string::npos);
    const std::size_t end = text.find("\n\n", at);
    MESSAGE("finalisation list of the split thermal model:\n" << text.substr(at, end == std::string::npos ? std::string::npos : end - at));
    const std::size_t line = text.find("pass init_g:", at);
    REQUIRE(line != std::string::npos);
    const std::string l = text.substr(line, text.find('\n', line) - line);
    INFO("line: " << l);
    const auto field = [&](const std::string& key, const std::string& next) {
        const std::size_t a = l.find(key);
        REQUIRE(a != std::string::npos);
        const std::size_t b = next.empty() ? l.size() : l.find(next, a);
        return l.substr(a + key.size(), b == std::string::npos ? std::string::npos : b - a - key.size());
    };
    const std::string domain = field(", domain ", ", reads ");
    const std::string reads = field(", reads ", ", writes ");
    const std::string writes = field(", writes ", "");
    CHECK_FALSE(domain.empty());
    CHECK_FALSE(reads.empty());
    CHECK_FALSE(writes.empty());
    CHECK(reads.find('T') != std::string::npos);
    CHECK(reads.find('u') != std::string::npos);
    CHECK(writes.find('g') != std::string::npos);
}
