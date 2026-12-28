#include <doctest/doctest.h>

#include <algorithm>
#include <map>

#include "../../l1/render_read_only/m61b_rig.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m61b;

namespace {

#if M61B_HAVE_IMAGES

namespace sm = turbolbm::sim;

std::string pass_text(const sm::ScheduledPass& p) {
    if (p.role != sm::PassRole::exchange) return p.kernel.empty() ? p.name : p.kernel;
    std::string s = "X{";
    for (std::size_t i = 0; i < p.exchange.size(); ++i) {
        const sm::ExchangePart& e = p.exchange[i];
        s += (i ? "," : "") + e.field + (e.part.empty() ? "" : ":" + e.part);
        if (e.mode == md::HaloMode::ddf) s += "/ddf";
        if (e.mode == md::HaloMode::sum) s += "/sum";
    }
    return s + "}";
}
std::vector<std::string> seq(const std::vector<sm::ScheduledPass>& v) {
    std::vector<std::string> out;
    for (const sm::ScheduledPass& p : v) out.push_back(pass_text(p));
    return out;
}

const U3 kShape{48, 40, 32};
constexpr std::uint32_t kW = 64, kH = 48;
const U3 kOne{1, 1, 1}, kEight{2, 2, 2};

struct Options {
    U3 blocks{1, 1, 1};
    bool graphics = false;
    bool component_reads = true;
    unsigned steps = 20;
    int perturb_after = -1;
};

struct Series {
    std::vector<std::vector<std::uint32_t>> probe;
    std::map<unsigned, FieldBytes> at;
    std::uint64_t step = 0;
};

void flip_one_slot(sa::Engine& eng) {
    std::vector<turbolbm::sim::RawState> states = eng.raw_states();
    const auto places = eng.partition();
    REQUIRE(states.size() == places.size());
    const std::size_t b = states.size() == 1 ? 0 : 7;
    REQUIRE(b < states.size());
    const md::BlockGeometry g{places[b].owned, places[b].split, places[b].halo};
    const std::size_t n = states.size() == 1 ? static_cast<std::size_t>(g.owned_index(10, 10, 10)) : static_cast<std::size_t>(g.owned_index(3, 2, 1));
    for (auto& [name, bytes] : states[b].fields)
        if (name == "f") {
            const std::size_t at = (3 * static_cast<std::size_t>(g.cells_padded()) + n) * 4;
            REQUIRE(at < bytes.size());
            bytes[at] ^= std::byte{1};
            eng.restore(states);
            return;
        }
    FAIL("raw state has no field f");
}

Series run(const Options& o) {
    md::ModelConfig cfg = plain_config(kShape);
    if (o.graphics && o.component_reads) M61B_NEED_HALO_REQUESTS(cfg);
    std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, o.blocks, cfg);
    std::unique_ptr<sa::ImageOutputs> out;
    if (o.graphics) {
        sa::ProbeFrameOptions po;
        po.width = kW;
        po.height = kH;
        po.colour_by = "u";
        po.iso_field = "iso";
        po.every = 1;
        out = std::make_unique<sa::ImageOutputs>(*eng, po);
        if (!o.component_reads) M61B_NEED_BYPASS(*out);
    }
    Series s;
    if (out) {
        const auto f = sa::frame_now(*out);
        REQUIRE(f.size() == eng->block_count());
        CHECK(depth_untouched(f));
        s.probe.push_back(merged_colour(f));
    }
    for (unsigned t = 1; t <= o.steps; ++t) {
        eng->run(1);
        REQUIRE(eng->step() == t);
        if (out) {
            CHECK_MESSAGE(sa::last_frame_time(*out) == t, "the frame of step " << t << " has time " << sa::last_frame_time(*out));
            const auto f = sa::last_block_frames(*out);
            REQUIRE(f.size() == eng->block_count());
            CHECK(depth_untouched(f));
            s.probe.push_back(merged_colour(f));
        }
        if (o.perturb_after == static_cast<int>(t)) flip_one_slot(*eng);
        if (t == 1 || t == 10 || t == o.steps) s.at[t] = owned_fields(*eng, kShape);
    }
    eng->finish();
    s.step = eng->step();
    return s;
}

std::size_t f_bytes_differing(const Series& a, const Series& b, unsigned t) {
    const FieldBytes& x = a.at.at(t);
    const FieldBytes& y = b.at.at(t);
    std::size_t n = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (x[i].first == "f")
            for (std::size_t k = 0; k < x[i].second.size(); ++k) n += x[i].second[k] != y[i].second[k] ? 1 : 0;
    return n;
}

std::string label(const U3& b) { return std::to_string(b[0]) + "x" + std::to_string(b[1]) + "x" + std::to_string(b[2]) + " blocks"; }

int first_probe_difference(const Series& a, const Series& b) {
    if (a.probe.size() != b.probe.size()) return 0;
    for (std::size_t t = 0; t < a.probe.size(); ++t)
        if (a.probe[t] != b.probe[t]) return static_cast<int>(t);
    return -1;
}

void check_exchange_points() {
    md::ModelConfig off = plain_config(kShape);
    off.block = md::BlockGeometry{{24, 20, 16}, {true, true, true}, 1};
    md::ModelConfig on = off;
    M61B_NEED_HALO_REQUESTS(on);
    on.block.halo = 2;
    const sm::Schedule so = sm::make_schedule(sm::program_graph(modules(), off), sm::ScheduleOptions{});
    const sm::Schedule sn = sm::make_schedule(sm::program_graph(modules(), on), sm::ScheduleOptions{});
    REQUIRE(so.steps.size() == sn.steps.size());
    for (std::size_t i = 0; i < so.steps.size(); ++i) {
        REQUIRE(so.steps[i].name == sn.steps[i].name);
        CHECK_MESSAGE(seq(so.steps[i].passes) == seq(sn.steps[i].passes), "step class " << so.steps[i].name << ": the passes or exchange points differ with the component reads");
    }
    CHECK_MESSAGE(seq(so.moments) == seq(sn.moments), "the on-demand moments sequence differs with the component reads");
}

void i7(unsigned steps) {
    M61B_NEED_IMAGES();
    check_exchange_points();
    std::vector<Series> on;
    for (const U3& blocks : {kOne, kEight}) {
        Options o;
        o.blocks = blocks;
        o.steps = steps;
        const Series without = run(o);
        o.graphics = true;
        const Series with = run(o);
        REQUIRE(with.step == steps);
        REQUIRE(without.at.size() == with.at.size());
        for (const auto& [t, fields] : without.at) {
            const Diff d = compare(fields, with.at.at(t));
            if (d.bytes != 0) write_differences("m6_1b_i7", label(blocks) + " step " + std::to_string(t), d);
            std::string names;
            for (const std::string& f : d.fields) names += f + " ";
            CHECK_MESSAGE(d.bytes == 0, label(blocks) << ", step " << t << ": " << d.bytes << " bytes differ with graphics on, in the fields: " << names << "(first: " << (d.first.empty() ? "" : d.first[0])
                                                      << ")");
        }
        on.push_back(with);
    }
    const int bad = first_probe_difference(on[0], on[1]);
    CHECK_MESSAGE(bad < 0, "the probe frame of 1 block and of 8 blocks differ first at step " << bad);
    REQUIRE(on[0].probe.size() == steps + 1);
    CHECK_MESSAGE(on[0].probe.front() != on[0].probe.back(), "the probe frame does not change with the colour field u over " << steps << " steps");
    std::uint64_t nonzero = 0;
    for (std::uint32_t v : on[0].probe.back()) nonzero += v != 0 ? 1 : 0;
    CHECK_MESSAGE(nonzero > 0, "the probe frame is empty");
}

#endif

}

TEST_CASE("I7 plain flow: fields, populations and exchange points bit-identical with rendering on and off, 20 steps, frame every step, 1 block and 2 x 2 x 2 blocks") {
#if M61B_HAVE_IMAGES
    i7(20);
#else
    M61B_NEED_IMAGES();
#endif
}

TEST_CASE("I7 plain flow, the 200 steps of the gate" * doctest::test_suite("full")) {
#if M61B_HAVE_IMAGES
    i7(200);
#else
    M61B_NEED_IMAGES();
#endif
}

TEST_CASE("I7 control (a): a one-ULP change of one population slot is detected by the comparison at the step of the change, on 1 block and on 2 x 2 x 2 blocks") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    for (const U3& blocks : {kOne, kEight}) {
        INFO(label(blocks));
        Options o;
        o.blocks = blocks;
        o.steps = 20;
        const Series reference = run(o);
        o.graphics = true;
        const Series unchanged = run(o);
        for (unsigned t : {1u, 10u, 20u}) CHECK(compare(reference.at.at(t), unchanged.at.at(t)).bytes == 0);
        for (int k : {10, 20}) {
            Options p = o;
            p.steps = static_cast<unsigned>(k);
            p.perturb_after = k;
            const Series changed = run(p);
            const Diff d = compare(reference.at.at(static_cast<unsigned>(k)), changed.at.at(static_cast<unsigned>(k)));
            CHECK_MESSAGE(d.bytes > 0, "a one-ULP change of a slot at step " << k << " left every field equal at step " << k << ": the comparison is blind");
            CHECK_MESSAGE(std::find(d.fields.begin(), d.fields.end(), "f") != d.fields.end(), "the change at step " << k << " is not reported in the population field f");
            const std::size_t n = f_bytes_differing(reference, changed, static_cast<unsigned>(k));
            CHECK_MESSAGE(n == 1, "step " << k << ": the population field differs in " << n << " bytes, the flip is one bit of one byte");
        }
    }
#endif
}

TEST_CASE("I7 control (b): without the component read the 8-block probe frame at step 0 differs from the 1-block frame; with it they are equal") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    Options o;
    o.graphics = true;
    o.steps = 0;
    const Series one = run(o);
    o.blocks = kEight;
    o.component_reads = false;
    const Series without_reads = run(o);
    o.component_reads = true;
    const Series with_reads = run(o);
    REQUIRE(one.probe.size() == 1);
    CHECK_MESSAGE(one.probe[0] != without_reads.probe[0], "the probe frame does not depend on the halo layer 2: the probe or the control is blind");
    CHECK_MESSAGE(one.probe[0] == with_reads.probe[0], "with the component reads the 8-block probe frame at step 0 differs from the 1-block frame");
#endif
}

TEST_CASE("I7 control (d): the crop of the raw buffers to the owned cells equals Engine::host on 8 blocks, with halo 1 and with halo 2") {
    M61B_NEED_IMAGES();
#if M61B_HAVE_IMAGES
    for (int halo : {1, 2}) {
        INFO("halo " << halo);
        md::ModelConfig cfg = plain_config(kShape);
        if (halo == 2) M61B_NEED_HALO_REQUESTS(cfg);
        std::unique_ptr<sa::Engine> eng = make_plain_engine(kShape, kEight, cfg);
        eng->run(3);
        eng->finish();
        const auto places = eng->partition();
        REQUIRE(places.size() == 8);
        for (const auto& p : places) CHECK_MESSAGE(static_cast<int>(p.halo) == halo, "block " << p.index << " has halo " << p.halo);
        for (const char* name : {"rho", "u", "iso", "celltype"}) {
            const md::FieldSpec* f = eng->registry().find(name);
            REQUIRE(f != nullptr);
            const std::vector<std::byte> host = eng->host(name).bytes;
            const std::vector<std::byte> crop = owned_raw_slots(*eng, *f, kShape);
            CHECK_MESSAGE(host.size() == crop.size(), name << ": host " << host.size() << " bytes, crop " << crop.size());
            CHECK_MESSAGE(host == crop, name << ": the cropped raw read differs from Engine::host with halo " << halo);
        }
    }
#endif
}
