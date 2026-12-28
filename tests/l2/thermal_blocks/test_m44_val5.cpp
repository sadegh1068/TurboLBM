#include <ostream>

#include <doctest/doctest.h>

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/checkpoint/partition.hpp"
#include "thermal_blocks_rig.hpp"

using namespace turbolbm_m44;
namespace ck = turbolbm::sim::ckpt;

namespace {

constexpr std::uint64_t kAt = 800, kAfter = 25;

Cuts cuts(std::vector<std::uint32_t> x, std::vector<std::uint32_t> y = {}) { return Cuts{std::move(x), std::move(y), {}}; }

struct Mode {
    bool shift = false;
    bool g_phase_zero = false;
    int outlet = 0;
};

struct Out {
    Diffs views;
    std::size_t fields = 0, outlet = 0;
    std::uint64_t restored_step = 0;
};

Out restart(const Geometry& g, const Cuts& src_cuts, const Cuts& dst_cuts, const std::string& tag, const Mode& m) {
    const md::ModelConfig cfg = config_of(g.w.s, g.x);
    be::Device* dev = &be::test_device();
    const auto make_group = [&](const Cuts& c) {
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = partition_of(g.w, c);
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
    };
    Ref ref(be::test_device(), cfg);
    std::unique_ptr<sm::BlockGroup> src = make_group(src_cuts);
    const std::vector<std::byte> ct = celltype_words(ref.built.registry.celltypes, g.w);
    for (const auto& kv : {std::pair<const char*, std::vector<std::byte>>{"celltype", ct}, {"rho", turbolbm_m09b::bytes_of(g.w.rho)}, {"u", turbolbm_m09b::bytes_of(g.w.u)}, {"T", turbolbm_m09b::bytes_of(g.w.T)}}) {
        ref.drv.write_field(kv.first, kv.second);
        src->write_field(kv.first, kv.second);
    }
    ref.drv.setup();
    src->setup();
    ref.drv.run(kAt, "lean");
    src->run(kAt, "lean");
    REQUIRE(src->step() == kAt);

    const std::vector<sm::RawState> states = src->raw_states();
    std::vector<float> T_now;
    if (m.outlet == 2) T_now = turbolbm_m09b::floats_of(src->read_field("T"));
    ck::Meta meta;
    meta.code_version = "turbolbm-test 0.0.1";
    meta.step = kAt;
    meta.config = cfg;
    meta.shape = g.w.s.box;
    for (const dm::Block& b : src->partition().blocks()) {
        ck::BlockPlace p;
        p.index = b.index;
        p.owned = b.owned;
        p.offset = b.origin;
        p.split = b.split;
        p.halo = (b.split[0] || b.split[1] || b.split[2]) ? b.halo : 0;
        meta.partition.push_back(p);
    }
    meta.celltype_table = ck::celltype_to_toml(src->model(0).registry.celltypes);
    ck::Loaded loaded = ck::read(ck::write(fresh_dir(tag), meta, states, src->model(0).registry.fields, 1));
    const std::uint64_t label = m.shift ? kAt + 1 : kAt;
    if (m.shift) {
        loaded.meta.step = label;
        for (sm::RawState& st : loaded.states) {
            st.step = label;
            if (m.g_phase_zero)
                for (auto& p : st.parity)
                    if (p.first == "g") p.second = static_cast<std::uint8_t>(label & 1u);
        }
    }
    std::unique_ptr<sm::BlockGroup> dst = make_group(dst_cuts);
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t b = 0; b < dst->size(); ++b) regs.push_back(&dst->model(b).registry.fields);
    std::vector<sm::RawState> restored = ck::repartition(loaded, dst->partition(), std::span<const md::FieldRegistry* const>(regs.data(), regs.size()), &turbolbm_m41::modules());
    REQUIRE(restored.size() == dst->size());
    if (m.outlet != 0) {
        const std::vector<std::size_t> list = outlet_cells(g.w, turbolbm::lattice("d3q7"));
        for (std::uint32_t b = 0; b < dst->size(); ++b) {
            const std::vector<std::size_t> mine = owned_entries(g.w, dst->partition(), b, list);
            std::vector<float> payload;
            for (const std::size_t n : mine) payload.push_back(m.outlet == 1 ? g.w.T[n] : T_now[n]);
            bool found = false;
            for (auto& f : restored[b].fields)
                if (f.first == "thermal_outlet_T") {
                    REQUIRE(f.second.size() == payload.size() * sizeof(float));
                    f.second = turbolbm_m09b::bytes_of(payload);
                    found = true;
                }
            REQUIRE(found);
        }
    }
    dst->restore(restored);
    Out o;
    o.restored_step = dst->step();
    dst->run(kAfter, "lean");
    ref.drv.run(kAfter, "lean");
    REQUIRE(dst->step() == label + kAfter);
    REQUIRE(ref.drv.step() == kAt + kAfter);
    o.views = views_diff(ref, *dst);
    ref.drv.run(1, "writing");
    dst->run(1, "writing");
    o.views = [&] {
        Diffs d = o.views;
        const Diffs e = views_diff(ref, *dst);
        d.in_f += e.in_f;
        d.in_g += e.in_g;
        d.out_f += e.out_f;
        d.out_g += e.out_g;
        d.raw_f += e.raw_f;
        d.raw_g += e.raw_g;
        return d;
    }();
    o.fields = m24::count_diff(ref.drv.read_field("rho"), dst->read_field("rho")) + m24::count_diff(ref.drv.read_field("u"), dst->read_field("u")) +
               m24::count_diff(ref.drv.read_field("T"), dst->read_field("T"));
    o.outlet = g.x.outlet ? outlet_payload_diff(g, ref.drv, *dst) : 0;
    return o;
}

const Cuts kNone{};
const Cuts kSame = cuts({33});
const Cuts k2x2 = cuts({33}, {2});

}

TEST_CASE("thermal T4 L = 64: checkpoint at 800, restart on the same partition and on 2 x 2 blocks equals the uninterrupted single block") {
    const Geometry g = t4_geometry(64, true);
    REQUIRE(outlet_cells(g.w, turbolbm::lattice("d3q19")).size() > outlet_cells(g.w, turbolbm::lattice("d3q7")).size());
    struct Row {
        const Cuts& src;
        const Cuts& dst;
        bool shift;
        const char* name;
    };
    for (const Row& row : {Row{kNone, kNone, false, "one block, phase 0 (the harness on the path that exists before the package)"}, Row{kNone, kNone, true, "one block, phase 1 (stored step labelled 801)"},
                           Row{kSame, kSame, false, "same partition x{33}, phase 0"}, Row{kSame, k2x2, false, "2 x 2 blocks x{33} y{2}, phase 0"}, Row{kSame, kSame, true, "same partition, phase 1 (stored step labelled 801)"},
                           Row{kSame, k2x2, true, "2 x 2 blocks, phase 1 (stored step labelled 801)"}}) {
        INFO(row.name);
        Mode m;
        m.shift = row.shift;
        const Out o = restart(g, row.src, row.dst, "val5_rows", m);
        CHECK(o.restored_step == (row.shift ? kAt + 1 : kAt));
        CHECK(o.views.in_f == 0);
        CHECK(o.views.in_g == 0);
        CHECK(o.views.out_f == 0);
        CHECK(o.views.out_g == 0);
        CHECK(o.views.raw_f == 0);
        CHECK(o.views.raw_g == 0);
        CHECK(o.fields == 0);
        CHECK(o.outlet == 0);
    }
}

TEST_CASE("thermal control: the phase of g forced to 0 (f at phase 1) and an outlet state restored with T of the current step or with the initial T all differ") {
    const Geometry g = t4_geometry(64, true);
    const auto run_all = [&](const Cuts& src, const Cuts& dst) {
        {
            Mode m;
            m.shift = true;
            m.g_phase_zero = true;
            const Out o = restart(g, src, dst, "val5_ctl_phase", m);
            INFO("phase of g forced to 0, " << cuts_label(dst) << ": differing slots of g " << o.views.raw_g + o.views.in_g + o.views.out_g);
            CHECK(o.views.raw_g + o.views.in_g + o.views.out_g > 0);
        }
        for (const int variant : {1, 2}) {
            Mode m;
            m.outlet = variant;
            const Out o = restart(g, src, dst, "val5_ctl_outlet", m);
            const std::size_t d = o.views.raw_g + o.views.in_g + o.views.out_g + o.views.raw_f + o.fields + o.outlet;
            INFO("outlet state restored with " << (variant == 1 ? "the initial T" : "T of the current step") << ", " << cuts_label(dst) << ": " << d << " differing values");
            CHECK(d > 0);
        }
    };
    run_all(kNone, kNone);
    run_all(kSame, kSame);
    run_all(kSame, k2x2);
}

TEST_CASE("thermal T5 (b) with the u16 cell-type word: checkpoint at 800, restart on the same and on another partition equals the single block") {
    const Geometry g = t5b_geometry();
    const Cuts a = cuts({16}), b = Cuts{std::vector<std::uint32_t>{16, 40}, std::vector<std::uint32_t>{24}, {}};
    for (const bool shift : {false, true})
        for (const Cuts* dst : {&a, &b}) {
            INFO("T5 (b), x{16} -> " << cuts_label(*dst) << (shift ? ", phase 1" : ", phase 0"));
            Mode m;
            m.shift = shift;
            const Out o = restart(g, a, *dst, "val5_t5b", m);
            CHECK(o.views.total() == 0);
            CHECK(o.fields == 0);
        }
    Mode m;
    m.shift = true;
    m.g_phase_zero = true;
    const Out o = restart(g, a, b, "val5_t5b_ctl", m);
    CHECK(o.views.thermal() > 0);
}
