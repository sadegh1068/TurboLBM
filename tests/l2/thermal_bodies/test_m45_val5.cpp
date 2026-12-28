#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>

#include "sim/io/checkpoint/checkpoint.hpp"
#include "sim/io/checkpoint/partition.hpp"
#include "moving_blocks_rig.hpp"

using namespace turbolbm_m45;
namespace ck = turbolbm::sim::ckpt;

namespace {

constexpr std::uint64_t kAt = 200, kAfter = 100;

Cuts cuts(std::vector<std::uint32_t> x, std::vector<std::uint32_t> y = {}) { return Cuts{std::move(x), std::move(y), {}}; }

struct Out {
    Diffs views;
    std::size_t fields = 0, celltype = 0;
    std::uint64_t restored_step = 0;
    std::size_t moves_after = 0, covered_after = 0, uncovered_after = 0;
};

Out restart(const MovingWorld& m, const Cuts& src_cuts, const Cuts& dst_cuts, const std::string& tag, bool shift, bool g_phase_zero, sm::GeometryFault dst_fault = sm::GeometryFault::none) {
    const md::ModelConfig cfg = config_of(m.s, m.body);
    be::Device* dev = &be::test_device();
    const auto make_group = [&](const Cuts& c, sm::GeometryFault fault = sm::GeometryFault::none) {
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = turbolbm_m44::partition_of(m.w, c);
        bc.driver.geometry_fault = fault;
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m41::modules(), bc);
    };
    Ref ref(be::test_device(), cfg, Hand::opts());
    std::unique_ptr<sm::BlockGroup> src = make_group(src_cuts);
    Mover mv(m.w, ref.built.registry.celltypes, m.body);
    World w0 = m.w;
    mv.stamp(w0, m.slab.mask(0.0));
    mv.load(ref.drv, w0);
    mv.load(*src, w0);
    ref.drv.setup();
    src->setup();
    Out o;
    const auto step_to = [&](std::uint64_t from, std::uint64_t to, sm::BlockGroup& g, bool count) {
        for (std::uint64_t t = from + 1; t <= to; ++t) {
            ref.drv.run(1, "lean");
            g.run(1, "lean");
            const std::vector<std::uint8_t> next = m.slab.mask(static_cast<double>(t));
            const Conv r = mv.convert(next);
            if (r.cv.cells.empty()) continue;
            if (count) {
                ++o.moves_after;
                o.covered_after += r.cv.covered;
                o.uncovered_after += r.cv.unc.size();
            }
            g.move_body(kBody, r.cv.cells, r.cv.words);
            mv.move(ref.drv, next);
        }
    };
    step_to(0, kAt, *src, false);
    REQUIRE(src->step() == kAt);

    const std::vector<sm::RawState> states = src->raw_states();
    ck::Meta meta;
    meta.code_version = "turbolbm-test 0.0.1";
    meta.step = kAt;
    meta.config = cfg;
    meta.shape = m.s.box;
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
    const std::filesystem::path dir = turbolbm_m08::output_dir("m4_5/" + tag);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    ck::Loaded loaded = ck::read(ck::write(dir, meta, states, src->model(0).registry.fields, 1));
    const std::uint64_t label = shift ? kAt + 1 : kAt;
    if (shift) {
        loaded.meta.step = label;
        for (sm::RawState& st : loaded.states) {
            st.step = label;
            if (g_phase_zero)
                for (auto& p : st.parity)
                    if (p.first == "g") p.second = static_cast<std::uint8_t>(label & 1u);
        }
    }
    std::unique_ptr<sm::BlockGroup> dst = make_group(dst_cuts, dst_fault);
    std::vector<const md::FieldRegistry*> regs;
    for (std::size_t b = 0; b < dst->size(); ++b) regs.push_back(&dst->model(b).registry.fields);
    std::vector<sm::RawState> restored = ck::repartition(loaded, dst->partition(), std::span<const md::FieldRegistry* const>(regs.data(), regs.size()), &turbolbm_m41::modules());
    REQUIRE(restored.size() == dst->size());
    dst->restore(restored);
    o.restored_step = dst->step();
    step_to(kAt, kAt + kAfter, *dst, true);
    REQUIRE(dst->step() == label + kAfter);
    REQUIRE(ref.drv.step() == kAt + kAfter);
    o.views = turbolbm_m44::views_diff(ref, *dst);
    ref.drv.run(1, "writing");
    dst->run(1, "writing");
    {
        const Diffs e = turbolbm_m44::views_diff(ref, *dst);
        o.views.in_f += e.in_f;
        o.views.in_g += e.in_g;
        o.views.out_f += e.out_f;
        o.views.out_g += e.out_g;
        o.views.raw_f += e.raw_f;
        o.views.raw_g += e.raw_g;
    }
    o.fields = m24::count_diff(ref.drv.read_field("rho"), dst->read_field("rho")) + m24::count_diff(ref.drv.read_field("u"), dst->read_field("u")) +
               m24::count_diff(ref.drv.read_field("T"), dst->read_field("T"));
    o.celltype = m24::count_diff(ref.drv.read_field("celltype"), dst->read_field("celltype"));
    if (dst->size() > 1) {
        CHECK(turbolbm_m44::cut_links(m.w, dst->partition(), turbolbm::lattice("d2q9")).wall_like > 0);
        CHECK(turbolbm_m44::cut_links(m.w, dst->partition(), turbolbm::lattice("d2q5")).wall_like > 0);
    }
    return o;
}

const Cuts kNone{};
const Cuts k2x2 = cuts({24}, {24});
const Cuts k4slabs = cuts({16, 40, 64});

}

TEST_CASE("moving thermal body: checkpoint at 200 with the body across a cut, restart on the same partition, on 4 x-slabs and on one block equals the uninterrupted single block") {
    const MovingWorld m = moving_world(false, "adiabatic");
    struct Row {
        const Cuts& dst;
        bool shift;
        const char* name;
    };
    for (const Row& row : {Row{k2x2, false, "same partition x{24} y{24}, phase 0"}, Row{k4slabs, false, "4 x-slabs x{16,40,64}, phase 0"}, Row{kNone, false, "one block, phase 0"}, Row{k2x2, true, "same partition, phase 1 (stored step labelled 201)"},
                           Row{k4slabs, true, "4 x-slabs, phase 1"}, Row{kNone, true, "one block, phase 1"}}) {
        INFO(row.name);
        const Out o = restart(m, k2x2, row.dst, "val5_rows", row.shift, false);
        CHECK(o.restored_step == (row.shift ? kAt + 1 : kAt));
        CHECK(o.views.total() == 0);
        CHECK(o.fields == 0);
        CHECK(o.celltype == 0);
        CHECK(o.moves_after + 1 >= kAfter / 20);
        CHECK(o.covered_after > 0);
        CHECK(o.uncovered_after > 0);
    }
}

TEST_CASE("moving thermal body control: the phase of g forced to 0 (f at phase 1) differs from the single block (another partition and the same)") {
    const MovingWorld m = moving_world(false, "adiabatic");
    for (const Cuts* dst : {&k2x2, &k4slabs}) {
        const Out o = restart(m, k2x2, *dst, "val5_ctl_phase", true, true);
        INFO("phase of g forced to 0, " << turbolbm_m44::cuts_label(*dst) << ": differing slots of g " << o.views.raw_g + o.views.in_g + o.views.out_g);
        CHECK(o.views.raw_g + o.views.in_g + o.views.out_g > 0);
    }
}

TEST_CASE("moving thermal body T_w: fixed-temperature body, checkpoint at 200, restart on 4 x-slabs and on x{38} y{24} with the leading edge across the cuts equals the single block; control: T_w into owned cells only differs") {
    const MovingWorld m = moving_world(false, "fixed");
    const Cuts k38 = cuts({38}, {24});
    for (const Cuts* dst : {&k4slabs, &k38})
        for (const bool shift : {false, true}) {
            INFO(turbolbm_m44::cuts_label(*dst) << (shift ? ", phase 1" : ", phase 0"));
            const Out o = restart(m, k2x2, *dst, "val5_fixed", shift, false);
            CHECK(o.views.total() == 0);
            CHECK(o.fields == 0);
            CHECK(o.celltype == 0);
            CHECK(o.moves_after + 1 >= kAfter / 20);
            CHECK(o.covered_after > 0);
        }
    for (const Cuts* dst : {&k4slabs, &k38}) {
        const Out o = restart(m, k2x2, *dst, "val5_fixed_ctl", false, false, fault_t_w_owned_only());
        INFO("T_w into owned cells only, " << turbolbm_m44::cuts_label(*dst) << ": differing values " << o.views.total() + o.fields);
        CHECK(o.views.total() + o.fields > 0);
    }
}
