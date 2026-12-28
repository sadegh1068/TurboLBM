#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "m51c_rig.hpp"

using namespace turbolbm_m51c_l1;

namespace {

struct Groups {
    const md::BitGroup* kind = nullptr;
    const md::BitGroup* phase = nullptr;
    const md::BitGroup* mark = nullptr;
    const md::BitGroup* user = nullptr;
    std::size_t width = 1;
    explicit Groups(const md::ModelRegistry& reg) {
        const md::CelltypeLayout& l = reg.celltypes;
        kind = l.find("kind");
        phase = l.find("phase");
        mark = l.find("mark");
        user = l.find("user");
        width = md::elem_bytes(l.elem());
        REQUIRE(kind != nullptr);
        REQUIRE(phase != nullptr);
        REQUIRE(mark != nullptr);
    }
};

std::vector<std::uint32_t> host_marks(const Groups& gr, const std::vector<std::uint32_t>& before, bool wrong) {
    std::vector<std::uint32_t> out = before;
    const std::uint32_t kI = gr.phase->code("I"), kG = gr.phase->code("G"), up = gr.mark->code("up"), down = gr.mark->code("down");
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) {
                const std::size_t n = cell_index(x, y, z);
                if ((before[n] & gr.phase->mask()) != kI) continue;
                std::uint32_t cnt = 0;
                cnt += (before[cell_index(x + 1, y, z)] & gr.phase->mask()) == kG ? 1u : 0u;
                cnt += (before[cell_index(x, y + (wrong ? -1 : 1), z)] & gr.phase->mask()) == kG ? 1u : 0u;
                cnt += (before[cell_index(x, y, z - 1)] & gr.phase->mask()) == kG ? 1u : 0u;
                out[n] = (before[n] & ~gr.mark->mask()) | ((cnt & 1u) ? up : down);
            }
    return out;
}

std::size_t differing_words(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}

std::vector<std::uint32_t> make_words(const Groups& gr) {
    std::mt19937 g(20261120);
    const char* phases[4] = {"none", "F", "I", "G"};
    const char* marks[4] = {"none", "up", "down", "new"};
    std::vector<std::uint32_t> w(kCells);
    for (std::size_t n = 0; n < kCells; ++n) {
        w[n] = gr.kind->code("fluid") | gr.phase->code(phases[g() % 4u]) | gr.mark->code(marks[g() % 4u]);
        if (gr.user != nullptr) w[n] |= (g() % 4u) << gr.user->offset;
    }
    return w;
}

struct Run {
    std::vector<std::uint32_t> before, after;
};

void check_run(const Groups& gr, const Run& r, const char* what) {
    INFO(what);
    REQUIRE(r.before.size() == kCells);
    REQUIRE(r.after.size() == kCells);
    const std::vector<std::uint32_t> want = host_marks(gr, r.before, false);
    CHECK_MESSAGE(differing_words(r.after, want) == 0u, differing_words(r.after, want) << " of " << kCells << " words differ from the host");
    std::size_t i_cells = 0, ups = 0, downs = 0, other_changed = 0, other_bits_changed = 0;
    for (std::size_t n = 0; n < kCells; ++n) {
        const bool is_i = (r.before[n] & gr.phase->mask()) == gr.phase->code("I");
        i_cells += is_i ? 1u : 0u;
        if (is_i) {
            ups += (r.after[n] & gr.mark->mask()) == gr.mark->code("up") ? 1u : 0u;
            downs += (r.after[n] & gr.mark->mask()) == gr.mark->code("down") ? 1u : 0u;
        } else {
            other_changed += r.after[n] != r.before[n] ? 1u : 0u;
        }
        other_bits_changed += (r.after[n] & ~gr.mark->mask()) != (r.before[n] & ~gr.mark->mask()) ? 1u : 0u;
    }
    CHECK(i_cells > kCells / 8);
    CHECK(ups > 0u);
    CHECK(downs > 0u);
    CHECK(other_changed == 0u);
    CHECK(other_bits_changed == 0u);
    CHECK(differing_words(r.after, host_marks(gr, r.before, true)) > 0u);
}

Run run_single(const Mocks& m) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.cell"});
    Rig r(m.reg, cfg);
    const Groups gr(r.built.registry);
    const std::vector<std::uint32_t> words = make_words(gr);
    upload_state(r.drv, kCells, gr.width, std::vector<float>(kCells, 1.0f), std::vector<float>(3 * kCells, 0.0f), &words);
    r.drv.setup();
    Run out;
    out.before = words_of(r.drv.read_field("celltype"), gr.width);
    r.drv.run(1, "lean");
    out.after = words_of(r.drv.read_field("celltype"), gr.width);
    check_run(gr, out, "one block");
    return out;
}

Run run_group(const Mocks& m) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.cell"});
    std::unique_ptr<sm::BlockGroup> g = make_group(m.reg, cfg);
    REQUIRE(g->size() == 2);
    const Groups gr(g->model(0).registry);
    const std::vector<std::uint32_t> words = make_words(gr);
    upload_state(*g, kCells, gr.width, std::vector<float>(kCells, 1.0f), std::vector<float>(3 * kCells, 0.0f), &words);
    g->setup();
    Run out;
    out.before = words_of(g->read_field("celltype"), gr.width);
    g->run(1, "lean");
    out.after = words_of(g->read_field("celltype"), gr.width);
    check_run(gr, out, "two blocks");
    return out;
}

}

TEST_CASE("pass with CELL_SET on one block: the marks of the I cells equal the host, every other word and bit is unchanged") {
    const Mocks m({"m51c_cell"});
    (void)run_single(m);
}

TEST_CASE("pass with CELL_SET on two blocks: the halo of the cell-type field carries phase across the cut, the words equal the host and the one-block run") {
    const Mocks m({"m51c_cell"});
    const Run two = run_group(m);
    const Run one = run_single(m);
    CHECK(differing_words(one.after, two.after) == 0u);
}
