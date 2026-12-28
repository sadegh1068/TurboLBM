#include "m6_1a_rig.hpp"

#include <cstring>
#include <vector>

#include "free_surface_init/fs_setup_rig.hpp"

using namespace turbolbm_m6_1a;
using namespace turbolbm_m6_1a_l1;

namespace {

namespace m54 = turbolbm_m54;
using turbolbm::test::m54::FsKind;

constexpr m54::Dims kDims{24, 24, 24};

m54::Case drop_case() {
    m54::Case c;
    c.dims = kDims;
    const std::size_t N = turbolbm::test::m54::cells_of(kDims);
    c.kind = turbolbm::test::m54::closed_box_kind(kDims);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 1; z + 1 < kDims[2]; ++z)
        for (std::uint32_t y = 1; y + 1 < kDims[1]; ++y)
            for (std::uint32_t x = 1; x + 1 < kDims[0]; ++x) {
                const double r = std::sqrt((x - 12.0) * (x - 12.0) + (y - 12.0) * (y - 12.0) + (z - 15.0) * (z - 15.0));
                const double v = std::fmin(std::fmax(0.5 - (r - 6.0), 0.0), 1.0);
                c.phi_in[turbolbm::test::m54::index_of(kDims, x, y, z)] = static_cast<float>(v);
            }
    return c;
}

struct Snapshot {
    std::vector<std::byte> f, fill, mass, excess, celltype;
};

Snapshot run(const m54::Case& c, bool with_frames, std::uint64_t steps, std::uint64_t flip_after, std::vector<std::uint64_t>* frame_times = nullptr) {
    md::ModelConfig cfg = m54::fs_config(kDims);
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, -2.0e-5}, false};
    m54::Single s(cfg);
    s.load(c);
    if (with_frames) {
        sm::Consumer cons;
        cons.name = "frame";
        cons.fields = {"u", "rho"};
        cons.start = 1;
        cons.every = 1;
        REQUIRE_MESSAGE(set_bring_up(cons, [frame_times](std::uint64_t t) {
                            if (frame_times != nullptr) frame_times->push_back(t);
                        }),
                        kNoBringUp);
        s.drv.add_consumer(cons);
    }
    s.drv.setup();
    if (flip_after > 0) {
        s.drv.run(flip_after);
        std::vector<std::byte> f = s.drv.read_field("f");
        std::size_t at = 0;
        float best = 0.0f;
        for (std::size_t i = 0; i + 4 <= f.size(); i += 4) {
            float v = 0.0f;
            std::memcpy(&v, &f[i], 4);
            if (std::fabs(v) > best) {
                best = std::fabs(v);
                at = i;
            }
        }
        REQUIRE(best > 0.0f);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f[at], 4);
        bits ^= 1u;
        std::memcpy(&f[at], &bits, 4);
        s.drv.write_field("f", f);
        if (steps > flip_after) s.drv.run(steps - flip_after);
    } else {
        s.drv.run(steps);
    }
    (void)s.drv.finish();
    return {s.drv.read_field("f"), s.drv.read_field("fill_level"), s.drv.read_field("mass"), s.drv.read_field("excess_mass"), s.drv.read_field("celltype")};
}

}

TEST_CASE("no side effect: a bring_up consumer every step for 10 steps leaves populations, fill level, mass, excess mass and cell types bit-identical (free-surface drop 24^3)") {
    const m54::Case c = drop_case();
    const Snapshot ref = run(c, false, 10, 0);

    const Snapshot start = run(c, false, 0, 0);
    CHECK(differing(ref.f, start.f) > 0);
    CHECK(differing(ref.fill, start.fill) > 0);
    const Snapshot ref5 = run(c, false, 5, 0);
    const Snapshot flipped = run(c, false, 5, 5);
    const std::size_t d = differing(ref5.f, flipped.f);
    CHECK_MESSAGE((d >= 1 && d <= 4), "a one-ULP change of one slot (at most 4 bytes) must show as 1 to 4 differing bytes, got " << d);
    CHECK(differing(ref5.fill, flipped.fill) == 0);

    std::vector<std::uint64_t> times;
    const Snapshot got = run(c, true, 10, 0, &times);
    CHECK(times == std::vector<std::uint64_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    CHECK(differing(ref.f, got.f) == 0);
    CHECK(differing(ref.fill, got.fill) == 0);
    CHECK(differing(ref.mass, got.mass) == 0);
    CHECK(differing(ref.excess, got.excess) == 0);
    CHECK(differing(ref.celltype, got.celltype) == 0);
}
