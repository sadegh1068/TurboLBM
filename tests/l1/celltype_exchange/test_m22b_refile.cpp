#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../l0/modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

namespace {

const md::ModuleRegistry& modules() {
    static const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }();
    return reg;
}

struct Case {
    const char* lattice;
    std::array<std::uint32_t, 3> owned;
    std::array<bool, 3> split;
    md::WallMode wall;
    md::LaunchShape shape;
};

md::ModelConfig config_of(const Case& c) {
    md::ModelConfig cfg;
    cfg.modules = {std::string("lattice.") + c.lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = c.wall;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{c.owned, c.split, 1};
    cfg.shape = c.shape;
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.6}, false};
    return cfg;
}

struct Rig {
    sm::BuiltModel built;
    const md::BlockGeometry g;
    const turbolbm::Lattice& lat;
    const md::KernelInfo* info = nullptr;
    std::unique_ptr<be::Queue> queue;
    std::unique_ptr<be::Buffer> pop, ct, ctn;
    std::size_t eb = 1;
    std::uint32_t wall_code = 0, fluid_code = 0;

    explicit Rig(const Case& c)
        : built(sm::build_model(be::test_device(), modules(), config_of(c))), g(built.config.block), lat(turbolbm::lattice(c.lattice)) {
        for (const md::KernelInfo& k : built.source.kernels)
            if (k.name == "refile_f") info = &k;
        REQUIRE(info != nullptr);
        queue = be::test_device().queue();
        eb = md::elem_bytes(built.registry.celltypes.elem());
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        wall_code = kind->code("wall");
        fluid_code = kind->code("fluid");
        const std::uint64_t N = g.cells_padded();
        be::BufferDesc d;
        d.bytes = 4ull * lat.q * N;
        pop = be::test_device().allocate(d);
        d.bytes = eb * N;
        ct = be::test_device().allocate(d);
        ctn = be::test_device().allocate(d);
    }

    std::vector<std::uint8_t> words(const std::vector<std::uint8_t>& wall) const {
        std::vector<std::uint8_t> raw(wall.size() * eb);
        for (std::size_t n = 0; n < wall.size(); ++n) {
            const std::uint32_t w = wall[n] != 0 ? wall_code : fluid_code;
            std::memcpy(&raw[n * eb], &w, eb);
        }
        return raw;
    }

    std::vector<std::uint32_t> run(const std::vector<std::uint32_t>& start, const std::vector<std::uint8_t>& before, const std::vector<std::uint8_t>& after, std::uint32_t parity, std::uint32_t owned_only) {
        const std::vector<std::uint8_t> b = words(before), a = words(after);
        queue->write(*pop, 0, start.size() * 4, start.data()).wait();
        queue->write(*ct, 0, b.size(), b.data()).wait();
        queue->write(*ctn, 0, a.size(), a.data()).wait();
        be::Kernel& k = built.program->kernel("refile_f");
        k.set("pop_f", *pop);
        k.set("fld_celltype", *ct);
        k.set("celltype_next", *ctn);
        k.set("parity_f", parity);
        if (info->args.size() > 4) k.set("owned_only", owned_only);
        queue->launch(k, md::launch_for(*info, 64)).wait();
        std::vector<std::uint32_t> out(start.size());
        queue->read(*pop, 0, out.size() * 4, out.data()).wait();
        return out;
    }
};

std::vector<std::uint32_t> pattern(std::size_t n) {
    std::vector<std::uint32_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::bit_cast<std::uint32_t>(static_cast<float>(i + 1));
    return v;
}

std::size_t differing(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}

bool is_ghost(const md::BlockGeometry& g, const std::array<std::uint32_t, 3>& xyz) {
    const auto pad = g.pad();
    for (int a = 0; a < 3; ++a)
        if (g.split[static_cast<std::size_t>(a)] && (xyz[static_cast<std::size_t>(a)] < pad[static_cast<std::size_t>(a)] || xyz[static_cast<std::size_t>(a)] >= pad[static_cast<std::size_t>(a)] + g.owned[static_cast<std::size_t>(a)])) return true;
    return false;
}

struct Counts {
    std::size_t copies = 0, ghost_plus = 0, outside_minus = 0;
};

std::vector<std::uint32_t> expected_slots(const md::BlockGeometry& g, const turbolbm::Lattice& lat, md::WallMode wall, const std::vector<std::uint32_t>& start, const std::vector<std::uint8_t>& before,
                                          const std::vector<std::uint8_t>& after, unsigned parity_arg, bool owned_only, Counts* counts = nullptr) {
    std::vector<std::uint32_t> expected = start;
    if (wall != md::WallMode::one_step) return expected;
    const unsigned p = 1u - parity_arg;
    const auto padded = g.padded();
    for (std::uint64_t n = 0; n < g.cells_padded(); ++n) {
        const std::array<std::uint32_t, 3> xyz = g.coords(n);
        const bool ghost = is_ghost(g, xyz);
        for (int k = 1; k < lat.q; k += 2) {
            std::array<std::uint32_t, 3> u{};
            bool inside = true;
            for (std::size_t a = 0; a < 3; ++a) {
                const std::int64_t c = lat.c[static_cast<std::size_t>(k)][a];
                std::int64_t v = static_cast<std::int64_t>(xyz[a]) - c;
                if (g.split[a]) {
                    if (v < 0 || v >= static_cast<std::int64_t>(padded[a])) inside = false;
                } else {
                    v = (v + padded[a]) % padded[a];
                }
                u[a] = static_cast<std::uint32_t>(v < 0 ? 0 : v);
            }
            const bool w0 = before[n] != 0, w1 = after[n] != 0;
            if (!inside) {
                if (counts != nullptr && w0 != w1) ++counts->outside_minus;
                continue;
            }
            if (owned_only && ghost) continue;
            const std::uint64_t um = g.index(u[0], u[1], u[2]);
            const bool v0 = before[um] != 0, v1 = after[um] != 0;
            md::SlotCopy cp{};
            if (w0 != w1 && !v0 && !v1) {
                cp = md::refile_addresses(g, n, k, p, w1 ? md::RefileChange::plus_end_to_wall : md::RefileChange::plus_end_from_wall);
            } else if (v0 != v1 && !w0 && !w1) {
                cp = md::refile_addresses(g, n, k, p, v1 ? md::RefileChange::minus_end_to_wall : md::RefileChange::minus_end_from_wall);
            } else {
                continue;
            }
            expected[cp.dst] = start[cp.src];
            if (counts != nullptr) {
                ++counts->copies;
                if (ghost) ++counts->ghost_plus;
            }
        }
    }
    return expected;
}

std::vector<std::uint8_t> random_kinds(std::size_t n, std::uint32_t seed, unsigned percent) {
    std::mt19937 gen(seed);
    std::vector<std::uint8_t> v(n);
    for (auto& x : v) x = (gen() % 100u) < percent ? 1 : 0;
    return v;
}

}

TEST_CASE("refile on ghost plus ends") {
    SUBCASE("hand-derived scenario: D2Q9 block 8x6 split x, h = 1, one_step") {
        const Case c{"d2q9", {8, 6, 1}, {true, false, false}, md::WallMode::one_step, md::LaunchShape::linear};
        Rig rig(c);
        const md::BlockGeometry& g = rig.g;
        REQUIRE(g.cells_padded() == 60);
        const std::uint64_t N = g.cells_padded();
        const auto idx = [&](std::uint32_t x, std::uint32_t y) { return g.index(x, y, 0); };
        std::vector<std::uint8_t> before(N, 0), after(N, 0);
        after[idx(0, 2)] = 1;
        after[idx(1, 4)] = 1;
        after[idx(8, 3)] = 1;
        const std::vector<std::uint32_t> start = pattern(9 * N);

        struct Item { std::uint64_t m; int k; md::RefileChange change; bool ghost_plus; };
        const md::RefileChange pw = md::RefileChange::plus_end_to_wall, mw = md::RefileChange::minus_end_to_wall;
        const std::vector<Item> items = {
            {idx(0, 2), 3, pw, true},
            {idx(1, 2), 1, mw, false}, {idx(1, 3), 5, mw, false}, {idx(1, 1), 7, mw, false}, {idx(0, 3), 3, mw, true},
            {idx(1, 4), 1, pw, false}, {idx(1, 4), 5, pw, false}, {idx(1, 4), 7, pw, false}, {idx(1, 4), 3, pw, false},
            {idx(2, 4), 1, mw, false}, {idx(1, 5), 3, mw, false}, {idx(2, 5), 5, mw, false}, {idx(2, 3), 7, mw, false},
            {idx(9, 3), 1, mw, true}, {idx(9, 4), 5, mw, true}, {idx(9, 2), 7, mw, true}, {idx(8, 4), 3, mw, false},
            {idx(8, 3), 1, pw, false}, {idx(8, 3), 3, pw, false}, {idx(8, 3), 5, pw, false}, {idx(8, 3), 7, pw, false},
        };
        for (const std::uint32_t parity : {0u, 1u})
            for (const std::uint32_t owned_only : {0u, 1u}) {
                INFO("parity argument " << parity << ", owned_only " << owned_only);
                std::vector<std::uint32_t> expected = start;
                std::size_t ghost_items = 0;
                for (const Item& it : items) {
                    if (owned_only != 0 && it.ghost_plus) continue;
                    ghost_items += it.ghost_plus ? 1u : 0u;
                    const md::SlotCopy cp = md::refile_addresses(g, it.m, it.k, 1u - parity, it.change);
                    expected[cp.dst] = start[cp.src];
                }
                CHECK(ghost_items == (owned_only != 0 ? 0u : 5u));
                CHECK(differing(expected, start) > 0);
                const std::vector<std::uint32_t> got = rig.run(start, before, after, parity, owned_only);
                CHECK(differing(got, expected) == 0);
                CHECK(differing(expected_slots(g, rig.lat, c.wall, start, before, after, parity, owned_only != 0), expected) == 0);
            }
        const md::SlotCopy ghost_copy = md::refile_addresses(g, idx(0, 2), 3, 1u, pw);
        const std::vector<std::uint32_t> all = rig.run(start, before, after, 0, 0);
        const std::vector<std::uint32_t> own = rig.run(start, before, after, 0, 1);
        CHECK(all[ghost_copy.dst] == start[ghost_copy.src]);
        CHECK(all[ghost_copy.dst] != start[ghost_copy.dst]);
        CHECK(own[ghost_copy.dst] == start[ghost_copy.dst]);
        for (const auto& [m, k] : {std::pair{idx(9, 3), 1}, std::pair{idx(9, 4), 5}, std::pair{idx(9, 2), 7}}) {
            const md::SlotCopy hc = md::refile_addresses(g, m, k, 1u, mw);
            CHECK(all[hc.dst] == start[hc.src]);
            CHECK(all[hc.dst] != start[hc.dst]);
            CHECK(own[hc.dst] == start[hc.dst]);
        }
    }

    SUBCASE("random cell types, every odd direction, both parities, owned_only 0 and 1") {
        const Case cases[] = {
            {"d2q9", {8, 6, 1}, {true, false, false}, md::WallMode::one_step, md::LaunchShape::linear},
            {"d2q9", {8, 6, 1}, {true, false, false}, md::WallMode::one_step, md::LaunchShape::grid3d},
            {"d2q9", {7, 5, 1}, {true, true, false}, md::WallMode::one_step, md::LaunchShape::linear},
            {"d3q19", {6, 5, 4}, {false, true, true}, md::WallMode::one_step, md::LaunchShape::linear},
            {"d3q19", {5, 4, 3}, {true, true, true}, md::WallMode::one_step, md::LaunchShape::grid3d},
        };
        std::uint32_t seed = 11;
        for (const Case& c : cases) {
            INFO("lattice " << std::string(c.lattice) << ", owned " << c.owned[0] << "x" << c.owned[1] << "x" << c.owned[2] << ", split " << c.split[0] << c.split[1] << c.split[2] << ", grid3d " << (c.shape == md::LaunchShape::grid3d));
            Rig rig(c);
            const md::BlockGeometry& g = rig.g;
            const std::uint64_t N = g.cells_padded();
            const std::vector<std::uint32_t> start = pattern(static_cast<std::size_t>(rig.lat.q) * N);
            const std::vector<std::uint8_t> before = random_kinds(N, seed++, 25);
            std::vector<std::uint8_t> after = before;
            {
                std::mt19937 flip(seed++);
                for (auto& x : after)
                    if (flip() % 100u < 20u) x = static_cast<std::uint8_t>(1 - x);
                std::size_t ghost_count = 0;
                for (std::uint64_t n = 0; n < N; ++n)
                    if (is_ghost(g, g.coords(n)) && ghost_count++ % 3 == 0) after[n] = static_cast<std::uint8_t>(1 - after[n]);
            }
            Counts counts;
            for (const std::uint32_t parity : {0u, 1u})
                for (const std::uint32_t owned_only : {0u, 1u}) {
                    INFO("parity argument " << parity << ", owned_only " << owned_only);
                    Counts cc;
                    const std::vector<std::uint32_t> expected = expected_slots(g, rig.lat, c.wall, start, before, after, parity, owned_only != 0, &cc);
                    if (owned_only == 0 && parity == 0) counts = cc;
                    const std::vector<std::uint32_t> got = rig.run(start, before, after, parity, owned_only);
                    CHECK(differing(got, expected) == 0);
                    CHECK(differing(got, start) > 0);
                }
            CHECK(counts.copies > 10);
            CHECK(counts.ghost_plus > 0);
            CHECK(counts.outside_minus > 0);
            const std::vector<std::uint32_t> e0 = expected_slots(g, rig.lat, c.wall, start, before, after, 0, false);
            const std::vector<std::uint32_t> e1 = expected_slots(g, rig.lat, c.wall, start, before, after, 0, true);
            CHECK(differing(e0, e1) > 0);
        }
    }

    SUBCASE("implicit mode: re-filing is no operation on a block either") {
        const Case c{"d2q9", {8, 6, 1}, {true, false, false}, md::WallMode::implicit, md::LaunchShape::linear};
        Rig rig(c);
        const std::uint64_t N = rig.g.cells_padded();
        const std::vector<std::uint32_t> start = pattern(9 * N);
        const std::vector<std::uint8_t> before = random_kinds(N, 5, 25);
        std::vector<std::uint8_t> after = before;
        for (std::size_t n = 0; n < after.size(); n += 3) after[n] = static_cast<std::uint8_t>(1 - after[n]);
        for (const std::uint32_t owned_only : {0u, 1u}) CHECK(differing(rig.run(start, before, after, 1, owned_only), start) == 0);
    }
}
