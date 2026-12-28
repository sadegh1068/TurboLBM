#include "m6_3_rig.hpp"

namespace {

using namespace turbolbm_m63;

#if M62_HAVE_ENGINE

struct Variant {
    std::string name;
    U3 blocks;
    std::array<bool, 3> periodic;
};

std::vector<Variant> variants() {
    return {{"1 block, open", {1, 1, 1}, {false, false, false}},
            {"2x1x1, open", {2, 1, 1}, {false, false, false}},
            {"2x2x2, open", {2, 2, 2}, {false, false, false}},
            {"2x2x2, x and z periodic", {2, 2, 2}, {true, false, true}},
            {"2x1x1, x periodic", {2, 1, 1}, {true, false, false}},
            {"1 block, y periodic", {1, 1, 1}, {false, true, false}}};
}

#endif

}

TEST_CASE("ownership on blocks: every dual cell is drawn by exactly one block, at cuts, at periodic wraps and at non-periodic outer faces") {
#if M62_HAVE_ENGINE
    const U3 shape{48, 40, 32};
    const Scene sc = random_scene(shape);
    const std::vector<float> field = field_random(shape, 20261124);
    const std::array<std::int32_t, 3> n{48, 40, 32};
    std::size_t one_block_triangles = 0;
    for (const Variant& v : variants()) {
        INFO("partition " << v.name);
        const IsoRun run = run_iso_scene(sc, field, v.blocks, iso_raster(), kIso, true, v.periodic);
        REQUIRE(run.records.size() == static_cast<std::size_t>(v.blocks[0]) * v.blocks[1] * v.blocks[2]);
        REQUIRE(run.blocks.size() == run.records.size());
        const std::vector<HostTri> host = host_mesh(shape, v.periodic, field, sc.kind, kIso);
        const TriCompare c = compare_triangles(host, run.records);
        MESSAGE(v.name << ": host " << c.host << " triangles, device " << c.device << ", missing " << c.missing << ", extra " << c.extra << ", duplicates " << c.duplicates << ", bad vertices " << c.vertex_bad);
        CHECK_MESSAGE(c.missing == 0, c.missing << " triangles of dual cells are drawn by no block");
        CHECK_MESSAGE(c.extra == 0, c.extra << " triangles of dual cells that do not exist (beyond a non-periodic face) or are not in the host mesh");
        CHECK_MESSAGE(c.duplicates == 0, c.duplicates << " triangles are drawn by two blocks");
        CHECK_MESSAGE(c.vertex_bad == 0, c.vertex_bad << " triangles differ in a vertex from the host mesh");
        CHECK(c.device == c.host);
        std::size_t outside = 0, beyond = 0, in_halo_layer = 0, sum = 0;
        for (std::size_t b = 0; b < run.records.size(); ++b) {
            const BlockBox& bb = run.blocks[b];
            const std::array<int, 3> lo{static_cast<int>(bb.offset[0]), static_cast<int>(bb.offset[1]), static_cast<int>(bb.offset[2])};
            const std::array<int, 3> hi{lo[0] + static_cast<int>(bb.owned[0]), lo[1] + static_cast<int>(bb.owned[1]), lo[2] + static_cast<int>(bb.owned[2])};
            const mc::McDualBox box = mc::mc_owned_dual_cells(lo, hi, n, v.periodic);
            sum += run.records[b].size();
            for (const TriRec& t : run.records[b]) {
                const int x = static_cast<int>(t.cell % 48), y = static_cast<int>((t.cell / 48) % 40), z = static_cast<int>(t.cell / (48 * 40));
                const int cc[3] = {x, y, z};
                bool inside = true;
                for (int a = 0; a < 3; ++a) {
                    inside = inside && cc[a] >= box.lo[static_cast<std::size_t>(a)] && cc[a] < box.hi[static_cast<std::size_t>(a)];
                    if (!v.periodic[static_cast<std::size_t>(a)] && cc[a] == n[static_cast<std::size_t>(a)] - 1) ++beyond;
                }
                outside += !inside;
                bool top = false;
                for (int a = 0; a < 3; ++a) top = top || (cc[a] == hi[static_cast<std::size_t>(a)] - 1 && (hi[static_cast<std::size_t>(a)] < n[static_cast<std::size_t>(a)] || v.periodic[static_cast<std::size_t>(a)]) && (v.blocks[static_cast<std::size_t>(a)] > 1));
                in_halo_layer += top;
            }
        }
        MESSAGE(v.name << ": records outside the owned dual cells " << outside << ", lowest corner N-1 on a non-periodic axis " << beyond << ", triangles in the layer that uses the halo " << in_halo_layer);
        CHECK_MESSAGE(outside == 0, outside << " triangles are drawn by a block that does not own the lowest corner");
        CHECK_MESSAGE(beyond == 0, beyond << " triangles have the lowest corner N - 1 on a non-periodic axis");
        CHECK(sum == c.host);
        if (v.blocks[0] * v.blocks[1] * v.blocks[2] == 1) {
            if (v.name == "1 block, open") one_block_triangles = sum;
        } else {
            CHECK_MESSAGE(in_halo_layer >= 100, "only " << in_halo_layer << " triangles lie in the layer of dual cells that uses the halo: the scene cannot see a block that skips it");
        }
        const bool any_open = !(v.periodic[0] && v.periodic[1] && v.periodic[2]);
        std::array<std::uint32_t, 256> hist{};
        const std::vector<HostTri> unrevised = host_mesh(shape, v.periodic, field, sc.kind, kIso, true, &hist, true);
        const TriCompare u = compare_triangles(unrevised, run.records);
        MESSAGE(v.name << ": control, unrevised rule: " << u.host << " triangles in the host mesh, missing in the device " << u.missing);
        if (any_open) CHECK_MESSAGE(u.missing >= 100, "the comparison does not see dual cells beyond a non-periodic face");
        if (v.blocks[0] * v.blocks[1] * v.blocks[2] > 1) {
            std::vector<HostTri> skipped;
            for (const HostTri& h : host) {
                const int cc[3] = {static_cast<int>(h.cell % 48), static_cast<int>((h.cell / 48) % 40), static_cast<int>(h.cell / (48 * 40))};
                bool top = false;
                for (const BlockBox& bb : run.blocks)
                    for (int a = 0; a < 3; ++a) {
                        const int lo = static_cast<int>(bb.offset[static_cast<std::size_t>(a)]), hi = lo + static_cast<int>(bb.owned[static_cast<std::size_t>(a)]);
                        const bool in_box = cc[0] >= static_cast<int>(bb.offset[0]) && cc[0] < static_cast<int>(bb.offset[0] + bb.owned[0]) && cc[1] >= static_cast<int>(bb.offset[1]) &&
                                            cc[1] < static_cast<int>(bb.offset[1] + bb.owned[1]) && cc[2] >= static_cast<int>(bb.offset[2]) && cc[2] < static_cast<int>(bb.offset[2] + bb.owned[2]);
                        if (in_box && cc[a] == hi - 1 && v.blocks[static_cast<std::size_t>(a)] > 1 && (hi < n[static_cast<std::size_t>(a)] || v.periodic[static_cast<std::size_t>(a)])) top = true;
                        (void)lo;
                    }
                if (!top) skipped.push_back(h);
            }
            const TriCompare s = compare_triangles(skipped, run.records);
            CHECK_MESSAGE(s.extra >= 100, "the comparison does not see a block that skips the layer of dual cells that needs the halo (extra " << s.extra << ")");
        }
    }
    CHECK(one_block_triangles > 100000);
#else
    M62_NEED_ENGINE();
#endif
}
