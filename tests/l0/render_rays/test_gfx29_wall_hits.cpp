#include <algorithm>

#include "m6_4a_iface.hpp"

namespace {

using namespace m64a;

constexpr int kN = 24;
[[maybe_unused]] constexpr int kTrials = 40, kRaysPerTrial = 100;

struct Truth {
    bool hit = false;
    double t = 0;
    std::array<int, 3> cell{};
    std::vector<std::pair<double, std::array<int, 3>>> crossings;
    bool near_tie = false;
    bool start_in_wall = false;
};

using Walls = std::vector<std::uint8_t>;
inline std::size_t gi(int x, int y, int z) { return static_cast<std::size_t>(x) + kN * (static_cast<std::size_t>(y) + kN * static_cast<std::size_t>(z)); }

[[maybe_unused]] Truth truth_of(const Walls& w, const std::array<float, 3>& of, const std::array<float, 3>& df) {
    Truth tr;
    double o[3], d[3];
    for (std::size_t a = 0; a < 3; ++a) { o[a] = of[a]; d[a] = df[a]; }
    std::vector<double> ts = {0.0};
    for (int a = 0; a < 3; ++a)
        for (int b = -1; b <= kN; ++b) {
            const double t = ((b + 0.5) - o[a]) / d[a];
            if (t > 0.0 && t < 200.0) ts.push_back(t);
        }
    std::sort(ts.begin(), ts.end());
    std::array<int, 3> prev{-1, -1, -1};
    bool have_prev = false;
    for (std::size_t i = 0; i + 1 < ts.size(); ++i) {
        std::array<int, 3> c{};
        const double tm = 0.5 * (ts[i] + ts[i + 1]);
        bool in = true;
        for (std::size_t a = 0; a < 3; ++a) {
            c[a] = static_cast<int>(std::floor(o[a] + d[a] * tm + 0.5));
            in = in && c[a] >= 0 && c[a] < kN;
        }
        if (!in) {
            if (have_prev) break;
            continue;
        }
        if (i > 0 && ts[i] - ts[i - 1] < 1e-3 && have_prev) tr.near_tie = true;
        const bool wall = w[gi(c[0], c[1], c[2])] != 0;
        if (!have_prev) tr.start_in_wall = wall;
        if (have_prev && wall && !(w[gi(prev[0], prev[1], prev[2])] != 0)) {
            if (!tr.hit) { tr.hit = true; tr.t = ts[i]; tr.cell = c; }
            tr.crossings.push_back({ts[i], c});
        }
        prev = c;
        have_prev = true;
    }
    return tr;
}

struct Slab {
    bool ok;
    double t0, t1;
};
[[maybe_unused]] Slab slab(const std::array<float, 3>& of, const std::array<float, 3>& df, const double L[3], const double U[3]) {
    double t0 = 0.0, t1 = 1e30;
    for (std::size_t a = 0; a < 3; ++a) {
        const double o = of[a], d = df[a];
        const double ta = (L[a] - o) / d, tb = (U[a] - o) / d;
        t0 = std::max(t0, std::min(ta, tb));
        t1 = std::min(t1, std::max(ta, tb));
    }
    return {t0 <= t1, t0, t1};
}

#if M64A_HAVE_HITS

namespace rt = turbolbm::render::ray;

void region_rule(const Blk& b, bool walls, double lo[3], double hi[3]) {
    for (std::size_t a = 0; a < 3; ++a) {
        lo[a] = b.lo[a];
        hi[a] = std::min(b.hi[a], kN - 1);
        if (walls) {
            hi[a] = b.hi[a];
            if (b.lo[a] == 0) lo[a] = -0.5;
            if (b.hi[a] == kN) hi[a] = kN - 0.5;
        }
    }
}

struct BlockMap {
    std::vector<unsigned char> flag;
    rt::WallMap map;
};
BlockMap make_map(const Walls& w, const Blk& b) {
    BlockMap bm;
    int lo[3], n[3];
    for (std::size_t a = 0; a < 3; ++a) {
        lo[a] = std::max(0, b.lo[a] - 2);
        n[a] = std::min(kN, b.hi[a] + 2) - lo[a];
    }
    bm.flag.assign(static_cast<std::size_t>(n[0]) * n[1] * n[2], 0);
    for (int z = 0; z < n[2]; ++z)
        for (int y = 0; y < n[1]; ++y)
            for (int x = 0; x < n[0]; ++x) bm.flag[static_cast<std::size_t>(x) + n[0] * (static_cast<std::size_t>(y) + n[1] * static_cast<std::size_t>(z))] = w[gi(lo[0] + x, lo[1] + y, lo[2] + z)] ? 1 : 0;
    bm.map.flag = bm.flag.data();
    for (int a = 0; a < 3; ++a) { bm.map.lo[a] = lo[a]; bm.map.n[a] = n[a]; }
    return bm;
}

struct Rep {
    bool hit = false;
    float t = 0;
    std::array<int, 3> cell{};
    int axis = -1;
};
bool same(const Rep& a, const Rep& b) {
    if (a.hit != b.hit) return false;
    if (!a.hit) return true;
    return std::memcmp(&a.t, &b.t, 4) == 0 && a.cell == b.cell && a.axis == b.axis;
}

Rep block_hit(const BlockMap& bm, const Blk& b, const std::array<float, 3>& o, const std::array<float, 3>& d) {
    const int own_lo[3] = {b.lo[0], b.lo[1], b.lo[2]}, own_hi[3] = {b.hi[0], b.hi[1], b.hi[2]}, n[3] = {kN, kN, kN}, per[3] = {0, 0, 0};
    float lo[3], hi[3];
    rt::ray_region(own_lo, own_hi, n, per, 1, lo, hi);
    rt::WallHit h{};
    Rep r;
    r.hit = rt::wall_hit(&bm.map, o.data(), d.data(), lo, hi, &h) != 0;
    if (r.hit) {
        r.t = h.t;
        r.cell = {h.cell[0], h.cell[1], h.cell[2]};
        r.axis = h.axis;
    }
    return r;
}

#endif

}

TEST_CASE("wall hits: on 4000 rays and random walls the composite nearest hit of 3 partitions equals the 1-block hit; control: owned cells only with the segment start as a hit differs") {
#if M64A_HAVE_HITS
    const std::vector<std::pair<std::string, std::vector<Blk>>> parts = {
        {"2x1x1", make_blocks({std::vector<int>{12}, std::vector<int>{}, std::vector<int>{}}, kN)},
        {"2x2x2", make_blocks({std::vector<int>{12}, std::vector<int>{12}, std::vector<int>{12}}, kN)},
        {"1x3x1", make_blocks({std::vector<int>{}, std::vector<int>{7, 16}, std::vector<int>{}}, kN)}};
    const std::vector<Blk> whole = make_blocks({std::vector<int>{}, std::vector<int>{}, std::vector<int>{}}, kN);
    REQUIRE(whole.size() == 1);

    std::size_t region_bad = 0;
    for (const auto& p : parts)
        for (const Blk& b : p.second)
            for (const int walls : {0, 1}) {
                const int own_lo[3] = {b.lo[0], b.lo[1], b.lo[2]}, own_hi[3] = {b.hi[0], b.hi[1], b.hi[2]}, n[3] = {kN, kN, kN}, per[3] = {0, 0, 0};
                float lo[3], hi[3];
                rt::ray_region(own_lo, own_hi, n, per, walls, lo, hi);
                double wl[3], wh[3];
                region_rule(b, walls != 0, wl, wh);
                for (int a = 0; a < 3; ++a) region_bad += (lo[a] != static_cast<float>(wl[a]) || hi[a] != static_cast<float>(wh[a]));
            }
    CHECK_MESSAGE(region_bad == 0, region_bad << " region bounds differ from the rule of the chapter (union of the owned dual cells; wall hits reach the domain face at a non-periodic outer face)");

    Rng rng(707);
    std::size_t rays = 0, discarded = 0, in_wall = 0, with_hit = 0, truth_bad = 0, reach = 0;
    std::array<std::size_t, 3> composite_bad{}, control_bad{};
    for (int trial = 0; trial < kTrials; ++trial) {
        Walls w(static_cast<std::size_t>(kN) * kN * kN);
        for (auto& c : w) c = rng.uniform() < 0.12 ? 1 : 0;
        std::vector<std::vector<BlockMap>> maps;
        for (const auto& p : parts) {
            maps.emplace_back();
            for (const Blk& b : p.second) maps.back().push_back(make_map(w, b));
        }
        const BlockMap whole_map = make_map(w, whole[0]);
        for (int k = 0; k < kRaysPerTrial; ++k) {
            std::array<float, 3> o{};
            for (std::size_t a = 0; a < 3; ++a) o[a] = static_cast<float>(rng.uniform(-0.45, kN - 0.55));
            const std::array<float, 3> d = unit_f(rng.normal(), rng.normal(), rng.normal());
            const Truth tr = truth_of(w, o, d);
            if (tr.near_tie) { ++discarded; continue; }
            ++rays;
            in_wall += tr.start_in_wall;
            with_hit += tr.hit;
            const Rep one = block_hit(whole_map, whole[0], o, d);
            const bool ok = one.hit == tr.hit && (!tr.hit || (one.cell == tr.cell && std::fabs(static_cast<double>(one.t) - tr.t) < 1e-3));
            truth_bad += !ok;
            for (std::size_t pi = 0; pi < parts.size(); ++pi) {
                Rep best;
                for (std::size_t bi = 0; bi < parts[pi].second.size(); ++bi) {
                    const Blk& b = parts[pi].second[bi];
                    const Rep r = block_hit(maps[pi][bi], b, o, d);
                    if (r.hit && (!best.hit || r.t < best.t)) {
                        best = r;
                        for (std::size_t a = 0; a < 3; ++a) {
                            const int outside = std::max({b.lo[a] - r.cell[a], r.cell[a] - (b.hi[a] - 1), 0});
                            reach = std::max(reach, static_cast<std::size_t>(outside));
                        }
                    }
                }
                composite_bad[pi] += !same(best, one);
                double ctrl = 1e30;
                for (const Blk& b : parts[pi].second) {
                    double L[3], U[3];
                    region_rule(b, true, L, U);
                    const Slab s = slab(o, d, L, U);
                    if (!s.ok) continue;
                    auto owned = [&](const std::array<int, 3>& c) {
                        for (std::size_t a = 0; a < 3; ++a)
                            if (c[a] < b.lo[a] || c[a] >= b.hi[a]) return false;
                        return true;
                    };
                    std::array<int, 3> c0{};
                    bool in = true;
                    for (std::size_t a = 0; a < 3; ++a) {
                        c0[a] = static_cast<int>(std::floor(static_cast<double>(o[a]) + s.t0 * d[a] + 0.5));
                        in = in && c0[a] >= 0 && c0[a] < kN;
                    }
                    if (s.t0 > 0.0 && in && owned(c0) && w[gi(c0[0], c0[1], c0[2])]) ctrl = std::min(ctrl, s.t0);
                    for (const auto& cr : tr.crossings)
                        if (cr.first >= s.t0 && cr.first <= s.t1 && owned(cr.second)) {
                            ctrl = std::min(ctrl, cr.first);
                            break;
                        }
                }
                const bool ctrl_ok = tr.hit ? std::fabs(ctrl - tr.t) < 1e-9 : ctrl > 1e29;
                control_bad[pi] += !ctrl_ok;
            }
        }
    }
    MESSAGE("GFX-29: " << rays << " rays used, " << discarded << " discarded (a pass within 1e-3 of a cell edge), " << in_wall << " start inside a wall cell, " << with_hit << " have a wall hit; composite differs from the 1-block hit: 2x1x1 "
                      << composite_bad[0] << ", 2x2x2 " << composite_bad[1] << ", 1x3x1 " << composite_bad[2] << "; 1-block hit differs from the float64 crossing on " << truth_bad
                      << " rays; farthest reported wall cell outside the owned cells: " << reach << "; control differs: " << control_bad[0] << ", " << control_bad[1] << ", " << control_bad[2]);
    CHECK(rays + discarded == static_cast<std::size_t>(kTrials * kRaysPerTrial));
    CHECK(discarded * 10 <= static_cast<std::size_t>(kTrials * kRaysPerTrial));
    CHECK(in_wall >= 300);
    CHECK(with_hit >= 2000);
    CHECK_MESSAGE(truth_bad == 0, "the 1-block wall hit differs from the float64 first crossing from a non-wall cell into a wall cell on " << truth_bad << " rays");
    const char* names[3] = {"2x1x1", "2x2x2", "1x3x1"};
    for (std::size_t pi = 0; pi < 3; ++pi) {
        CHECK_MESSAGE(composite_bad[pi] == 0, names[pi] << ": the composite nearest hit differs from the 1-block hit on " << composite_bad[pi] << " rays");
        CHECK_MESSAGE(control_bad[pi] >= 20, names[pi] << ": the control (owned cells only, segment start as a hit) differs on only " << control_bad[pi] << " rays: the test cannot see the entry rule");
    }
    CHECK_MESSAGE(reach <= 1, "a reported wall cell lies " << reach << " cells outside the owned cells (the rule needs at most 1, the halo has width 2)");

    {
        std::size_t bad = 0;
        for (const Blk& b : parts[0].second)
            for (const int walls : {0, 1}) {
                const int own_lo[3] = {b.lo[0], b.lo[1], b.lo[2]}, own_hi[3] = {b.hi[0], b.hi[1], b.hi[2]}, n[3] = {kN, kN, kN}, per[3] = {1, 0, 0};
                float lo[3], hi[3];
                rt::ray_region(own_lo, own_hi, n, per, walls, lo, hi);
                if (walls == 1)
                    bad += lo[0] != (b.lo[0] == 0 ? -0.5f : static_cast<float>(b.lo[0])) || hi[0] != (b.hi[0] == kN ? kN - 0.5f : static_cast<float>(b.hi[0]));
                else
                    bad += lo[0] != static_cast<float>(b.lo[0]) || hi[0] != static_cast<float>(b.hi[0]);
            }
        CHECK_MESSAGE(bad == 0, bad << " periodic-axis region bounds differ from the rule of C-45 and");
    }

    {
        Walls w(static_cast<std::size_t>(kN) * kN * kN, 0);
        for (int z = 0; z < kN; ++z)
            for (int y = 0; y < kN; ++y) w[gi(12, y, z)] = 1;
        const BlockMap bm = make_map(w, whole[0]);
        auto from = [&](float x) { return block_hit(bm, whole[0], std::array<float, 3>{x, 10.3f, 10.4f}, std::array<float, 3>{1.0f, 0.0f, 0.0f}); };
        const Rep beyond = from(9.0f + 2.4f);
        CHECK_MESSAGE((beyond.hit && beyond.cell[0] == 12 && std::fabs(beyond.t - 0.1f) < 1e-4f), "a wall face just beyond the near distance gives no hit");
        const Rep nearer = from(9.0f + 2.6f);
        CHECK_MESSAGE(!nearer.hit, "a wall nearer than the near distance gave a hit at t = " << nearer.t);
        const Rep camera = from(9.0f);
        CHECK_MESSAGE((camera.hit && std::fabs(camera.t - 2.5f) < 1e-4f), "control: the ray from the camera does not see the wall slab, so the check cannot tell the starts apart");
    }

    {
        Walls w(static_cast<std::size_t>(kN) * kN * kN, 0);
        for (int z = 0; z < kN; ++z)
            for (int y = 0; y < kN; ++y)
                for (int x = 0; x < kN; ++x) {
                    const bool layer = x == 0 || y == 0 || z == 0 || x == kN - 1 || y == kN - 1 || z == kN - 1;
                    const bool body = x >= 8 && x <= 10 && y >= 9 && y <= 12 && z >= 10 && z <= 13;
                    w[gi(x, y, z)] = (layer || body) ? 1 : 0;
                }
        std::vector<std::vector<BlockMap>> maps;
        for (const auto& p : parts) {
            maps.emplace_back();
            for (const Blk& b : p.second) maps.back().push_back(make_map(w, b));
        }
        const BlockMap whole_map = make_map(w, whole[0]);
        Rng r2(4404);
        std::size_t used = 0, hits = 0, truth_wrong = 0, comp_wrong = 0, body_hits = 0;
        for (int k = 0; k < 400; ++k) {
            std::array<float, 3> o{};
            const int axis = r2.below(3), side = r2.below(2);
            for (std::size_t a = 0; a < 3; ++a) o[a] = static_cast<float>(r2.uniform(-6.0, kN + 5.0));
            o[static_cast<std::size_t>(axis)] = static_cast<float>(side == 0 ? -r2.uniform(1.0, 9.0) : kN - 1 + r2.uniform(1.0, 9.0));
            const double tx = r2.uniform(3.0, kN - 4.0), ty = r2.uniform(3.0, kN - 4.0), tz = r2.uniform(3.0, kN - 4.0);
            const std::array<float, 3> d = unit_f(tx - o[0], ty - o[1], tz - o[2]);
            const Truth tr = truth_of(w, o, d);
            if (tr.near_tie) continue;
            ++used;
            const Rep one = block_hit(whole_map, whole[0], o, d);
            hits += one.hit;
            body_hits += one.hit && one.cell[0] >= 8 && one.cell[0] <= 10 && one.cell[1] >= 9 && one.cell[1] <= 12 && one.cell[2] >= 10 && one.cell[2] <= 13;
            truth_wrong += !(one.hit == tr.hit && (!tr.hit || (one.cell == tr.cell && std::fabs(static_cast<double>(one.t) - tr.t) < 1e-3)));
            for (std::size_t pi = 0; pi < parts.size(); ++pi) {
                Rep best;
                for (std::size_t bi = 0; bi < parts[pi].second.size(); ++bi) {
                    const Rep r = block_hit(maps[pi][bi], parts[pi].second[bi], o, d);
                    if (r.hit && (!best.hit || r.t < best.t)) best = r;
                }
                comp_wrong += !same(best, one);
            }
        }
        MESSAGE("" << used << " rays from outside the walled lattice, " << hits << " have a hit, " << body_hits << " on the body; differ from the float64 first crossing (no hit in the layer entered): " << truth_wrong << "; composite differs: " << comp_wrong);
        CHECK(used >= 350);
        CHECK_MESSAGE(hits == used, "a ray aimed into the lattice has no hit: the far layer must be seen");
        CHECK(body_hits >= 20);
        CHECK_MESSAGE(truth_wrong == 0, truth_wrong << " rays from outside differ from the float64 first crossing from a non-wall cell into a wall cell (the entry layer gives no hit)");
        CHECK_MESSAGE(comp_wrong == 0, comp_wrong << " rays from outside: the composite of the 3 partitions differs from the 1-block hit");
    }

    {
        Walls w(static_cast<std::size_t>(kN) * kN * kN, 0);
        for (int z = 0; z < kN; ++z)
            for (int y = 0; y < kN; ++y) w[gi(0, y, z)] = 1;
        std::vector<unsigned char> flag(static_cast<std::size_t>(kN + 2) * kN * kN, 0);
        for (int z = 0; z < kN; ++z)
            for (int y = 0; y < kN; ++y)
                for (int x = 0; x < kN + 2; ++x) flag[static_cast<std::size_t>(x) + (kN + 2) * (static_cast<std::size_t>(y) + kN * static_cast<std::size_t>(z))] = w[gi(x % kN, y, z)];
        rt::WallMap map{};
        map.flag = flag.data();
        const int mlo[3] = {0, 0, 0}, mn[3] = {kN + 2, kN, kN};
        for (int a = 0; a < 3; ++a) { map.lo[a] = mlo[a]; map.n[a] = mn[a]; }
        const int own_lo[3] = {0, 0, 0}, own_hi[3] = {kN, kN, kN}, n[3] = {kN, kN, kN}, per[3] = {1, 0, 0};
        float lo[3], hi[3];
        rt::ray_region(own_lo, own_hi, n, per, 1, lo, hi);
        float hi_old[3] = {hi[0], hi[1], hi[2]};
        hi_old[0] = static_cast<float>(kN);
        Rng r3(4505);
        std::size_t rays_used = 0, hits_new = 0, hits_old = 0;
        for (int k = 0; k < 300; ++k) {
            const std::array<float, 3> o = {static_cast<float>(r3.uniform(kN - 3.0, kN - 0.6)), static_cast<float>(r3.uniform(2.0, kN - 3.0)), static_cast<float>(r3.uniform(2.0, kN - 3.0))};
            const std::array<float, 3> d = unit_f(1.0, 0.2 * r3.normal(), 0.2 * r3.normal());
            ++rays_used;
            rt::WallHit h{};
            hits_new += rt::wall_hit(&map, o.data(), d.data(), lo, hi, &h) != 0;
            hits_old += rt::wall_hit(&map, o.data(), d.data(), lo, hi_old, &h) != 0;
        }
        MESSAGE("" << rays_used << " rays leave through the periodic face x = N - 1/2; hits with the region of C-45: " << hits_new << "; control (region reaching x = N): " << hits_old);
        CHECK_MESSAGE(hits_new == 0, hits_new << " rays that leave the lattice through a periodic face hit the wall on the other side of the wrap");
        CHECK_MESSAGE(hits_old >= 100, "the control (region half a cell beyond the face) gives only " << hits_old << " hits: the check cannot see a wrap");
    }
#else
    M64A_NEED(M64A_HAVE_HITS, "src/render/ray/hits.h");
#endif
}
