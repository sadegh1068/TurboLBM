#include <algorithm>

#include "m6_4a_iface.hpp"

namespace {

using namespace m64a;

constexpr int kN = 32;
constexpr int kBoxLo = -2;
[[maybe_unused]] int g_box_hi = 33;
[[maybe_unused]] constexpr float kTEnd = 40.0f;
[[maybe_unused]] double sliver_bound(double ray_length) { return 4.0 * 0x1p-24 * std::max(ray_length, static_cast<double>(g_box_hi)); }
[[maybe_unused]] constexpr int kRaysPerKind = 600;

struct RayCase {
    std::array<float, 3> o, d;
};

enum Kind { random_rays, integer_rays, zero_rays, edge_rays };

[[maybe_unused]] std::vector<RayCase> make_rays(Kind kind, int n, std::uint64_t seed, int lat = kN) {
    Rng rng(seed);
    std::vector<RayCase> out;
    for (int i = 0; i < n; ++i) {
        RayCase r{};
        double d[3];
        if (kind == random_rays) {
            for (int a = 0; a < 3; ++a) r.o[static_cast<std::size_t>(a)] = static_cast<float>(rng.uniform(0.5, lat - 0.5));
            for (double& x : d) x = rng.normal();
        } else if (kind == edge_rays) {
            for (int a = 0; a < 3; ++a) r.o[static_cast<std::size_t>(a)] = static_cast<float>(rng.uniform(0.5, lat - 0.5));
            double tgt[3];
            for (int a = 0; a < 3; ++a) tgt[a] = 1 + rng.below(lat - 2) + (a == 2 ? rng.uniform(0.0, 1.0) : rng.uniform(-2e-5, 2e-5));
            for (int a = 0; a < 3; ++a) d[a] = tgt[a] - r.o[static_cast<std::size_t>(a)];
        } else if (kind == integer_rays) {
            for (int a = 0; a < 3; ++a) r.o[static_cast<std::size_t>(a)] = static_cast<float>(1 + rng.below(lat - 2));
            for (double& x : d) x = rng.below(7) - 3;
            if (d[0] == 0 && d[1] == 0 && d[2] == 0) d[0] = 1;
        } else {
            for (int a = 0; a < 3; ++a) r.o[static_cast<std::size_t>(a)] = static_cast<float>(1 + rng.below(lat - 2));
            const float frac[4] = {0.0f, 0.25f, 0.5f, 0.0f};
            r.o[static_cast<std::size_t>(rng.below(3))] += frac[rng.below(4)];
            for (double& x : d) x = rng.normal();
            const int zeros = 1 + rng.below(2);
            int placed = 0;
            while (placed < zeros) {
                const int a = rng.below(3);
                if (d[a] != 0.0) { d[a] = 0.0; ++placed; }
            }
        }
        r.d = unit_f(d[0], d[1], d[2]);
        if (kind == zero_rays)
            for (std::size_t a = 0; a < 3; ++a)
                if (r.d[a] == 0.0f && rng.below(2) == 0) r.d[a] = -0.0f;
        out.push_back(r);
    }
    return out;
}

struct Crossing {
    std::array<int, 3> c;
    double len;
};

[[maybe_unused]] std::vector<Crossing> brute_force(const RayCase& r, double T) {
    double o[3], d[3];
    for (std::size_t a = 0; a < 3; ++a) { o[a] = r.o[a]; d[a] = r.d[a]; }
    for (int a = 0; a < 3; ++a)
        if (d[a] == 0.0 && o[a] == std::floor(o[a])) return {};
    std::vector<double> ts = {0.0, T};
    for (int a = 0; a < 3; ++a) {
        if (d[a] == 0.0) continue;
        const double e0 = o[a], e1 = o[a] + d[a] * T;
        for (int b = static_cast<int>(std::floor(std::min(e0, e1))) - 1; b <= static_cast<int>(std::ceil(std::max(e0, e1))) + 1; ++b) {
            const double t = (b - o[a]) / d[a];
            if (t > 0.0 && t < T) ts.push_back(t);
        }
    }
    std::sort(ts.begin(), ts.end());
    std::vector<Crossing> out;
    for (std::size_t i = 0; i + 1 < ts.size(); ++i) {
        const double len = ts[i + 1] - ts[i];
        if (len <= 1e-12) continue;
        const double tm = 0.5 * (ts[i] + ts[i + 1]);
        Crossing c{};
        bool inside = true;
        for (std::size_t a = 0; a < 3; ++a) {
            c.c[a] = static_cast<int>(std::floor(o[a] + d[a] * tm));
            inside = inside && c.c[a] >= kBoxLo && c.c[a] <= g_box_hi;
        }
        c.len = len;
        if (inside) out.push_back(c);
    }
    return out;
}

[[maybe_unused]] bool in_box(const int c[3]) {
    for (int a = 0; a < 3; ++a)
        if (c[a] < kBoxLo || c[a] > g_box_hi) return false;
    return true;
}
[[maybe_unused]] bool in_region(const int c[3], const std::array<int, 3>& lo, const std::array<int, 3>& hi) {
    for (std::size_t a = 0; a < 3; ++a)
        if (c[a] < lo[a] || c[a] >= hi[a]) return false;
    return true;
}

#if M64A_HAVE_TRAVERSE

namespace rt = turbolbm::render::ray;
using Cell = std::array<int, 3>;

struct WalkStats {
    int nan = 0, not_adjacent = 0, wrong_axis = 0;
};

std::vector<Cell> walk(rt::Trav t, float t_end, const std::array<int, 3>* lo, const std::array<int, 3>* hi, WalkStats& st) {
    std::vector<Cell> seq;
    for (int guard = 0; guard < 4000; ++guard) {
        const int c[3] = {t.c[0], t.c[1], t.c[2]};
        if (lo ? !in_region(c, *lo, *hi) : !in_box(c)) break;
        seq.push_back({c[0], c[1], c[2]});
        float tm[3];
        for (int a = 0; a < 3; ++a) {
            tm[a] = rt::trav_tmax(&t, a);
            st.nan += std::isnan(tm[a]);
        }
        int a = 0;
        for (int q = 1; q < 3; ++q)
            if (tm[q] < tm[a]) a = q;
        if (!(tm[a] <= t_end)) break;
        const int got = rt::trav_step(&t);
        st.wrong_axis += got != a;
        int diff = 0;
        for (int q = 0; q < 3; ++q) diff += std::abs(t.c[q] - c[q]);
        st.not_adjacent += diff != 1;
    }
    return seq;
}

std::vector<Cell> counted(const std::vector<Cell>& visited, const std::vector<Crossing>& ref, double bound) {
    std::vector<Cell> out;
    for (const Cell& c : visited)
        for (const Crossing& k : ref)
            if (k.c == c) {
                if (k.len >= bound) out.push_back(c);
                break;
            }
    return out;
}
std::vector<Cell> reference_cells(const std::vector<Crossing>& ref, double bound) {
    std::vector<Cell> out;
    for (const Crossing& k : ref)
        if (k.len >= bound) out.push_back(k.c);
    return out;
}

rt::Trav init_state(const RayCase& r) {
    rt::Trav t;
    rt::trav_init(&t, r.o.data(), r.d.data());
    return t;
}

bool floor_start(const RayCase& r, const std::array<int, 3>& lo, const std::array<int, 3>& hi, rt::Trav& out) {
    rt::Trav t = init_state(r);
    if (in_region(t.c, lo, hi)) { out = t; return true; }
    float te = -std::numeric_limits<float>::infinity();
    bool any = false;
    for (std::size_t a = 0; a < 3; ++a) {
        if (r.d[a] == 0.0f) continue;
        const float ri = 1.0f / r.d[a];
        const float t0 = (static_cast<float>(lo[a]) - r.o[a]) * ri, t1 = (static_cast<float>(hi[a]) - r.o[a]) * ri;
        te = std::max(te, std::min(t0, t1));
        any = true;
    }
    if (!any) return false;
    for (std::size_t a = 0; a < 3; ++a) {
        const float p = r.o[a] + r.d[a] * te;
        int c = static_cast<int>(std::floor(p));
        c = std::min(std::max(c, lo[a]), hi[a] - 1);
        t.c[a] = c;
    }
    out = t;
    return true;
}

#endif

}

TEST_CASE("traversal: every dual cell crossed over a positive length is visited in order (float64 enumeration); start-cell, zero-component and tie rules") {
#if M64A_HAVE_TRAVERSE
    std::size_t cells_compared = 0, rays_total = 0, skipped_slivers = 0, extra_visits = 0, bound_violations = 0;
    double longest_skipped_units = 0.0;
    struct Set { int lat; float t_end; int rays; std::vector<Kind> kinds; };
    const std::vector<Set> sets = {{kN, kTEnd, kRaysPerKind, {random_rays, integer_rays, zero_rays, edge_rays}}, {256, 256.0f, 150, {random_rays, edge_rays}}};
    for (const Set& set : sets) {
        g_box_hi = set.lat + 1;
        const double bound = sliver_bound(set.t_end);
        for (const Kind kind : set.kinds) {
            const std::vector<RayCase> rays = make_rays(kind, set.rays, 1107 + static_cast<std::uint64_t>(kind) + static_cast<std::uint64_t>(set.lat), set.lat);
            std::size_t bad_order = 0;
            WalkStats st;
            for (const RayCase& r : rays) {
                const std::vector<Crossing> ref = brute_force(r, set.t_end);
                const std::vector<Cell> visited = walk(init_state(r), set.t_end, nullptr, nullptr, st);
                const std::vector<Cell> got = counted(visited, ref, bound), want = reference_cells(ref, bound);
                if (got != want) {
                    if (bad_order < 3) {
                        std::string s = "ray o=(" + std::to_string(r.o[0]) + "," + std::to_string(r.o[1]) + "," + std::to_string(r.o[2]) + ") d=(" + std::to_string(r.d[0]) + "," + std::to_string(r.d[1]) + "," + std::to_string(r.d[2]) + ")";
                        MESSAGE("first differences: " << s << ": visited " << got.size() << " counted cells, reference " << want.size());
                    }
                    ++bad_order;
                }
                cells_compared += want.size();
                ++rays_total;
                for (const Crossing& k : ref) {
                    bool seen = false;
                    for (const Cell& c : visited) seen = seen || c == k.c;
                    if (!seen) {
                        ++skipped_slivers;
                        longest_skipped_units = std::max(longest_skipped_units, k.len / (0x1p-24 * std::max(static_cast<double>(set.t_end), static_cast<double>(g_box_hi))));
                        bound_violations += k.len >= bound;
                    }
                }
                for (const Cell& c : visited) {
                    bool known = false;
                    for (const Crossing& k : ref) known = known || k.c == c;
                    extra_visits += !known;
                }
            }
            const char* name = kind == random_rays ? "random" : kind == integer_rays ? "integer cameras" : kind == edge_rays ? "aimed next to lattice lines" : "zero components and boundary origins";
            CHECK_MESSAGE(bad_order == 0, "lattice " << set.lat << ", " << name << ": the visited cells differ from the float64 enumeration (crossings below the bound " << bound << " cells left out) for " << bad_order << " of " << set.rays << " rays");
            CHECK_MESSAGE(st.nan == 0, name << ": " << st.nan << " NaN t_max values");
            CHECK_MESSAGE(st.not_adjacent == 0, name << ": " << st.not_adjacent << " steps that do not move to a face neighbour");
            CHECK_MESSAGE(st.wrong_axis == 0, name << ": trav_step returned another axis than the smallest t_max (ties to the lowest axis) " << st.wrong_axis << " times");
        }
    }
    g_box_hi = kN + 1;
    MESSAGE("GFX-13: " << rays_total << " rays, " << cells_compared << " reference cells compared; reference crossings not visited: " << skipped_slivers << ", the longest " << longest_skipped_units
                      << " x 2^-24 L (bound 4); visited cells with no interior crossing (exact ties, boundary starts): " << extra_visits);
    CHECK(cells_compared >= 20000);
    CHECK_MESSAGE(bound_violations == 0, bound_violations << " skipped crossings are longer than 4 x 2^-24 x L cells");

    {
        auto start = [](std::array<float, 3> o, std::array<float, 3> d) {
            rt::Trav t;
            rt::trav_init(&t, o.data(), d.data());
            return std::array<int, 3>{t.c[0], t.c[1], t.c[2]};
        };
        CHECK(start({3.0f, 3.5f, 3.5f}, {-1.0f, 0.0f, 0.0f}) == std::array<int, 3>{2, 3, 3});
        CHECK(start({3.0f, 3.5f, 3.5f}, {1.0f, 0.0f, 0.0f}) == std::array<int, 3>{3, 3, 3});
        CHECK(start({3.25f, 3.5f, 3.5f}, {-1.0f, 0.0f, 0.0f}) == std::array<int, 3>{3, 3, 3});
        CHECK(start({3.0f, 3.0f, 3.0f}, {0.0f, -0.0f, 0.0f}) == std::array<int, 3>{3, 3, 3});
        CHECK(start({3.0f, 3.0f, 3.0f}, {-0.0f, -0.6f, -0.8f}) == std::array<int, 3>{3, 2, 2});
        rt::Trav t;
        const float o[3] = {3.25f, 3.5f, 3.75f}, d[3] = {-0.0f, 0.6f, -0.8f};
        rt::trav_init(&t, o, d);
        CHECK_MESSAGE((std::isinf(rt::trav_tmax(&t, 0)) && rt::trav_tmax(&t, 0) > 0), "t_max of a component -0 must be +inf");
        const float d2[3] = {0.0f, 0.6f, 0.8f};
        rt::trav_init(&t, o, d2);
        CHECK_MESSAGE((std::isinf(rt::trav_tmax(&t, 0)) && rt::trav_tmax(&t, 0) > 0), "t_max of a component +0 must be +inf");
        const float o3[3] = {3.25f, 3.5f, 3.75f}, d3[3] = {0.5f, -0.5f, 0.70710678f};
        rt::trav_init(&t, o3, d3);
        CHECK(rt::trav_tmax(&t, 0) == (4.0f - 3.25f) * (1.0f / 0.5f));
        CHECK(rt::trav_tmax(&t, 1) == (3.0f - 3.5f) * (1.0f / -0.5f));
        const float o4[3] = {3.0f, 3.0f, 3.0f}, d4[3] = {0.70710678f, 0.70710678f, 0.0f}, d5[3] = {0.57735027f, 0.57735027f, 0.57735027f};
        rt::trav_init(&t, o4, d4);
        const int s1 = rt::trav_step(&t), s2 = rt::trav_step(&t);
        CHECK_MESSAGE((s1 == 0 && s2 == 1), "tie between x and y: steps " << s1 << " then " << s2 << ", expected 0 then 1");
        rt::trav_init(&t, o4, d5);
        const int u1 = rt::trav_step(&t), u2 = rt::trav_step(&t), u3 = rt::trav_step(&t);
        CHECK_MESSAGE((u1 == 0 && u2 == 1 && u3 == 2), "three-way tie: steps " << u1 << ", " << u2 << ", " << u3 << ", expected 0, 1, 2");
    }
#else
    M64A_NEED(M64A_HAVE_TRAVERSE, "src/render/ray/traverse.h");
#endif
}

TEST_CASE("traversal start in a block: the cells visited inside each block equal the part of the camera sequence in that block, for every ray-block pair; control: the floor of the entry point differs") {
#if M64A_HAVE_TRAVERSE && M64A_HAVE_OWNERSHIP
    const std::vector<std::pair<std::string, std::vector<Blk>>> parts = {
        {"2x1x1", make_blocks({std::vector<int>{16}, std::vector<int>{}, std::vector<int>{}}, kN)},
        {"2x2x2", make_blocks({std::vector<int>{16}, std::vector<int>{16}, std::vector<int>{16}}, kN)},
        {"1x3x1", make_blocks({std::vector<int>{}, std::vector<int>{10, 21}, std::vector<int>{}}, kN)}};
    std::size_t pairs = 0, nonempty_pairs = 0, control_differs_integer = 0, control_differs_other = 0;
    WalkStats st;
    for (const Kind kind : {random_rays, integer_rays, zero_rays}) {
        const std::vector<RayCase> rays = make_rays(kind, kRaysPerKind, 2207 + static_cast<std::uint64_t>(kind));
        std::size_t bad = 0;
        for (const RayCase& r : rays) {
            const std::vector<Cell> full = walk(init_state(r), kTEnd, nullptr, nullptr, st);
            for (const auto& p : parts)
                for (const Blk& b : p.second) {
                    const turbolbm::render::mc::McDualBox box = turbolbm::render::mc::mc_owned_dual_cells(b.lo, b.hi, {kN, kN, kN}, {false, false, false});
                    const std::array<int, 3> lo = box.lo, hi = box.hi;
                    std::vector<Cell> inside;
                    for (const Cell& c : full)
                        if (in_region(c.data(), lo, hi)) inside.push_back(c);
                    ++pairs;
                    nonempty_pairs += !inside.empty();
                    rt::Trav t;
                    std::vector<Cell> part;
                    if (rt::trav_enter(&t, r.o.data(), r.d.data(), lo.data(), hi.data(), kTEnd)) part = walk(t, kTEnd, &lo, &hi, st);
                    if (part != inside) {
                        if (bad < 3) MESSAGE("block " << p.first << " [" << b.lo[0] << "," << b.lo[1] << "," << b.lo[2] << "]: block sequence " << part.size() << " cells, camera sequence in the block " << inside.size() << " cells");
                        ++bad;
                    }
                    if (!inside.empty()) {
                        rt::Trav ft;
                        std::vector<Cell> fl;
                        if (floor_start(r, lo, hi, ft)) fl = walk(ft, kTEnd, &lo, &hi, st);
                        if (fl != inside) (kind == integer_rays ? control_differs_integer : control_differs_other) += 1;
                    }
                }
        }
        const char* name = kind == random_rays ? "random" : kind == integer_rays ? "integer cameras" : "zero components and boundary origins";
        CHECK_MESSAGE(bad == 0, name << ": " << bad << " ray-block pairs (of " << kRaysPerKind * 13 << ") where the block sequence differs from the camera sequence in the block");
    }
    CHECK(st.nan == 0);
    MESSAGE("GFX-31 start in a block: " << pairs << " ray-block pairs, " << nonempty_pairs << " with at least one cell in the block; control (floor of the entry point) differs in " << control_differs_integer
                                        << " pairs of the integer rays and in " << control_differs_other << " pairs of the others");
    CHECK(nonempty_pairs >= 5000);
    CHECK_MESSAGE(control_differs_integer >= 20, "the control (start at the floor of the entry point) differs in only " << control_differs_integer << " pairs of the integer rays: the test cannot see a wrong start state");
#else
    M64A_NEED(M64A_HAVE_TRAVERSE && M64A_HAVE_OWNERSHIP, "src/render/ray/traverse.h (and src/render/mc/mc_ownership.hpp)");
#endif
}
