#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if __has_include("render/mc/mc_tables.hpp")
#include "render/mc/mc_tables.hpp"
#define TURBOLBM_M63_HAVE_TABLES 1
#else
#define TURBOLBM_M63_HAVE_TABLES 0
#endif
#if __has_include("render/mc/mc_vertex.h")
#include "render/mc/mc_vertex.h"
#define TURBOLBM_M63_HAVE_VERTEX 1
#else
#define TURBOLBM_M63_HAVE_VERTEX 0
#endif
#if __has_include("render/mc/mc_ownership.hpp")
#include "render/mc/mc_ownership.hpp"
#define TURBOLBM_M63_HAVE_OWNERSHIP 1
#else
#define TURBOLBM_M63_HAVE_OWNERSHIP 0
#endif

namespace m63 {

inline bool verbose() {
#ifdef _MSC_VER
    char* v = nullptr;
    std::size_t n = 0;
    const bool on = _dupenv_s(&v, &n, "TURBOLBM_M63_VERBOSE") == 0 && v != nullptr;
    std::free(v);
    return on;
#else
    return std::getenv("TURBOLBM_M63_VERBOSE") != nullptr;
#endif
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return static_cast<int>((next() >> 11) % static_cast<std::uint64_t>(n)); }
    float unit() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
};

constexpr int kEdgeCorner[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
constexpr int kTriStore = 12;

inline int edge_of(int a, int b) {
    if (a > b) std::swap(a, b);
    for (int e = 0; e < 12; ++e)
        if (kEdgeCorner[e][0] == a && kEdgeCorner[e][1] == b) return e;
    return -1;
}
inline unsigned cut_mask(unsigned cfg) {
    unsigned m = 0;
    for (int e = 0; e < 12; ++e)
        if (((cfg >> kEdgeCorner[e][0]) & 1u) != ((cfg >> kEdgeCorner[e][1]) & 1u)) m |= 1u << e;
    return m;
}

struct FaceGeom {
    int corner[4];
    int edge[4];
    unsigned edges;
};
inline const std::array<FaceGeom, 6>& faces() {
    static const std::array<FaceGeom, 6> f = [] {
        std::array<FaceGeom, 6> r{};
        for (int fi = 0; fi < 6; ++fi) {
            const int a = fi / 2, side = fi % 2, u = (a + 1) % 3, v = (a + 2) % 3;
            const int ub[4] = {0, 1, 1, 0}, vb[4] = {0, 0, 1, 1};
            for (int i = 0; i < 4; ++i) r[fi].corner[i] = (side << a) | (ub[i] << u) | (vb[i] << v);
            r[fi].edges = 0;
            for (int i = 0; i < 4; ++i) {
                r[fi].edge[i] = edge_of(r[fi].corner[i], r[fi].corner[(i + 1) & 3]);
                r[fi].edges |= 1u << r[fi].edge[i];
            }
        }
        return r;
    }();
    return f;
}
inline int common_face(int e0, int e1) {
    for (int f = 0; f < 6; ++f)
        if (((faces()[f].edges >> e0) & 1u) && ((faces()[f].edges >> e1) & 1u)) return f;
    return -1;
}

struct Seg { int u, v, face; };
inline std::vector<Seg> face_segments(unsigned cfg, unsigned flip) {
    std::vector<Seg> out;
    for (int f = 0; f < 6; ++f) {
        const FaceGeom& g = faces()[f];
        int s[4], cuts = 0;
        for (int i = 0; i < 4; ++i) s[i] = (cfg >> g.corner[i]) & 1;
        int ce[4], nc = 0;
        for (int i = 0; i < 4; ++i)
            if (s[i] != s[(i + 1) & 3]) { ++cuts; ce[nc++] = g.edge[i]; }
        if (cuts == 2) {
            out.push_back({ce[0], ce[1], f});
        } else if (cuts == 4) {
            const int around = ((flip >> f) & 1u) ? 0 : 1;
            for (int i = 0; i < 4; ++i)
                if (s[i] == around) out.push_back({g.edge[(i + 3) & 3], g.edge[i], f});
        }
    }
    return out;
}
inline std::vector<std::vector<int>> loops_of(const std::vector<Seg>& segs) {
    int nb[12][2], deg[12] = {};
    for (const Seg& s : segs) { nb[s.u][deg[s.u]++ & 1] = s.v; nb[s.v][deg[s.v]++ & 1] = s.u; }
    bool seen[12] = {};
    std::vector<std::vector<int>> loops;
    for (int e0 = 0; e0 < 12; ++e0) {
        if (deg[e0] == 0 || seen[e0]) continue;
        std::vector<int> loop;
        int prev = -1, cur = e0;
        while (!seen[cur]) {
            seen[cur] = true;
            loop.push_back(cur);
            const int nx = (nb[cur][0] != prev) ? nb[cur][0] : nb[cur][1];
            prev = cur;
            cur = nx;
        }
        loops.push_back(loop);
    }
    return loops;
}

struct TableData {
    unsigned mask[256];
    int count[256];
    int tri[256][kTriStore][3];
};
inline bool triangulate(const std::vector<int>& l, std::vector<std::array<int, 3>>& out) {
    const int n = static_cast<int>(l.size());
    std::vector<std::vector<int>> pick(n, std::vector<int>(n, -1));
    std::vector<std::vector<char>> can(n, std::vector<char>(n, 0));
    for (int i = 0; i + 1 < n; ++i) can[i][i + 1] = 1;
    for (int len = 2; len < n; ++len)
        for (int i = 0; i + len < n; ++i) {
            const int j = i + len;
            if (!(i == 0 && j == n - 1) && common_face(l[i], l[j]) >= 0) continue;
            for (int k = i + 1; k < j; ++k)
                if (can[i][k] && can[k][j]) { can[i][j] = 1; pick[i][j] = k; break; }
        }
    if (!can[0][n - 1]) return false;
    std::vector<std::pair<int, int>> stack = {{0, n - 1}};
    while (!stack.empty()) {
        const auto [i, j] = stack.back();
        stack.pop_back();
        if (j - i < 2) continue;
        const int k = pick[i][j];
        out.push_back({l[i], l[k], l[j]});
        stack.push_back({i, k});
        stack.push_back({k, j});
    }
    return true;
}
inline TableData derive_table(unsigned flip, int* unsolved = nullptr) {
    TableData t{};
    for (unsigned cfg = 0; cfg < 256; ++cfg) {
        t.mask[cfg] = cut_mask(cfg);
        int n = 0;
        for (const std::vector<int>& lp : loops_of(face_segments(cfg, flip))) {
            std::vector<std::array<int, 3>> tris;
            if (!triangulate(lp, tris)) {
                if (unsolved) ++*unsolved;
                tris.clear();
                for (std::size_t i = 1; i + 1 < lp.size(); ++i) tris.push_back({lp[0], lp[i], lp[i + 1]});
            }
            for (const auto& tr : tris) { for (int k = 0; k < 3; ++k) t.tri[cfg][n][k] = tr[k]; ++n; }
        }
        t.count[cfg] = n;
    }
    return t;
}

inline bool load_real(TableData& t) {
#if TURBOLBM_M63_HAVE_TABLES
    using namespace turbolbm::render::mc;
    bool ok = kMcMaxTriangles >= 1 && kMcMaxTriangles <= kTriStore;
    for (int e = 0; e < 12; ++e)
        for (int k = 0; k < 2; ++k) ok = ok && (kMcEdgeCorner[e][k] == kEdgeCorner[e][k]);
    t = TableData{};
    for (unsigned cfg = 0; cfg < 256; ++cfg) {
        t.mask[cfg] = mc_edge_mask(cfg);
        if (t.mask[cfg] >> 12) { ok = false; t.mask[cfg] &= 0xFFFu; }
        int n = mc_triangle_count(cfg);
        if (n < 0 || n > kMcMaxTriangles || n > kTriStore) { ok = false; n = 0; }
        t.count[cfg] = n;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) {
                int e = mc_triangle_edge(cfg, i, k);
                if (e < 0 || e > 11) { ok = false; e = 0; }
                t.tri[cfg][i][k] = e;
            }
    }
    return ok;
#else
    (void)t;
    return false;
#endif
}

struct Findings {
    int bad_mask = 0;
    int bad_tri_vertex = 0;
    int uncarried = 0;
    int bad_mult = 0;
    int bad_free_edge = 0;
    int bad_face_set = 0;
    int bad_diag = 0;
    int bad_loops = 0;
    int bad_closing = 0;
    long face_pairs = 0;
    int cut_edges = 0, triangles = 0, max_triangles = 0, multi_loop_cfgs = 0, diag_faces = 0;
    int sum() const { return bad_mask + bad_tri_vertex + uncarried + bad_mult + bad_free_edge + bad_face_set + bad_diag + bad_loops + bad_closing; }
};

inline std::vector<std::pair<int, int>> face_set(const TableData& t, unsigned cfg, int f) {
    std::vector<std::pair<int, int>> r;
    for (int i = 0; i < t.count[cfg]; ++i)
        for (int k = 0; k < 3; ++k) {
            int u = t.tri[cfg][i][k], v = t.tri[cfg][i][(k + 1) % 3];
            if (u > v) std::swap(u, v);
            if (u != v && ((faces()[f].edges >> u) & 1u) && ((faces()[f].edges >> v) & 1u)) r.push_back({u, v});
        }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}

inline Findings check_table(const TableData& t) {
    Findings F;
    for (unsigned cfg = 0; cfg < 256; ++cfg) {
        const unsigned cm = cut_mask(cfg);
        if (t.mask[cfg] != cm) ++F.bad_mask;
        for (int e = 0; e < 12; ++e) F.cut_edges += (cm >> e) & 1;
        const int n = t.count[cfg];
        F.triangles += n;
        F.max_triangles = std::max(F.max_triangles, n);
        unsigned used = 0;
        int mult[12][12] = {};
        for (int i = 0; i < n; ++i) {
            const int* e = t.tri[cfg][i];
            const bool distinct = e[0] != e[1] && e[1] != e[2] && e[0] != e[2];
            const bool oncut = ((cm >> e[0]) & 1u) && ((cm >> e[1]) & 1u) && ((cm >> e[2]) & 1u);
            if (!distinct || !oncut) { ++F.bad_tri_vertex; continue; }
            for (int k = 0; k < 3; ++k) {
                used |= 1u << e[k];
                int u = e[k], v = e[(k + 1) % 3];
                if (u > v) std::swap(u, v);
                ++mult[u][v];
            }
        }
        if (used != cm) ++F.uncarried;
        std::vector<std::pair<int, int>> actual_face;
        bool mult_bad = false, free_bad = false;
        for (int u = 0; u < 12; ++u)
            for (int v = u + 1; v < 12; ++v) {
                const int m = mult[u][v];
                if (m == 0) continue;
                const int cf = common_face(u, v);
                if (m > 2) mult_bad = true;
                if (cf >= 0) { actual_face.push_back({u, v}); if (m != 1) mult_bad = true; }
                else if (m == 1) free_bad = true;
            }
        F.bad_mult += mult_bad;
        F.bad_free_edge += free_bad;
        const std::vector<Seg> segs = face_segments(cfg, 0);
        std::vector<std::pair<int, int>> expected;
        for (const Seg& s : segs) expected.push_back({std::min(s.u, s.v), std::max(s.u, s.v)});
        std::sort(expected.begin(), expected.end());
        if (expected != actual_face) ++F.bad_face_set;
        bool diag_bad = false;
        for (int f = 0; f < 6; ++f) {
            const FaceGeom& g = faces()[f];
            int nc = 0;
            for (int i = 0; i < 4; ++i) nc += ((cfg >> g.corner[i]) & 1u) != ((cfg >> g.corner[(i + 1) & 3]) & 1u);
            if (nc != 4) continue;
            ++F.diag_faces;
            for (const auto& p : actual_face) {
                if (!((g.edges >> p.first) & 1u) || !((g.edges >> p.second) & 1u)) continue;
                int shared = -1;
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        if (kEdgeCorner[p.first][a] == kEdgeCorner[p.second][b]) shared = kEdgeCorner[p.first][a];
                if (shared < 0 || !((cfg >> shared) & 1u)) diag_bad = true;
            }
        }
        F.bad_diag += diag_bad;
        const std::vector<std::vector<int>> loops = loops_of(segs);
        int want = 0, loop_of[12];
        for (int e = 0; e < 12; ++e) loop_of[e] = -1;
        for (std::size_t l = 0; l < loops.size(); ++l) {
            want += static_cast<int>(loops[l].size()) - 2;
            for (int e : loops[l]) loop_of[e] = static_cast<int>(l);
        }
        bool loop_bad = (n != want);
        for (int i = 0; i < n; ++i) {
            const int* e = t.tri[cfg][i];
            if (loop_of[e[0]] < 0 || loop_of[e[0]] != loop_of[e[1]] || loop_of[e[1]] != loop_of[e[2]]) loop_bad = true;
        }
        F.bad_loops += loop_bad;
        if (loops.size() >= 2) ++F.multi_loop_cfgs;
    }
    for (int ax = 0; ax < 3; ++ax) {
        for (unsigned a = 0; a < 256; ++a)
            for (unsigned b = 0; b < 256; ++b) {
                bool agree = true;
                for (int c = 0; c < 8 && agree; ++c)
                    if ((c >> ax) & 1) agree = (((a >> c) & 1u) == ((b >> (c ^ (1 << ax))) & 1u));
                if (!agree) continue;
                ++F.face_pairs;
                const std::vector<std::pair<int, int>> fa = face_set(t, a, 2 * ax + 1);
                std::vector<std::pair<int, int>> fb;
                for (const auto& p : face_set(t, b, 2 * ax)) {
                    int q[2] = {p.first, p.second};
                    for (int& e : q) e = edge_of(kEdgeCorner[e][0] | (1 << ax), kEdgeCorner[e][1] | (1 << ax));
                    fb.push_back({std::min(q[0], q[1]), std::max(q[0], q[1])});
                }
                std::sort(fb.begin(), fb.end());
                if (fa != fb) ++F.bad_closing;
            }
    }
    return F;
}

inline int orientation_bad(const TableData& t, unsigned* first_cfg = nullptr) {
    int bad = 0;
    for (unsigned cfg = 0; cfg < 256; ++cfg)
        for (int i = 0; i < t.count[cfg]; ++i) {
            double m[3][3], O[3] = {0, 0, 0}, I[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k) {
                const int e = t.tri[cfg][i][k];
                for (int a = 0; a < 3; ++a) {
                    const int c0 = kEdgeCorner[e][0], c1 = kEdgeCorner[e][1];
                    m[k][a] = 0.5 * (((c0 >> a) & 1) + ((c1 >> a) & 1));
                    const int out_c = ((cfg >> c0) & 1u) ? c1 : c0, in_c = ((cfg >> c0) & 1u) ? c0 : c1;
                    O[a] += ((out_c >> a) & 1) / 3.0;
                    I[a] += ((in_c >> a) & 1) / 3.0;
                }
            }
            double u[3], v[3], n[3];
            for (int a = 0; a < 3; ++a) { u[a] = m[1][a] - m[0][a]; v[a] = m[2][a] - m[0][a]; }
            n[0] = u[1] * v[2] - u[2] * v[1];
            n[1] = u[2] * v[0] - u[0] * v[2];
            n[2] = u[0] * v[1] - u[1] * v[0];
            const double s = n[0] * (O[0] - I[0]) + n[1] * (O[1] - I[1]) + n[2] * (O[2] - I[2]);
            if (!(s > 1e-9)) {
                if (bad == 0 && first_cfg) *first_cfg = cfg;
                ++bad;
            }
        }
    return bad;
}
inline TableData derive_oriented_table() {
    TableData t = derive_table(0);
    for (unsigned cfg = 0; cfg < 256; ++cfg)
        for (int i = 0; i < t.count[cfg]; ++i) {
            TableData probe{};
            probe.count[cfg] = 1;
            for (int k = 0; k < 3; ++k) probe.tri[cfg][0][k] = t.tri[cfg][i][k];
            if (orientation_bad(probe) != 0) std::swap(t.tri[cfg][i][1], t.tri[cfg][i][2]);
        }
    return t;
}

}
