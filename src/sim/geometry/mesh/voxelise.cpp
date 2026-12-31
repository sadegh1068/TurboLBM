#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "sim/geometry/mesh/voxelise.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <string>
#include <thread>
#include <utility>

#include "base/error.hpp"

namespace turbolbm::sim::mesh {

namespace {

constexpr double kMergeTol = 1e-6;
constexpr double kBinMargin = 1e-6;

using Vec3 = std::array<double, 3>;
using Shape3 = std::array<std::uint32_t, 3>;

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::InvalidArgument, "IO-4: " + what); }

unsigned thread_count(std::uint64_t n, std::uint32_t requested) {
    std::uint64_t t = requested != 0 ? requested : std::max(1u, std::thread::hardware_concurrency());
    t = std::min<std::uint64_t>(t, std::max<std::uint64_t>(n, 1));
    return static_cast<unsigned>(t);
}

template <class F>
void parallel_chunks(std::uint64_t n, unsigned t, F&& f) {
    if (n == 0) return;
    if (t <= 1) {
        f(0u, std::uint64_t{0}, n);
        return;
    }
    std::vector<std::exception_ptr> errors(t);
    std::vector<std::thread> pool;
    auto bound = [&](unsigned w) { return n / t * w + std::min<std::uint64_t>(w, n % t); };
    auto work = [&](unsigned w) {
        try {
            f(w, bound(w), bound(w + 1));
        } catch (...) {
            errors[w] = std::current_exception();
        }
    };
    try {
        for (unsigned w = 1; w < t; ++w) pool.emplace_back(work, w);
    } catch (...) {
        for (auto& th : pool) th.join();
        throw;
    }
    work(0);
    for (auto& th : pool) th.join();
    for (const auto& e : errors)
        if (e) std::rethrow_exception(e);
}

struct Crossing {
    double s;
    int o;
};

struct AxisResult {
    std::vector<std::uint8_t> mask;
    std::vector<std::uint8_t> odd;
    std::uint64_t odd_count = 0;
    std::optional<std::array<std::uint32_t, 2>> first;
};

std::uint64_t cells_of(const Shape3& s) { return static_cast<std::uint64_t>(s[0]) * s[1] * s[2]; }

double edge(const Vec3& p, const Vec3& q, double x0, double y0, int& sign) {
    const bool swap = std::lexicographical_compare(q.begin(), q.end(), p.begin(), p.end());
    const Vec3& a = swap ? q : p;
    const Vec3& b = swap ? p : q;
    const double du = b[0] - a[0], dv = b[1] - a[1];
    double e = du * (y0 - a[1]) - dv * (x0 - a[0]);
    int sg = e > 0.0 ? 1 : (e < 0.0 ? -1 : 0);
    if (sg == 0) sg = dv < 0.0 ? 1 : (dv > 0.0 ? -1 : (du > 0.0 ? 1 : (du < 0.0 ? -1 : 0)));
    if (swap) {
        e = -e;
        sg = -sg;
    }
    sign = sg;
    return e;
}

void column(const std::vector<Vec3>& P, const std::vector<std::array<std::uint32_t, 3>>& tris, const std::uint32_t* cand, std::uint64_t n, double x0, double y0,
            std::vector<Crossing>& cr, std::vector<double>& merged) {
    cr.clear();
    for (std::uint64_t q = 0; q < n; ++q) {
        const auto& t = tris[cand[q]];
        const Vec3 &a = P[t[0]], &b = P[t[1]], &cc = P[t[2]];
        if (x0 < std::min({a[0], b[0], cc[0]}) - kBinMargin || x0 > std::max({a[0], b[0], cc[0]}) + kBinMargin || y0 < std::min({a[1], b[1], cc[1]}) - kBinMargin ||
            y0 > std::max({a[1], b[1], cc[1]}) + kBinMargin)
            continue;
        const double A = (b[0] - a[0]) * (cc[1] - a[1]) - (b[1] - a[1]) * (cc[0] - a[0]);
        if (A == 0.0) continue;
        const int o = A > 0.0 ? 1 : -1;
        int sab, sbc, sca;
        const double Eab = edge(a, b, x0, y0, sab);
        const double Ebc = edge(b, cc, x0, y0, sbc);
        const double Eca = edge(cc, a, x0, y0, sca);
        if (sab != o || sbc != o || sca != o) continue;
        const double s = (Ebc * a[2] + Eca * b[2] + Eab * cc[2]) / A;
        if (!std::isfinite(s)) continue;
        cr.push_back({s, o});
    }
    std::sort(cr.begin(), cr.end(), [](const Crossing& l, const Crossing& r2) { return l.s < r2.s || (l.s == r2.s && l.o < r2.o); });
    merged.clear();
    for (std::size_t i = 0; i < cr.size();) {
        std::size_t j = i;
        int net = cr[i].o;
        while (j + 1 < cr.size() && cr[j + 1].s - cr[j].s <= kMergeTol) {
            ++j;
            net += cr[j].o;
        }
        if (net != 0) merged.push_back(cr[i].s);
        i = j + 1;
    }
}

AxisResult run_axis(const std::vector<Vec3>& verts, const std::vector<std::array<std::uint32_t, 3>>& tris, const Shape3& shape, int axis, std::uint32_t threads, const std::array<std::int64_t, 3>& first) {
    const std::size_t w = static_cast<std::size_t>(axis), u = static_cast<std::size_t>((axis + 1) % 3), v = static_cast<std::size_t>((axis + 2) % 3);
    const std::uint64_t nu = shape[u], nv = shape[v], nw = shape[w];
    const std::uint64_t ncol = nu * nv;
    const std::int64_t fu = first[u], fv = first[v], fw = first[w];
    std::uint64_t stride[3] = {1, shape[0], static_cast<std::uint64_t>(shape[0]) * shape[1]};

    std::vector<Vec3> P(verts.size());
    for (std::size_t i = 0; i < verts.size(); ++i) P[i] = {verts[i][u], verts[i][v], verts[i][w]};

    auto range = [&](double lo, double hi, std::int64_t f, std::uint64_t n, std::uint64_t& i0, std::uint64_t& i1) {
        const double a = std::ceil(lo - kBinMargin) - static_cast<double>(f), b = std::floor(hi + kBinMargin) - static_cast<double>(f);
        if (!(b >= 0.0) || !(a <= static_cast<double>(n) - 1.0) || a > b) return false;
        i0 = a <= 0.0 ? 0 : static_cast<std::uint64_t>(a);
        i1 = b >= static_cast<double>(n) - 1.0 ? n - 1 : static_cast<std::uint64_t>(b);
        return i0 <= i1;
    };
    auto tri_range = [&](const std::array<std::uint32_t, 3>& t, std::uint64_t& i0, std::uint64_t& i1, std::uint64_t& j0, std::uint64_t& j1) {
        const Vec3 &a = P[t[0]], &b = P[t[1]], &c = P[t[2]];
        return range(std::min({a[0], b[0], c[0]}), std::max({a[0], b[0], c[0]}), fu, nu, i0, i1) &&
               range(std::min({a[1], b[1], c[1]}), std::max({a[1], b[1], c[1]}), fv, nv, j0, j1);
    };
    std::vector<std::uint64_t> offset(ncol + 1, 0);
    for (const auto& t : tris) {
        std::uint64_t i0, i1, j0, j1;
        if (!tri_range(t, i0, i1, j0, j1)) continue;
        for (std::uint64_t j = j0; j <= j1; ++j)
            for (std::uint64_t i = i0; i <= i1; ++i) ++offset[i + nu * j + 1];
    }
    for (std::uint64_t c = 0; c < ncol; ++c) offset[c + 1] += offset[c];
    std::vector<std::uint32_t> list(offset[ncol]);
    {
        std::vector<std::uint64_t> fill(offset.begin(), offset.end() - 1);
        for (std::size_t n = 0; n < tris.size(); ++n) {
            std::uint64_t i0, i1, j0, j1;
            if (!tri_range(tris[n], i0, i1, j0, j1)) continue;
            for (std::uint64_t j = j0; j <= j1; ++j)
                for (std::uint64_t i = i0; i <= i1; ++i) list[fill[i + nu * j]++] = static_cast<std::uint32_t>(n);
        }
    }

    AxisResult r;
    r.mask.assign(cells_of(shape), 0);
    r.odd.assign(ncol, 0);
    const unsigned T = thread_count(ncol, threads);
    std::vector<std::uint64_t> odd_count(T, 0);
    std::vector<std::uint64_t> first_col(T, std::numeric_limits<std::uint64_t>::max());

    parallel_chunks(ncol, T, [&](unsigned worker, std::uint64_t c0, std::uint64_t c1) {
        std::vector<Crossing> cr;
        std::vector<double> merged;
        for (std::uint64_t c = c0; c < c1; ++c) {
            const std::uint64_t ci = c % nu, cj = c / nu;
            const double x0 = static_cast<double>(fu + static_cast<std::int64_t>(ci)), y0 = static_cast<double>(fv + static_cast<std::int64_t>(cj));
            column(P, tris, list.data() + offset[c], offset[c + 1] - offset[c], x0, y0, cr, merged);
            if (merged.size() & 1u) {
                r.odd[c] = 1;
                ++odd_count[worker];
                first_col[worker] = std::min(first_col[worker], c);
            }
            const std::uint64_t base = ci * stride[u] + cj * stride[v];
            std::size_t ptr = 0;
            for (std::uint64_t k = 0; k < nw; ++k) {
                while (ptr < merged.size() && merged[ptr] < static_cast<double>(fw + static_cast<std::int64_t>(k))) ++ptr;
                r.mask[base + k * stride[w]] = static_cast<std::uint8_t>(ptr & 1u);
            }
        }
    });

    std::uint64_t col = std::numeric_limits<std::uint64_t>::max();
    for (unsigned t = 0; t < T; ++t) {
        r.odd_count += odd_count[t];
        col = std::min(col, first_col[t]);
    }
    if (r.odd_count > 0) r.first = std::array<std::uint32_t, 2>{static_cast<std::uint32_t>(col % nu), static_cast<std::uint32_t>(col / nu)};
    return r;
}

std::uint64_t covered(double lo, double hi, std::uint32_t n) {
    const double a = std::max(std::ceil(lo), 0.0), b = std::min(std::floor(hi), static_cast<double>(n) - 1.0);
    return b >= a ? static_cast<std::uint64_t>(b - a) + 1 : 0;
}

int choose_axis(const std::vector<Vec3>& verts, const Shape3& shape) {
    return mesh::choose_axis(verts, {std::vector<geo::CellRange>{{0.0, shape[0]}}, std::vector<geo::CellRange>{{0.0, shape[1]}}, std::vector<geo::CellRange>{{0.0, shape[2]}}});
}

std::vector<std::uint8_t> voxelise_lattice(const std::vector<Vec3>& verts, const std::vector<std::array<std::uint32_t, 3>>& tris, const Shape3& shape,
                                           const VoxelOptions& opt, VoxelReport* report) {
    if (opt.axis && (*opt.axis < 0 || *opt.axis > 2)) fail("axis must be 0, 1 or 2 (got " + std::to_string(*opt.axis) + ")");
    VoxelReport rep;
    if (cells_of(shape) == 0) {
        if (report) *report = rep;
        return {};
    }
    const int axis = opt.axis ? *opt.axis : choose_axis(verts, shape);
    rep.axis = axis;
    AxisResult main = run_axis(verts, tris, shape, axis, opt.threads, opt.first);
    rep.odd_columns = main.odd_count;
    rep.first_odd = main.first;

    if (opt.repair && main.odd_count > 0) {
        const int b1 = (axis + 1) % 3, b2 = (axis + 2) % 3;
        const AxisResult other[2] = {run_axis(verts, tris, shape, b1, opt.threads, opt.first), run_axis(verts, tris, shape, b2, opt.threads, opt.first)};
        const int bax[2] = {b1, b2};
        const std::size_t u = static_cast<std::size_t>((axis + 1) % 3), v = static_cast<std::size_t>((axis + 2) % 3), w = static_cast<std::size_t>(axis);
        const std::uint64_t stride[3] = {1, shape[0], static_cast<std::uint64_t>(shape[0]) * shape[1]};
        const std::uint64_t nu = shape[u];
        const std::uint64_t ncol = nu * shape[v];
        std::vector<std::uint8_t> fixed = main.mask;
        for (std::uint64_t c = 0; c < ncol; ++c) {
            if (!main.odd[c]) continue;
            const std::uint64_t ci = c % nu, cj = c / nu;
            for (std::uint64_t k = 0; k < shape[w]; ++k) {
                const std::uint64_t cell = ci * stride[u] + cj * stride[v] + k * stride[w];
                const std::uint64_t pos[3] = {cell % shape[0], (cell / shape[0]) % shape[1], cell / stride[2]};
                int in = 0, out = 0;
                for (int n = 0; n < 2; ++n) {
                    const std::size_t bu = static_cast<std::size_t>((bax[n] + 1) % 3), bv = static_cast<std::size_t>((bax[n] + 2) % 3);
                    const std::uint64_t col = pos[bu] + static_cast<std::uint64_t>(shape[bu]) * pos[bv];
                    if (other[n].odd[col]) continue;
                    (other[n].mask[cell] ? in : out) += 1;
                }
                if (in + out > 0) fixed[cell] = static_cast<std::uint8_t>(in >= out);
            }
        }
        main.mask = std::move(fixed);
    }
    if (report) *report = rep;
    return std::move(main.mask);
}

void check_mesh(const Mesh& m) {
    for (const auto& p : m.vertices)
        for (double x : p)
            if (!std::isfinite(x)) fail("the mesh has a non-finite vertex coordinate");
    for (const auto& t : m.triangles)
        for (std::uint32_t i : t)
            if (i >= m.vertices.size()) fail("a triangle refers to vertex " + std::to_string(i) + " but the mesh has " + std::to_string(m.vertices.size()));
}

std::vector<Vec3> lattice_vertices(const Mesh& m, const VoxelOptions& opt, std::uint32_t sub) {
    if (opt.si_m && !(std::isfinite(*opt.si_m) && *opt.si_m > 0.0)) fail("si_m must be finite and positive");
    std::vector<Vec3> out = m.vertices;
    for (auto& p : out)
        for (double& x : p) {
            if (opt.si_m) x /= *opt.si_m;
            if (sub > 1) x = (x + 0.5) * static_cast<double>(sub) - 0.5;
        }
    return out;
}

}

int choose_axis(const std::vector<std::array<double, 3>>& verts, const std::array<std::vector<geo::CellRange>, 3>& ranges) {
    if (verts.empty()) return 2;
    Vec3 lo = verts[0], hi = verts[0];
    for (const auto& p : verts)
        for (std::size_t a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], p[a]);
            hi[a] = std::max(hi[a], p[a]);
        }
    std::uint64_t cnt[3] = {0, 0, 0};
    for (std::size_t a = 0; a < 3; ++a)
        for (const geo::CellRange& r : ranges[a]) cnt[a] += covered(lo[a] - r.first, hi[a] - r.first, r.n);
    int best = 2;
    std::uint64_t best_cols = cnt[0] * cnt[1];
    for (int a : {1, 0}) {
        const std::uint64_t cols = cnt[static_cast<std::size_t>((a + 1) % 3)] * cnt[static_cast<std::size_t>((a + 2) % 3)];
        if (cols < best_cols) {
            best = a;
            best_cols = cols;
        }
    }
    return best;
}

std::vector<std::uint8_t> voxelise(const Mesh& mesh, std::array<std::uint32_t, 3> shape, const VoxelOptions& opt, VoxelReport* report) {
    check_mesh(mesh);
    return voxelise_lattice(lattice_vertices(mesh, opt, 1), mesh.triangles, shape, opt, report);
}

std::vector<float> volume_fraction(const Mesh& mesh, std::array<std::uint32_t, 3> shape, std::uint32_t sub, const VoxelOptions& opt) {
    if (sub == 0) fail("sub must be at least 1");
    check_mesh(mesh);
    Shape3 fine{};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::uint64_t n = static_cast<std::uint64_t>(shape[a]) * sub;
        if (n > std::numeric_limits<std::uint32_t>::max()) fail("the sub-cell grid is too large");
        fine[a] = static_cast<std::uint32_t>(n);
    }
    VoxelOptions o = opt;
    o.repair = false;
    const std::vector<std::uint8_t> sm = voxelise_lattice(lattice_vertices(mesh, opt, sub), mesh.triangles, fine, o, nullptr);
    const std::uint64_t ncell = cells_of(shape);
    std::vector<float> out(ncell, 0.0f);
    if (ncell == 0) return out;
    const double total = static_cast<double>(sub) * sub * sub;
    const std::uint64_t nx = shape[0], ny = shape[1];
    const std::uint64_t fx = fine[0], fy = fine[1];
    parallel_chunks(ncell, thread_count(ncell, opt.threads), [&](unsigned, std::uint64_t b, std::uint64_t e) {
        for (std::uint64_t c = b; c < e; ++c) {
            const std::uint64_t i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
            std::uint32_t q = 0;
            for (std::uint64_t d = 0; d < sub; ++d)
                for (std::uint64_t bb = 0; bb < sub; ++bb)
                    for (std::uint64_t a = 0; a < sub; ++a) q += sm[(i * sub + a) + fx * ((j * sub + bb) + fy * (k * sub + d))];
            out[c] = static_cast<float>(static_cast<double>(q) / total);
        }
    });
    return out;
}

PointTest::PointTest(Mesh mesh, std::array<std::uint32_t, 3> shape, bool repair, std::optional<int> axis) : mesh_(std::move(mesh)), repair_(repair) {
    check_mesh(mesh_);
    axis_ = axis ? *axis : choose_axis(mesh_.vertices, shape);
    all_.resize(mesh_.triangles.size());
    for (std::size_t n = 0; n < all_.size(); ++n) all_[n] = static_cast<std::uint32_t>(n);
    for (int a = 0; a < 3; ++a) {
        if (a != axis_ && !repair_) continue;
        Axis& A = ax_[static_cast<std::size_t>(a)];
        const std::size_t u = static_cast<std::size_t>((a + 1) % 3), v = static_cast<std::size_t>((a + 2) % 3), w = static_cast<std::size_t>(a);
        A.P.resize(mesh_.vertices.size());
        for (std::size_t i = 0; i < A.P.size(); ++i) A.P[i] = {mesh_.vertices[i][u], mesh_.vertices[i][v], mesh_.vertices[i][w]};
        A.n = {static_cast<std::int64_t>(shape[u]) + 4, static_cast<std::int64_t>(shape[v]) + 4};
        auto range = [&](double lo, double hi, std::int64_t n, std::int64_t& b0, std::int64_t& b1) {
            const double a0 = std::floor(lo - kBinMargin + 0.5) + 2.0, a1 = std::floor(hi + kBinMargin + 0.5) + 2.0;
            if (!(a1 >= 0.0) || !(a0 <= static_cast<double>(n) - 1.0)) return false;
            b0 = a0 <= 0.0 ? 0 : static_cast<std::int64_t>(a0);
            b1 = a1 >= static_cast<double>(n) - 1.0 ? n - 1 : static_cast<std::int64_t>(a1);
            return b0 <= b1;
        };
        auto tri_range = [&](const std::array<std::uint32_t, 3>& t, std::int64_t& i0, std::int64_t& i1, std::int64_t& j0, std::int64_t& j1) {
            const Vec3 &p = A.P[t[0]], &q = A.P[t[1]], &r = A.P[t[2]];
            return range(std::min({p[0], q[0], r[0]}), std::max({p[0], q[0], r[0]}), A.n[0], i0, i1) && range(std::min({p[1], q[1], r[1]}), std::max({p[1], q[1], r[1]}), A.n[1], j0, j1);
        };
        const std::uint64_t nb = static_cast<std::uint64_t>(A.n[0] * A.n[1]);
        A.offset.assign(nb + 1, 0);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<std::uint64_t> fill(A.offset.begin(), A.offset.end() - 1);
            for (std::size_t n = 0; n < mesh_.triangles.size(); ++n) {
                std::int64_t i0, i1, j0, j1;
                if (!tri_range(mesh_.triangles[n], i0, i1, j0, j1)) continue;
                for (std::int64_t j = j0; j <= j1; ++j)
                    for (std::int64_t i = i0; i <= i1; ++i) {
                        const std::uint64_t c = static_cast<std::uint64_t>(i + A.n[0] * j);
                        if (pass == 0) ++A.offset[c + 1];
                        else A.list[fill[c]++] = static_cast<std::uint32_t>(n);
                    }
            }
            if (pass == 0) {
                for (std::uint64_t c = 0; c < nb; ++c) A.offset[c + 1] += A.offset[c];
                A.list.resize(A.offset[nb]);
            }
        }
    }
}

bool PointTest::parity(int a, const std::array<double, 3>& p, bool& odd) const {
    const Axis& A = ax_[static_cast<std::size_t>(a)];
    const double x0 = p[static_cast<std::size_t>((a + 1) % 3)], y0 = p[static_cast<std::size_t>((a + 2) % 3)];
    const double bu = std::floor(x0 + 0.5) + 2.0, bv = std::floor(y0 + 0.5) + 2.0;
    const std::uint32_t* cand = all_.data();
    std::uint64_t n = all_.size();
    if (bu >= 0.0 && bv >= 0.0 && bu < static_cast<double>(A.n[0]) && bv < static_cast<double>(A.n[1])) {
        const std::uint64_t c = static_cast<std::uint64_t>(bu) + static_cast<std::uint64_t>(A.n[0]) * static_cast<std::uint64_t>(bv);
        cand = A.list.data() + A.offset[c];
        n = A.offset[c + 1] - A.offset[c];
    }
    thread_local std::vector<Crossing> cr;
    thread_local std::vector<double> merged;
    column(A.P, mesh_.triangles, cand, n, x0, y0, cr, merged);
    odd = (merged.size() & 1u) != 0;
    std::size_t below = 0;
    while (below < merged.size() && merged[below] < p[static_cast<std::size_t>(a)]) ++below;
    return (below & 1u) != 0;
}

bool PointTest::inside(const std::array<double, 3>& p) const {
    bool odd = false;
    const bool in = parity(axis_, p, odd);
    if (!odd || !repair_) return in;
    int vin = 0, vout = 0;
    for (int b : {(axis_ + 1) % 3, (axis_ + 2) % 3}) {
        bool o2 = false;
        const bool r = parity(b, p, o2);
        if (!o2) (r ? vin : vout) += 1;
    }
    return vin + vout > 0 ? vin >= vout : in;
}

}
