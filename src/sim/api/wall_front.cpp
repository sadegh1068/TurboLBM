#include <cctype>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/geometry/interpolated.hpp"
#include "sim/refine/multilevel.hpp"

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

constexpr double kSmooth = 0.95;
constexpr double kLayer = 8.0;
constexpr double kReach = 80.0;
constexpr double kSigma = 0.9 + 1.0e-9;

/* Mixing length of Nikuradse in a pipe or channel of half width R (kappa y at the wall, 0.14 R in the middle); kappa y if no opposite wall is near. */
double mixing_length(double y, double R) {
    if (R >= 0.5 * kReach) return 0.41 * y;
    const double e = 1.0 - std::min(y / R, 1.0), e2 = e * e;
    return 0.41 / 0.4 * R * (0.14 - 0.08 * e2 - 0.06 * e2 * e2);
}

using V3 = std::array<double, 3>;

double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct Hit {
    V3 p{};
    double r = 0.0;
};

struct Plane {
    V3 n{};
    double d = 0.0, rms = 0.0;
};

std::optional<Plane> fit_plane(const std::vector<Hit>& hits, double reach, int dim) {
    V3 mean{};
    double sw = 0.0;
    std::size_t used = 0;
    for (const Hit& h : hits) {
        if (h.r > reach) continue;
        const double w = 1.0 / (h.r * h.r + 0.01);
        for (std::size_t a = 0; a < 3; ++a) mean[a] += w * h.p[a];
        sw += w;
        ++used;
    }
    if (used < static_cast<std::size_t>(dim)) return std::nullopt;
    for (double& v : mean) v /= sw;
    double m[3][3] = {}, v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (const Hit& h : hits) {
        if (h.r > reach) continue;
        const double w = 1.0 / (h.r * h.r + 0.01) / sw;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t b = 0; b < 3; ++b) m[a][b] += w * (h.p[a] - mean[a]) * (h.p[b] - mean[b]);
    }
    if (dim == 2) m[2][2] = 1.0e6;
    for (int sweep = 0; sweep < 30; ++sweep)
        for (std::size_t p = 0; p < 2; ++p)
            for (std::size_t q = p + 1; q < 3; ++q) {
                if (std::fabs(m[p][q]) < 1.0e-15) continue;
                const double th = 0.5 * (m[q][q] - m[p][p]) / m[p][q];
                const double t = (th >= 0.0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (std::size_t k = 0; k < 3; ++k) {
                    const double a = m[k][p], b = m[k][q];
                    m[k][p] = c * a - s * b;
                    m[k][q] = s * a + c * b;
                }
                for (std::size_t k = 0; k < 3; ++k) {
                    const double a = m[p][k], b = m[q][k];
                    m[p][k] = c * a - s * b;
                    m[q][k] = s * a + c * b;
                }
                for (std::size_t k = 0; k < 3; ++k) {
                    const double a = v[k][p], b = v[k][q];
                    v[k][p] = c * a - s * b;
                    v[k][q] = s * a + c * b;
                }
            }
    std::array<std::size_t, 3> o{0, 1, 2};
    std::sort(o.begin(), o.end(), [&](std::size_t a, std::size_t b) { return m[a][a] < m[b][b]; });
    if (m[o[1]][o[1]] < 0.02 * m[dim == 2 ? o[1] : o[2]][dim == 2 ? o[1] : o[2]] || m[o[1]][o[1]] < 1.0e-5) return std::nullopt;
    Plane out;
    out.n = {v[0][o[0]], v[1][o[0]], v[2][o[0]]};
    out.rms = std::sqrt(std::max(m[o[0]][o[0]], 0.0));
    out.d = -dot(out.n, mean);
    if (out.d < 0.0) {
        out.d = -out.d;
        for (double& x : out.n) x = -x;
    }
    for (double& x : out.n)
        if (std::fabs(x) < 1.0e-6) x = 0.0;
    return out;
}

}

/* The shapes are not known after a restart; the module of the running model is. */
bool Simulation::Impl::wall_function_on() const {
    if (std::any_of(geoms.begin(), geoms.end(), [](const GeomDecl& g) { return g.shape.wall_function > 0.0; })) return true;
    if (!engine && !ml_engine) return false;
    const std::vector<std::string>& m = ml_engine ? ml_engine->built_model(0).config.modules : engine->config().modules;
    return std::find(m.begin(), m.end(), "boundary.wall_function") != m.end();
}

bool Simulation::Impl::wall_function_sigma_ok(const std::vector<double>& sigma) { return sigma.size() == 1 && sigma[0] <= kSigma; }

void Simulation::Impl::check_wall_function() const {
    bool any = false;
    for (const GeomDecl& g : geoms) {
        const double h = g.shape.wall_function;
        if (h == 0.0) continue;
        any = true;
        if (!(std::isfinite(h) && h >= 1.0 && h <= 6.0)) throw Error(ErrorKind::Configuration, "BND-21: the sampling distance of a wall function must be 1 to 6 cells");
        if (!g.shape.interpolated || g.kind != "wall") throw Error(ErrorKind::Configuration, "BND-21: a wall function needs a stationary wall with interpolated=True");
    }
    if (!any) return;
    if (n_force > 0) throw Error(ErrorKind::Configuration, "BND-21: a wall function cannot be used together with force=True yet: the force sum does not contain the stress of the law of the wall");
    if (!subgrid_cs || subgrid_model != "wale") throw Error(ErrorKind::Configuration, "BND-21: a wall function needs the subgrid model WALE (Subgrid(\"wale\")): the cells next to the wall get their eddy viscosity through it");
    std::string kind = opt.collision.kind;
    std::transform(kind.begin(), kind.end(), kind.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (kind != "hrr" && kind != "rr") throw Error(ErrorKind::Configuration, "BND-21: a wall function needs the regularised collision (Regularised), not " + opt.collision.kind);
    std::vector<double> sigma{opt.collision.sigma.value_or(0.9)};
    for (const auto& p : params)
        if (p.first == "reg_sigma") sigma = p.second;
    if (kind == "rr" || !wall_function_sigma_ok(sigma)) throw Error(ErrorKind::Configuration, "BND-21: a wall function needs Regularised with sigma of at most 0.9: above that the friction came out 4 to 17 times too high");
}

Simulation::Impl::WmRows Simulation::Impl::wm_rows(const geo::Grid& grid, const std::vector<std::int32_t>& src, const std::array<double, 3>& origin, const std::array<double, 3>& step, const std::array<bool, 3>& wrap, const std::vector<std::array<double, 6>>& covered, const std::array<double, 6>* patch_box) const {
    using P3 = std::array<std::int64_t, 3>;
    const std::array<std::uint32_t, 3>& S = grid.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const auto coord = [&](std::size_t c) { return P3{static_cast<std::int64_t>(c % S[0]), static_cast<std::int64_t>((c / S[0]) % S[1]), static_cast<std::int64_t>(c / (static_cast<std::size_t>(S[0]) * S[1]))}; };
    const auto index = [&](P3 p) -> std::optional<std::size_t> {
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t e = S[a];
            if (p[a] >= 0 && p[a] < e) continue;
            if (!wrap[a]) return std::nullopt;
            p[a] = (p[a] % e + e) % e;
        }
        return static_cast<std::size_t>(p[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(p[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(p[2]));
    };
    const auto wall_of = [&](std::size_t c) { return grid.kind[c] == 1 && src[c] >= 0 ? geoms[static_cast<std::size_t>(src[c])].shape.wall_function : 0.0; };
    const auto fluid = [&](std::size_t c) { return grid.kind[c] == 0 && (grid.open.empty() || grid.open[c] == 0) && (grid.wet.empty() || grid.wet[c] == 0); };
    std::map<std::int32_t, geo::ShapePtr> shapes;
    for (std::size_t i = 0; i < geoms.size(); ++i)
        if (geoms[i].shape.wall_function > 0.0)
            shapes.emplace(static_cast<std::int32_t>(i), geo::for_grid(geoms[i].built, geo::Frame{S, origin, step, geoms[i].shape.si ? std::optional<double>(units->m()) : std::nullopt}));
    WmRows out;
    if (shapes.empty()) return out;

    struct Found {
        std::size_t cell = 0;
        double want = 0.0;
        std::optional<Plane> plane;
    };
    const auto find = [&](std::size_t c, std::vector<Found>& found, WmRows& w) {
        if (!fluid(c)) return;
        const P3 p = coord(c);
        /* a finer patch does the work there; the coarse cells below it only follow */
        for (const std::array<double, 6>& b : covered) {
            bool in = true;
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) {
                const double x = origin[a] + static_cast<double>(p[a]) * step[a];
                in = in && x > b[a] && x < b[a + 3];
            }
            if (in) return;
        }
        double want = 0.0;
        bool mixed = false;
        for (int k = 1; k < lat->q; ++k) {
            const auto& ck = lat->c[static_cast<std::size_t>(k)];
            const auto m = index({p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]});
            if (!m) {
                mixed = true;
                continue;
            }
            if (fluid(*m)) continue;
            const double h = wall_of(*m);
            if (h > 0.0) want = std::max(want, h);
            else mixed = true;
        }
        if (want == 0.0) return;
        ++w.candidates;
        if (mixed) {
            ++w.left_out;
            return;
        }
        std::vector<Hit> hits;
        for (int k = 1; k < lat->q; ++k) {
            const auto& ck = lat->c[static_cast<std::size_t>(k)];
            for (int j = 1; j <= 3; ++j) {
                const auto m = index({p[0] + j * ck[0], p[1] + j * ck[1], p[2] + j * ck[2]});
                if (!m) break;
                if (fluid(*m)) continue;
                if (wall_of(*m) <= 0.0) break;
                const std::int32_t gi = src[*m];
                const P3 q = coord(*m);
                const geo::Vec3 cs{ck[0] * step[0], ck[1] * step[1], ck[2] * step[2]};
                geo::Vec3 xb{};
                for (std::size_t a = 0; a < 3; ++a) xb[a] = origin[a] + static_cast<double>(q[a]) * step[a] - cs[a];
                const double t = j - 1 + geo::link_q(*shapes.at(gi), xb, cs, geoms[static_cast<std::size_t>(gi)].shape.si ? units->m() : 1.0);
                Hit h;
                for (std::size_t a = 0; a < 3; ++a) h.p[a] = t * ck[a];
                h.r = std::sqrt(dot(h.p, h.p));
                hits.push_back(h);
                break;
            }
        }
        std::optional<Plane> pl;
        for (const double reach : {3.0, 2.2, 1.5}) {
            pl = fit_plane(hits, reach, dim);
            if (pl && pl->rms <= 0.1 && pl->d > 0.01 && pl->d < 1.75) break;
            pl.reset();
        }
        found.push_back({c, want, pl});
    };
    const auto build = [&](const Found& q, WmRows& w) {
        const std::size_t c = q.cell;
        const double want = q.want;
        const std::optional<Plane>& pl = q.plane;
        const P3 p = coord(c);
        const V3& n = pl->n;
        double gap = 1.0e9;
        for (double t = 0.5; t < kReach; t += 0.25) {
            const auto m = index({p[0] + std::llround(t * n[0]), p[1] + std::llround(t * n[1]), p[2] + std::llround(t * n[2])});
            if (m && fluid(*m)) continue;
            /* the edge of a patch and an open face are no opposite wall */
            if (m && (grid.kind[*m] == 1 || grid.kind[*m] == 2)) gap = pl->d + t - 0.5;
            break;
        }
        if (patch_box != nullptr) {
            double t = 1.0e9;
            for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a)
                if (std::fabs(n[a]) > 1.0e-6) t = std::min(t, ((n[a] > 0.0 ? (*patch_box)[a + 3] : (*patch_box)[a]) - static_cast<double>(p[a])) / n[a]);
            if (pl->d + t < w.edge && t < (gap < 1.0e8 ? gap - pl->d : 1.0e9)) {
                w.edge = pl->d + t;
                w.edge_cell = c;
            }
        }
        const auto sample_ok = [&](double off) {
            std::int64_t b[3];
            double f[3];
            for (std::size_t a = 0; a < 3; ++a) {
                const double x = off * n[a];
                b[a] = static_cast<std::int64_t>(std::floor(x));
                f[a] = x - static_cast<double>(b[a]);
            }
            for (int c8 = 0; c8 < 8; ++c8) {
                const double wt = ((c8 & 1) ? f[0] : 1.0 - f[0]) * ((c8 & 2) ? f[1] : 1.0 - f[1]) * ((c8 & 4) ? f[2] : 1.0 - f[2]);
                if (wt < 1.0e-6) continue;
                const auto m = index({p[0] + b[0] + (c8 & 1), p[1] + b[1] + ((c8 >> 1) & 1), p[2] + b[2] + ((c8 >> 2) & 1)});
                if (!m || !fluid(*m)) return false;
            }
            return true;
        };
        double off = std::max(0.0, std::min(want, 0.5 * gap) - pl->d);
        while (off > 0.0 && !sample_ok(off)) off = std::max(0.0, off - 0.25);
        double nearer = std::max(0.0, std::min(1.5, 0.5 * gap) - pl->d);
        while (nearer > 0.0 && !sample_ok(nearer)) nearer = std::max(0.0, nearer - 0.25);
        if (pl->d + off < want - 1.0e-9 && pl->d < want) ++w.shortened;
        w.cells.push_back(c);
        w.half_gap.push_back(0.5 * gap);
        w.rows.push_back({static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]), static_cast<float>(pl->d), static_cast<float>(pl->d + off), static_cast<float>(off), static_cast<float>(nearer), 0.0f, 0.0f});
    };

    const std::size_t nt = std::max<std::size_t>(1, std::min<std::size_t>(std::thread::hardware_concurrency(), N));
    std::vector<WmRows> part(nt);
    std::vector<std::vector<Found>> found(nt);
    const auto threads = [&](const auto& job) {
        std::vector<std::exception_ptr> errors(nt);
        const auto guarded = [&](std::size_t j) {
            try {
                job(j);
            } catch (...) {
                errors[j] = std::current_exception();
            }
        };
        std::vector<std::thread> pool;
        try {
            for (std::size_t j = 1; j < nt; ++j) pool.emplace_back(guarded, j);
        } catch (...) {
            for (std::thread& t : pool) t.join();
            throw;
        }
        guarded(0);
        for (std::thread& t : pool) t.join();
        for (const std::exception_ptr& e : errors)
            if (e) std::rethrow_exception(e);
    };
    threads([&](std::size_t j) {
        for (std::size_t c = N * j / nt; c < N * (j + 1) / nt; ++c) find(c, found[j], part[j]);
    });
    std::unordered_map<std::size_t, Plane> planes;
    for (const std::vector<Found>& f : found)
        for (const Found& q : f)
            if (q.plane) planes.emplace(q.cell, *q.plane);
    threads([&](std::size_t j) {
        for (Found& q : found[j]) {
            if (!q.plane) {
                const P3 p = coord(q.cell);
                V3 sum{};
                double dist = 0.0;
                int count = 0;
                std::vector<V3> normals;
                for (int k = 1; k < lat->q; ++k) {
                    const auto& ck = lat->c[static_cast<std::size_t>(k)];
                    const auto m = index({p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]});
                    const auto it = m ? planes.find(*m) : planes.end();
                    if (it == planes.end()) continue;
                    const V3& n = it->second.n;
                    for (std::size_t a = 0; a < 3; ++a) sum[a] += n[a];
                    dist += it->second.d - (ck[0] * n[0] + ck[1] * n[1] + ck[2] * n[2]);
                    normals.push_back(n);
                    ++count;
                }
                const double len = std::sqrt(dot(sum, sum));
                bool agree = count >= 2 && len > 0.0;
                for (const V3& n : normals) agree = agree && dot(n, sum) > 0.95 * len;
                if (agree && dist / count > 0.0 && dist / count < 1.75) q.plane = Plane{{sum[0] / len, sum[1] / len, sum[2] / len}, dist / count, 0.0};
            }
            if (q.plane) build(q, part[j]);
            else ++part[j].left_out;
        }
    });
    for (WmRows& r : part) {
        out.cells.insert(out.cells.end(), r.cells.begin(), r.cells.end());
        out.rows.insert(out.rows.end(), r.rows.begin(), r.rows.end());
        out.half_gap.insert(out.half_gap.end(), r.half_gap.begin(), r.half_gap.end());
        out.candidates += r.candidates;
        out.left_out += r.left_out;
        out.shortened += r.shortened;
        if (r.edge < out.edge) {
            out.edge = r.edge;
            out.edge_cell = r.edge_cell;
        }
    }

    /* wm_lay holds the entry number of the wall cell as a float */
    if (out.cells.size() > 16777216u) throw Error(ErrorKind::Configuration, "BND-21: " + std::to_string(out.cells.size()) + " cells with a wall function in one patch; at most 16777216 are possible");

    /* wall area of each cell (component 7) and the sum of the areas of the wall cells around it (component 8) */
    std::unordered_map<std::uint64_t, std::size_t> entry;
    entry.reserve(out.cells.size() * 2);
    for (std::size_t e = 0; e < out.cells.size(); ++e) {
        entry.emplace(out.cells[e], e);
        const P3 p = coord(out.cells[e]);
        double area = 0.0;
        for (int k = 1; k < lat->q; ++k) {
            const auto& ck = lat->c[static_cast<std::size_t>(k)];
            const auto m = index({p[0] + ck[0], p[1] + ck[1], p[2] + ck[2]});
            if (m && !fluid(*m)) area -= 6.0 * lat->w[static_cast<std::size_t>(k)] * (ck[0] * out.rows[e][0] + ck[1] * out.rows[e][1] + ck[2] * out.rows[e][2]);
        }
        out.rows[e][7] = static_cast<float>(area);
    }
    /* around(e, f): f(weight, entry) for the wall cells around the wall cell e, itself included, with the weights 1-2-1 along each axis */
    const auto around = [&](std::size_t e, const auto& f) {
        const P3 p = coord(out.cells[e]);
        for (int c = 0; c < (dim == 3 ? 27 : 9); ++c) {
            const auto m = index({p[0] + c % 3 - 1, p[1] + (c / 3) % 3 - 1, p[2] + (dim == 3 ? c / 9 - 1 : 0)});
            const auto it = m ? entry.find(*m) : entry.end();
            if (it != entry.end()) f((c % 3 == 1 ? 2.0 : 1.0) * ((c / 3) % 3 == 1 ? 2.0 : 1.0) * (dim == 3 && c / 9 != 1 ? 1.0 : 2.0), it->second);
        }
    };
    /* no wall function at an edge: there the cells around have different normals, and a wall that slides in several directions pushes the fluid */
    std::vector<std::size_t> keep;
    for (std::size_t e = 0; e < out.cells.size(); ++e) {
        double sum = 0.0;
        V3 n{0.0, 0.0, 0.0};
        around(e, [&](double w, std::size_t j) {
            const double a = w * std::max(static_cast<double>(out.rows[j][7]), 0.0);
            sum += a;
            for (std::size_t i = 0; i < 3; ++i) n[i] += a * out.rows[j][i];
        });
        if (out.rows[e][7] > 0.0f && std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) >= kSmooth * sum) keep.push_back(e);
    }
    if (keep.size() < out.cells.size()) {
        out.left_out += out.cells.size() - keep.size();
        for (std::size_t i = 0; i < keep.size(); ++i) {
            out.cells[i] = out.cells[keep[i]];
            out.rows[i] = out.rows[keep[i]];
            out.half_gap[i] = out.half_gap[keep[i]];
        }
        out.cells.resize(keep.size());
        out.rows.resize(keep.size());
        out.half_gap.resize(keep.size());
        entry.clear();
        for (std::size_t e = 0; e < out.cells.size(); ++e) entry.emplace(out.cells[e], e);
    }
    for (std::size_t e = 0; e < out.cells.size(); ++e) {
        double sum = 0.0;
        around(e, [&](double w, std::size_t j) { sum += w * out.rows[j][7]; });
        out.rows[e][8] = static_cast<float>(std::max(sum, 1.0e-3));
    }

    struct Near {
        double side = 0.0, y = 0.0;
        std::size_t entry = 0;
    };
    
    std::unordered_map<std::uint64_t, Near> near;
    near.reserve(out.cells.size() * 5);
    for (std::size_t e = 0; e < out.cells.size(); ++e) {
        const P3 p = coord(out.cells[e]);
        const std::array<float, 9>& r = out.rows[e];
        const V3 n{r[0], r[1], r[2]};
        for (int j = 0; j <= static_cast<int>(kLayer); ++j)
            for (int dz = dim == 3 ? -1 : 0; dz <= (dim == 3 ? 1 : 0); ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const P3 o{std::llround(j * n[0]) + dx, std::llround(j * n[1]) + dy, std::llround(j * n[2]) + dz};
                        const V3 v{static_cast<double>(o[0]), static_cast<double>(o[1]), static_cast<double>(o[2])};
                        const double off = dot(v, n), y = r[3] + off;
                        if (off < 0.0 || y > std::min(kLayer, out.half_gap[e])) continue;
                        const double side = std::sqrt(std::max(dot(v, v) - off * off, 0.0));
                        if (side > 1.0) continue;
                        const auto m = index({p[0] + o[0], p[1] + o[1], p[2] + o[2]});
                        if (!m || !fluid(*m)) continue;
                        bool rim = false;
                        for (std::size_t a = 0; a < static_cast<std::size_t>(dim); ++a) rim = rim || (!wrap[a] && (p[a] + o[a] == 0 || p[a] + o[a] == static_cast<std::int64_t>(S[a]) - 1));
                        if (rim) continue;
                        const auto [it, fresh] = near.try_emplace(*m, Near{side, y, e});
                        if (!fresh && (y < it->second.y - 0.5 || (y < it->second.y + 0.5 && side < it->second.side))) it->second = Near{side, y, e};
                    }
    }
    for (const auto& [c, w] : near) out.layer_cells.push_back(c);
    std::sort(out.layer_cells.begin(), out.layer_cells.end());
    for (const std::uint64_t c : out.layer_cells) {
        const Near& q = near.at(c);
        const double half = out.half_gap[q.entry];
        /* fourth value: factor on wm_y1 and wm_y2, so that the layer leaves at least half of a narrow gap to the resolved flow */
        out.layer.push_back({static_cast<float>(q.y), static_cast<float>(q.entry), static_cast<float>(mixing_length(q.y, half)), static_cast<float>(std::min(1.0, 0.5 * (half + 0.5) / kLayer))});
    }
    return out;
}

std::vector<std::byte> Simulation::Impl::wm_payload(const WmRows& r) {
    const std::size_t E = r.cells.size();
    std::vector<std::byte> out(E * 9 * sizeof(float));
    for (std::size_t e = 0; e < E; ++e)
        for (std::size_t k = 0; k < 9; ++k) std::memcpy(out.data() + (k * E + e) * sizeof(float), &r.rows[e][k], sizeof(float));
    return out;
}

std::vector<std::byte> Simulation::Impl::wm_layer_payload(const WmRows& r) {
    const std::size_t E = r.layer.size();
    std::vector<std::byte> out(E * 4 * sizeof(float));
    for (std::size_t e = 0; e < E; ++e)
        for (std::size_t k = 0; k < 4; ++k) std::memcpy(out.data() + (k * E + e) * sizeof(float), &r.layer[e][k], sizeof(float));
    return out;
}

void Simulation::Impl::wm_note(std::size_t patch, const WmRows& r) {
    wm_text += "boundary.wall_function: patch " + std::to_string(patch) + ": " + std::to_string(r.cells.size()) + " cells of " + std::to_string(r.candidates) + " with links to such a wall; " + std::to_string(r.left_out) +
               " left out (corner, edge, thin gap or a second kind of boundary: plain no-slip there), " + std::to_string(r.shortened) + " with a shortened sampling distance\n";
}

WallFunctionData Simulation::Impl::wall_function_data(std::size_t patch) {
    finalize();
    WallFunctionData out;
    if (patch >= patch_count()) throw Error(ErrorKind::InvalidArgument, "BND-21: patch index out of range");
    std::vector<std::byte> geo_bytes, st_bytes;
    std::vector<std::uint64_t> cells;
    std::array<std::int64_t, 3> S{opt.shape[0], opt.shape[1], opt.shape[2]}, pad{};
    if (ml_engine) {
        cells = ml_engine->driver(patch).user_list_cells("wm_geo");
        for (std::size_t a = 0; a < 3; ++a) {
            S[a] = refine_geoms[patch].shape[a];
            pad[a] = refine_geoms[patch].pad_lo[a];
        }
    } else {
        cells = engine->user_list_cells("wm_geo");
    }
    if (cells.empty()) return out;
    geo_bytes = ml_engine ? ml_engine->driver(patch).sparse_payload("wm_geo") : engine->sparse_payload("wm_geo");
    st_bytes = ml_engine ? ml_engine->driver(patch).sparse_payload("wm_st") : engine->sparse_payload("wm_st");
    for (const std::uint64_t c : cells) {
        const std::int64_t i = static_cast<std::int64_t>(c);
        out.cells.push_back(i % S[0] - pad[0]);
        out.cells.push_back(i / S[0] % S[1] - pad[1]);
        out.cells.push_back(i / (S[0] * S[1]) - pad[2]);
    }
    out.geometry.resize(geo_bytes.size() / sizeof(float));
    out.state.resize(st_bytes.size() / sizeof(float));
    std::memcpy(out.geometry.data(), geo_bytes.data(), geo_bytes.size());
    std::memcpy(out.state.data(), st_bytes.data(), st_bytes.size());
    return out;
}

}
