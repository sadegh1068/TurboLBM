#include "sim/api/box_cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <span>
#include <string>

#include "base/error.hpp"
#include "model/program/host_finalise.hpp"
#include "sim/api/impl.hpp"
#include "sim/geometry/faces_detail.hpp"

namespace turbolbm {

namespace geo = turbolbm::sim::geo;
namespace md = turbolbm::model;
namespace rf = turbolbm::sim::refine;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

std::uint8_t face_kind_code(geo::Condition cond) {
    switch (cond) {
        case geo::Condition::wall: return 1;
        case geo::Condition::moving_wall: return 2;
        case geo::Condition::equilibrium: return 3;
        case geo::Condition::pressure: return 4;
        case geo::Condition::open:
        case geo::Condition::wet_velocity:
        case geo::Condition::wet_pressure:
        case geo::Condition::slip:
        case geo::Condition::outflow:
        case geo::Condition::periodic: return 0;
    }
    return 0;
}

}

std::pair<std::array<double, 3>, std::array<double, 3>> frame0(const rf::PatchGeometry& pg, int dim) {
    const std::array<double, 3> origin0 = {
        pg.cell_lo_0[0] + (0.5 - static_cast<double>(pg.pad_lo[0])) * pg.dx,
        pg.cell_lo_0[1] + (0.5 - static_cast<double>(pg.pad_lo[1])) * pg.dx,
        dim == 2 ? 0.0 : (pg.cell_lo_0[2] + (0.5 - static_cast<double>(pg.pad_lo[2])) * pg.dx),
    };
    return {origin0, {pg.dx, pg.dx, dim == 2 ? 1.0 : pg.dx}};
}

void apply_touching_faces(geo::Grid& grid, const rf::PatchGeometry& pg, const std::array<std::uint32_t, 3>& root_shape, const std::vector<geo::FaceSpec>& specs, int dim, std::vector<std::int32_t>* src,
                          std::vector<std::int32_t>* order) {
    if (pg.level == 0) {
        geo::apply_faces(grid, specs);
        if (src != nullptr || order != nullptr) {
            const auto eff = geo::detail::effective_faces_pos(specs);
            geo::detail::for_each_layer_cell(grid.shape, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k, std::size_t c) {
                const geo::FaceSpec* best = geo::detail::resolve_cell(eff, geo::detail::faces_at(grid.shape, i, j, k));
                if (best == nullptr) return;
                if (src != nullptr) (*src)[c] = -1;
                if (order != nullptr) (*order)[c] = static_cast<std::int32_t>(best->order);
            });
        }
        return;
    }
    std::array<const geo::FaceSpec*, 6> eff{};
    for (const geo::FaceSpec& s : specs) {
        const auto fi = static_cast<std::size_t>(s.face);
        if (eff[fi] == nullptr || s.order >= eff[fi]->order) eff[fi] = &s;
    }

    const std::array<std::uint32_t, 3> S = pg.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    const std::size_t D = static_cast<std::size_t>(dim);

    std::vector<std::pair<std::size_t, const geo::FaceSpec*>> active;
    for (std::size_t fi = 0; fi < 6; ++fi) {
        if (fi / 2 >= D || eff[fi] == nullptr) continue;
        if (eff[fi]->cond == geo::Condition::periodic || eff[fi]->cond == geo::Condition::open) continue;
        active.emplace_back(fi, eff[fi]);
    }
    std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
        return a.second->order < b.second->order;
    });

    const auto resolved = geo::detail::effective_faces_pos(specs);
    unsigned moving_faces = 0;
    for (const auto& [fi, sp] : active)
        if (sp->cond == geo::Condition::moving_wall) moving_faces |= 1u << fi;
    const auto faces_on = [&](const std::array<std::uint32_t, 3>& cell) {
        unsigned on = 0;
        for (std::size_t a = 0; a < D; ++a) {
            const double pos0 = pg.cell_lo_0[a] + (static_cast<double>(cell[a]) + 0.5 - static_cast<double>(pg.pad_lo[a])) * pg.dx;
            if (pos0 < 0.5) on |= 1u << (2 * a);
            if (pos0 > static_cast<double>(root_shape[a]) - 1.5) on |= 1u << (2 * a + 1);
        }
        return on;
    };

    for (const auto& [fi, sp] : active) {
        const std::size_t axis = fi / 2;
        const bool high = (fi % 2) == 1;
        const std::uint8_t kcode = face_kind_code(sp->cond);
        const double hi_thresh = static_cast<double>(root_shape[axis]) - 1.5;

        for (std::uint32_t z = 0; z < S[2]; ++z) {
            for (std::uint32_t y = 0; y < S[1]; ++y) {
                for (std::uint32_t x = 0; x < S[0]; ++x) {
                    const std::uint32_t c = (axis == 0) ? x : (axis == 1 ? y : z);
                    const double pos0 = pg.cell_lo_0[axis] + (static_cast<double>(c) + 0.5 - static_cast<double>(pg.pad_lo[axis])) * pg.dx;
                    const bool in_band = high ? (pos0 > hi_thresh) : (pos0 < 0.5);
                    if (!in_band) continue;
                    const unsigned on = moving_faces != 0 ? faces_on({x, y, z}) : 0u;
                    const bool tangential = (on & moving_faces) != 0 && geo::detail::moving_walls_tangential(resolved, on);
                    if (tangential && geo::detail::resolve_cell(resolved, on)->face != sp->face) continue;
                    const bool at_rest = tangential && sp->cond == geo::Condition::moving_wall && geo::detail::moving_walls_differ(resolved, on);
                    const std::size_t n = x + static_cast<std::size_t>(S[0]) * (y + static_cast<std::size_t>(S[1]) * z);
                    grid.kind[n] = kcode;
                    grid.user[n] = 0;
                    if (src != nullptr) (*src)[n] = -1;
                    if (order != nullptr) (*order)[n] = static_cast<std::int32_t>(sp->order);
                    if (!grid.open.empty()) grid.open[n] = 0;
                    if (sp->cond == geo::Condition::moving_wall || sp->cond == geo::Condition::equilibrium) {
                        for (std::size_t a = 0; a < D; ++a) grid.u[a * N + n] = at_rest ? 0.0f : static_cast<float>(sp->velocity[a]);
                    }
                    if (sp->cond == geo::Condition::equilibrium || sp->cond == geo::Condition::pressure) {
                        grid.rho[n] = static_cast<float>(sp->density);
                    }
                }
            }
        }
    }
}

std::vector<std::byte> pack_celltypes(const md::CelltypeLayout& layout, const geo::Grid& grid, const std::vector<std::uint8_t>& tfixed) {
    const std::size_t N = grid.kind.size();
    const md::BitGroup* kg = layout.find("kind");
    const md::BitGroup* ug = layout.find("user");
    const md::BitGroup* og = grid.open.empty() ? nullptr : layout.find("open");
    const md::BitGroup* tkg = !tfixed.empty() ? layout.find("thermal_kind") : nullptr;
    if (!tfixed.empty() && tkg == nullptr) throw Error(ErrorKind::Internal, "IO-29: the thermal model has no cell-type group `thermal_kind`");
    const std::uint32_t kind_code[5] = {0u, kg->code("wall"), kg->code("moving_wall"), kg->code("equilibrium"), kg->code("pressure")};
    std::uint32_t user_code[4] = {0u, 0u, 0u, 0u};
    if (ug != nullptr) {
        for (unsigned u = 1; u <= 3; ++u) user_code[u] = ug->code("u" + std::to_string(u));
    }
    const std::size_t w = md::elem_bytes(layout.elem());
    std::vector<std::byte> words(N * w);
    for (std::size_t n = 0; n < N; ++n) {
        std::uint32_t word = kind_code[grid.kind[n]];
        if (og != nullptr && grid.open[n] != 0) word |= og->code("set");
        if (grid.user[n] != 0 && ug != nullptr) word |= user_code[grid.user[n]];
        if (tkg != nullptr) word |= tkg->code(tfixed[n] != 0 ? "fixed" : "adiabatic");
        std::memcpy(words.data() + n * w, &word, w);
    }
    return words;
}

/* The cells of a patch grid inside a shape. Ghost cells beyond a periodic end take the shape at the cells that they stand for. The result for a mesh that is not watertight depends on its ray axis: it is one for
   the whole grid, and so is the note. */
std::vector<std::uint8_t> Simulation::Impl::shape_cells(const GeomDecl& g, const rf::PatchGeometry& pg, std::vector<geo::MeshNote>* notes, bool of_level) const {
    const std::size_t D = static_cast<std::size_t>(dim);
    const std::array<bool, 3> per = periodic_axes();
    struct Part {  // cells [at, at + n) of an axis, whose centres `shift` moves into the domain [-0.5, extent - 0.5)
        std::uint32_t at = 0, n = 0;
        double shift = 0.0;
    };
    const auto [origin, step] = frame0(pg, dim);
    std::array<std::vector<Part>, 3> parts;
    for (std::size_t a = 0; a < 3; ++a) {
        if (a >= D || !per[a]) {
            parts[a] = {Part{0, pg.shape[a], 0.0}};
            continue;
        }
        const double extent = static_cast<double>(opt.shape[a]);
        for (std::uint32_t c = 0; c < pg.shape[a]; ++c) {
            const double shift = -extent * std::floor((origin[a] + static_cast<double>(c) * step[a] + 0.5) / extent);
            if (parts[a].empty() || parts[a].back().shift != shift) parts[a].push_back(Part{c, 0, shift});
            ++parts[a].back().n;
        }
    }
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(pg.shape[0]) * pg.shape[1] * pg.shape[2], 0);
    const bool whole = parts[0].size() == 1 && parts[1].size() == 1 && parts[2].size() == 1;
    for (const Part& pz : parts[2])
        for (const Part& py : parts[1])
            for (const Part& px : parts[0]) {
                const std::array<std::uint32_t, 3> n3 = {px.n, py.n, pz.n};
                const std::array<double, 3> first = {origin[0] + static_cast<double>(px.at) * step[0] + px.shift, origin[1] + static_cast<double>(py.at) * step[1] + py.shift, origin[2] + static_cast<double>(pz.at) * step[2] + pz.shift};
                const std::array<const Part*, 3> own = {&px, &py, &pz};
                std::array<std::vector<geo::CellRange>, 3> ranges;
                for (std::size_t a = 0; a < 3 && !whole; ++a)
                    for (const Part& q : parts[a]) ranges[a].push_back({static_cast<double>(q.at) - static_cast<double>(own[a]->at) + (q.shift - own[a]->shift) / step[a], q.n});
                std::vector<geo::MeshNote> found;
                const std::vector<std::uint8_t> part = geo::rasterise_mapped(*g.built, n3, first, step, g.shape.si ? std::optional<double>(units->m()) : std::nullopt, of_level ? 1 : 0, notes != nullptr ? &found : nullptr, ranges, of_level ? whole_level(first, step) : std::nullopt);
                if (notes != nullptr && notes->empty())
                    for (const geo::MeshNote& f : found) notes->push_back({f.mesh, f.axis, 0, {}, f.repair});
                for (std::size_t m = 0; m < found.size(); ++m) {
                    const auto w = static_cast<std::size_t>(found[m].axis);
                    if (found[m].columns == 0 || own[w] != &parts[w].front()) continue;   // the parts along the rays share their columns
                    const std::array<std::uint32_t, 2> at = {found[m].first[0] + own[(w + 1) % 3]->at, found[m].first[1] + own[(w + 2) % 3]->at};
                    geo::MeshNote& sum = (*notes)[m];
                    if (sum.columns == 0 || at[1] < sum.first[1] || (at[1] == sum.first[1] && at[0] < sum.first[0])) sum.first = at;
                    sum.columns += found[m].columns;
                }
                for (std::size_t m = 0; m < part.size(); ++m) {
                    const std::size_t x = px.at + m % n3[0], y = py.at + (m / n3[0]) % n3[1], z = pz.at + m / (static_cast<std::size_t>(n3[0]) * n3[1]);
                    mask[x + pg.shape[0] * (y + static_cast<std::size_t>(pg.shape[1]) * z)] = part[m];
                }
            }
    return mask;
}

void Simulation::Impl::stamp_thermal(const rf::PatchGeometry& pg, const geo::Grid& grid, const std::vector<std::int32_t>& gsrc, const std::vector<std::int32_t>& order, std::vector<std::uint8_t>& tfixed, std::vector<float>* Tfield) const {
    const std::size_t N = grid.kind.size();
    tfixed.assign(N, 0);
    for (std::size_t n = 0; n < N; ++n) {
        if (grid.kind[n] != 1 && grid.kind[n] != 2) continue;
        const std::int32_t g = gsrc[n];
        if (g >= 0 && geoms[static_cast<std::size_t>(g)].temperature) {
            tfixed[n] = 1;
            if (Tfield != nullptr) (*Tfield)[n] = static_cast<float>(*geoms[static_cast<std::size_t>(g)].temperature);
        }
    }
    for (std::size_t n = 0; n < N; ++n) {
        if (order[n] < 0) continue;
        const FaceDecl& fd = faces[static_cast<std::size_t>(order[n])];
        tfixed[n] = 0;
        if (!fd.cond.temperature) continue;
        if (grid.kind[n] == 1 || grid.kind[n] == 2) tfixed[n] = 1;
        if (Tfield != nullptr) (*Tfield)[n] = static_cast<float>(*fd.cond.temperature);
    }
    const std::array<std::uint32_t, 3>& S = pg.shape;
    const turbolbm::Lattice& lg = turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7");
    for (std::size_t n = 0; n < N; ++n) {
        if (grid.kind[n] != 1 || tfixed[n] == 0) continue;
        const std::int64_t p[3] = {static_cast<std::int64_t>(n % S[0]), static_cast<std::int64_t>((n / S[0]) % S[1]), static_cast<std::int64_t>(n / (static_cast<std::size_t>(S[0]) * S[1]))};
        int own = 0, across = 0;
        for (int k = 1; k < lg.q; ++k) {
            std::int64_t q[3];
            bool wrapped = false;
            for (std::size_t a = 0; a < 3; ++a) {
                const std::int64_t ext = S[a];
                q[a] = p[a] + lg.c[static_cast<std::size_t>(k)][a];
                if (q[a] < 0 || q[a] >= ext) {
                    wrapped = wrapped || (q[a] < 0 && pg.pad_hi[a] > 0) || (q[a] >= ext && pg.pad_lo[a] > 0);
                    q[a] = ((q[a] % ext) + ext) % ext;
                }
            }
            const std::size_t m = static_cast<std::size_t>(q[0]) + static_cast<std::size_t>(S[0]) * (static_cast<std::size_t>(q[1]) + static_cast<std::size_t>(S[1]) * static_cast<std::size_t>(q[2]));
            if (grid.kind[m] != 0) continue;
            (wrapped ? across : own)++;
        }
        if (own == 0 && across > 0) tfixed[n] = 0;
    }
}

std::optional<geo::Frame::Whole> Simulation::Impl::whole_level(const std::array<double, 3>& origin, const std::array<double, 3>& step) const {
    geo::Frame::Whole w;
    for (std::size_t a = 0; a < 3; ++a) {
        const bool used = a < static_cast<std::size_t>(dim);
        w.dims[a] = used ? static_cast<std::uint32_t>(std::llround(static_cast<double>(opt.shape[a]) / step[a])) : 1u;
        w.origin[a] = used ? -0.5 + 0.5 * step[a] : origin[a];   /* exact, as the steps are powers of two */
        w.first[a] = used ? std::llround((origin[a] - w.origin[a]) / step[a]) : 0;
    }
    return w;
}

/* The cells of a box of an adaptive level, which may reach beyond the domain: over a periodic end the cells that they stand for, else walls. The layer of the face lies between these and the inside, so no fluid cell reads them. */
geo::Grid Simulation::Impl::box_grid(const rf::PatchGeometry& pg, std::vector<std::int32_t>* src, std::vector<std::int32_t>* order, std::vector<geo::MeshNote>* notes) const {
    const std::size_t D = static_cast<std::size_t>(dim);
    const std::array<std::uint32_t, 3>& S = pg.shape;
    const std::size_t N = static_cast<std::size_t>(S[0]) * S[1] * S[2];
    geo::Grid grid;
    grid.shape = S;
    grid.dim = static_cast<std::uint32_t>(dim);
    grid.kind.assign(N, 0);
    grid.user.assign(N, 0);
    grid.rho.assign(N, 1.0f);
    grid.u.assign(D * N, 0.0f);
    if (src != nullptr) src->assign(N, -1);
    if (order != nullptr) order->assign(N, -1);
    for (const Op& op : ops) {
        if (!op.geometry) continue;
        const GeomDecl& g = geoms[op.index];
        std::vector<geo::MeshNote> found;
        const std::vector<std::uint8_t> mask = shape_cells(g, pg, notes != nullptr ? &found : nullptr, true);
        for (std::size_t n = 0; n < N; ++n) {
            if (!mask[n]) continue;
            grid.kind[n] = g.kind == "moving_wall" ? 2 : 1;
            if (src != nullptr) (*src)[n] = static_cast<std::int32_t>(op.index);
        }
        if (notes != nullptr) notes->insert(notes->end(), found.begin(), found.end());
    }
    std::vector<geo::FaceSpec> specs;
    for (const FaceDecl& f : faces) specs.push_back(f.spec);
    apply_touching_faces(grid, pg, opt.shape, specs, dim, src, order);
    const std::array<bool, 3> per = periodic_axes();
    const auto [origin, step] = frame0(pg, dim);
    for (std::size_t a = 0; a < D; ++a) {
        if (per[a]) continue;
        for (std::size_t n = 0; n < N; ++n) {
            const std::size_t c = a == 0 ? n % S[0] : a == 1 ? (n / S[0]) % S[1] : n / (static_cast<std::size_t>(S[0]) * S[1]);
            const double x = origin[a] + static_cast<double>(c) * step[a];
            if (x < -0.5 || x > static_cast<double>(opt.shape[a]) - 0.5) grid.kind[n] = 1;
        }
    }
    return grid;
}

/* The final cell types of such a box, with the tags of the cells next to a wall. `of_box`: the registry of the model on a block of this shape. The neighbours wrap at the ends of the box, so the tags of its outermost layer may be wrong. */
std::vector<std::byte> Simulation::Impl::box_celltypes(const rf::PatchGeometry& pg, const turbolbm::sim::BuiltModel& built, const md::ModelRegistry& of_box, std::vector<geo::MeshNote>* notes) const {
    if (of_box.fields.block().padded() != pg.shape) throw Error(ErrorKind::Internal, "box_celltypes: the registry is for a block of another shape");
    std::vector<std::int32_t> src, order;
    const geo::Grid grid = box_grid(pg, &src, &order, notes);
    std::vector<std::uint8_t> tfixed;
    if (thermal_on()) stamp_thermal(pg, grid, src, order, tfixed, nullptr);
    const md::CelltypeLayout& layout = built.registry.celltypes;
    std::vector<std::byte> words = pack_celltypes(layout, grid, tfixed);
    const std::size_t N = grid.kind.size(), w = md::elem_bytes(layout.elem());
    std::vector<std::uint64_t> all(N);
    std::iota(all.begin(), all.end(), std::uint64_t{0});
    md::host_retag({*built.modules, built.active, of_box, built.config, std::span<const std::byte>(words), {}}, words, all);

    const md::BitGroup* adj = layout.find("wall_adjacent");
    if (adj == nullptr) return words;
    const auto word = [&](std::size_t n) {
        std::uint32_t v = 0;
        std::memcpy(&v, words.data() + n * w, w);
        return v;
    };
    std::vector<std::uint8_t> tag(N, 0);
    const std::array<std::int64_t, 3> S = {pg.shape[0], pg.shape[1], pg.shape[2]};
    for (const md::SetKinds& kinds : built.registry.kinds) {
        const turbolbm::Lattice& l = kinds.set == "g" ? turbolbm::lattice(dim == 2 ? "d2q5" : "d3q7") : *lat;
        std::vector<std::uint8_t> solid(N);
        for (std::size_t n = 0; n < N; ++n) solid[n] = md::is_wall_like(kinds, layout, word(n)) ? 1 : 0;
        for (std::size_t n = 0; n < N; ++n) {
            if (tag[n] != 0 || !md::is_updated(kinds, layout, word(n))) continue;
            const std::int64_t i = static_cast<std::int64_t>(n), x = i % S[0], y = (i / S[0]) % S[1], z = i / (S[0] * S[1]);
            for (int k = 1; k < l.q && tag[n] == 0; ++k) {
                const auto& c = l.c[static_cast<std::size_t>(k)];
                tag[n] = solid[static_cast<std::size_t>((x + c[0] + S[0]) % S[0] + S[0] * ((y + c[1] + S[1]) % S[1] + S[1] * ((z + c[2] + S[2]) % S[2])))];
            }
        }
    }
    for (std::size_t n = 0; n < N; ++n) {
        if (tag[n] == 0) continue;
        const std::uint32_t v = word(n) | adj->code("set");
        std::memcpy(words.data() + n * w, &v, w);
    }
    return words;
}

}
