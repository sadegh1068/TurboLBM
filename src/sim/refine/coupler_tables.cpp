#include "sim/refine/coupler.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace turbolbm::sim::refine {

namespace {

std::uint32_t wrap_host(int v, std::uint32_t n) {
    int r = v % static_cast<int>(n);
    if (r < 0) r += static_cast<int>(n);
    return static_cast<std::uint32_t>(r);
}

}

CouplerTables build_coupler_tables(const CouplerSpec& sp) {
    const int dim = sp.lat->dim;
    const int stencil_n = (dim == 3) ? 27 : 9;

    const std::uint32_t fx = sp.shape_f[0], fy = sp.shape_f[1], fz = sp.shape_f[2];
    const std::uint32_t ix_lo = sp.pad_lo[0], ix_hi = fx - sp.pad_hi[0];
    const std::uint32_t iy_lo = sp.pad_lo[1], iy_hi = fy - sp.pad_hi[1];
    const std::uint32_t iz_lo = sp.pad_lo[2], iz_hi = fz - sp.pad_hi[2];
    const std::uint64_t nxc = sp.shape_c[0], nyc = sp.shape_c[1];

    const auto pack_coarse = [&](std::uint32_t cx, std::uint32_t cy, std::uint32_t cz) -> std::uint64_t {
        return static_cast<std::uint64_t>(cx) + nxc * (static_cast<std::uint64_t>(cy) + nyc * static_cast<std::uint64_t>(cz));
    };

    const auto map_coarse_axis = [&](int v, int axis, std::uint32_t& out_u) -> bool {
        const auto s = static_cast<std::size_t>(axis);
        const std::uint32_t N = sp.shape_c[s];
        if (sp.periodic_c[s]) {
            out_u = wrap_host(v, N);
            return true;
        }
        if (v < 0 || v >= static_cast<int>(N)) return false;
        out_u = static_cast<std::uint32_t>(v);
        return true;
    };

    CouplerTables t;
    std::vector<std::uint32_t>& ghosts = t.ghosts;
    std::vector<std::array<int, 3>> unique_parents;
    std::unordered_map<std::uint64_t, std::uint32_t> parent_map;

    for (std::uint32_t z = 0; z < fz; ++z) {
        const bool gz = (z < iz_lo || z >= iz_hi);
        for (std::uint32_t y = 0; y < fy; ++y) {
            const bool gy = gz || (y < iy_lo || y >= iy_hi);
            for (std::uint32_t x = 0; x < fx; ++x) {
                if (!(gy || x < ix_lo || x >= ix_hi)) continue;
                const int rx = static_cast<int>(x) - static_cast<int>(sp.pad_lo[0]);
                const int ry = static_cast<int>(y) - static_cast<int>(sp.pad_lo[1]);
                const int dcx = (rx >= 0) ? (rx / 2) : ((rx - 1) / 2);
                const int dcy = (ry >= 0) ? (ry / 2) : ((ry - 1) / 2);
                const int ic = static_cast<int>(sp.lo[0]) + dcx;
                const int jc = static_cast<int>(sp.lo[1]) + dcy;
                int kc = 0;
                if (dim == 3) {
                    const int rz = static_cast<int>(z) - static_cast<int>(sp.pad_lo[2]);
                    const int dcz = (rz >= 0) ? (rz / 2) : ((rz - 1) / 2);
                    kc = static_cast<int>(sp.lo[2]) + dcz;
                }

                const std::uint64_t kx = static_cast<std::uint64_t>(ic + 4);
                const std::uint64_t ky = static_cast<std::uint64_t>(jc + 4);
                const std::uint64_t kz = static_cast<std::uint64_t>(kc + 4);
                const std::uint64_t pkey = kx + (nxc + 8) * (ky + (nyc + 8) * kz);
                auto [it, inserted] = parent_map.emplace(pkey, static_cast<std::uint32_t>(unique_parents.size()));
                if (inserted) unique_parents.push_back({ic, jc, kc});

                ghosts.push_back(x);
                ghosts.push_back(y);
                ghosts.push_back(z);
                ghosts.push_back(it->second);
            }
        }
    }
    t.parent_count = unique_parents.size();

    std::vector<std::uint32_t>& snap_cells = t.snap_cells;
    std::unordered_map<std::uint64_t, std::int32_t> snap_map;
    std::vector<std::int32_t>& parent_stencil = t.parent_stencil;
    parent_stencil.assign(t.parent_count * static_cast<std::size_t>(stencil_n), -1);

    const int dz_lo = (dim == 3) ? -1 : 0;
    const int dz_hi = (dim == 3) ? 1 : 0;
    for (std::size_t p = 0; p < t.parent_count; ++p) {
        const auto [ic, jc, kc] = unique_parents[p];
        for (int dz = dz_lo; dz <= dz_hi; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int sidx = (dim == 3) ? (((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1))
                                                : ((dy + 1) * 3 + (dx + 1));
                    std::uint32_t cx = 0, cy = 0, cz = 0;
                    if (!map_coarse_axis(ic + dx, 0, cx)) continue;
                    if (!map_coarse_axis(jc + dy, 1, cy)) continue;
                    if (dim == 3) {
                        if (!map_coarse_axis(kc + dz, 2, cz)) continue;
                    }
                    const std::uint64_t key = pack_coarse(cx, cy, cz);
                    auto [it, inserted] = snap_map.emplace(key, static_cast<std::int32_t>(snap_cells.size() / 4));
                    if (inserted) {
                        snap_cells.push_back(cx);
                        snap_cells.push_back(cy);
                        snap_cells.push_back(cz);
                        snap_cells.push_back(0u);
                    }
                    parent_stencil[p * static_cast<std::size_t>(stencil_n) + static_cast<std::size_t>(sidx)] = it->second;
                }
            }
        }
    }
    return t;
}

std::vector<std::uint32_t> edge_cells(const CouplerSpec& sp) {
    struct At {
        std::uint32_t cell;
        bool inside;  // two rows or more inside the box
    };
    std::array<std::vector<At>, 3> at;
    for (std::size_t a = 0; a < 3; ++a) {
        const int n = static_cast<int>(sp.shape_c[a]), lo = static_cast<int>(sp.lo[a]), hi = static_cast<int>(sp.hi[a]);
        const int below = sp.pad_lo[a] > 0 ? 2 : 0, above = sp.pad_hi[a] > 0 ? 2 : 0;
        std::vector<int> place(static_cast<std::size_t>(n), -1);  // a box that nearly fills a periodic axis reaches a cell from both ends
        for (int v = lo - below; v < hi + above; ++v) {
            if (!sp.periodic_c[a] && (v < 0 || v >= n)) continue;
            const std::uint32_t cell = wrap_host(v, sp.shape_c[a]);
            const bool inside = v >= lo + below && v < hi - above;
            if (place[cell] < 0) {
                place[cell] = static_cast<int>(at[a].size());
                at[a].push_back({cell, inside});
            } else {
                At& before = at[a][static_cast<std::size_t>(place[cell])];
                before.inside = before.inside && inside;
            }
        }
    }
    std::vector<std::uint32_t> out;
    for (const At& z : at[2])
        for (const At& y : at[1])
            for (const At& x : at[0])
                if (!(x.inside && y.inside && z.inside)) out.insert(out.end(), {x.cell, y.cell, z.cell, 0u});
    return out;
}

}
