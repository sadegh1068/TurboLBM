#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <vector>

namespace turbolbm_m63 {

struct TriRec {
    std::uint32_t cell = 0, index = 0;
    std::array<float, 9> v{};
};

template <class Scn>
void enable_iso(Scn& rs, float isovalue, const std::array<float, 3>& colour, bool emit_triangles) {
    if constexpr (requires { rs.isosurface; }) {
        using T = typename std::decay_t<decltype(rs.isosurface)>::value_type;
        T s{};
        s.isovalue = isovalue;
        s.colour = colour;
        s.emit_triangles = emit_triangles;
        rs.isosurface = s;
    } else {
        FAIL("interface missing: device: RasterScene::isosurface (std::optional<IsoSurface>, tests/l0/render_isosurface/m6_3_iface.hpp (1))");
    }
}

template <class Out>
std::vector<std::vector<TriRec>> iso_records(const Out& out) {
    if constexpr (requires { last_iso_triangles(out); }) {
        std::vector<std::vector<TriRec>> r;
        for (const auto& blk : last_iso_triangles(out)) {
            std::vector<TriRec> one;
            one.reserve(blk.size());
            for (const auto& t : blk) {
                TriRec x;
                x.cell = t.cell;
                x.index = t.index;
                for (int k = 0; k < 9; ++k) x.v[static_cast<std::size_t>(k)] = t.v[static_cast<std::size_t>(k)];
                one.push_back(x);
            }
            r.push_back(std::move(one));
        }
        return r;
    } else {
        FAIL("interface missing: device: sim::api::last_iso_triangles(const ImageOutputs&) in images_test.hpp (tests/l0/render_isosurface/m6_3_iface.hpp (2))");
        return {};
    }
}

}
