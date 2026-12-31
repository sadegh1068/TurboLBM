#include "model/program/boundary_checks.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

namespace {

constexpr double kLimit = 0.5;

struct ClassCount {
    const char* label;
    bool active = false;
    std::uint32_t code = 0;
    std::uint64_t count = 0;
    std::array<std::uint32_t, 3> first{0, 0, 0};
    std::uint64_t first_index = 0;
};

template <class W>
void scan(const BlockGeometry& block, const std::byte* words, std::uint32_t mask, const std::byte* u, std::uint32_t dim, std::uint64_t stride,
          std::array<ClassCount, 3>& cls, double& u_max) {
    for (std::uint32_t z = 0; z < block.owned[2]; ++z)
        for (std::uint32_t y = 0; y < block.owned[1]; ++y)
            for (std::uint32_t x = 0; x < block.owned[0]; ++x) {
                const std::uint64_t i = block.owned_index(x, y, z);
                W w;
                std::memcpy(&w, words + i * sizeof(W), sizeof(W));
                const std::uint32_t kind = static_cast<std::uint32_t>(w) & mask;
                ClassCount* c = nullptr;
                for (ClassCount& k : cls)
                    if (k.active && k.code == kind) c = &k;
                if (c == nullptr) continue;
                double s = 0.0;
                for (std::uint32_t a = 0; a < dim; ++a) {
                    float f;
                    std::memcpy(&f, u + (a * stride + i) * sizeof(float), sizeof(float));
                    const double v = static_cast<double>(f);
                    s += v * v;
                }
                const double speed = std::sqrt(s);
                if (speed > u_max) u_max = speed;
                if (speed > kLimit) {
                    if (c->count == 0 || i < c->first_index) {
                        c->first = {x, y, z};
                        c->first_index = i;
                    }
                    ++c->count;
                }
            }
}

template <class W>
void scan_pressure(const BlockGeometry& block, const std::byte* words, std::uint32_t mask, std::uint32_t fluid, std::uint32_t pressure,
                   const std::vector<std::array<int, 3>>& offsets, std::uint64_t& count, std::array<std::uint32_t, 3>& first) {
    std::uint64_t first_index = 0;
    const std::array<std::uint32_t, 3> pad = block.pad();
    auto kind_at = [&](std::uint64_t i) {
        W w;
        std::memcpy(&w, words + i * sizeof(W), sizeof(W));
        return static_cast<std::uint32_t>(w) & mask;
    };
    for (std::uint32_t z = 0; z < block.owned[2]; ++z)
        for (std::uint32_t y = 0; y < block.owned[1]; ++y)
            for (std::uint32_t x = 0; x < block.owned[0]; ++x) {
                if (kind_at(block.owned_index(x, y, z)) != pressure) continue;
                const std::int64_t c[3] = {x, y, z};
                bool open = false;
                for (const std::array<int, 3>& o : offsets) {
                    std::uint64_t j = 0;
                    bool inside = true;
                    for (std::size_t a = 0; a < 3 && inside; ++a) {
                        const std::int64_t n = block.owned[a];
                        std::int64_t p = c[a] + o[a];
                        if (!block.split[a]) p = ((p % n) + n) % n;
                        else if (p < -static_cast<std::int64_t>(pad[a]) || p >= n + static_cast<std::int64_t>(pad[a])) inside = false;
                        if (inside) j += block.axis_index(static_cast<int>(a), static_cast<std::uint32_t>(p + static_cast<std::int64_t>(pad[a])));
                    }
                    if (inside && kind_at(j) == fluid) {
                        open = true;
                        break;
                    }
                }
                if (open) continue;
                const std::uint64_t i = block.owned_index(x, y, z);
                if (count == 0 || i < first_index) {
                    first = {x, y, z};
                    first_index = i;
                }
                ++count;
            }
}

}

void boundary_checks(const FinaliseInput& in, std::span<const std::byte> celltype, const FieldCache& field, std::vector<HostWarning>& warnings, double* u_max_out) {
    std::string set;
    for (const Module* m : in.active.modules) {
        for (const std::string& p : m->provides)
            if (set.empty() && p.rfind("velocity:", 0) == 0) set = p.substr(9);
    }
    if (set.empty()) return;
    int dim = 0;
    for (const Module* m : in.active.modules)
        for (const SetDecl& s : m->sets)
            if (s.name == set) dim = turbolbm::lattice(s.lattice).dim;
    if (dim == 0) return;

    const CelltypeLayout& layout = in.registry.celltypes;
    const BitGroup* kind = layout.find("kind");
    const FieldSpec* uf = in.registry.fields.find("u");
    if (kind == nullptr || uf == nullptr) return;
    auto enabled = [&](std::string_view name) {
        for (const Module* m : in.active.modules)
            if (m->name == name) return true;
        return false;
    };

    std::array<ClassCount, 3> cls{{{"initial velocity"}, {"moving-wall velocity"}, {"equilibrium-boundary velocity"}}};
    cls[0].active = true;
    cls[0].code = kind->code("fluid");
    cls[1].active = enabled("boundary.moving_wall");
    if (cls[1].active) cls[1].code = kind->code("moving_wall");
    cls[2].active = enabled("boundary.equilibrium");
    if (cls[2].active) cls[2].code = kind->code("equilibrium");

    const BlockGeometry& block = in.registry.fields.block();
    const std::uint64_t cells_padded = block.cells_padded();
    const std::vector<std::byte>& bytes = field("u");
    const std::uint32_t comps = static_cast<std::uint32_t>(dim) < uf->components ? static_cast<std::uint32_t>(dim) : uf->components;
    if (bytes.size() < 4ull * uf->components * cells_padded)
        throw Error(ErrorKind::InvalidArgument, "boundary_checks: the buffer of 'u' has " + std::to_string(bytes.size()) + " bytes, " + std::to_string(4ull * uf->components * cells_padded) + " expected");
    const std::byte* u = bytes.data();

    const std::size_t width = elem_bytes(layout.elem());
    double u_max = 0.0;
    if (width == 1) scan<std::uint8_t>(block, celltype.data(), kind->mask(), u, comps, cells_padded, cls, u_max);
    else if (width == 2) scan<std::uint16_t>(block, celltype.data(), kind->mask(), u, comps, cells_padded, cls, u_max);
    else scan<std::uint32_t>(block, celltype.data(), kind->mask(), u, comps, cells_padded, cls, u_max);
    if (u_max_out != nullptr) *u_max_out = u_max;

    for (const ClassCount& c : cls)
        if (c.count != 0)
            warnings.push_back({"CORE-19", std::string("[CORE-19] ") + c.label + ": |u| > 0.5 in " + std::to_string(c.count) + " cell(s), first at (" + std::to_string(c.first[0]) + ", " +
                                               std::to_string(c.first[1]) + ", " + std::to_string(c.first[2]) + ")"});

    if (enabled("boundary.pressure")) {
        std::vector<std::array<int, 3>> offsets;
        for (const Module* m : in.active.modules)
            for (const SetDecl& s : m->sets)
                if (s.name == set)
                    for (const auto& c : turbolbm::lattice(s.lattice).c)
                        if (c[0] != 0 || c[1] != 0 || c[2] != 0) offsets.push_back({c[0], c[1], c[2]});
        std::uint64_t count = 0;
        std::array<std::uint32_t, 3> first{0, 0, 0};
        const std::uint32_t fluid = kind->code("fluid"), pressure = kind->code("pressure");
        if (width == 1) scan_pressure<std::uint8_t>(block, celltype.data(), kind->mask(), fluid, pressure, offsets, count, first);
        else if (width == 2) scan_pressure<std::uint16_t>(block, celltype.data(), kind->mask(), fluid, pressure, offsets, count, first);
        else scan_pressure<std::uint32_t>(block, celltype.data(), kind->mask(), fluid, pressure, offsets, count, first);
        if (count != 0)
            warnings.push_back({"CORE-31", "[CORE-31] " + std::to_string(count) + " pressure cell(s) without a fluid neighbour (inert), first at (" + std::to_string(first[0]) + ", " +
                                               std::to_string(first[1]) + ", " + std::to_string(first[2]) + ")"});
    }
}

}
