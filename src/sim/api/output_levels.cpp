#include <cmath>
#include <cstring>

#include "base/error.hpp"
#include "sim/api/impl.hpp"

namespace turbolbm {

namespace out = turbolbm::sim::out;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

std::uint64_t cells_of(const out::AmrBox& b) { return static_cast<std::uint64_t>(b.n[0]) * b.n[1] * b.n[2]; }

}

void Simulation::Impl::write_levels(OutputDecl& o, std::uint64_t t) {
    out::AmrOutput a;
    a.step = t;
    a.dim = dim;
    if (units) a.m_kg_s = std::array<double, 3>{units->m(), units->kg(), units->s()};
    a.levels = {{out::AmrBox{{0, 0, 0}, opt.shape}}};

    std::vector<std::vector<std::size_t>> patches{{0}};   // of each level, in the order of its boxes
    if (amr_state) {
        for (std::uint32_t l = 1; l <= amr_state->opt.levels; ++l) {
            const std::vector<std::array<std::uint32_t, 3>> tiles = amr_tiles(l);
            if (tiles.empty()) break;   // so are the finer levels
            std::vector<out::AmrBox> boxes(tiles.size());
            for (std::size_t b = 0; b < tiles.size(); ++b)
                for (std::size_t axis = 0; axis < static_cast<std::size_t>(dim); ++axis) {
                    boxes[b].n[axis] = 2 * amr_state->opt.block;
                    boxes[b].lo[axis] = tiles[b][axis] * boxes[b].n[axis];
                }
            a.levels.push_back(std::move(boxes));
        }
    } else if (ml_engine) {
        for (std::size_t p = 1; p < patch_count(); ++p) {
            const turbolbm::sim::refine::PatchGeometry& g = ml_engine->geometry(p);
            if (g.level >= a.levels.size()) {
                a.levels.resize(g.level + 1);
                patches.resize(g.level + 1);
            }
            out::AmrBox box;
            box.n = g.interior;
            for (std::size_t axis = 0; axis < static_cast<std::size_t>(dim); ++axis) box.lo[axis] = static_cast<std::uint32_t>(std::llround((g.cell_lo_0[axis] + 0.5) / g.dx));
            a.levels[g.level].push_back(box);
            patches[g.level].push_back(p);
        }
    }

    for (const std::string& name : o.fields) {
        const turbolbm::model::FieldSpec* spec = (ml_engine ? ml_engine->built_model(0).registry.fields : engine->registry()).find(name);
        if (spec == nullptr) throw Error(ErrorKind::InvalidArgument, "IO-16: output field '" + name + "' is not in the model");
        a.fields.push_back({name, spec->components, *output_dim(name)});
    }

    a.values = [this, &a, &patches](std::size_t l, std::size_t n) {
        const out::AmrFieldInfo& info = a.fields[n];
        std::uint64_t total = 0;
        for (const out::AmrBox& b : a.levels[l]) total += cells_of(b);
        std::vector<float> v(total * info.components);
        const auto put = [&](bool f32, std::uint32_t components, const std::vector<std::byte>& bytes, std::uint64_t first, std::uint64_t cells) {
            if (!f32) throw Error(ErrorKind::InvalidArgument, "IO-16: field '" + info.name + "' is not a 32-bit float field");
            if (components != info.components || bytes.size() != cells * components * sizeof(float)) throw Error(ErrorKind::Internal, "IO-16: field '" + info.name + "' has not the size of the boxes of level " + std::to_string(l));
            for (std::uint32_t c = 0; c < components; ++c)
                for (std::uint64_t i = 0; i < cells; ++i) std::memcpy(&v[(first + i) * components + c], bytes.data() + (c * cells + i) * sizeof(float), sizeof(float));
        };
        if (l > 0 && amr_state) {
            const AmrField f = amr_field(info.name, static_cast<std::uint32_t>(l));
            put(f.element == "f32", f.components, f.bytes, 0, total);
            return v;
        }
        std::uint64_t first = 0;
        for (std::size_t b = 0; b < a.levels[l].size(); ++b) {
            fs_prepare_read(info.name);
            const turbolbm::sim::HostArray h = ml_engine ? ml_engine->read_field(patches[l][b], info.name, false) : engine->host(info.name);
            put(h.elem == turbolbm::model::Elem::f32, h.components, h.bytes, first, cells_of(a.levels[l][b]));
            first += cells_of(a.levels[l][b]);
            if (l == 0 && h.valid_time && !a.valid_time) a.valid_time = h.valid_time;
        }
        return v;
    };
    o.writer->write_amr(a);
}

}
