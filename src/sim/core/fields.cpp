#include "sim/core/fields.hpp"

#include <algorithm>
#include <cstring>

#include "base/error.hpp"
#include "model/assembler/bricks.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::sim {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

bool is_name(const model::FieldSpec& f) {
    return f.name == "celltype" || f.kind == model::FieldKind::scalar || f.kind == model::FieldKind::vector;
}

std::uint32_t word_at(const std::vector<std::byte>& ct, std::size_t w, std::uint64_t n) {
    std::uint32_t v = 0;
    std::memcpy(&v, ct.data() + n * w, w);
    return v;
}

}

std::vector<FrameworkWrite> framework_writes(const model::ActiveSet& active, std::string_view field) {
    std::vector<FrameworkWrite> out;
    for (const model::Module* m : active.modules)
        for (const model::PassDecl& p : m->passes) {
            if (!p.generator || !model::pass_selected(active, p) || p.domain.rfind("entries(", 0) != 0 || p.domain.back() != ')') continue;
            if (std::none_of(p.writes.begin(), p.writes.end(), [&](const model::Access& a) { return a.kind == model::Access::Kind::field && a.name == field; })) continue;
            out.push_back(FrameworkWrite{p.name, *p.generator, p.domain.substr(8, p.domain.size() - 9)});
        }
    return out;
}

std::string framework_edit_message(const FrameworkWrite& w, std::string_view field, const std::string& cell) {
    return "ARCH-35: field '" + std::string(field) + "' at cell " + cell + " is written by the pass '" + w.pass + "' (generator '" + w.generator + "') over the cells of '" + w.list +
           "' in every step, so an edit there is refused" +
           (w.generator == "body.velocity" ? " (the wall velocity of a moving body, IO-6 (a): move the body with Driver::move_body and its parameters)"
            : w.generator == "boundary.open.target" ? " (OPEN-4: the density and velocity at an open cell are the boundary state, inputs written only by the pass open_target; set their initial values before the first step)" : "");
}

std::vector<std::uint64_t> rule_list_cells(const model::ActiveSet& active, const model::CelltypeLayout& layout, std::string_view list, const std::vector<std::byte>& ct) {
    std::vector<std::uint64_t> out;
    for (const model::Module* m : active.modules)
        for (const model::FieldDecl& f : m->fields) {
            if (f.name != list || !f.entries || f.entries->user || !f.entries->near.empty()) continue;
            const model::BitGroup* g = layout.find(f.entries->cls);
            if (g == nullptr) return out;
            const std::size_t w = model::elem_bytes(layout.elem());
            const std::uint32_t mask = g->mask();
            for (std::uint64_t n = 0; (n + 1) * w <= ct.size(); ++n)
                if ((word_at(ct, w, n) & mask) != 0) out.push_back(n);
            return out;
        }
    return out;
}

std::uint64_t owned_to_padded(const model::BlockGeometry& g, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return g.owned_index(i, j, k); }

FieldAccess::FieldAccess(Driver& d, const BuiltModel& b) : drv_(&d), built_(&b) {}

void FieldAccess::check_order() const {
    if (drv_->plain_order()) throw Error(ErrorKind::Internal, "a field of a block of bricks that is in the plain order for a while");
}

const model::FieldSpec& FieldAccess::spec(std::string_view field) const {
    const model::FieldSpec* f = built_->registry.fields.find(field);
    if (f == nullptr) fail("ARCH-25: unknown field '" + std::string(field) + "'");
    if (!is_name(*f)) fail("ARCH-25: field '" + std::string(field) + "' is a population or sparse field and has no host array");
    return *f;
}

std::vector<std::string> FieldAccess::names() const {
    std::vector<std::string> out;
    for (const model::FieldSpec& f : built_->registry.fields.fields())
        if (is_name(f)) out.push_back(f.name);
    return out;
}

HostArray FieldAccess::host(std::string_view field) {
    const model::FieldSpec& f = spec(field);
    const model::BlockGeometry& g = built_->registry.fields.block();
    check_order();
    const std::vector<std::byte> dev = drv_->read(field);
    HostArray h;
    h.field = f.name;
    h.elem = f.elem;
    h.shape = g.owned;
    h.components = f.components;
    h.step = drv_->step();
    if (f.persistence == model::Persistence::derived)
        h.valid_time = drv_->valid_time(field);
    const std::size_t w = model::elem_bytes(f.elem);
    const std::size_t cells = static_cast<std::size_t>(g.owned[0]) * g.owned[1] * g.owned[2];
    const std::uint64_t np = g.cells_padded();
    if (dev.size() < static_cast<std::size_t>(f.components) * np * w) fail("ARCH-25: device buffer of '" + f.name + "' is smaller than expected");
    h.bytes.resize(f.components * cells * w);
    for (std::uint32_t c = 0; c < f.components; ++c)
        for (std::uint32_t k = 0; k < g.owned[2]; ++k)
            for (std::uint32_t j = 0; j < g.owned[1]; ++j) {
                const std::size_t hn = c * cells + static_cast<std::size_t>(g.owned[0]) * (j + static_cast<std::size_t>(g.owned[1]) * k);
                const std::uint32_t run = model::has_bricks(g.brick) ? g.brick[0] : g.owned[0];
                for (std::uint32_t i = 0; i < g.owned[0]; i += run) std::memcpy(&h.bytes[(hn + i) * w], &dev[(c * np + owned_to_padded(g, i, j, k)) * w], run * w);
            }
    return h;
}

HostArray FieldAccess::stored(std::string_view field) {
    const model::FieldSpec& f = spec(field);
    HostArray h;
    h.field = f.name;
    h.elem = f.elem;
    h.shape = {static_cast<std::uint32_t>(built_->registry.fields.block().cells_padded()), 1, 1};
    h.components = f.components;
    h.step = drv_->step();
    h.bytes = drv_->read(field);
    if (f.persistence == model::Persistence::derived) h.valid_time = drv_->valid_time(field);
    return h;
}

EditKind FieldAccess::edit_kind(std::string_view field, bool finalised) const {
    const model::FieldSpec& f = spec(field);
    if (!finalised) return EditKind::whole;
    if (f.name == "celltype") return EditKind::refused;
    if (f.persistence == model::Persistence::derived) return EditKind::input_cells;
    return EditKind::whole;
}

void FieldAccess::upload(std::string_view field, const HostArray& base, const HostArray& edited, bool finalised) {
    const model::FieldSpec& f = spec(field);
    const model::BlockGeometry& g = built_->registry.fields.block();
    check_order();
    if (finalised != drv_->started())
        fail(std::string("ARCH-25: upload of '") + f.name + "' given finalised = " + (finalised ? "true" : "false") + " but the driver has " + (drv_->started() ? "" : "not ") + "run setup()");
    const EditKind kind = edit_kind(field, finalised);
    if (kind == EditKind::refused) fail("IO-6: cell types cannot change after finalisation here");
    if (base.step != drv_->step())
        fail("ARCH-25: base array of '" + f.name + "' was read at step " + std::to_string(base.step) + ", the driver is at step " + std::to_string(drv_->step()));
    const std::size_t w = model::elem_bytes(f.elem);
    const std::size_t cells = static_cast<std::size_t>(g.owned[0]) * g.owned[1] * g.owned[2];
    for (const HostArray* a : {&base, &edited})
        if (a->shape != g.owned || a->elem != f.elem || a->components != f.components || a->bytes.size() != f.components * cells * w)
            fail("ARCH-25: array of '" + f.name + "' does not match the field (shape, element, components or size)");

    std::vector<std::byte> dev = drv_->read_field(field);
    const std::uint64_t np = g.cells_padded();
    if (dev.size() < static_cast<std::size_t>(f.components) * np * w) fail("ARCH-25: device buffer of '" + f.name + "' is smaller than expected");

    {
        std::size_t bn = 0;
        for (std::uint32_t k = 0; k < g.owned[2]; ++k)
            for (std::uint32_t j = 0; j < g.owned[1]; ++j)
                for (std::uint32_t i = 0; i < g.owned[0]; ++i, ++bn)
                    for (std::uint32_t c = 0; c < f.components; ++c)
                        if (std::memcmp(&base.bytes[(c * cells + bn) * w], &dev[(c * np + owned_to_padded(g, i, j, k)) * w], w) != 0)
                            fail("ARCH-25: base array of '" + f.name + "' no longer matches the device");
    }

    std::vector<std::byte> ct;
    const model::SetKinds* sk = nullptr;
    const model::BitGroup* kg = nullptr;
    std::size_t ctw = 0;
    std::uint32_t eq_code = 0;
    bool has_eq = false;
    if (kind == EditKind::input_cells) {
        ct = drv_->read_field("celltype");
        ctw = model::elem_bytes(built_->registry.celltypes.elem());
        for (const model::SetKinds& s : built_->registry.kinds)
            if (sk == nullptr && built_->active.provides("velocity:" + s.set)) sk = &s;
        if (sk == nullptr && !built_->registry.kinds.empty()) sk = &built_->registry.kinds.front();
        kg = built_->registry.celltypes.find("kind");
        if (sk != nullptr && kg != nullptr && writes_prescribed(built_->active, sk->set) &&
            std::find(kg->values.begin(), kg->values.end(), "equilibrium") != kg->values.end()) {
            eq_code = kg->code("equilibrium");
            has_eq = true;
        }
    }
    const model::BitGroup* wf = kind == EditKind::input_cells ? built_->registry.celltypes.find("wet_face") : nullptr;
    auto is_input = [&](std::uint64_t pn) {
        if (sk == nullptr) return false;
        const std::uint32_t word = word_at(ct, ctw, pn);
        if (!model::is_updated(*sk, built_->registry.celltypes, word)) return true;
        if (wf != nullptr && (word & wf->mask()) != 0) return true;
        return has_eq && (word & kg->mask()) == eq_code;
    };

    std::vector<std::pair<FrameworkWrite, std::vector<std::uint64_t>>> framework;
    if (finalised)
        for (const FrameworkWrite& fw : framework_writes(built_->active, f.name)) {
            std::vector<std::uint64_t> cl = drv_->user_list_cells(fw.list);
            if (cl.empty()) {
                if (ct.empty()) ct = drv_->read_field("celltype");
                cl = rule_list_cells(built_->active, built_->registry.celltypes, fw.list, ct);
            }
            if (!cl.empty()) framework.emplace_back(fw, std::move(cl));
        }

    bool input_changed = false;
    std::size_t n = 0;
    for (std::uint32_t k = 0; k < g.owned[2]; ++k)
        for (std::uint32_t j = 0; j < g.owned[1]; ++j)
            for (std::uint32_t i = 0; i < g.owned[0]; ++i, ++n) {
                bool differs = false;
                for (std::uint32_t c = 0; c < f.components && !differs; ++c)
                    differs = std::memcmp(&base.bytes[(c * cells + n) * w], &edited.bytes[(c * cells + n) * w], w) != 0;
                if (!differs) continue;
                for (const auto& [fw, cl] : framework)
                    if (std::binary_search(cl.begin(), cl.end(), owned_to_padded(g, i, j, k)))
                        fail(framework_edit_message(fw, f.name, "(" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")"));
                if (kind != EditKind::input_cells) continue;
                if (!is_input(owned_to_padded(g, i, j, k)))
                    fail("ARCH-25: field '" + f.name + "' is an output at cell (" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) +
                         "); only cells where it is an input (wall, moving wall, pressure, equilibrium) may be edited");
                input_changed = true;
            }

    n = 0;
    for (std::uint32_t k = 0; k < g.owned[2]; ++k)
        for (std::uint32_t j = 0; j < g.owned[1]; ++j)
            for (std::uint32_t i = 0; i < g.owned[0]; ++i, ++n)
                for (std::uint32_t c = 0; c < f.components; ++c)
                    std::memcpy(&dev[(c * np + owned_to_padded(g, i, j, k)) * w], &edited.bytes[(c * cells + n) * w], w);
    drv_->write_field(field, dev);
    if (input_changed) drv_->invalidate_derived();
}

}
