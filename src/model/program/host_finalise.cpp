#include "model/program/host_finalise.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <map>

#include "base/error.hpp"
#include "model/assembler/classes.hpp"
#include "model/program/boundary_checks.hpp"
#include "model/program/open_checks.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

namespace {

struct Offset {
    int d[3];
};

std::vector<Offset> stencil_offsets(const std::string& text, const ActiveSet& active) {
    std::vector<Offset> v;
    if (text == "faces" || text == "full") {
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    const int nz = (dx != 0) + (dy != 0) + (dz != 0);
                    if (nz == 0 || (text == "faces" && nz != 1)) continue;
                    v.push_back({{dx, dy, dz}});
                }
        return v;
    }
    if (text.rfind("lattice(", 0) == 0 && text.back() == ')') {
        std::string set = text.substr(8, text.size() - 9);
        set.erase(std::remove_if(set.begin(), set.end(), [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }), set.end());
        for (const Module* m : active.modules)
            for (const SetDecl& s : m->sets)
                if (s.name == set) {
                    for (const auto& c : turbolbm::lattice(s.lattice).c)
                        if (c[0] != 0 || c[1] != 0 || c[2] != 0) v.push_back({{c[0], c[1], c[2]}});
                    return v;
                }
        throw Error(ErrorKind::Configuration, "host finalisation: stencil '" + text + "' names a population set that no enabled module declares");
    }
    throw Error(ErrorKind::Configuration, "host finalisation: stencil '" + text + "' is not faces, full or lattice(<set>)");
}

struct Test {
    const CellClass* cls = nullptr;
    const CelltypeLayout* layout = nullptr;
    bool simple = false;
    std::uint32_t mask = 0, code = 0;

    Test(const CellClass& c, const CelltypeLayout& l) : cls(&c), layout(&l) {
        if (c.op == CellClass::Op::all) {
            simple = true;
        } else if (c.op == CellClass::Op::atom) {
            const BitGroup* g = l.find(c.group);
            if (g != nullptr && (c.value.empty() || std::find(g->values.begin(), g->values.end(), c.value) != g->values.end())) {
                simple = true;
                mask = g->mask();
                code = c.value.empty() ? mask : g->code(c.value);
            }
        }
    }
    bool operator()(std::uint32_t word) const { return simple ? (word & mask) == code : matches(*cls, *layout, word); }
};

struct Rule {
    CellClass cls, near;
    bool has_near = false;
    std::vector<Offset> offsets;
};

Rule make_rule(const NeighbourRuleDecl& d, const Module& m, const FinaliseInput& in) {
    const ClassScope scope{in.modules, in.registry.celltypes, in.registry.kinds};
    Rule r;
    r.cls = parse_class(d.cls, scope, m.name, d.pos);
    if (!d.near.empty()) {
        r.near = parse_class(d.near, scope, m.name, d.pos);
        r.has_near = true;
        r.offsets = stencil_offsets(d.stencil, in.active);
    }
    return r;
}

template <class W>
class Grid {
public:
    explicit Grid(const BlockGeometry& b) : b_(b) {
        const std::array<std::uint32_t, 3> pad = b.pad();
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t n = b.owned[a];
            tab_[a].resize(static_cast<std::size_t>(n) * 3);
            for (std::int64_t c = 0; c < n; ++c)
                for (int d = -1; d <= 1; ++d) {
                    std::int64_t p = c + d;
                    if (!b.split[a]) p = ((p % n) + n) % n;
                    tab_[a][static_cast<std::size_t>(c) * 3 + static_cast<std::size_t>(d + 1)] = b.axis_index(static_cast<int>(a), static_cast<std::uint32_t>(p + pad[a]));
                }
        }
    }

    std::uint32_t load(const std::byte* words, std::uint64_t i) const {
        W w;
        std::memcpy(&w, words + i * sizeof(W), sizeof(W));
        return w;
    }
    void store(std::byte* words, std::uint64_t i, std::uint32_t w) const {
        const W v = static_cast<W>(w);
        std::memcpy(words + i * sizeof(W), &v, sizeof(W));
    }

    std::uint64_t at(const Offset& o, std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
        return tab_[0][static_cast<std::size_t>(x) * 3 + static_cast<std::size_t>(o.d[0] + 1)] + tab_[1][static_cast<std::size_t>(y) * 3 + static_cast<std::size_t>(o.d[1] + 1)] +
               tab_[2][static_cast<std::size_t>(z) * 3 + static_cast<std::size_t>(o.d[2] + 1)];
    }

    template <class F>
    void for_each(F&& f) const {
        for (std::uint32_t z = 0; z < b_.owned[2]; ++z)
            for (std::uint32_t y = 0; y < b_.owned[1]; ++y)
                for (std::uint32_t x = 0; x < b_.owned[0]; ++x) f(b_.owned_index(x, y, z), x, y, z);
    }

private:
    const BlockGeometry& b_;
    std::vector<std::uint64_t> tab_[3];
};

template <class W>
struct Evaluator {
    const Grid<W>& grid;
    const Test cls, near;
    const std::vector<Offset>& offsets;
    bool has_near;

    Evaluator(const Grid<W>& g, const Rule& r, const CelltypeLayout& layout) : grid(g), cls(r.cls, layout), near(r.near, layout), offsets(r.offsets), has_near(r.has_near) {}

    bool operator()(const std::byte* words, std::uint64_t i, std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
        if (!cls(grid.load(words, i))) return false;
        if (!has_near) return true;
        for (const Offset& o : offsets) {
            const std::uint64_t j = grid.at(o, x, y, z);
            if (j != i && near(grid.load(words, j))) return true;
        }
        return false;
    }
};

template <class W>
FinaliseOutput run_host_finalise(const FinaliseInput& in) {
    const ModelRegistry& reg = in.registry;
    const CelltypeLayout& layout = reg.celltypes;
    const BlockGeometry& block = reg.fields.block();
    const std::uint64_t cells_padded = block.cells_padded();
    const Grid<W> grid(block);

    FinaliseOutput out;
    out.celltype.assign(in.celltype.begin(), in.celltype.end());

    for (const Module* m : in.active.modules)
        for (const BitGroupDecl& g : m->celltypes) {
            if (!g.rule) continue;
            const BitGroup* group = layout.find(g.name);
            if (group == nullptr) throw Error(ErrorKind::InvalidArgument, "host_finalise: cell-type group '" + g.name + "' is not allocated");
            const Rule rule = make_rule(*g.rule, *m, in);
            const Evaluator<W> eval(grid, rule, layout);
            const std::uint32_t mask = group->mask(), set = group->code(g.values[1]);
            const std::vector<std::byte> before = out.celltype;
            grid.for_each([&](std::uint64_t i, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const std::uint32_t w = grid.load(before.data(), i);
                const std::uint32_t want = (w & ~mask) | (eval(before.data(), i, x, y, z) ? set : 0u);
                if (want != w) grid.store(out.celltype.data(), i, want);
            });
        }
    const BitGroup* kind_group = layout.find("kind");
    const BitGroup* thermal_group = layout.find("thermal_kind");
    if (kind_group != nullptr && thermal_group != nullptr) {
        const auto has = [](const BitGroup& g, const char* v) { return std::find(g.values.begin(), g.values.end(), v) != g.values.end(); };
        if (has(*kind_group, "equilibrium") && has(*kind_group, "wall") && has(*kind_group, "moving_wall")) {
            const std::uint32_t kmask = kind_group->mask(), tmask = thermal_group->mask();
            const std::uint32_t k_eq = kind_group->code("equilibrium"), k_wall = kind_group->code("wall"), k_moving = kind_group->code("moving_wall");
            const std::uint32_t t_fixed = thermal_group->code("fixed"), t_conjugate = thermal_group->code("conjugate");
            const auto at = [](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return "(" + std::to_string(x) + ", " + std::to_string(y) + ", " + std::to_string(z) + ")"; };
            grid.for_each([&](std::uint64_t i, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const std::uint32_t w = grid.load(out.celltype.data(), i);
                const std::uint32_t k = w & kmask, t = w & tmask;
                if (k == k_eq) {
                    if (t != 0u && t != t_fixed)
                        throw Error(ErrorKind::Configuration, "[EXT-39] prescribed-equilibrium cell " + at(x, y, z) + " has thermal_kind '" + (t == t_conjugate ? "conjugate" : "unused") +
                                                                  "': only a fixed temperature is allowed there (the thermal set of such a cell is always prescribed)");
                    if (t != t_fixed) grid.store(out.celltype.data(), i, (w & ~tmask) | t_fixed);
                } else if ((k == k_wall || k == k_moving) && t == t_conjugate) {
                    throw Error(ErrorKind::Configuration, "[05-Q16] " + std::string(k == k_wall ? "wall" : "moving-wall") + " cell " + at(x, y, z) +
                                                              " has thermal_kind 'conjugate': conjugate heat transfer is not in version 1");
                }
            });
        }
    }
    out.celltype_changed = std::memcmp(out.celltype.data(), in.celltype.data(), out.celltype.size()) != 0;

    std::map<std::string, std::vector<std::byte>> field_cache;
    const FieldCache cached = [&](std::string_view name) -> const std::vector<std::byte>& {
        auto it = field_cache.find(std::string(name));
        if (it == field_cache.end()) it = field_cache.emplace(std::string(name), in.field(name)).first;
        return it->second;
    };
    for (const FieldSpec& f : reg.fields.fields()) {
        if (f.kind != FieldKind::sparse) continue;
        if (!f.entries) throw Error(ErrorKind::InvalidArgument, "host_finalise: sparse field '" + f.name + "' has no `entries`");
        const Module* owner = nullptr;
        for (const Module* m : in.active.modules)
            if (m->name == f.module) owner = m;
        if (owner == nullptr) throw Error(ErrorKind::InvalidArgument, "host_finalise: module '" + f.module + "' of sparse field '" + f.name + "' is not active");
        SparseList list;
        list.field = f.name;
        const Rule rule = make_rule(*f.entries, *owner, in);
        const std::size_t payload_bytes_per_entry = static_cast<std::size_t>(f.components) * elem_bytes(f.elem);
        if (f.entries->user) {
            const UserList* given = nullptr;
            for (const UserList& u : in.user_lists)
                if (u.field == f.name) given = &u;
            if (given != nullptr) {
                const Test cls(rule.cls, layout);
                const std::array<std::uint32_t, 3> pad = block.pad();
                for (std::size_t i = 0; i < given->cells.size(); ++i) {
                    const std::uint64_t c = given->cells[i];
                    const std::string at = "[ARCH-47] sparse field '" + f.name + "': list position " + std::to_string(i) + " (cell " + std::to_string(c) + ") ";
                    if (c >= cells_padded) throw Error(ErrorKind::Configuration, at + "is outside the block");
                    if (i > 0 && c <= given->cells[i - 1]) throw Error(ErrorKind::Configuration, at + "is not strictly ascending");
                }
                for (const std::uint64_t c : given->cells) {
                    if (cls(grid.load(out.celltype.data(), c))) continue;
                    const std::array<std::uint32_t, 3> xyz = block.coords(c);
                    throw Error(ErrorKind::Configuration, "[ARCH-47] sparse field '" + f.name + "': listed cell (" + std::to_string(static_cast<std::int64_t>(xyz[0]) - pad[0]) + ", " +
                                                              std::to_string(static_cast<std::int64_t>(xyz[1]) - pad[1]) + ", " + std::to_string(static_cast<std::int64_t>(xyz[2]) - pad[2]) +
                                                              ") is not of class '" + f.entries->cls + "'");
                }
                if (given->payload.size() != given->cells.size() * payload_bytes_per_entry)
                    throw Error(ErrorKind::InvalidArgument, "host_finalise: the payload of the user list of '" + f.name + "' has " + std::to_string(given->payload.size()) + " bytes, " +
                                                                std::to_string(given->cells.size() * payload_bytes_per_entry) + " expected");
                list.cells = given->cells;
                list.table = build_sparse_table(list.cells, block.index64());
                list.payload = given->payload;
            } else {
                list.table = build_sparse_table(list.cells, block.index64());
            }
            out.sparse.push_back(std::move(list));
            continue;
        }
        const Evaluator<W> eval(grid, rule, layout);
        grid.for_each([&](std::uint64_t i, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
            if (eval(out.celltype.data(), i, x, y, z)) list.cells.push_back(i);
        });
        if (!std::is_sorted(list.cells.begin(), list.cells.end())) std::sort(list.cells.begin(), list.cells.end());
        list.table = build_sparse_table(list.cells, block.index64());

        const std::size_t entries = list.cells.size();
        list.payload.assign(entries * f.components * elem_bytes(f.elem), std::byte{0});
        if (entries != 0 && !f.initial.empty()) {
            const FieldSpec* src = reg.fields.find(f.initial);
            if (src == nullptr) throw Error(ErrorKind::InvalidArgument, "host_finalise: `initial` of '" + f.name + "' names '" + f.initial + "', which is not a registry field");
            if (elem_bytes(src->elem) != 4 || elem_bytes(f.elem) != 4)
                throw Error(ErrorKind::Configuration, "host_finalise: the payload of '" + f.name + "' is copied bitwise from '" + f.initial + "'; both need 4-byte elements");
            const std::vector<std::byte>& bytes = cached(f.initial);
            if (bytes.size() < 4ull * src->components * cells_padded)
                throw Error(ErrorKind::InvalidArgument, "host_finalise: the buffer of '" + f.initial + "' has " + std::to_string(bytes.size()) + " bytes, " +
                                                            std::to_string(4ull * src->components * cells_padded) + " expected");
            for (std::uint32_t c = 0; c < std::min(f.components, src->components); ++c)
                for (std::size_t e = 0; e < entries; ++e)
                    std::memcpy(list.payload.data() + (static_cast<std::size_t>(c) * entries + e) * 4,
                                bytes.data() + (static_cast<std::size_t>(c) * cells_padded + list.cells[e]) * 4, 4);
        }
        out.sparse.push_back(std::move(list));
    }

    boundary_checks(in, out.celltype, cached, out.warnings, &out.u_max);
    check_open_geometry(in, std::span<const std::byte>(out.celltype.data(), out.celltype.size()));
    force_checks(in, std::span<const std::byte>(out.celltype.data(), out.celltype.size()), cached, out.warnings);
    thermal_checks(in, cached, out.warnings);
    const bool force_module = std::any_of(in.active.modules.begin(), in.active.modules.end(), [](const Module* m) { return m->name == "observe.force"; });
    const BitGroup* kind = layout.find("kind");
    const BitGroup* user = layout.find("user");
    if (force_module && kind != nullptr) {
        std::string set;
        for (const Module* m : in.active.modules)
            for (const std::string& p : m->provides)
                if (set.empty() && p.rfind("velocity:", 0) == 0) set = p.substr(9);
        const SparseList* ids = nullptr;
        for (const SparseList& l : out.sparse)
            if (l.field == "body_id") ids = &l;
        if (!set.empty()) {
            const std::vector<Offset> offsets = stencil_offsets("lattice(" + set + ")", in.active);
            const std::uint32_t k_wall = kind->code("wall"), k_moving = kind->code("moving_wall"), k_eq = kind->code("equilibrium"), kmask = kind->mask();
            std::map<std::string, std::array<std::uint32_t, 3>> first;
            grid.for_each([&](std::uint64_t i, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
                const std::uint32_t w = grid.load(out.celltype.data(), i);
                if ((w & kmask) != k_wall && (w & kmask) != k_moving) return;
                std::vector<std::string> bodies;
                if (ids != nullptr) {
                    const auto it = std::lower_bound(ids->cells.begin(), ids->cells.end(), i);
                    if (it != ids->cells.end() && *it == i) {
                        std::uint32_t id = 0;
                        std::memcpy(&id, ids->payload.data() + static_cast<std::size_t>(it - ids->cells.begin()) * 4, 4);
                        if (id != 0) bodies.push_back("body " + std::to_string(id));
                    }
                }
                if (user != nullptr)
                    for (int u = 1; u <= 3; ++u)
                        if ((w & user->mask()) == user->code("u" + std::to_string(u))) bodies.push_back("user group u" + std::to_string(u));
                if (bodies.empty()) return;
                for (const Offset& o : offsets) {
                    const std::uint64_t j = grid.at(o, x, y, z);
                    if (j != i && (grid.load(out.celltype.data(), j) & kmask) == k_eq) {
                        for (const std::string& b : bodies) first.emplace(b, std::array<std::uint32_t, 3>{x, y, z});
                        break;
                    }
                }
            });
            for (const auto& [subject, at] : first)
                out.warnings.push_back({"CORE-23", "[CORE-23] " + subject + ": a cell of the body has an equilibrium-boundary cell among its lattice neighbours (the force pass counts no link there), first at (" +
                                                       std::to_string(at[0]) + ", " + std::to_string(at[1]) + ", " + std::to_string(at[2]) + ")"});
        }
    }
    return out;
}

template <class W>
void run_host_retag(const FinaliseInput& in, std::vector<std::byte>& words, std::span<const std::uint64_t> cells) {
    const CelltypeLayout& layout = in.registry.celltypes;
    const BlockGeometry& block = in.registry.fields.block();
    const std::array<std::uint32_t, 3> pad = block.pad();
    const Grid<W> grid(block);
    for (const Module* m : in.active.modules)
        for (const BitGroupDecl& g : m->celltypes) {
            if (!g.rule) continue;
            const BitGroup* group = layout.find(g.name);
            if (group == nullptr) throw Error(ErrorKind::InvalidArgument, "host_retag: cell-type group '" + g.name + "' is not allocated");
            const Rule rule = make_rule(*g.rule, *m, in);
            const Evaluator<W> eval(grid, rule, layout);
            const std::uint32_t mask = group->mask(), set = group->code(g.values[1]);
            std::vector<std::pair<std::uint64_t, std::uint32_t>> want;
            for (const std::uint64_t i : cells) {
                const std::array<std::uint32_t, 3> c = block.coords(i);
                bool owned = true;
                for (std::size_t a = 0; a < 3; ++a) owned = owned && c[a] >= pad[a] && c[a] < pad[a] + block.owned[a];
                if (!owned) continue;
                const std::uint32_t w = grid.load(words.data(), i);
                const std::uint32_t v = (w & ~mask) | (eval(words.data(), i, c[0] - pad[0], c[1] - pad[1], c[2] - pad[2]) ? set : 0u);
                if (v != w) want.emplace_back(i, v);
            }
            for (const auto& [i, v] : want) grid.store(words.data(), i, v);
        }
}

template <class W>
std::map<std::string, std::vector<bool>> run_host_entries(const FinaliseInput& in, std::span<const std::byte> words, std::span<const std::uint64_t> cells) {
    const CelltypeLayout& layout = in.registry.celltypes;
    const BlockGeometry& block = in.registry.fields.block();
    const std::array<std::uint32_t, 3> pad = block.pad();
    const Grid<W> grid(block);
    std::map<std::string, std::vector<bool>> out;
    for (const FieldSpec& f : in.registry.fields.fields()) {
        if (f.kind != FieldKind::sparse || !f.entries || f.entries->user) continue;
        const Module* owner = nullptr;
        for (const Module* m : in.active.modules)
            if (m->name == f.module) owner = m;
        if (owner == nullptr) continue;
        const Rule rule = make_rule(*f.entries, *owner, in);
        const Evaluator<W> eval(grid, rule, layout);
        std::vector<bool>& v = out[f.name];
        for (const std::uint64_t i : cells) {
            const std::array<std::uint32_t, 3> c = block.coords(i);
            bool owned = true;
            for (std::size_t a = 0; a < 3; ++a) owned = owned && c[a] >= pad[a] && c[a] < pad[a] + block.owned[a];
            v.push_back(owned && eval(words.data(), i, c[0] - pad[0], c[1] - pad[1], c[2] - pad[2]));
        }
    }
    return out;
}

}

void host_retag(const FinaliseInput& in, std::vector<std::byte>& words, std::span<const std::uint64_t> cells) {
    const std::size_t width = elem_bytes(in.registry.celltypes.elem());
    if (width == 1) run_host_retag<std::uint8_t>(in, words, cells);
    else if (width == 2) run_host_retag<std::uint16_t>(in, words, cells);
    else run_host_retag<std::uint32_t>(in, words, cells);
}

std::map<std::string, std::vector<bool>> host_entries(const FinaliseInput& in, std::span<const std::byte> words, std::span<const std::uint64_t> cells) {
    const std::size_t width = elem_bytes(in.registry.celltypes.elem());
    if (width == 1) return run_host_entries<std::uint8_t>(in, words, cells);
    if (width == 2) return run_host_entries<std::uint16_t>(in, words, cells);
    return run_host_entries<std::uint32_t>(in, words, cells);
}
FinaliseOutput host_finalise(const FinaliseInput& in) {
    const std::size_t width = elem_bytes(in.registry.celltypes.elem());
    const std::uint64_t cells_padded = in.registry.fields.block().cells_padded();
    if (in.celltype.size() != cells_padded * width)
        throw Error(ErrorKind::InvalidArgument, "host_finalise: the cell-type buffer has " + std::to_string(in.celltype.size()) + " bytes, the block needs " +
                                                    std::to_string(cells_padded * width));
    if (width == 1) return run_host_finalise<std::uint8_t>(in);
    if (width == 2) return run_host_finalise<std::uint16_t>(in);
    return run_host_finalise<std::uint32_t>(in);
}

}
