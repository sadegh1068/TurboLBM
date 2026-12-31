#include "render/core/program.hpp"

#include <set>

#include "backend/probe.hpp"
#include "base/error.hpp"
#include "model/gen_storage/gen_storage.hpp"
#include "render/core/binding.hpp"
#include "render/core/sections.hpp"

namespace turbolbm::render {

namespace {

const model::FieldSpec& find_field(const model::ModelRegistry& reg, const std::string& name, const char* what) {
    const model::FieldSpec* f = reg.fields.find(name);
    if (f == nullptr) throw Error(ErrorKind::Configuration, std::string("GFX-2: the ") + what + " '" + name + "' is not a field of the model");
    if (f->kind != model::FieldKind::scalar && f->kind != model::FieldKind::vector)
        throw Error(ErrorKind::Configuration, std::string("GFX-2: the ") + what + " '" + name + "' is not a scalar or vector field");
    if (f->copies != 1 || (f->elem != model::Elem::f32 && f->elem != model::Elem::f16s && f->elem != model::Elem::f16c))
        throw Error(ErrorKind::Configuration, std::string("GFX-2: the ") + what + " '" + name + "' is not a floating-point field of one copy");
    return *f;
}

std::string loaders_only(const std::string& text) {
    std::string out;
    std::size_t b = 0;
    while (b < text.size()) {
        const std::size_t n = text.find('\n', b);
        const std::string line = text.substr(b, n == std::string::npos ? std::string::npos : n - b);
        if (line.find("static inline void") == std::string::npos || line.find("_st(GLOBAL ") == std::string::npos) out += line + "\n";
        if (n == std::string::npos) break;
        b = n + 1;
    }
    return out;
}

void emit_constants(model::Emitter& e, const BlockInputs& in, const RenderSettings& st, const model::ModelRegistry& reg) {
    static const char axis[3] = {'X', 'Y', 'Z'};
    const model::BlockGeometry& g = in.geometry;
    const std::array<std::uint32_t, 3> pad = g.pad(), padded = g.padded();
    if (g.brick[0] != 0 || g.tile != 0) throw Error(ErrorKind::Internal, "a picture of a block of bricks or tiles: the kernels know the plain order of the cells only");
    e.section("render", "render.constants");
    std::uint64_t owned_cells = 1;
    for (std::size_t a = 0; a < 3; ++a) {
        const std::string x(1, axis[a]);
        e.line("#define RD_OWN_" + x + " " + std::to_string(g.owned[a]));
        e.line("#define RD_PAD_" + x + " " + std::to_string(pad[a]));
        e.line("#define RD_PADDED_" + x + " " + std::to_string(padded[a]));
        e.line("#define RD_OFF_" + x + " " + std::to_string(in.offset[a]));
        e.line("#define RD_GLOB_" + x + " " + std::to_string(in.global[a]));
        e.line("#define RD_PER_" + x + " " + std::to_string(in.periodic[a] ? 1 : 0));
        owned_cells *= g.owned[a];
    }
    e.line("#define RD_WIDTH " + std::to_string(st.width) + "u");
    e.line("#define RD_HEIGHT " + std::to_string(st.height) + "u");
    e.line("#define RD_OWNED_CELLS " + std::to_string(owned_cells) + "ul");
    e.line("#define RD_NPAD " + std::to_string(g.cells_padded()) + "ul");
    const model::CelltypeLayout& ct = reg.celltypes;
    std::uint32_t surface = 0;
    for (const model::BitGroup& grp : ct.groups()) {
        if (grp.name != "kind" && grp.name != "phase") continue;
        surface |= grp.mask();
        e.line("#define CT_MASK_" + grp.name + " " + model::hex_literal(grp.mask(), ct.elem()));
        for (const std::string& v : grp.values) e.line("#define " + model::upper_ident(grp.name) + "_" + model::upper_ident(v) + " " + model::hex_literal(grp.code(v), ct.elem()));
    }
    {
        const model::BitGroup* kind = ct.find("kind");
        bool has_wall = false;
        if (kind != nullptr)
            for (const std::string& v : kind->values) has_wall = has_wall || v == "wall";
        e.line("#define RD_CT_BEYOND " + (has_wall ? model::hex_literal(kind->code("wall"), ct.elem()) : std::string("0xFFFFFFFFu")));
    }
    e.line("#define RD_CT_SURFACE " + model::hex_literal(surface != 0 ? surface : 0xFFFFFFFFu, ct.elem()));
    e.line("");
}

void emit_index(model::Emitter& e) {
    e.section("render", "render.index");
    e.line(R"(static inline int rd_axis(const int g, const int off, const int own, const int pad, const int glob, const int periodic)
{
    int d = g - off;
    if (periodic != 0) {
        d = d % glob;
        if (d < 0) d += glob;
        if (d < own + pad) return d + pad;
        if (d >= glob - pad) return d - glob + pad;
        return -1;
    }
    if (g < 0 || g >= glob) return -2;
    if (d >= -pad && d < own + pad) return d + pad;
    return -1;
}
static inline long rd_cell(const int gx, const int gy, const int gz)
{
    const int px = rd_axis(gx, RD_OFF_X, RD_OWN_X, RD_PAD_X, RD_GLOB_X, RD_PER_X);
    const int py = rd_axis(gy, RD_OFF_Y, RD_OWN_Y, RD_PAD_Y, RD_GLOB_Y, RD_PER_Y);
    const int pz = rd_axis(gz, RD_OFF_Z, RD_OWN_Z, RD_PAD_Z, RD_GLOB_Z, RD_PER_Z);
    if (px == -1 || py == -1 || pz == -1) return -1;
    if (px < 0 || py < 0 || pz < 0) return -2;
    return (long)px + (long)RD_PADDED_X * ((long)py + (long)RD_PADDED_Y * (long)pz);
}
static inline uint rd_mix(uint h, const uint v)
{
    h ^= v;
    h *= 0x01000193u;
    h ^= h >> 13;
    return h;
})");
    e.line("");
}

void emit_accessors(model::Emitter& e, const model::FieldSpec* iso) {
    e.section("render", "render.accessors");
    e.line(R"(static inline uint rd_read_ct(const GLOBAL fld_celltype_t* restrict a, const int gx, const int gy, const int gz)
{
    const long n = rd_cell(gx, gy, gz);
    if (n == -2) return (uint)RD_CT_BEYOND;
    return n < 0 ? 0xFFFFFFFFu : (uint)fld_celltype_ld(a, (ulong)n);
}
#define rd_ct_at(gx, gy, gz) rd_read_ct(fld_celltype, (gx), (gy), (gz)))");
    if (iso != nullptr) {
        const std::string p = "fld_" + iso->name;
        e.line("static inline float rd_read_iso(const GLOBAL " + p + "_t* restrict a, const int gx, const int gy, const int gz)");
        e.line("{");
        e.line("    const long n = rd_cell(gx, gy, gz);");
        e.line("    return n < 0 ? 0.0f : (float)" + p + "_ld(a, (ulong)n);");
        e.line("}");
        e.line("#define rd_iso_at(gx, gy, gz) rd_read_iso(" + p + ", (gx), (gy), (gz))");
    } else {
        e.line("#define rd_iso_at(gx, gy, gz) ((void)(gx), (void)(gy), (void)(gz), 0.0f)");
    }
    e.line("");
}

}

void SectionContext::begin_kernel(const std::string& name, const std::string& attr, std::vector<model::KernelArg> args, std::array<std::uint32_t, 3> domain) {
    model::KernelInfo info;
    info.name = name;
    info.instance = "render";
    info.role = model::KernelRole::view;
    info.domain = domain;
    e.line("KERNEL " + (attr.empty() ? std::string() : attr + " ") + "void " + name + "(");
    e.indent(1);
    for (std::size_t i = 0; i < args.size(); ++i) e.line(arg_decl(args[i]) + (i + 1 < args.size() ? "," : ")"));
    e.indent(-1);
    info.args = std::move(args);
    kernels.push_back(std::move(info));
}

std::vector<model::KernelArg> SectionContext::sim_args() const {
    std::vector<model::KernelArg> a;
    const model::FieldSpec* ct = in.registry->fields.find("celltype");
    if (ct == nullptr) throw Error(ErrorKind::Internal, "GFX-25: the registry has no celltype field");
    a.push_back(sim_arg(*ct));
    if (iso != nullptr) a.push_back(sim_arg(*iso));
    if (colour != nullptr && colour != iso) a.push_back(sim_arg(*colour));
    return a;
}

RenderProgram make_render_program(const BlockInputs& in, const RenderSettings& st) {
    if (in.registry == nullptr || in.config == nullptr) throw Error(ErrorKind::Internal, "GFX-1: the render program needs the registry and the configuration of the block");
    if (st.width == 0 || st.height == 0) throw Error(ErrorKind::InvalidArgument, "GFX-1: a frame has at least one pixel");
    const model::ModelRegistry& reg = *in.registry;
    const model::FieldSpec* iso = st.iso_field.empty() ? nullptr : &find_field(reg, st.iso_field, "isosurface scalar");
    const model::FieldSpec* colour = st.colour_field.empty() ? nullptr : &find_field(reg, st.colour_field, "colour field");

    model::Emitter e;
    e.section("render", "render.portability");
    e.line(std::string(backend::portability_prologue(true)));
    e.line(std::string("typedef ") + celltype_c_type(reg.celltypes.elem()) + " celltype_t;");
    e.line("");

    e.section("render", "render.fields");
    std::vector<model::StorageBuffer> buffers{{"fld_celltype", reg.celltypes.elem()}};
    std::set<std::string> seen{"celltype"};
    for (const model::FieldSpec* f : {iso, colour})
        if (f != nullptr && seen.insert(f->name).second) buffers.push_back({"fld_" + f->name, f->elem});
    for (const std::string& n : st.slice_fields)
        if (seen.insert(n).second) buffers.push_back({"fld_" + n, find_field(reg, n, "slice field").elem});
    if (st.qcriterion && seen.insert("u").second) buffers.push_back({"fld_u", find_field(reg, "u", "velocity of the Q-criterion").elem});
    e.line(loaders_only(model::accessor_section(buffers, in.config->f16s)));
    e.line("");

    emit_constants(e, in, st, reg);
    emit_index(e);
    emit_accessors(e, iso);

    RenderProgram p;
    SectionContext ctx{in, st, iso, colour, e, p.kernels};
    for (const Section& s : render_sections()) {
        if (s.enabled != nullptr && !s.enabled(ctx)) continue;
        e.section("render", std::string("render.") + s.name);
        s.emit(ctx);
        e.line("");
    }
    p.text = e.text();
    p.lines = e.lines();
    return p;
}

}
