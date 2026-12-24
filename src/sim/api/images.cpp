#include "sim/api/images.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <set>
#include <thread>

#include "base/error.hpp"
#include "sim/api/support.hpp"
#if TURBOLBM_GRAPHICS
#include "render/image/image.hpp"
#include "render/raster/raster.hpp"
#include "render/bodies/bodies.hpp"
#include "render/qcrit/qcrit.hpp"
#include "render/ray/ray_pass.hpp"
#include "render/slices/slices.hpp"
#endif

namespace turbolbm::sim::api {

namespace {

constexpr std::size_t kNoCamera = static_cast<std::size_t>(-1);

std::string num(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.10g", v);
    return buf;
}

ImagesProblem problem(const std::string& key, const std::string& text, std::size_t camera = kNoCamera) { return ImagesProblem{key, camera, text}; }

bool finite3(const std::array<double, 3>& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
bool colour_ok(const std::array<double, 3>& c) { return finite3(c) && c[0] >= 0.0 && c[0] <= 1.0 && c[1] >= 0.0 && c[1] <= 1.0 && c[2] >= 0.0 && c[2] <= 1.0; }
bool has_separator(const std::string& s) { return s.find_first_of("/\\:") != std::string::npos; }

constexpr std::size_t kMaxSlicesDecl = 3;
const char* const kSliceFieldNames[] = {"u", "ux", "uy", "uz", "rho", "T", "phi", "fill"};
bool slice_field_ok(const std::string& f) {
    for (const char* n : kSliceFieldNames)
        if (f == n) return true;
    return false;
}
std::string slice_registry_name(const std::string& f) { return f == "ux" || f == "uy" || f == "uz" ? std::string("u") : f == "fill" ? std::string("fill_level") : f; }
int axis_index(const std::string& a) { return a == "x" ? 0 : a == "y" ? 1 : a == "z" ? 2 : -1; }

std::optional<ImagesProblem> check_slice(const turbolbm::Slice& s, const std::size_t k) {
    const std::string who = "slice " + std::to_string(k) + ": ";
    if (axis_index(s.axis) < 0) return problem("slices.axis", who + "axis '" + s.axis + "' is none of x, y, z (GFX-34)");
    if (!slice_field_ok(s.field)) return problem("slices.field", who + "field '" + s.field + "' is none of u, ux, uy, uz, rho, T, phi, fill (GFX-34)");
    if (s.colormap != "viridis" && s.colormap != "coolwarm" && s.colormap != "grey") return problem("slices.colormap", who + "colormap '" + s.colormap + "' is none of viridis, coolwarm, grey (GFX-34)");
    if (!std::isfinite(s.opacity) || !(s.opacity >= 0.0 && s.opacity <= 1.0)) return problem("slices.opacity", who + "opacity = " + num(s.opacity) + " is outside [0, 1] (GFX-34)");
    if (s.range && !(std::isfinite((*s.range)[0]) && std::isfinite((*s.range)[1]) && (*s.range)[0] < (*s.range)[1]))
        return problem("slices.range", who + "range must be two finite numbers, the lower one below the upper one (GFX-34)");
    if (!std::isfinite(s.position)) return problem("slices.position", who + "position is not finite (GFX-34)");
    if (s.fraction && !(s.position >= 0.0 && s.position <= 1.0)) return problem("slices.position", who + "the fraction " + num(s.position) + " is outside [0, 1] (GFX-34)");
    if (!s.fraction && !(s.position >= 0.0 && std::floor(s.position) == s.position)) return problem("slices.position", who + "the cell index " + num(s.position) + " is not a whole number of at least 0 (GFX-34)");
    return std::nullopt;
}

std::optional<ImagesProblem> check_camera(const turbolbm::Camera& c, std::size_t index) {
    const std::string who = "camera '" + c.name + "'";
    if (c.name.empty()) return problem("cameras.name", "camera " + std::to_string(index) + " has an empty name (IO-30: the name is part of the file name)", index);
    if (has_separator(c.name)) return problem("cameras.name", who + ": the name holds a path separator (IO-30: the name is part of the file name)", index);
    if (!finite3(c.position)) return problem("cameras.position", who + ": position is not finite", index);
    if (!finite3(c.look_at)) return problem("cameras.look_at", who + ": look_at is not finite", index);
    if (!finite3(c.up)) return problem("cameras.up", who + ": up is not finite", index);
    if (!std::isfinite(c.fov) || !(c.fov > 0.0 && c.fov < 180.0)) return problem("cameras.fov", who + ": fov = " + num(c.fov) + " is outside (0, 180) degrees", index);
    if (!std::isfinite(c.near_distance) || !(c.near_distance > 0.0)) return problem("cameras.near", who + ": near = " + num(c.near_distance) + " must be above 0", index);
    std::array<double, 3> f{}, v{};
    for (std::size_t k = 0; k < 3; ++k) {
        f[k] = static_cast<double>(static_cast<float>(c.look_at[k])) - static_cast<double>(static_cast<float>(c.position[k]));
        v[k] = static_cast<double>(static_cast<float>(c.up[k]));
    }
    const double fl = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (!(fl > 0.0)) return problem("cameras.look_at", who + ": look_at equals position, so the view direction is undefined", index);
    const double ul = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (!(ul > 0.0)) return problem("cameras.up", who + ": up is the zero vector, parallel to every view direction", index);
    const double xl = std::sqrt((f[1] * v[2] - f[2] * v[1]) * (f[1] * v[2] - f[2] * v[1]) + (f[2] * v[0] - f[0] * v[2]) * (f[2] * v[0] - f[0] * v[2]) + (f[0] * v[1] - f[1] * v[0]) * (f[0] * v[1] - f[1] * v[0]));
    if (!(xl > 1e-6 * fl * ul)) return problem("cameras.up", who + ": up is parallel to the view direction (look_at - position), so the image has no right-hand axis", index);
    return std::nullopt;
}

}

std::optional<ImagesProblem> check_images(const turbolbm::Images& i) {
    if (i.path.empty()) return problem("path", "an image output needs a directory (IO-30)");
    if (i.every == 0) return problem("every", "IO-16: every must be at least 1 (a frame every 0 steps would be due at step 0, where no file is written)");
    if (i.name.empty() || has_separator(i.name)) return problem("name", "the name '" + i.name + "' is empty or holds a path separator (IO-30: the name is part of the file name)");
    if (i.cameras.empty()) return problem("cameras", "an image output needs at least one camera (IO-30)");
    if (i.format != "png" && i.format != "qoi") return problem("format", "format '" + i.format + "' is none of png, qoi (IO-30)");
    if (i.mode == "streamlines") return problem("mode", "mode = \"streamlines\": streamlines are deferred (GFX-33)");
    if (i.mode != "raster" && i.mode != "raytrace") return problem("mode", "mode '" + i.mode + "' is none of raster, raytrace (IO-30)");
    if (i.depth > 4) return problem("depth", "GFX-5: depth = " + std::to_string(i.depth) + " is above 4; the recursion depth of the raytracer is 0 to 4");
    if (!std::isfinite(i.iso)) return problem("iso", "iso must be a finite number (IO-30)");
    if (!std::isfinite(i.refractive_index) || !(i.refractive_index >= 1.0)) return problem("refractive_index", "refractive_index must be a finite number of at least 1 (IO-30)");
    if (!(std::isfinite(i.range[0]) && std::isfinite(i.range[1]) && i.range[0] < i.range[1])) return problem("range", "range must be two finite numbers, the lower one below the upper one (IO-30)");
    if (!colour_ok(i.surface_colour)) return problem("surface_colour", "surface_colour must be three numbers in [0, 1] (IO-30)");
    if (!colour_ok(i.wall_colour)) return problem("wall_colour", "wall_colour must be three numbers in [0, 1] (IO-30)");
    if (!colour_ok(i.tracer_colour)) return problem("tracer_colour", "tracer_colour must be three numbers in [0, 1] (IO-30)");
    if (!colour_ok(i.terminal_colour)) return problem("terminal_colour", "terminal_colour must be three numbers in [0, 1] (IO-30)");
    if (!colour_ok(i.sky[0]) || !colour_ok(i.sky[1])) return problem("sky", "sky must be two colours (nadir, zenith) of three numbers in [0, 1] (IO-30)");
    if (i.colour_by) {
        if (*i.colour_by == "force") return problem("colour_by", "colour_by = \"force\": the force display is deferred (GFX-33; the per-cell force is not stored)");
        if (*i.colour_by != "u" && *i.colour_by != "rho" && *i.colour_by != "T") return problem("colour_by", "colour_by '" + *i.colour_by + "' is none of u, rho, T (IO-30)");
    }
    if (i.scalar && i.scalar->empty()) return problem("scalar", "scalar is an empty name (IO-30)");
    if (i.tracers && i.tracers->empty()) return problem("tracers", "tracers is an empty name (IO-30)");
    if (i.size[0] == 0 || i.size[1] == 0) {
        const std::string axis = i.size[0] == 0 ? "width" : "height";
        return problem("size", "the frame " + axis + " of 0 (key size = [" + std::to_string(i.size[0]) + ", " + std::to_string(i.size[1]) + "] of the Images '" + i.name + "') is refused for camera '" + i.cameras.front().name +
                                   "': a frame needs at least 1 pixel per axis");
    }
    if (i.q_criterion) {
        const turbolbm::QCriterion& q = *i.q_criterion;
        if (!(q.value >= kQMin && q.value <= kQMax))
            return problem("q_criterion.value", "q_criterion: value = " + num(q.value) + " is outside [" + num(kQMin) + ", " + num(kQMax) + "] (the isovalue q0 in lattice units, GFX-36)");
        if (q.colormap != "viridis" && q.colormap != "coolwarm" && q.colormap != "grey") return problem("q_criterion.colormap", "q_criterion: colormap '" + q.colormap + "' is none of viridis, coolwarm, grey (GFX-36)");
        if (q.range && !(std::isfinite((*q.range)[0]) && std::isfinite((*q.range)[1]) && (*q.range)[0] < (*q.range)[1]))
            return problem("q_criterion.range", "q_criterion: range must be two finite numbers, the lower one below the upper one (GFX-36)");
    }
    if (i.slices.size() > kMaxSlicesDecl) return problem("slices", std::to_string(i.slices.size()) + " slices: an output has at most " + std::to_string(kMaxSlicesDecl) + " (GFX-34)");
    for (std::size_t k = 0; k < i.slices.size(); ++k)
        if (std::optional<ImagesProblem> p = check_slice(i.slices[k], k)) return p;
    std::set<std::string> seen;
    for (std::size_t k = 0; k < i.cameras.size(); ++k) {
        if (std::optional<ImagesProblem> p = check_camera(i.cameras[k], k)) return p;
        if (!seen.insert(i.cameras[k].name).second)
            return problem("cameras.name", "camera name '" + i.cameras[k].name + "' is used more than once; camera names are unique within an output (IO-30)", k);
    }
    return std::nullopt;
}

void check_images_model(const std::vector<turbolbm::Images>& decls, const model::FieldRegistry& registry, const std::vector<std::string>& particle_sets, bool free_surface, const std::array<std::uint32_t, 3>& shape) {
    const auto refuse = [](const std::string& text) { throw Error(ErrorKind::Configuration, "IO-30: " + text); };
    for (const turbolbm::Images& i : decls) {
        const std::string who = "Images '" + i.name + "'";
        if (i.q_criterion) {
            if (free_surface) refuse(who + ": q_criterion in a free-surface run: a frame has one isosurface scalar, here the fill level (GFX-36)");
            if (i.scalar) refuse(who + ": q_criterion together with scalar '" + *i.scalar + "': a frame has one isosurface scalar (GFX-36)");
            if (registry.find("u") == nullptr) refuse(who + ": q_criterion needs the velocity u, which the model lacks (GFX-36)");
            if (shape[0] < 2 || shape[1] < 2 || shape[2] < 2)
                refuse(who + ": q_criterion on a flat grid (" + std::to_string(shape[0]) + " x " + std::to_string(shape[1]) + " x " + std::to_string(shape[2]) + "): the Q surface needs 2 cells or more on every axis (GFX-36)");
        }
        if (i.scalar) {
            const std::string& n = *i.scalar;
            const model::FieldSpec* f = registry.find(n);
            if (f != nullptr && f->persistence == model::Persistence::derived)
                refuse(who + ": scalar '" + n + "' names a derived field; the isosurface of a derived field is deferred (GFX-33)");
            if (f == nullptr) refuse(who + ": scalar '" + n + "' names no field of the model (the isosurface scalar is the fill level or a scalar f32 field with a read halo)");
            if (f->kind != model::FieldKind::scalar || f->elem != model::Elem::f32 || f->components != 1) refuse(who + ": scalar '" + n + "' is not an f32 scalar field");
            if (f->halo != model::HaloMode::read) refuse(who + ": scalar '" + n + "' has no read halo, which the isosurface needs at block faces (GFX-26)");
        } else if (free_surface && registry.find("fill_level") == nullptr) {
            refuse(who + ": the model has no field 'fill_level' for the isosurface");
        }
        if (i.colour_by && registry.find(*i.colour_by) == nullptr)
            refuse(who + ": colour_by '" + *i.colour_by + "' names a field that the model lacks (" + *i.colour_by + " needs its module, for example Thermal for T)");
        if (i.tracers && std::find(particle_sets.begin(), particle_sets.end(), *i.tracers) == particle_sets.end())
            refuse(who + ": tracers '" + *i.tracers + "' names no particle set of the model (declare it with Particles)");
        for (std::size_t k = 0; k < i.slices.size(); ++k) {
            const turbolbm::Slice& s = i.slices[k];
            const std::string sw = who + ": slice " + std::to_string(k) + ": ";
            const std::string reg = slice_registry_name(s.field);
            const model::FieldSpec* f = registry.find(reg);
            if (f == nullptr)
                refuse(sw + "field '" + s.field + "' is not in this run (" + (reg == "T" ? "T needs Thermal" : reg == "phi" ? "phi needs PhaseField" : reg == "fill_level" ? "fill needs FreeSurface" : "the model has no field '" + reg + "'") +
                       ", GFX-34)");
            const std::size_t comp = s.field == "ux" ? 1 : s.field == "uy" ? 2 : s.field == "uz" ? 3 : 0;
            if (comp > f->components) refuse(sw + "field '" + s.field + "': u has " + std::to_string(f->components) + " components in this run (GFX-34)");
            const int a = axis_index(s.axis);
            const std::uint32_t n = shape[static_cast<std::size_t>(a)];
            if (!s.fraction && s.position >= static_cast<double>(n))
                refuse(sw + "position " + num(s.position) + " is outside the grid (" + std::to_string(n) + " cells along " + s.axis + ", GFX-34)");
        }
    }
}

std::uint32_t slice_layer(const turbolbm::Slice& s, const std::uint32_t n) {
    if (n == 0) return 0;
    if (!s.fraction) return std::min<std::uint32_t>(static_cast<std::uint32_t>(s.position), n - 1);
    return std::min<std::uint32_t>(static_cast<std::uint32_t>(std::floor(s.position * static_cast<double>(n))), n - 1);
}

std::array<double, 2> slice_default_range(const std::string& field) {
    if (field == "u") return {0.0, 0.1};
    if (field == "ux" || field == "uy" || field == "uz") return {-0.1, 0.1};
    if (field == "rho") return {0.99, 1.01};
    return {0.0, 1.0};
}

turbolbm::Images window_view(const turbolbm::Window& w) {
    turbolbm::Images v = w.view;
    if (v.mode == "ray") v.mode = "raytrace";
    return v;
}

bool window_headless(const turbolbm::Window& w) {
    return w.headless || env_value("TURBOLBM_WINDOW_HEADLESS") == "1";
}

std::optional<ImagesProblem> check_window(const turbolbm::Window& w) {
#ifndef _WIN32
    (void)w;
    return problem("window", "lb.Window: the live window exists on Windows only (a native Win32 window with GDI); this platform is not Windows (GFX-35)");
#else
    turbolbm::Images v = window_view(w);
    if (v.mode != "raster" && v.mode != "raytrace" && v.mode != "streamlines") return problem("mode", "mode '" + w.view.mode + "' is none of raster, raytrace, ray (GFX-35)");
    if (v.cameras.size() > 1) return problem("cameras", "a window has one camera, its start view, not " + std::to_string(v.cameras.size()) + " (GFX-35)");
    v.path = "window";
    v.name = "window";
    v.format = "png";
    add_placeholder_camera(v);
    return check_images(v);
#endif
}

void add_placeholder_camera(turbolbm::Images& v) {
    if (!v.cameras.empty()) return;
    turbolbm::Camera c;
    c.name = "view";
    c.position = {1.0, 1.0, 1.0};
    v.cameras.push_back(c);
}

std::vector<model::HaloRequest> image_halo_requests(const std::vector<turbolbm::Images>& decls, bool free_surface) {
    std::vector<model::HaloRequest> r;
    if (decls.empty()) return r;
    const auto add = [&](const std::string& field) {
        for (const model::HaloRequest& q : r)
            if (q.field == field) return;
        r.push_back(model::HaloRequest{field, 2, model::HaloShape::full});
    };
    for (const turbolbm::Images& i : decls) {
        if (i.scalar) add(*i.scalar);
        else if (free_surface) add("fill_level");
    }
    add("celltype");
    return r;
}

#if TURBOLBM_GRAPHICS

void require_graphics() {}

std::string png_form() { return render::png_zlib_available() ? "zlib" : "stored"; }

namespace {

class Runtime final : public ImageRuntime {
public:
    Runtime(Engine& e, const ProbeFrameOptions& o, std::string mode, std::uint32_t depth) : out_(e, o), mode_(std::move(mode)), width_(o.width), height_(o.height), depth_(depth), blocks_(e.block_count()) {}
    std::string describe() const override { return out_.describe(); }
    void drain() override { out_.drain(); }
    void drop_after(std::uint64_t step) override { out_.drop_after(step); }
    Stats stats() const override {
        const ImageOutputs::FrameStats s = out_.frame_stats();
        return Stats{mode_, width_, height_, s.frames, s.device_seconds, s.file_seconds, s.loop_frames, depth_, blocks_};
    }
    ImageOutputs& outputs() { return out_; }

private:
    ImageOutputs out_;
    std::string mode_;
    std::uint32_t width_, height_;
    std::uint32_t depth_;
    std::size_t blocks_;
};

static_assert(kMaxSlicesDecl == render::kMaxSlices, "GFX-34: the declaration checks and the settings layout disagree on the number of slices");

}

render::SliceScene slice_scene_of(const turbolbm::Slice& s, const std::array<std::uint32_t, 3>& shape) {
    render::SliceScene r;
    r.axis = static_cast<std::uint32_t>(axis_index(s.axis));
    r.cell = slice_layer(s, shape[r.axis]);
    r.source = static_cast<std::uint32_t>(*render::slice_source(s.field));
    r.map = *render::slice_colormap(s.colormap);
    const std::array<double, 2> range = s.range ? *s.range : slice_default_range(s.field);
    r.range_min = static_cast<float>(range[0]);
    r.range_max = static_cast<float>(range[1]);
    r.opacity = static_cast<float>(s.opacity);
    return r;
}

std::vector<std::string> slice_fields_of(const turbolbm::Images& i) {
    std::vector<std::string> f;
    for (const turbolbm::Slice& s : i.slices) {
        const std::string n = slice_registry_name(s.field);
        if (std::find(f.begin(), f.end(), n) == f.end()) f.push_back(n);
    }
    return f;
}

render::QScene q_scene_of(const turbolbm::QCriterion& q) {
    render::QScene s;
    const std::array<double, 2> range = q.range ? *q.range : slice_default_range("u");
    s.value = static_cast<float>(q.value);
    s.range_min = static_cast<float>(range[0]);
    s.range_max = static_cast<float>(range[1]);
    s.map = *render::slice_colormap(q.colormap);
    return s;
}

namespace {

render::RasterScene scene_of(const turbolbm::Images& i, const turbolbm::Camera& c, const bool iso, const std::array<std::uint32_t, 3>& shape) {
    render::RasterScene s;
    render::CameraSetup& k = s.camera;
    k.name = c.name;
    s.walls = i.walls;
    for (std::size_t a = 0; a < 3; ++a) {
        k.position[a] = static_cast<float>(c.position[a]);
        k.look_at[a] = static_cast<float>(c.look_at[a]);
        k.up[a] = static_cast<float>(c.up[a]);
        s.wall_colour[a] = static_cast<float>(i.wall_colour[a]);
        s.sky.nadir[a] = static_cast<float>(i.sky[0][a]);
        s.sky.zenith[a] = static_cast<float>(i.sky[1][a]);
    }
    if (iso) {
        render::IsoSurface f;
        f.isovalue = static_cast<float>(i.iso);
        for (std::size_t a = 0; a < 3; ++a) f.colour[a] = static_cast<float>(i.surface_colour[a]);
        s.isosurface = f;
    } else if (i.q_criterion) {
        s.q = q_scene_of(*i.q_criterion);
    }
    k.fov_y = static_cast<float>(c.fov * 3.14159265358979323846 / 180.0);
    k.near_distance = static_cast<float>(c.near_distance);
    k.width = i.size[0];
    k.height = i.size[1];
    for (const turbolbm::Slice& sl : i.slices) s.slices.push_back(slice_scene_of(sl, shape));
    return s;
}

}

ImageOutputs& image_outputs_of(ImageRuntime& r) { return static_cast<Runtime&>(r).outputs(); }

ProbeFrameOptions image_options(Engine& engine, const turbolbm::Images& i, bool free_surface) {
    ProbeFrameOptions o;
    o.width = i.size[0];
    o.height = i.size[1];
    o.colour_by = i.colour_by ? *i.colour_by : std::string();
    o.iso_field = i.scalar ? *i.scalar : (free_surface ? std::string("fill_level") : std::string());
    o.every = i.every;
    ProbeFrameOptions::FileOutput f;
    f.dir = path_from_utf8(i.path);
    f.name = i.name;
    f.format = i.format == "qoi" ? render::ImageFormat::qoi : render::ImageFormat::png;
    f.png = render::png_zlib_available() ? render::PngMode::zlib : render::PngMode::stored;
    f.mode = i.mode;
    f.depth = i.depth;
    f.refractive_index = static_cast<float>(i.refractive_index);
    for (std::size_t a = 0; a < 3; ++a) f.terminal_colour[a] = static_cast<float>(i.terminal_colour[a]);
    const std::array<std::uint32_t, 3> shape = engine.render_block(0, {"celltype"}).global;
    for (const turbolbm::Camera& c : i.cameras) f.scenes.push_back(scene_of(i, c, !o.iso_field.empty(), shape));
    o.files = std::move(f);
    o.slice_fields = slice_fields_of(i);
    o.qcriterion = i.q_criterion.has_value();
    if (i.tracers) {
        render::TracerScene t;
        t.range_min = static_cast<float>(i.range[0]);
        t.range_max = static_cast<float>(i.range[1]);
        for (std::size_t a = 0; a < 3; ++a) t.colour[a] = static_cast<float>(i.tracer_colour[a]);
        o.tracers = t;
    }
    o.raytrace = i.mode == "raytrace";
    return o;
}

std::unique_ptr<ImageRuntime> open_image_runtime(Engine& engine, const turbolbm::Images& i, bool free_surface, BodyField bodies) {
    ProbeFrameOptions o = image_options(engine, i, free_surface);
    if (i.smooth_bodies) o.bodies = std::move(bodies);
    return std::make_unique<Runtime>(engine, o, i.mode, i.depth);
}

class FrameWriter {
public:
    struct Job {
        std::vector<render::Frame> frames;
        std::size_t scene = 0;
        std::uint64_t step = 0;
    };
    struct Stats {
        std::uint64_t frames = 0;
        double seconds = 0.0;
    };
    explicit FrameWriter(const ProbeFrameOptions::FileOutput& f) : f_(f), thread_([this] { work(); }) {}
    ~FrameWriter() {
        {
            std::unique_lock<std::mutex> lk(m_);
            space_.wait(lk, [&] { return in_flight_ == 0; });
            stop_ = true;
        }
        work_.notify_one();
        thread_.join();
    }
    FrameWriter(const FrameWriter&) = delete;
    FrameWriter& operator=(const FrameWriter&) = delete;

    void push(Job&& job) {
        std::unique_lock<std::mutex> lk(m_);
        space_.wait(lk, [&] { return in_flight_ < kMaxInFlight || failed_; });
        if (failed_) return;
        queue_.push_back(std::move(job));
        ++in_flight_;
        lk.unlock();
        work_.notify_one();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(m_);
        space_.wait(lk, [&] { return in_flight_ == 0; });
        if (failed_) throw Error(error_kind_, error_);
    }
    void rethrow_if_failed() {
        std::lock_guard<std::mutex> lk(m_);
        if (failed_) throw Error(error_kind_, error_);
    }
    Stats stats() {
        std::lock_guard<std::mutex> lk(m_);
        return stats_;
    }

private:
    static constexpr std::size_t kMaxInFlight = 2;

    void work() noexcept {
        try {
            run_jobs();
        } catch (...) {
            try {
                std::lock_guard<std::mutex> lk(m_);
                failed_ = true;
                error_kind_ = ErrorKind::Io;
                error_ = "IO-30: the image writer failed unexpectedly";
                queue_.clear();
                in_flight_ = 0;
            } catch (...) {
            }
            space_.notify_all();
        }
    }
    void run_jobs() {
        for (;;) {
            Job job;
            bool skip = false;
            {
                std::unique_lock<std::mutex> lk(m_);
                work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
                skip = failed_;
            }
            double seconds = 0.0;
            bool done = false;
            if (!skip) {
                std::filesystem::path file;
                try {
                    file = f_.dir / path_from_utf8(render::image_file_name(f_.name, f_.scenes[job.scene].camera.name, job.step, f_.format));
                    const auto t0 = std::chrono::steady_clock::now();
                    write(job, file);
                    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    done = true;
                } catch (...) {
                    fail_current(file);
                }
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (done) {
                    stats_.frames += 1;
                    stats_.seconds += seconds;
                }
                --in_flight_;
            }
            space_.notify_all();
        }
    }
    void write(const Job& job, const std::filesystem::path& file) {
        const render::RasterScene& s = f_.scenes[job.scene];
        const render::Composite c = render::composite_blocks(job.frames, s.camera, s.sky);
        const std::vector<std::uint8_t> rgba = render::composite_rgba(c);
        std::filesystem::path tmp = file;
        tmp += ".tmp";
        if (f_.format == render::ImageFormat::qoi) render::write_qoi(tmp, c.w, c.h, rgba.data());
        else render::write_png(tmp, c.w, c.h, rgba.data(), f_.png);
        std::error_code ec;
        std::filesystem::rename(tmp, file, ec);
        if (ec) {
            std::error_code ignore;
            std::filesystem::remove(tmp, ignore);
            throw Error(ErrorKind::Io, "cannot rename the temporary file to the final name: " + ec.message());
        }
    }
    void fail_current(const std::filesystem::path& file) noexcept {
        ErrorKind kind = ErrorKind::Io;
        std::string msg;
        try {
            msg = "IO-30: image file " + path_to_utf8(file) + ": ";
            try {
                throw;
            } catch (const Error& e) {
                kind = e.kind();
                msg += e.what();
            } catch (const std::exception& e) {
                msg += e.what();
            } catch (...) {
                msg += "unknown error";
            }
        } catch (...) {
            msg = "IO-30: image file: the write failed and the message could not be formed";
        }
        try {
            std::lock_guard<std::mutex> lk(m_);
            if (failed_) return;
            failed_ = true;
            error_kind_ = kind;
            error_ = std::move(msg);
        } catch (...) {
            failed_ = true;
        }
    }

    const ProbeFrameOptions::FileOutput& f_;
    std::mutex m_;
    std::condition_variable work_, space_;
    std::deque<Job> queue_;
    std::size_t in_flight_ = 0;
    bool stop_ = false, failed_ = false;
    ErrorKind error_kind_ = ErrorKind::Io;
    std::string error_;
    Stats stats_;
    std::thread thread_;
};

static bool colour_field_used(const ProbeFrameOptions& o) { return !o.colour_by.empty() && (o.tracers || !o.files); }

ImageOutputs::ImageOutputs(Engine& engine, const ProbeFrameOptions& options) : engine_(&engine), options_(options) {
    if (options_.every == 0) throw Error(ErrorKind::InvalidArgument, "IO-16: a frame every 0 steps would be due at step 0, where no file is written");
    render::RenderSettings st;
    st.width = options_.width;
    st.height = options_.height;
    st.iso_field = options_.iso_field;
    st.colour_field = colour_field_used(options_) ? options_.colour_by : std::string();
    if (options_.raytrace && !options_.raster && !options_.files) throw Error(ErrorKind::InvalidArgument, "GFX-5: a raytraced frame needs the scene of the raster frame (ProbeFrameOptions::raster)");
    if (options_.live && !options_.files) throw Error(ErrorKind::Internal, "GFX-35: the live window needs the drawing keys of its declaration (ProbeFrameOptions::files)");
    st.raytrace = options_.raytrace || options_.live != nullptr;
    if (options_.files && st.raytrace) {
        options_.ray_depth = static_cast<int>(options_.files->depth);
        options_.refractive_index = options_.files->refractive_index;
    }
    if (st.raytrace) render::check_ray_shading(options_.ray_depth, options_.refractive_index);
    st.slice_fields = options_.slice_fields;
    st.qcriterion = options_.qcriterion;
    const bool frame_walls = options_.files ? (options_.files->scenes.empty() || options_.files->scenes.front().walls) : options_.raster && options_.raster->walls;
    st.bodies = options_.bodies != nullptr && frame_walls && !(!options_.iso_field.empty() && st.raytrace);
    if (options_.files) {
        if (options_.files->scenes.empty()) throw Error(ErrorKind::InvalidArgument, "IO-30: an image output needs at least one camera");
        for (const render::RasterScene& s : options_.files->scenes) {
            render::check_camera(s.camera);
            if (s.camera.width != options_.width || s.camera.height != options_.height)
                throw Error(ErrorKind::InvalidArgument, "GFX-19: camera '" + s.camera.name + "' has the frame size " + std::to_string(s.camera.width) + " x " + std::to_string(s.camera.height) + ", the image output " + std::to_string(options_.width) + " x " +
                                                            std::to_string(options_.height));
        }
        st.isosurface = !options_.iso_field.empty();
        st.ray_walls = options_.files->scenes.front().walls;
    } else if (options_.raster) {
        render::check_camera(options_.raster->camera);
        if (options_.raster->camera.width != options_.width || options_.raster->camera.height != options_.height)
            throw Error(ErrorKind::InvalidArgument, "GFX-19: camera '" + options_.raster->camera.name + "' has the frame size " + std::to_string(options_.raster->camera.width) + " x " + std::to_string(options_.raster->camera.height) +
                                                        ", the image output " + std::to_string(options_.width) + " x " + std::to_string(options_.height));
        st.ray_walls = options_.raster->walls;
        st.count_fragments = options_.raster->count_fragments;
        st.test_triangles = static_cast<std::uint32_t>(options_.raster->test_triangles.size());
        if (options_.raster->isosurface) {
            if (options_.iso_field.empty()) options_.iso_field = "fill_level";
            st.iso_field = options_.iso_field;
            st.isosurface = true;
            st.iso_emit = options_.raster->isosurface->emit_triangles;
        }
    }
    if (options_.tracers) {
        if (!options_.raster && !options_.files) throw Error(ErrorKind::Configuration, "GFX-22: tracers are drawn into the raster frame, and the image output has no camera (ProbeFrameOptions::raster)");
        if (!engine.has_particles()) throw Error(ErrorKind::Configuration, "GFX-22: tracers are the particle module's set, and the model has no module 'particles'");
        st.tracers = true;
        st.count_points = options_.tracers->count_points;
    }
    std::vector<std::string> read{"celltype"};
    if (!options_.iso_field.empty()) read.push_back(options_.iso_field);
    if (colour_field_used(options_)) read.push_back(options_.colour_by);
    for (const std::string& f : options_.slice_fields)
        if (std::find(read.begin(), read.end(), f) == read.end()) read.push_back(f);
    if (options_.qcriterion && std::find(read.begin(), read.end(), "u") == read.end()) read.push_back("u");
    for (std::size_t b = 0; b < engine.block_count(); ++b) blocks_.push_back(std::make_unique<render::BlockRenderer>(engine.render_block(b, read), st));
    if (options_.qcriterion) qx_ = std::make_unique<render::QExchange>(blocks_);
    if (st.bodies) set_body_samples();
    if (options_.files && !options_.live) {
        std::error_code ec;
        std::filesystem::create_directories(options_.files->dir, ec);
        if (ec || !std::filesystem::is_directory(options_.files->dir))
            throw Error(ErrorKind::Configuration, "IO-30: the output directory " + path_to_utf8(options_.files->dir) + " cannot be created" + (ec ? ": " + ec.message() : std::string(" (it is not a directory)")));
        writer_ = std::make_unique<FrameWriter>(*options_.files);
    }
    if (options_.raster && !options_.raster->test_triangles.empty()) {
        std::vector<float> words;
        for (const render::TestTriangle& t : options_.raster->test_triangles) {
            for (const auto& v : t.v) words.insert(words.end(), v.begin(), v.end());
            words.insert(words.end(), t.colour.begin(), t.colour.end());
        }
        for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) b->set_triangles(words);
    }
    Consumer c;
    c.name = "images";
    if (colour_field_used(options_)) c.fields.push_back(options_.colour_by);
    for (const std::string& f : options_.slice_fields) {
        const model::FieldSpec* spec = engine.registry().find(f);
        if (spec != nullptr && spec->persistence == model::Persistence::derived && std::find(c.fields.begin(), c.fields.end(), f) == c.fields.end()) c.fields.push_back(f);
    }
    if (options_.qcriterion) {
        const model::FieldSpec* spec = engine.registry().find("u");
        if (spec != nullptr && spec->persistence == model::Persistence::derived && std::find(c.fields.begin(), c.fields.end(), "u") == c.fields.end()) c.fields.push_back("u");
    }
    c.start = options_.every;
    c.every = options_.every;
    c.bring_up = true;
    if (options_.live) return;
    if (options_.files) c.on_frame = [this](std::uint64_t t) { frame_due(t); };
    else c.on_frame = [this](std::uint64_t t) { render_frame(t); };
    consumer_ = engine.add_consumer(std::move(c));
    has_consumer_ = true;
}

ImageOutputs::~ImageOutputs() {
    try {
        if (has_consumer_) engine_->remove_consumer(consumer_);
    } catch (...) {
    }
}

void ImageOutputs::check_halo() const {
    if (allow_thin_halo_) return;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) {
        const render::BlockInputs& in = b->inputs();
        for (std::size_t a = 0; a < 3; ++a) {
            if (!in.geometry.split[a]) continue;
            for (const std::string& name : {std::string("celltype"), options_.iso_field}) {
                const model::FieldSpec* f = name.empty() ? nullptr : in.registry->fields.find(name);
                if (f != nullptr && f->halo_width < 2)
                    throw Error(ErrorKind::Configuration, "GFX-26: the model is split on axis " + std::to_string(a) + " and the field '" + name + "' has halo width " + std::to_string(f->halo_width) +
                                                              ", below 2: the render component needs the halo request of GFX-26 (ModelConfig::component_halos)");
            }
        }
    }
}

BodyField make_body_field(Engine& engine, const BodySample& sample) {
    if (!sample) return {};
    auto field = std::make_shared<BodyBuffers>();
    for (std::size_t bi = 0; bi < engine.block_count(); ++bi) {
        const render::BlockInputs in = engine.render_block(bi, {"celltype"});
        const model::BlockGeometry& g = in.geometry;
        const std::array<std::uint32_t, 3> pad = g.pad(), padded = g.padded();
        std::vector<float> v(g.cells_padded(), -1.0f);
        const auto layers = [&](std::uint32_t z0, std::uint32_t z1) {
            for (std::uint32_t z = z0; z < z1; ++z)
                for (std::uint32_t y = 0; y < padded[1]; ++y)
                    for (std::uint32_t x = 0; x < padded[0]; ++x) {
                        const std::array<std::uint32_t, 3> p{x, y, z};
                        std::array<std::int64_t, 3> gc{};
                        bool beyond = false;
                        for (std::size_t a = 0; a < 3; ++a) {
                            const std::int64_t n = in.global[a];
                            std::int64_t c = static_cast<std::int64_t>(in.offset[a]) + p[a] - pad[a];
                            if (in.periodic[a]) c = ((c % n) + n) % n;
                            beyond = beyond || c < 0 || c >= n;
                            gc[a] = c;
                        }
                        if (!beyond) v[g.index(x, y, z)] = sample(gc[0], gc[1], gc[2]);
                    }
        };
        const std::uint32_t nt = std::max(1u, std::min({8u, std::thread::hardware_concurrency(), padded[2]}));
        std::vector<std::thread> pool;
        for (std::uint32_t k = 0; k < nt; ++k) pool.emplace_back(layers, padded[2] * k / nt, padded[2] * (k + 1) / nt);
        for (std::thread& t : pool) t.join();
        field->blocks.push_back(render::make_body_buffer(in, v));
    }
    return field;
}

void ImageOutputs::set_body_samples() {
    if (options_.bodies->blocks.size() != blocks_.size()) throw Error(ErrorKind::Internal, "GFX-37: the body sample does not match the blocks of the engine");
    for (std::size_t b = 0; b < blocks_.size(); ++b) blocks_[b]->set_bodies(options_.bodies->blocks[b]);
}

void ImageOutputs::render_frame(std::uint64_t t) { render_with(t, options_.raster ? &*options_.raster : nullptr, options_.raytrace); }

void ImageOutputs::render_with(std::uint64_t t, const render::RasterScene* scene, const bool raytrace) {
    check_halo();
    std::vector<std::uint32_t> words(render::kRasterSettingsWords, 0u);
    if (scene) {
        const std::array<std::uint32_t, render::kRasterSettingsWords> rw = render::raster_settings_words(*scene);
        std::copy(rw.begin(), rw.end(), words.begin());
        if (raytrace) {
            words.resize(render::kRayWordsFirst - render::kRasterSettingsFirst, 0u);
            const std::array<std::uint32_t, render::kRaySettingsWords> yw = render::ray_settings_words(*scene, options_.ray_depth, options_.refractive_index, options_.files ? &options_.files->terminal_colour : nullptr);
            words.insert(words.end(), yw.begin(), yw.end());
        }
        if (!options_.slice_fields.empty()) {
            words.resize(render::kSettingsSlices.first + render::kSettingsSlices.count - render::kRasterSettingsFirst, 0u);
            const auto sw = render::slice_settings_words(scene->slices);
            std::copy(sw.begin(), sw.end(), words.begin() + static_cast<std::ptrdiff_t>(render::kSettingsSlices.first - render::kRasterSettingsFirst));
        }
    }
    const bool q = scene != nullptr && scene->q.has_value() && qx_ != nullptr;
    if (q) qx_->run(blocks_);
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) {
        if (scene) {
            if (options_.tracers) {
                std::vector<std::uint32_t> w = words;
                if (w.size() < render::kTracerSettingsFirst + render::kTracerSettingsWords - render::kRasterSettingsFirst) w.resize(render::kTracerSettingsFirst + render::kTracerSettingsWords - render::kRasterSettingsFirst, 0u);
                const auto tw = render::tracer_settings_words(*options_.tracers, b->inputs().particles_owned());
                std::copy(tw.begin(), tw.end(), w.begin() + (render::kTracerSettingsFirst - render::kRasterSettingsFirst));
                b->upload_settings(t, w);
            } else {
                b->upload_settings(t, words);
            }
            b->clear();
            if (raytrace) b->ray_pass(options_.ray_tile_w, options_.ray_tile_h);
            for (const int pass : {1, 2}) {
                if (!raytrace && scene->walls) b->raster_walls(pass);
                b->raster_triangles(pass);
                if (!raytrace) b->raster_iso(pass);
                b->raster_tracers(pass);
                b->raster_slices(pass);
                if (q) b->raster_q(pass);
                if (scene->walls) b->raster_bodies(pass);
            }
            if (raytrace) b->ray_resolve();
        } else {
            b->upload_settings(t);
            b->clear();
            b->probe();
        }
        b->flush();
    }
    std::vector<render::Frame> frames;
    frames.reserve(blocks_.size());
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) frames.push_back(b->read_frame());
    frames_ = std::move(frames);
    time_ = t;
}

std::vector<std::uint32_t> ImageOutputs::ray_launches() const {
    std::vector<std::uint32_t> n;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) n.push_back(b->last_ray_launches());
    return n;
}

std::vector<render::Frame> ImageOutputs::frame_now() {
    if (colour_field_used(options_)) (void)engine_->bring_current(options_.colour_by);
    for (const std::string& f : options_.slice_fields) (void)engine_->bring_current(f);
    if (options_.qcriterion) (void)engine_->bring_current("u");
    render_frame(engine_->step());
    return frames_;
}

render::Composite ImageOutputs::composite() const {
    if (!options_.raster) throw Error(ErrorKind::InvalidArgument, "GFX-20: only a raster frame is composited (ProbeFrameOptions::raster is not set)");
    return render::composite_blocks(frames_, options_.raster->camera, options_.raster->sky);
}

std::vector<std::uint32_t> ImageOutputs::tracer_counts() const {
    std::vector<std::uint32_t> all;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) all.push_back(b->read_point_count());
    return all;
}

render::Composite ImageOutputs::composite_camera(const std::string& camera) {
    if (!options_.files) throw Error(ErrorKind::InvalidArgument, "GFX-20: composite_camera needs an image output with files");
    for (const render::RasterScene& s : options_.files->scenes)
        if (s.camera.name == camera) {
            if (colour_field_used(options_)) (void)engine_->bring_current(options_.colour_by);
            for (const std::string& f : options_.slice_fields) (void)engine_->bring_current(f);
            if (s.q) (void)engine_->bring_current("u");
            render_with(engine_->step(), &s, options_.raytrace);
            return render::composite_blocks(frames_, s.camera, s.sky);
        }
    throw Error(ErrorKind::InvalidArgument, "GFX-9: the image output has no camera '" + camera + "'");
}

void ImageOutputs::frame_due(std::uint64_t t) {
    writer_->rethrow_if_failed();
    using Clock = std::chrono::steady_clock;
    for (std::size_t k = 0; k < options_.files->scenes.size(); ++k) {
        const Clock::time_point t0 = Clock::now();
        render_with(t, &options_.files->scenes[k], options_.raytrace);
        writer_->push(FrameWriter::Job{std::move(frames_), k, t});
        device_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        ++loop_frames_;
    }
}

void ImageOutputs::live_due(std::uint64_t t) {
    using Clock = std::chrono::steady_clock;
    LiveView& live = *options_.live;
    for (;;) {
        LiveView::View v;
        if (!live.next(t, v)) return;
        const Clock::time_point t0 = Clock::now();
        if (colour_field_used(options_)) (void)engine_->bring_current(options_.colour_by);
        for (const render::SliceScene& s : v.scene.slices) (void)engine_->bring_current(render::slice_registry_field(static_cast<render::SliceSource>(s.source)));
        if (v.scene.q) (void)engine_->bring_current("u");
        render_with(t, &v.scene, v.raytrace);
        live.present(t, std::move(frames_), v.scene);
        frames_.clear();
        device_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        ++loop_frames_;
        if (!live.hold(t)) return;
    }
}

void ImageOutputs::drain_writer() { writer_->drain(); }

ImageOutputs::FrameStats ImageOutputs::frame_stats() const {
    FrameStats s;
    if (writer_) {
        const FrameWriter::Stats w = writer_->stats();
        s.frames = w.frames;
        s.file_seconds = w.seconds;
    }
    s.device_seconds = device_seconds_;
    s.loop_frames = loop_frames_;
    return s;
}

void ImageOutputs::drop_after(std::uint64_t step) {
    if (!options_.files) return;
    const ProbeFrameOptions::FileOutput& f = *options_.files;
    const std::string ext = f.format == render::ImageFormat::qoi ? ".qoi" : ".png";
    std::error_code ec;
    const auto erase = [&](const std::filesystem::path& file) {
        std::error_code rc;
        std::filesystem::remove(file, rc);
        if (rc) throw Error(ErrorKind::Io, "IO-30: cannot remove " + path_to_utf8(file) + " on restart: " + rc.message());
    };
    for (std::filesystem::directory_iterator it(f.dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string n = path_to_utf8(it->path().filename());
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
            for (const render::RasterScene& s : f.scenes)
                if (n.compare(0, f.name.size() + s.camera.name.size() + 2, f.name + "_" + s.camera.name + "_") == 0) {
                    erase(it->path());
                    break;
                }
            continue;
        }
        if (n.size() < ext.size() + 11 || n.compare(n.size() - ext.size(), ext.size(), ext) != 0) continue;
        const std::string digits = n.substr(n.size() - ext.size() - 10, 10);
        if (digits.find_first_not_of("0123456789") != std::string::npos) continue;
        bool ours = false;
        for (const render::RasterScene& s : f.scenes) ours = ours || n.compare(0, f.name.size() + s.camera.name.size() + 2, f.name + "_" + s.camera.name + "_") == 0;
        if (ours && std::stoull(digits) > step) erase(it->path());
    }
}

std::vector<std::vector<std::uint32_t>> ImageOutputs::fragment_counts() const {
    std::vector<std::vector<std::uint32_t>> all;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) all.push_back(b->read_counts());
    return all;
}

std::vector<std::uint32_t> ImageOutputs::triangle_fragments() const {
    std::vector<std::uint32_t> counts(options_.raster ? options_.raster->test_triangles.size() : 0, 0u);
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) {
        if (counts.empty()) break;
        const render::BlockInputs& in = b->inputs();
        if (in.offset[0] == 0 && in.offset[1] == 0 && in.offset[2] == 0) counts = b->read_triangle_counts();
    }
    return counts;
}

std::vector<std::vector<float>> ImageOutputs::q_fields() const {
    std::vector<std::vector<float>> all;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) all.push_back(b->read_q());
    return all;
}

std::vector<std::vector<render::IsoTriangle>> ImageOutputs::iso_triangles() const {
    std::vector<std::vector<render::IsoTriangle>> all;
    for (const std::unique_ptr<render::BlockRenderer>& b : blocks_) all.push_back(b->read_iso_triangles());
    return all;
}

std::string ImageOutputs::describe() const {
    if (options_.live) {
        std::string o;
        if (loop_frames_ > 0) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "live window frame time: %.3f ms per frame in the stepping loop (device work and download, %llu frames)\n", 1000.0 * device_seconds_ / static_cast<double>(loop_frames_), static_cast<unsigned long long>(loop_frames_));
            o += buf;
        }
        if (!blocks_.empty()) o += blocks_.front()->describe();
        return o;
    }
    if (options_.files) {
        const std::string& mode = options_.files->mode;
        const bool ray = mode == "raytrace";
        std::string o = "image outputs: " + mode + " frames " + std::to_string(options_.width) + " x " + std::to_string(options_.height) + ", every " + std::to_string(options_.every) + " steps, " + std::to_string(options_.files->scenes.size()) +
                        " cameras, " + std::to_string(blocks_.size()) + " blocks\n";
        const FrameStats fs = frame_stats();
        if (fs.frames > 0) {
            char buf[460];
            const std::string depth_text = ray ? " at depth " + std::to_string(options_.files->depth) : std::string();
            std::snprintf(buf, sizeof buf, "frame time: %s %u x %u%s: %.3f ms per frame in the stepping loop (device work and download), %.3f ms per frame in the writer thread (composite, encode and write) (%llu frames)\n", mode.c_str(), options_.width, options_.height, depth_text.c_str(),
                          1000.0 * fs.device_seconds / static_cast<double>(std::max<std::uint64_t>(fs.loop_frames, 1)), 1000.0 * fs.file_seconds / static_cast<double>(fs.frames), static_cast<unsigned long long>(fs.frames));
            o += buf;
        }
        if (ray && blocks_.size() > 1) o += "secondary rays end at block faces (forwarded rays between blocks are deferred; colours of pixels whose secondary rays cross a block face differ from the one-block frame, depth and hit mask do not)\n";
        if (!blocks_.empty()) o += blocks_.front()->describe();
        return o;
    }
    std::string o = "image outputs: probe frame " + std::to_string(options_.width) + " x " + std::to_string(options_.height) + ", every " + std::to_string(options_.every) + " steps, " + std::to_string(blocks_.size()) + " blocks\n";
    if (!blocks_.empty()) o += blocks_.front()->describe();
    return o;
}

#else

void require_graphics() { throw Error(ErrorKind::Configuration, "IO-30: the graphics component is not built (TURBOLBM_GRAPHICS=OFF)"); }

std::string png_form() { return std::string(); }

BodyField make_body_field(Engine&, const BodySample&) { return {}; }

std::unique_ptr<ImageRuntime> open_image_runtime(Engine&, const turbolbm::Images&, bool, BodyField) {
    require_graphics();
    return nullptr;
}

#endif

}
