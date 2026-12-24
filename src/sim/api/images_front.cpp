#include <algorithm>
#include <cctype>
#include <exception>
#include <functional>

#include "base/error.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/api/image_decls.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/core/run/control.hpp"
#include "sim/core/run/manifest.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace md = turbolbm::model;
using turbolbm::Error;
using turbolbm::ErrorKind;

void Simulation::Impl::output_images(const Images& in) {
    require_open("output_images");
    sa::require_graphics();
    if (const std::optional<sa::ImagesProblem> p = sa::check_images(in)) throw Error(ErrorKind::Configuration, "IO-30: " + p->text);
    for (const Images& e : images) {
        if (e.name != in.name || e.format != in.format) continue;
        if (sa::path_from_utf8(e.path).lexically_normal() != std::filesystem::absolute(sa::path_from_utf8(in.path)).lexically_normal()) continue;
        for (const Camera& a : e.cameras)
            for (const Camera& b : in.cameras)
                if (a.name == b.name)
                    throw Error(ErrorKind::Configuration, "IO-30: the image output '" + in.name + "' in " + sa::path_to_utf8(std::filesystem::absolute(sa::path_from_utf8(in.path))) + " would write the same files as an output declared before it (camera '" + a.name + "', name '" + in.name + "', format " + in.format + ")");
    }
    Images d = in;
    d.path = sa::path_to_utf8(std::filesystem::absolute(sa::path_from_utf8(in.path)));
    images.push_back(std::move(d));
}

void Simulation::output_images(const Images& in) { impl_->output_images(in); }

void Simulation::Impl::live_window(const Window& in) {
    require_open("live_window");
    sa::require_graphics();
    if (window) throw Error(ErrorKind::Configuration, "GFX-35: a simulation has at most one live window");
    if (const std::optional<sa::ImagesProblem> p = sa::check_window(in)) throw Error(ErrorKind::Configuration, "GFX-35: " + p->text);
    window = in;
}

std::vector<Images> Simulation::Impl::image_views() const {
    std::vector<Images> v = images;
    if (window) {
        v.push_back(sa::window_view(*window));
        sa::add_placeholder_camera(v.back());
    }
    return v;
}

void Simulation::live_window(const Window& in) { impl_->live_window(in); }

bool Simulation::Impl::show() {
    stop_why = StopReason::none;
    if (!window || (sa::window_headless(*window) && !show_headless)) return false;
    finalize();
    if (!window_rt || !window_rt->open()) return false;
    if (opt.policy == "strict" && !window_rt->derived_fields().empty()) {
        turbolbm::sim::Consumer c;
        c.name = "window";
        c.fields = window_rt->derived_fields();
        c.start = time();
        c.every = 0;
        const std::size_t id = engine->add_consumer(std::move(c));
        struct Remove {
            turbolbm::sim::api::Engine& e;
            std::size_t id;
            ~Remove() {
                try {
                    e.remove_consumer(id);
                } catch (...) {
                }
            }
        } remove{*engine, id};
        engine->run(0);
    }
    std::error_code ec;
    turbolbm::sim::run::StopControl ctl(std::filesystem::temp_directory_path(ec) / "turbolbm_no_stop_file_directory");
    struct Installed {
        turbolbm::sim::run::StopControl* c = nullptr;
        ~Installed() {
            if (c != nullptr) c->uninstall();
        }
    } installed;
    try {
        ctl.install();
        installed.c = &ctl;
    } catch (const Error&) {
    }
    window_rt->show(time(), [&] { return installed.c != nullptr && ctl.poll(); });
    if (ctl.reason() != turbolbm::sim::run::StopReason::signal) return false;
    stop_why = StopReason::signal;
    return true;
}

bool Simulation::show() { return impl_->show(); }
bool Simulation::window_open() const { return impl_->window_rt != nullptr && impl_->window_rt->open(); }

void Simulation::Impl::check_images_model(const md::ModelConfig& cfg, const md::ModuleRegistry& modules) const {
    if (images.empty() && !window) return;
    md::ModelConfig probe = cfg;
    probe.component_halos.clear();
    probe.block = md::BlockGeometry{opt.shape, {false, false, false}, 0};
    const md::ActiveSet active = md::resolve(modules, probe);
    const md::ModelRegistry reg = md::build_registry(active, probe);
    std::vector<std::string> sets;
    for (const Particles& p : opt.particles) sets.push_back(p.name);
    sa::check_images_model(image_views(), reg.fields, sets, fs_on(), opt.shape);
}

std::vector<ShapeSpec> Simulation::Impl::smooth_shapes() const {
    const std::function<bool(const ShapeSpec&)> boxes_only = [&](const ShapeSpec& s) {
        std::string t = s.type;
        for (char& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (t != "box") return false;
        for (const ShapeSpec& w : s.with)
            if (!boxes_only(w)) return false;
        return true;
    };
    std::vector<ShapeSpec> out;
    for (const GeomDecl& g : geoms)
        if (g.kind == "wall" && !g.motion && !boxes_only(g.shape) && !has_mesh(g.shape)) out.push_back(g.shape);
    out.insert(out.end(), restored_smooth.begin(), restored_smooth.end());
    return out;
}

sa::BodySample Simulation::Impl::body_sample() const {
    const auto draws = [&](const Images& i, const bool is_window) { return i.smooth_bodies && i.walls && !((fs_on() || i.scalar) && (is_window || i.mode == "raytrace")); };
    bool wanted = window && draws(window->view, true);
    for (const Images& i : images) wanted = wanted || draws(i, false);
    if (!wanted) return {};
    std::vector<std::pair<turbolbm::sim::geo::ShapePtr, double>> shapes;
    for (const ShapeSpec& s : smooth_shapes()) shapes.emplace_back(build_shape(s), s.si ? units->m() : 1.0);
    if (shapes.empty()) return {};
    return [shapes = std::move(shapes)](std::int64_t x, std::int64_t y, std::int64_t z) {
        double v = -1.0e300;
        for (const auto& [s, m] : shapes) v = std::max(v, 1e-6 - s->sd({static_cast<double>(x) * m, static_cast<double>(y) * m, static_cast<double>(z) * m}) / m);
        return static_cast<float>(v);
    };
}

void Simulation::Impl::open_images() {
    window_rt.reset();
    image_rt.clear();
    const sa::BodyField body_field = sa::make_body_field(*engine, body_sample());
    for (const Images& i : images) image_rt.push_back(sa::open_image_runtime(*engine, i, fs_on(), body_field));
    if (window) window_rt = sa::open_window_runtime(*engine, *window, fs_on(), body_field);
}

std::string Simulation::Impl::images_describe() const {
    if (images.empty() && !window) return {};
    std::string t;
    bool png = false;
    for (const Images& i : images) {
        png = png || i.format == "png";
        t += "image output: " + i.path + "/" + i.name + "_<camera>_<step>." + i.format + ", mode " + i.mode + ", frame " + std::to_string(i.size[0]) + " x " + std::to_string(i.size[1]) + ", every " + std::to_string(i.every) +
             " steps, cameras";
        for (std::size_t k = 0; k < i.cameras.size(); ++k) t += (k ? ", " : " ") + i.cameras[k].name;
        t += "\n";
    }
    if (png) t += "image files: PNG written with " + sa::png_form() + " deflate blocks\n";
    std::vector<std::string> fields;
    for (const md::HaloRequest& r : sa::image_halo_requests(image_views(), fs_on())) fields.push_back(r.field);
    t += "image halo: ";
    for (std::size_t k = 0; k < fields.size(); ++k) t += (k ? ", " : "") + fields[k];
    t += " at width 2, shape full (GFX-26); the extra bytes per exchange of the raised width are listed with the halo lines of each block\n";
    for (const std::unique_ptr<sa::ImageRuntime>& r : image_rt) t += r->describe();
    if (window_rt) t += window_rt->describe();
    return t;
}

void Simulation::Impl::images_fill_manifest(turbolbm::sim::run::Manifest& m) const {
    if (!images.empty()) {
        m.images_png = sa::png_form();
        m.images_writer = "background";
    }
    if (restore_halo_only) m.restore_repartition = "halo_width";
    struct Sum {
        double loop_s = 0.0, work_s = 0.0;
        std::uint64_t loop_n = 0;
    };
    std::vector<Sum> sums;
    for (const std::unique_ptr<sa::ImageRuntime>& r : image_rt) {
        const sa::ImageRuntime::Stats s = r->stats();
        const bool ray = s.mode == "raytrace";
        if (ray && s.blocks > 1) m.images_secondary_rays = "end at block faces";
        if (s.frames == 0) continue;
        turbolbm::sim::run::FrameTimeRecord* into = nullptr;
        for (turbolbm::sim::run::FrameTimeRecord& f : m.frame_times)
            if (f.mode == s.mode && f.width == s.width && f.height == s.height && (!ray || (f.depth && *f.depth == s.depth))) into = &f;
        if (into == nullptr) {
            std::string lattice_name = opt.lattice;
            for (char& ch : lattice_name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            m.frame_times.push_back({s.mode, lattice_name, s.width, s.height, opt.blocks, 0, 0.0, 0.0, 0.0, std::nullopt});
            if (ray) m.frame_times.back().depth = s.depth;
            into = &m.frame_times.back();
        }
        const std::size_t at = static_cast<std::size_t>(into - m.frame_times.data());
        if (sums.size() <= at) sums.resize(at + 1);
        sums[at].loop_s += s.device_seconds;
        sums[at].loop_n += s.loop_frames;
        sums[at].work_s += s.file_seconds;
        into->frames += s.frames;
    }
    for (std::size_t k = 0; k < sums.size() && k < m.frame_times.size(); ++k) {
        turbolbm::sim::run::FrameTimeRecord& f = m.frame_times[k];
        f.ms_loop_per_frame = sums[k].loop_n > 0 ? 1000.0 * sums[k].loop_s / static_cast<double>(sums[k].loop_n) : 0.0;
        f.ms_worker_per_frame = f.frames > 0 ? 1000.0 * sums[k].work_s / static_cast<double>(f.frames) : 0.0;
        f.ms_per_frame = f.ms_loop_per_frame + f.ms_worker_per_frame;
    }
}

void Simulation::Impl::drain_images() {
    std::exception_ptr first;
    for (const std::unique_ptr<sa::ImageRuntime>& r : image_rt) {
        try {
            r->drain();
        } catch (...) {
            if (!first) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
}

}
