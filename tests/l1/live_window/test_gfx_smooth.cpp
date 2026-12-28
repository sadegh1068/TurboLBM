#include <ostream>

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "turbolbm/turbolbm.hpp"
#include "render/image/image.hpp"
#include "render/raster/camera.hpp"
#include "render/raster/composite.hpp"
#include "sim/api/images_test.hpp"
#include "sim/api/impl.hpp"
#include "gfx_rig.hpp"

namespace {

using namespace turbolbm_gfx_live;

ol::ShapeSpec sphere(std::array<double, 3> c, double r) {
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args = {{"center", {c[0], c[1], c[2]}}, {"radius", {r}}};
    return s;
}

ol::Images images(const fs::path& dir, const char* name, ol::Camera c, bool smooth, const char* mode = "raster", std::uint64_t every = 1000000000ull, std::array<std::uint32_t, 2> size = {160, 120}) {
    ol::Images i;
    i.path = dir.string();
    i.name = name;
    i.every = every;
    i.cameras = {c};
    i.size = size;
    i.mode = mode;
    i.smooth_bodies = smooth;
    i.wall_colour = {0.75, 0.75, 0.75};
    return i;
}

void save(const rd::Composite& c, const std::string& file) {
    const std::vector<std::uint8_t> rgba = rd::composite_rgba(c);
    rd::write_png(out_dir() / file, c.w, c.h, rgba.data(), rd::PngMode::stored);
}

std::size_t differing(const rd::Composite& a, const rd::Composite& b) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.colour.size(); ++i) n += a.colour[i] != b.colour[i] || a.depth[i] != b.depth[i] ? 1 : 0;
    return n;
}

constexpr double kR = 14.0, kDist = 60.0, kFov = 40.0;
constexpr std::uint32_t kPx = 256;
constexpr double kTol = 1.5;

struct Outline {
    std::size_t covered = 0, analytic = 0, mismatched = 0;
    double worst = 0.0;
};

Outline outline(const rd::Composite& c, const std::array<double, 3>& centre, const ol::Camera& cam) {
    rd::CameraSetup k;
    for (std::size_t a = 0; a < 3; ++a) {
        k.position[a] = static_cast<float>(cam.position[a]);
        k.look_at[a] = static_cast<float>(cam.look_at[a]);
        k.up[a] = static_cast<float>(cam.up[a]);
    }
    k.fov_y = static_cast<float>(cam.fov * 3.14159265358979323846 / 180.0);
    k.near_distance = static_cast<float>(cam.near_distance);
    k.width = c.w;
    k.height = c.h;
    const rd::cam::Basis b = rd::cam::make_basis(k);
    const double r_px = 0.5 * c.h * std::tan(std::asin(kR / kDist)) / std::tan(0.5 * kFov * 3.14159265358979323846 / 180.0);
    Outline o;
    for (std::uint32_t j = 0; j < c.h; ++j)
        for (std::uint32_t i = 0; i < c.w; ++i) {
            float d[3];
            rd::cam::pixel_ray(b, i, j, d);
            double dd[3], oc[3], bq = 0.0, cq = 0.0, n2 = 0.0;
            for (int a = 0; a < 3; ++a) n2 += static_cast<double>(d[a]) * d[a];
            for (int a = 0; a < 3; ++a) {
                dd[a] = d[a] / std::sqrt(n2);
                oc[a] = cam.position[static_cast<std::size_t>(a)] - centre[static_cast<std::size_t>(a)];
                bq += dd[a] * oc[a];
                cq += oc[a] * oc[a];
            }
            const bool hit = bq * bq - (cq - kR * kR) > 0.0;
            const bool got = c.depth[static_cast<std::size_t>(j) * c.w + i] != 0xFFFFFFFFu;
            o.covered += got ? 1 : 0;
            o.analytic += hit ? 1 : 0;
            if (hit != got) {
                ++o.mismatched;
                const double rho = std::hypot(i + 0.5 - 0.5 * c.w, j + 0.5 - 0.5 * c.h);
                o.worst = std::max(o.worst, std::abs(rho - r_px));
            }
        }
    return o;
}

void silhouette(const char* device) {
    const std::array<double, 3> centre{19.3, 19.6, 19.45};
    const ol::Camera cam = camera("eye", {centre[0] - kDist * 0.8, centre[1] - kDist * 0.6, centre[2]}, centre, {0.0, 0.0, 1.0}, kFov);
    ol::Simulation sim(options(device, {40, 40, 40}, {1, 1, 1}));
    for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(f, face("Periodic"));
    (void)sim.geometry_add(sphere(centre, kR), "wall");
    const fs::path dir = out_dir() / (std::string("smooth_silhouette_") + device);
    sim.output_images(images(dir, "smooth", cam, true, "raster", 1000000000ull, {kPx, kPx}));
    sim.output_images(images(dir, "cubes", cam, false, "raster", 1000000000ull, {kPx, kPx}));
    sim.output_images(images(dir, "ray", cam, true, "raytrace", 1000000000ull, {kPx, kPx}));
    const rd::Composite smooth = turbolbm::sim::api::composite_camera_now(sim, 0, "eye");
    const rd::Composite cubes = turbolbm::sim::api::composite_camera_now(sim, 1, "eye");
    const rd::Composite ray = turbolbm::sim::api::composite_camera_now(sim, 2, "eye");
    save(smooth, std::string("smooth_silhouette_") + device + ".png");
    save(cubes, std::string("smooth_silhouette_cubes_") + device + ".png");
    save(ray, std::string("smooth_silhouette_ray_") + device + ".png");
    const Outline s = outline(smooth, centre, cam), k = outline(cubes, centre, cam), y = outline(ray, centre, cam);
    MESSAGE(std::string(device) << ": smooth " << s.covered << " px vs disc " << s.analytic << ", " << s.mismatched << " disagree, worst " << s.worst << " px; cubes " << k.mismatched << " disagree, worst " << k.worst << " px; raytrace " << y.mismatched
                   << " disagree, worst " << y.worst << " px");
    CHECK_MESSAGE(s.worst <= kTol, std::string(device) << ": a pixel " << s.worst << " px from the analytic outline (tolerance " << kTol << ")");
    CHECK_MESSAGE(y.worst <= kTol, std::string(device) << ": raytrace frame, a pixel " << y.worst << " px from the analytic outline (tolerance " << kTol << ")");
    CHECK_MESSAGE(s.analytic > 20000, "the disc has " << s.analytic << " pixels");
    CHECK_MESSAGE(k.worst > kTol, "control: the cube faces stay within " << k.worst << " px of the outline");
}

constexpr Part kShape{24, 22, 14};

ol::Simulation channel(const char* device, const Part& blocks) {
    ol::Simulation sim(options(device, kShape, blocks));
    sim.boundary("x-", face("Periodic"));
    sim.boundary("x+", face("Periodic"));
    for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
    sim.add_body_force({2e-5, 0.0, 0.0});
    (void)sim.geometry_add(sphere({12.0, 11.3, 7.4}, 4.6), "wall");
    (void)sim.geometry_add(sphere({4.0, 6.0, 0.5}, 3.2), "wall");
    sim.init("u", "0.01*sin(2*pi*z/Nz), 0.004*sin(2*pi*x/Nx), 0.006*sin(2*pi*y/Ny)");
    return sim;
}

const ol::Camera kView = camera("view", {40.0, -16.0, 26.0}, {12.0, 11.0, 5.0}, {0.0, 0.0, 1.0}, 50.0);

void partitions(const char* device) {
    std::map<std::string, std::vector<rd::Composite>> got;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}, Part{2, 2, 1}}) {
        const fs::path dir = out_dir() / (std::string("smooth_parts_") + device);
        ol::Simulation sim = channel(device, p);
        ol::Slice sl;
        sl.axis = "y";
        sl.position = 0.75;
        ol::QCriterion q;
        q.value = 2e-7;
        q.range = std::array<double, 2>{0.0, 0.02};
        for (const char* mode : {"raster", "raytrace"}) {
            ol::Images i = images(dir, mode, kView, true, mode);
            i.slices = {sl};
            i.q_criterion = q;
            sim.output_images(i);
        }
        sim.output_images(images(dir, "cubes", kView, false));
        sim.run(20);
        got["raster"].push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "view"));
        got["raytrace"].push_back(turbolbm::sim::api::composite_camera_now(sim, 1, "view"));
        if (p == Part{1, 1, 1}) {
            save(got["raster"].back(), std::string("smooth_parts_raster_") + device + ".png");
            save(got["raytrace"].back(), std::string("smooth_parts_raytrace_") + device + ".png");
            ol::Simulation plain = channel(device, p);
            plain.output_images(images(dir, "smooth", kView, true));
            plain.output_images(images(dir, "cubes", kView, false));
            plain.run(20);
            const rd::Composite a = turbolbm::sim::api::composite_camera_now(plain, 0, "view"), b = turbolbm::sim::api::composite_camera_now(plain, 1, "view");
            save(a, std::string("smooth_plain_") + device + ".png");
            save(b, std::string("smooth_plain_cubes_") + device + ".png");
            const std::size_t n = differing(a, b);
            CHECK_MESSAGE(n > 500, "control: the smooth bodies change only " << n << " pixels of the frame");
        }
    }
    for (const auto& [mode, cs] : got)
        for (std::size_t k = 1; k < cs.size(); ++k) {
            std::size_t dc = 0, dd = 0;
            for (std::size_t i = 0; i < cs[0].colour.size(); ++i) {
                dc += cs[0].colour[i] != cs[k].colour[i] ? 1 : 0;
                dd += cs[0].depth[i] != cs[k].depth[i] ? 1 : 0;
            }
            CHECK_MESSAGE(dc == 0, std::string(device) << " " << mode << " partition " << k << ": " << dc << " colours differ from one block");
            CHECK_MESSAGE(dd == 0, std::string(device) << " " << mode << " partition " << k << ": " << dd << " depth keys differ from one block");
        }
}

void identity(const char* device, const Part& blocks) {
    const fs::path dir = out_dir() / (std::string("smooth_identity_") + device);
    ol::Simulation a = channel(device, blocks);
    a.output_images(images(dir, "never", kView, false));
    a.run(20);
    a.run(20);
    ol::Simulation b = channel(device, blocks);
    b.output_images(images(dir, "smooth", kView, true, "raster", 4));
    b.output_images(images(dir, "cubes", kView, false, "raytrace", 8));
    ol::Window w;
    w.headless = true;
    w.view.every = 4;
    w.view.size = {96, 72};
    b.live_window(w);
    b.run(20);
    ol::SimulationTestAccess::impl(b).window_rt->input_key(int('R'));
    b.run(20);
    CHECK_MESSAGE(ol::SimulationTestAccess::impl(b).window_rt->frames_shown() == 10, "window frames at 4, 8, ..., 40: " << ol::SimulationTestAccess::impl(b).window_rt->frames_shown());
    CHECK(fs::exists(dir / "smooth_view_0000000040.png"));
    compare(state_of(a), state_of(b), std::string(device) + " smooth bodies, blocks " + std::to_string(blocks[0]) + "x" + std::to_string(blocks[1]) + "x" + std::to_string(blocks[2]));
}

void program_text(const char* device) {
    const fs::path dir = out_dir() / (std::string("smooth_text_") + device);
    for (const bool curved : {false, true}) {
        ol::Simulation sim(options(device, kShape, {2, 1, 1}));
        sim.boundary("x-", face("Periodic"));
        sim.boundary("x+", face("Periodic"));
        for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
        ol::ShapeSpec box;
        box.type = "Box";
        box.args = {{"lo", {9.0, 8.0, 4.0}}, {"hi", {14.0, 13.0, 9.0}}};
        (void)sim.geometry_add(box, "wall");
        if (curved) (void)sim.geometry_add(sphere({18.0, 11.0, 7.0}, 3.0), "wall");
        for (const char* mode : {"raster", "raytrace"}) {
            sim.output_images(images(dir, (std::string(mode) + "_on").c_str(), kView, true, mode));
            sim.output_images(images(dir, (std::string(mode) + "_off").c_str(), kView, false, mode));
        }
        auto& impl = ol::SimulationTestAccess::impl(sim);
        for (std::size_t m = 0; m < 2; ++m) {
            const rd::Composite on = turbolbm::sim::api::composite_camera_now(sim, 2 * m, "view"), off = turbolbm::sim::api::composite_camera_now(sim, 2 * m + 1, "view");
            for (std::size_t b = 0; b < 2; ++b) {
                const std::string t_on = turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(2 * m)), b);
                const std::string t_off = turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(2 * m + 1)), b);
                if (!curved) {
                    CHECK_MESSAGE(t_on == t_off, std::string(device) << " mode " << m << " block " << b << ": the program text without a curved shape depends on smooth_bodies");
                    CHECK(t_on.find("rd_body_") == std::string::npos);
                } else {
                    CHECK_MESSAGE(t_on.find("rd_body_1") != std::string::npos, "control: no body section with a sphere");
                    CHECK(t_off.find("rd_body_") == std::string::npos);
                }
            }
            if (!curved) CHECK_MESSAGE(differing(on, off) == 0, std::string(device) << " mode " << m << ": the frame without a curved shape depends on smooth_bodies");
            else CHECK_MESSAGE(differing(on, off) > 50, std::string(device) << " mode " << m << " control: the sphere changes only " << differing(on, off) << " pixels");
        }
    }
}

void free_surface(const char* device) {
    std::vector<rd::Composite> raster, ray;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}}) {
        ol::Options o = options(device, {20, 14, 14}, p);
        o.collision.kind = "TRT";
        o.collision.viscosity = 0.1;
        o.free_surface = ol::FreeSurface{};
        o.free_surface->sigma = 0.01;
        ol::Simulation sim(o);
        for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, face("Periodic"));
        for (const char* f : {"z-", "z+"}) sim.boundary(f, face("Wall"));
        sim.add_body_force({0.0, 0.0, -1e-4});
        ol::ShapeSpec pool;
        pool.type = "Box";
        pool.args = {{"lo", {-1.0, -1.0, -1.0}}, {"hi", {21.0, 15.0, 6.0}}};
        sim.fill(pool);
        (void)sim.geometry_add(sphere({10.2, 6.8, 5.6}, 3.4), "wall");
        const fs::path dir = out_dir() / (std::string("smooth_fs_") + device);
        const ol::Camera v = camera("v", {34.0, -12.0, 20.0}, {10.0, 7.0, 5.0}, {0.0, 0.0, 1.0}, 50.0);
        sim.output_images(images(dir, "raster", v, true, "raster"));
        sim.output_images(images(dir, "ray", v, true, "raytrace"));
        sim.output_images(images(dir, "cubes", v, false, "raster"));
        sim.run(10);
        raster.push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "v"));
        ray.push_back(turbolbm::sim::api::composite_camera_now(sim, 1, "v"));
        if (p == Part{1, 1, 1}) {
            auto& impl = ol::SimulationTestAccess::impl(sim);
            CHECK(turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(0)), 0).find("rd_body_1") != std::string::npos);
            CHECK_MESSAGE(turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(1)), 0).find("rd_body_") == std::string::npos, "a raytraced free-surface output keeps the cube faces");
            save(raster.back(), std::string("smooth_fs_raster_") + device + ".png");
            save(ray.back(), std::string("smooth_fs_raytrace_") + device + ".png");
            const std::size_t n = differing(raster.back(), turbolbm::sim::api::composite_camera_now(sim, 2, "v"));
            CHECK_MESSAGE(n > 50, "control: the smooth body changes only " << n << " pixels of the free-surface frame");
        }
    }
    CHECK_MESSAGE(differing(raster[0], raster[1]) == 0, std::string(device) << " free surface raster: the 2 x 1 x 1 frame differs from one block");
    std::size_t depth = 0;
    for (std::size_t i = 0; i < ray[0].depth.size(); ++i) depth += ray[0].depth[i] != ray[1].depth[i] ? 1 : 0;
    CHECK_MESSAGE(depth == 0, std::string(device) << " free surface raytrace: " << depth << " depth keys differ from one block (colours may differ by the approximation of 07-G3)");
}

constexpr Part kPer{32, 24, 20};

void periodic_caps(const char* device) {
    struct End {
        const char* cam;
        std::array<double, 3> centre;
        double plane, cam_x;
    };
    const double r = 5.0;
    const End ends[2] = {{"low", {1.3, 7.0, 10.0}, -0.5, -30.0}, {"high", {29.4, 16.0, 10.0}, 31.5, 62.0}};
    std::map<std::string, std::vector<rd::Composite>> got;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}}) {
        ol::Simulation sim(options(device, kPer, p));
        for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(f, face("Periodic"));
        for (const End& e : ends) (void)sim.geometry_add(sphere(e.centre, r), "wall");
        const fs::path dir = out_dir() / (std::string("smooth_periodic_") + device);
        for (const End& e : ends) {
            const ol::Camera cam = camera(e.cam, {e.cam_x, e.centre[1], e.centre[2]}, e.centre, {0.0, 0.0, 1.0}, 24.0);
            sim.output_images(images(dir, e.cam, cam, true, "raster", 1000000000ull, {160, 160}));
        }
        for (std::size_t k = 0; k < 2; ++k) {
            const End& e = ends[k];
            const rd::Composite c = turbolbm::sim::api::composite_camera_now(sim, k, e.cam);
            got[e.cam].push_back(c);
            if (p != Part{1, 1, 1}) continue;
            save(c, std::string("smooth_periodic_") + e.cam + "_" + device + ".png");
            const ol::Camera cam = camera(e.cam, {e.cam_x, e.centre[1], e.centre[2]}, e.centre, {0.0, 0.0, 1.0}, 24.0);
            rd::CameraSetup k2;
            for (std::size_t a = 0; a < 3; ++a) {
                k2.position[a] = static_cast<float>(cam.position[a]);
                k2.look_at[a] = static_cast<float>(cam.look_at[a]);
                k2.up[a] = static_cast<float>(cam.up[a]);
            }
            k2.fov_y = static_cast<float>(cam.fov * 3.14159265358979323846 / 180.0);
            k2.near_distance = static_cast<float>(cam.near_distance);
            k2.width = c.w;
            k2.height = c.h;
            const rd::cam::Basis b = rd::cam::make_basis(k2);
            const double rc = std::sqrt(r * r - (e.centre[0] - e.plane) * (e.centre[0] - e.plane));
            std::size_t checked = 0, bad = 0;
            double worst = 0.0;
            for (std::uint32_t j = 0; j < c.h; ++j)
                for (std::uint32_t i = 0; i < c.w; ++i) {
                    float d[3];
                    rd::cam::pixel_ray(b, i, j, d);
                    double n2 = 0.0;
                    for (int a = 0; a < 3; ++a) n2 += static_cast<double>(d[a]) * d[a];
                    const double dx = d[0] / std::sqrt(n2);
                    const double t = (e.plane - e.cam_x) / dx;
                    const double py = e.centre[1] + t * d[1] / std::sqrt(n2), pz = e.centre[2] + t * d[2] / std::sqrt(n2);
                    if (std::hypot(py - e.centre[1], pz - e.centre[2]) > rc - 1.5) continue;
                    ++checked;
                    const std::uint32_t key = c.depth[static_cast<std::size_t>(j) * c.w + i];
                    const double got_t = key == 0xFFFFFFFFu ? 1e30 : static_cast<double>(std::bit_cast<float>(key));
                    worst = std::max(worst, std::abs(got_t - t));
                    bad += std::abs(got_t - t) > 0.01 ? 1 : 0;
                }
            MESSAGE(std::string(device) << " " << std::string(e.cam) << " cap: " << checked << " pixels inside the cut circle, " << bad << " off the plane, worst " << worst << " cells");
            CHECK(checked > 500);
            CHECK_MESSAGE(bad == 0, std::string(device) << " " << std::string(e.cam) << ": " << bad << " pixels of the cut do not lie on the plane x = " << e.plane << " (a hole), worst " << worst << " cells");
        }
    }
    for (const auto& [cam, cs] : got) CHECK_MESSAGE(differing(cs[0], cs[1]) == 0, std::string(device) << " " << cam << ": the 2 x 1 x 1 frame differs from one block");
}

ol::ShapeSpec box(std::array<double, 3> lo, std::array<double, 3> hi) {
    ol::ShapeSpec s;
    s.type = "Box";
    s.args = {{"lo", {lo[0], lo[1], lo[2]}}, {"hi", {hi[0], hi[1], hi[2]}}};
    return s;
}

void shapes(const char* device) {
    const fs::path dir = out_dir() / (std::string("smooth_shapes_") + device);
    std::vector<rd::Composite> uni;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}}) {
        ol::Simulation sim(options(device, kShape, p));
        sim.boundary("x-", face("Periodic"));
        sim.boundary("x+", face("Periodic"));
        for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
        ol::ShapeSpec u = sphere({12.0, 11.3, 7.4}, 4.0);
        u.with = {box({12.0, 9.0, 5.0}, {18.0, 13.0, 9.0})};
        (void)sim.geometry_add(u, "wall");
        ol::ShapeSpec bb = box({3.0, 4.0, 3.0}, {6.0, 7.0, 6.0});
        bb.with = {box({5.0, 6.0, 5.0}, {8.0, 9.0, 8.0})};
        sim.output_images(images(dir, "union", kView, true));
        sim.output_images(images(dir, "cubes", kView, false));
        uni.push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "view"));
        if (p == Part{1, 1, 1}) {
            save(uni.back(), std::string("smooth_union_") + device + ".png");
            CHECK_MESSAGE(differing(uni.back(), turbolbm::sim::api::composite_camera_now(sim, 1, "view")) > 100, "control: the union is not drawn smooth");
            ol::Simulation boxes(options(device, kShape, p));
            boxes.boundary("x-", face("Periodic"));
            boxes.boundary("x+", face("Periodic"));
            (void)boxes.geometry_add(bb, "wall");
            boxes.output_images(images(dir, "boxes", kView, true));
            (void)turbolbm::sim::api::composite_camera_now(boxes, 0, "view");
            auto& impl = ol::SimulationTestAccess::impl(boxes);
            CHECK(turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(0)), 0).find("rd_body_") == std::string::npos);
            auto& impl2 = ol::SimulationTestAccess::impl(sim);
            CHECK(turbolbm::sim::api::render_program_text(turbolbm::sim::api::image_outputs_of(*impl2.image_rt.at(0)), 0).find("rd_body_1") != std::string::npos);
        }
    }
    CHECK_MESSAGE(differing(uni[0], uni[1]) == 0, std::string(device) << " union: the 2 x 1 x 1 frame differs from one block");

    std::vector<rd::Composite> si;
    for (const bool in_si : {false, true}) {
        ol::Options o = options(device, kShape, {1, 1, 1});
        o.units = std::array<std::pair<double, double>, 3>{{{0.001, 1.0}, {0.1, 0.05}, {1000.0, 1.0}}};
        ol::Simulation sim(o);
        sim.boundary("x-", face("Periodic"));
        sim.boundary("x+", face("Periodic"));
        for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
        ol::ShapeSpec s = in_si ? sphere({0.0121, 0.0113, 0.0074}, 0.0046) : sphere({12.1, 11.3, 7.4}, 4.6);
        s.si = in_si;
        (void)sim.geometry_add(s, "wall");
        sim.output_images(images(dir, in_si ? "si" : "lattice", kView, true));
        si.push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "view"));
    }
    save(si[1], std::string("smooth_si_") + device + ".png");
    const std::size_t n = differing(si[0], si[1]);
    MESSAGE(std::string(device) << " SI sphere: " << n << " pixels differ from the lattice sphere");
    CHECK_MESSAGE(n <= 10, std::string(device) << " SI sphere: " << n << " pixels differ from the same sphere in lattice units");
}

}

TEST_CASE("smooth bodies cut by periodic faces are closed at the cut, on 1 block and on a block cut along that axis") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { periodic_caps(d); }
    }
}

TEST_CASE("a sphere united with a box is drawn smooth, two boxes are not; an SI sphere equals the lattice sphere") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { shapes(d); }
    }
}

TEST_CASE("smooth bodies: the sphere frame covers the analytic disc within 1.5 pixels of its outline, the cube faces do not") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) {
            MESSAGE("no " << std::string(d) << " device: skipped");
            continue;
        }
        SUBCASE(d) { silhouette(d); }
    }
}

TEST_CASE("smooth bodies with a slice and the Q surface: frames on 2x1x1 and 2x2x1 blocks equal one block, raster and raytrace") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { partitions(d); }
    }
}

TEST_CASE("image outputs and a window drawing smooth bodies leave the state bit-identical on 1 and 2 blocks") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            identity(d, {1, 1, 1});
            identity(d, {2, 1, 1});
        }
    }
}

TEST_CASE("without a curved shape the render program and the frame do not depend on smooth_bodies") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { program_text(d); }
    }
}

TEST_CASE("smooth bodies with the free surface: frames on 2x1x1 blocks equal one block") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { free_surface(d); }
    }
}
