#include <ostream>

#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "turbolbm/turbolbm.hpp"
#include "render/image/image.hpp"
#include "render/raster/camera.hpp"
#include "render/raster/composite.hpp"
#include "render/slices/slice_map.h"
#include "render/window/native_window.hpp"
#include "render/window/overlay.hpp"
#include "sim/api/images_test.hpp"
#include "sim/api/impl.hpp"
#include "gfx_rig.hpp"

#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall FindWindowExW(void* parent, void* after, const wchar_t* cls, const wchar_t* title);
extern "C" __declspec(dllimport) unsigned long __stdcall GetWindowThreadProcessId(void* hwnd, unsigned long* pid);
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentProcessId(void);
extern "C" __declspec(dllimport) int __stdcall PostMessageW(void* hwnd, unsigned int msg, std::uintptr_t wp, std::intptr_t lp);
extern "C" __declspec(dllimport) int __stdcall GetWindowTextW(void* hwnd, wchar_t* text, int max);
#endif

namespace {

using namespace turbolbm_gfx_live;

void write_png(const rd::Composite& c, const std::string& name) {
    const std::vector<std::uint8_t> rgba = rd::composite_rgba(c);
    rd::write_png(out_dir() / (name + ".png"), c.w, c.h, rgba.data(), rd::PngMode::stored);
}

ol::Slice slice(const char* axis, double position, bool fraction, const char* field, std::optional<std::array<double, 2>> range, const char* map, double opacity = 1.0) {
    ol::Slice s;
    s.axis = axis;
    s.position = position;
    s.fraction = fraction;
    s.field = field;
    s.range = range;
    s.colormap = map;
    s.opacity = opacity;
    return s;
}

ol::Images images(const fs::path& dir, const char* name, ol::Camera c, std::vector<ol::Slice> slices, const char* mode = "raster", std::uint64_t every = 1000000000ull) {
    ol::Images i;
    i.path = dir.string();
    i.name = name;
    i.every = every;
    i.cameras = {c};
    i.size = {160, 120};
    i.mode = mode;
    i.slices = std::move(slices);
    return i;
}

constexpr Part kShape1{24, 16, 12};
constexpr double kA = 0.001, kB = 0.0005;

struct Expect {
    const char* camera;
    rd::CameraSetup cam;
    std::uint32_t axis, cell, map;
    float lo, hi;
    int tolerance;
    std::function<double(int, int, int)> value;
};

rd::CameraSetup setup_of(const ol::Camera& c, const std::uint32_t w, const std::uint32_t h) {
    rd::CameraSetup k;
    k.name = c.name;
    for (std::size_t a = 0; a < 3; ++a) {
        k.position[a] = static_cast<float>(c.position[a]);
        k.look_at[a] = static_cast<float>(c.look_at[a]);
        k.up[a] = static_cast<float>(c.up[a]);
    }
    k.fov_y = static_cast<float>(c.fov * 3.14159265358979323846 / 180.0);
    k.near_distance = static_cast<float>(c.near_distance);
    k.width = w;
    k.height = h;
    return k;
}

int check_pixels(const rd::Composite& got, const Expect& e) {
    const rd::cam::Basis b = rd::cam::make_basis(e.cam);
    int checked = 0, bad = 0;
    for (std::uint32_t j = 1; j < got.h; j += 3)
        for (std::uint32_t i = 1; i < got.w; i += 3) {
            float d[3];
            rd::cam::pixel_ray(b, i, j, d);
            if (d[e.axis] == 0.0f) continue;
            const float t = (static_cast<float>(e.cell) - b.p[e.axis]) / d[e.axis];
            if (!(t > rd::cam::ray_start(b, d))) continue;
            int g[3];
            bool ok = true;
            for (std::uint32_t a = 0; a < 3; ++a) {
                if (a == e.axis) {
                    g[a] = static_cast<int>(e.cell);
                    continue;
                }
                const float x = b.p[a] + t * d[a] + 0.5f;
                const float fr = x - std::floor(x);
                g[a] = static_cast<int>(std::floor(x));
                ok = ok && fr > 0.05f && fr < 0.95f && g[a] >= 0 && g[a] < static_cast<int>(kShape1[a]);
            }
            if (!ok) continue;
            float rgb[3];
            rd::slm::slice_colour(e.map, rd::slm::slice_scale(static_cast<float>(e.value(g[0], g[1], g[2])), e.lo, e.hi), rgb);
            const std::uint32_t want = rd::cam::pack_colour(rgb), have_c = got.colour[j * got.w + i];
            int worst = 0;
            for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(static_cast<int>((want >> (8 * k)) & 0xFFu) - static_cast<int>((have_c >> (8 * k)) & 0xFFu)));
            if (worst > e.tolerance) {
                if (bad < 5) MESSAGE(e.camera << ": pixel (" << i << ", " << j << ") cell (" << g[0] << ", " << g[1] << ", " << g[2] << "): colour " << std::hex << have_c << ", reference " << want << std::dec);
                ++bad;
            }
            ++checked;
        }
    CHECK_MESSAGE(bad == 0, e.camera << ": " << bad << " of " << checked << " pixels differ from the reference");
    return checked;
}

void analytic(const char* device) {
    const fs::path dir = out_dir() / (std::string("analytic_") + device);
    ol::Simulation sim(options(device, kShape1, {1, 1, 1}));
    for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(f, face("Periodic"));
    sim.init("u", "A*y, A*z, 0", {{"A", kA}});
    sim.init("rho", "1 + B*x", {{"B", kB}});
    const ol::Camera top = camera("top", {11.5, 7.5, 40.0}, {11.5, 7.5, 5.0}, {0.0, 1.0, 0.0});
    const ol::Camera side = camera("side", {60.0, 7.5, 5.5}, {10.0, 7.5, 5.5}, {0.0, 0.0, 1.0});
    const ol::Camera front = camera("front", {11.5, -30.0, 5.5}, {11.5, 3.0, 5.5}, {0.0, 0.0, 1.0});
    sim.output_images(images(dir, "ux", top, {slice("z", 5, false, "ux", std::array<double, 2>{0.0, 15.0 * kA}, "grey")}));
    sim.output_images(images(dir, "speed", top, {slice("z", 5, false, "u", std::array<double, 2>{0.0, 16.0 * kA}, "viridis")}));
    sim.output_images(images(dir, "uy", side, {slice("x", 0.43, true, "uy", std::array<double, 2>{0.0, 11.0 * kA}, "viridis")}));
    sim.output_images(images(dir, "rho", front, {slice("y", 3, false, "rho", std::array<double, 2>{1.0, 1.0 + 23.0 * kB}, "coolwarm")}));
    sim.output_images(images(dir, "control", top, {slice("z", 5, false, "ux", std::array<double, 2>{0.0, 30.0 * kA}, "grey")}));
    const rd::Composite c0 = turbolbm::sim::api::composite_camera_now(sim, 0, "top");
    const rd::Composite c1 = turbolbm::sim::api::composite_camera_now(sim, 1, "top");
    const rd::Composite c2 = turbolbm::sim::api::composite_camera_now(sim, 2, "side");
    const rd::Composite c3 = turbolbm::sim::api::composite_camera_now(sim, 3, "front");
    const rd::Composite cc = turbolbm::sim::api::composite_camera_now(sim, 4, "top");
    write_png(c0, std::string("analytic_ux_") + device);
    write_png(c1, std::string("analytic_speed_") + device);
    write_png(c2, std::string("analytic_uy_") + device);
    write_png(c3, std::string("analytic_rho_") + device);
    const int n0 = check_pixels(c0, Expect{"ux", setup_of(top, 160, 120), 2, 5, 0, 0.0f, static_cast<float>(15.0 * kA), 0, [](int, int y, int) { return kA * y; }});
    const int n1 = check_pixels(c1, Expect{"speed", setup_of(top, 160, 120), 2, 5, 1, 0.0f, static_cast<float>(16.0 * kA), 1, [](int, int y, int) { return kA * std::sqrt(static_cast<double>(y) * y + 25.0); }});
    const int n2 = check_pixels(c2, Expect{"uy", setup_of(side, 160, 120), 0, 10, 1, 0.0f, static_cast<float>(11.0 * kA), 1, [](int, int, int z) { return kA * z; }});
    const int n3 = check_pixels(c3, Expect{"rho", setup_of(front, 160, 120), 1, 3, 2, 1.0f, static_cast<float>(1.0 + 23.0 * kB), 1, [](int x, int, int) { return 1.0 + kB * x; }});
    MESSAGE(std::string(device) << ": pixels checked " << n0 << ", " << n1 << ", " << n2 << ", " << n3);
    CHECK(n0 > 300);
    CHECK(n1 > 300);
    CHECK(n2 > 150);
    CHECK(n3 > 150);
    std::size_t differ = 0;
    for (std::size_t k = 0; k < c0.colour.size(); ++k) differ += c0.colour[k] != cc.colour[k] ? 1 : 0;
    CHECK_MESSAGE(differ > 1000, "control: another range changes only " << differ << " pixels");
}

constexpr Part kShape2{32, 24, 16};

ol::Simulation channel(const char* device, const Part& blocks, const char* policy = "auto") {
    ol::Options o = options(device, kShape2, blocks);
    o.policy = policy;
    ol::Simulation sim(o);
    sim.boundary("x-", face("Periodic"));
    sim.boundary("x+", face("Periodic"));
    for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
    sim.add_body_force({2e-5, 0.0, 0.0});
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args = {{"center", {12.0, 11.5, 7.5}}, {"radius", {4.0}}};
    (void)sim.geometry_add(s, "wall");
    sim.init("u", "0.01*sin(2*pi*z/Nz), 0.004*sin(2*pi*x/Nx), 0");
    return sim;
}

std::vector<ol::Slice> three_slices() {
    return {slice("z", 0.5, true, "u", std::array<double, 2>{0.0, 0.02}, "viridis"), slice("x", 21, false, "ux", std::array<double, 2>{-0.02, 0.02}, "coolwarm", 0.5),
            slice("y", 0.25, true, "rho", std::array<double, 2>{0.995, 1.005}, "grey")};
}

void partitions(const char* device) {
    const ol::Camera view = camera("view", {46.0, -18.0, 28.0}, {15.5, 11.5, 6.5}, {0.0, 0.0, 1.0}, 50.0);
    std::map<std::string, std::vector<rd::Composite>> got;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}, Part{2, 2, 1}}) {
        const std::string tag = std::to_string(p[0]) + "x" + std::to_string(p[1]) + "x" + std::to_string(p[2]);
        const fs::path dir = out_dir() / (std::string("parts_") + device + "_" + tag);
        ol::Simulation sim = channel(device, p);
        sim.output_images(images(dir, "raster", view, three_slices(), "raster"));
        sim.output_images(images(dir, "ray", view, three_slices(), "raytrace"));
        sim.output_images(images(dir, "plain", view, {}, "raster"));
        sim.output_images(images(dir, "prod", view, three_slices(), "raster", 20));
        sim.run(20);
        {
            const fs::path file = dir / "prod_view_0000000020.png";
            REQUIRE_MESSAGE(fs::exists(file), file.string());
            std::ifstream in(file, std::ios::binary);
            const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const rd::Composite c = turbolbm::sim::api::composite_camera_now(sim, 3, "view");
            const std::vector<std::uint8_t> rgba = rd::composite_rgba(c);
            CHECK_MESSAGE(bytes == rd::encode_png(c.w, c.h, rgba.data(), rd::png_zlib_available() ? rd::PngMode::zlib : rd::PngMode::stored), std::string(device) << " " << tag << ": the frame of the consumer is not the frame at step 20");
        }
        got["raster"].push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "view"));
        got["raytrace"].push_back(turbolbm::sim::api::composite_camera_now(sim, 1, "view"));
        if (p == Part{1, 1, 1}) {
            write_png(got["raster"].back(), std::string("parts_raster_") + device);
            write_png(got["raytrace"].back(), std::string("parts_raytrace_") + device);
            const rd::Composite plain = turbolbm::sim::api::composite_camera_now(sim, 2, "view");
            std::size_t differ = 0;
            for (std::size_t i = 0; i < plain.colour.size(); ++i) differ += plain.colour[i] != got["raster"].back().colour[i] ? 1 : 0;
            CHECK_MESSAGE(differ > 2000, "control: the slices change only " << differ << " pixels of the frame");
        }
    }
    for (const auto& [mode, cs] : got) {
        std::size_t content = 0;
        for (const std::uint32_t k : cs[0].depth) content += k != 0xFFFFFFFFu ? 1 : 0;
        CHECK_MESSAGE(content > 4000, mode << ": the frame is nearly empty (" << content << " pixels with content)");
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
}

ol::Window window(std::uint64_t every) {
    ol::Window w;
    w.headless = true;
    w.view.every = every;
    w.view.size = {96, 72};
    w.view.slices = {slice("z", 0.5, true, "u", std::array<double, 2>{0.0, 0.02}, "viridis"), slice("x", 0.3, true, "rho", std::nullopt, "grey", 0.75)};
    return w;
}

void identity(const char* device, const Part& blocks) {
    const fs::path dir = out_dir() / (std::string("identity_") + device);
    ol::Simulation a = channel(device, blocks);
    a.output_images(images(dir, "never", camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0}), {}));
    a.run(30);
    a.run(30);
    ol::Simulation b = channel(device, blocks);
    b.output_images(images(dir, "never", camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0}), {}));
    b.live_window(window(4));
    b.run(30);
    auto& w = *ol::SimulationTestAccess::impl(b).window_rt;
    for (const int k : {int('F'), int('R'), rd::kKeyPageUp, int('X'), int(' '), int(' '), rd::kKeyLeft}) w.input_key(k);
    w.input_drag(0, 15, -7);
    w.input_drag(1, 4, 3);
    w.input_wheel(2);
    b.run(30);
    CHECK(b.window_open());
    CHECK_MESSAGE(w.frames_shown() == 15, "frames at the steps 4, 8, ..., 60: " << w.frames_shown());
    CHECK(w.last_colour().size() == 96u * 72u);
    compare(state_of(a), state_of(b), std::string(device) + " blocks " + std::to_string(blocks[0]) + "x" + std::to_string(blocks[1]) + "x" + std::to_string(blocks[2]));
}

void pause(const char* device) {
    const fs::path dir = out_dir() / (std::string("pause_") + device);
    ol::Simulation a = channel(device, {1, 1, 1});
    a.output_images(images(dir, "never", camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0}), {}));
    a.run(20);
    ol::Simulation b = channel(device, {1, 1, 1});
    b.output_images(images(dir, "never", camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0}), {}));
    b.live_window(window(5));
    b.finalize();
    auto& w = *ol::SimulationTestAccess::impl(b).window_rt;
    w.input_key('P');
    std::atomic<bool> ok{true};
    std::string why;
    std::thread helper([&] {
        const auto wait_for = [&](std::uint64_t n) {
            const auto t0 = std::chrono::steady_clock::now();
            while (w.frames_shown() < n) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            return true;
        };
        if (!wait_for(1)) {
            ok = false;
            why = "no first frame";
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        if (w.frames_shown() != 1) {
            ok = false;
            why = "frames went on while paused: " + std::to_string(w.frames_shown());
        }
        w.input_drag(0, 20, 0);
        if (!wait_for(2)) {
            ok = false;
            why = "no frame after a change of the view while paused";
        }
        w.input_key('P');
    });
    b.run(20);
    helper.join();
    CHECK_MESSAGE(ok.load(), why);
    CHECK_MESSAGE(w.frames_shown() == 5, "frames at 5, 10, 15, 20 and one again while paused: " << w.frames_shown());
    compare(state_of(a), state_of(b), std::string(device) + " pause");
}

ol::Simulation model_sim(const char* device, const std::string& what) {
    ol::Options o = options(device, {16, 12, 12}, {1, 1, 1});
    o.collision.kind = "TRT";
    o.collision.viscosity = 0.1;
    if (what == "free surface") {
        o.free_surface = ol::FreeSurface{};
        o.free_surface->sigma = 0.01;
    } else if (what == "thermal") {
        o.thermal = ol::Thermal{};
        o.thermal->tau = 0.8;
    } else {
        o.phase_field = ol::PhaseField{0.1, 1.0, 0.1, 0.1, 1e-3, 3.0, 0.1, {0.0, 0.0, 0.0}};
    }
    ol::Simulation sim(o);
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, face("Periodic"));
    for (const char* f : {"z-", "z+"}) sim.boundary(f, face(what == "free surface" ? "Wall" : "Periodic"));
    if (what == "free surface") {
        sim.add_body_force({0.0, 0.0, -1e-4});
        ol::ShapeSpec d;
        d.type = "Sphere";
        d.args = {{"center", {7.5, 5.5, 5.0}}, {"radius", {3.5}}};
        sim.fill(d);
    } else if (what == "thermal") {
        sim.init("T", "x / Nx");
        sim.init("u", "0.01*sin(2*pi*z/Nz), 0.004*sin(2*pi*x/Nx), 0");
    } else {
        sim.init("phi", "0.5 + 0.5 * tanh((4 - sqrt((x - 7.5)**2 + (y - 5.5)**2 + (z - 5.5)**2)) / 1.5)");
    }
    return sim;
}

void model_identity(const char* device, const std::string& what, const char* slice_field, const char* registry_field) {
    const fs::path dir = out_dir() / (std::string("model_identity_") + device);
    const ol::Camera v = camera("v", {40.0, -14.0, 22.0}, {7.5, 5.5, 5.5}, {0.0, 0.0, 1.0});
    ol::Simulation a = model_sim(device, what);
    a.output_images(images(dir, "never", v, {}));
    a.run(6);
    a.run(6);
    ol::Simulation b = model_sim(device, what);
    b.output_images(images(dir, "never", v, {}));
    ol::Window win;
    win.headless = true;
    win.view.every = 3;
    win.view.size = {64, 48};
    win.view.slices = {slice("z", 0.5, true, slice_field, std::array<double, 2>{0.0, 1.0}, "viridis"), slice("x", 0.3, true, "u", std::array<double, 2>{0.0, 0.02}, "coolwarm", 0.5)};
    b.live_window(win);
    b.run(6);
    auto& w = *ol::SimulationTestAccess::impl(b).window_rt;
    for (const int k : {int('F'), int('R'), rd::kKeyPageUp, int('Y'), int(' '), int(' ')}) w.input_key(k);
    w.input_drag(0, 9, -4);
    w.input_wheel(-1);
    b.run(6);
    CHECK_MESSAGE(w.frames_shown() == 4, what << ": frames at the steps 3, 6, 9, 12: " << w.frames_shown());
    State sa = state_of(a), sb = state_of(b);
    sa[std::string("host ") + registry_field] = a.field_host(registry_field).bytes;
    sb[std::string("host ") + registry_field] = b.field_host(registry_field).bytes;
    compare(sa, sb, std::string(device) + " " + what);
}

#ifdef _WIN32
void* own_window() {
    for (void* h = FindWindowExW(nullptr, nullptr, L"turbolbm_live_window", nullptr); h != nullptr; h = FindWindowExW(nullptr, h, L"turbolbm_live_window", nullptr)) {
        unsigned long pid = 0;
        GetWindowThreadProcessId(h, &pid);
        if (pid == GetCurrentProcessId()) return h;
    }
    return nullptr;
}
#endif

}

TEST_CASE("slice colours of analytic fields equal the host reference") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) {
            MESSAGE("no " << d << " device: skipped");
            continue;
        }
        SUBCASE(d) { analytic(d); }
    }
}

TEST_CASE("slices on 2x1x1 and 2x2x1 blocks equal one block, raster and raytrace") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { partitions(d); }
    }
}

TEST_CASE("a headless window with slices and input leaves the state bit-identical") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            identity(d, {1, 1, 1});
            identity(d, {2, 1, 1});
        }
    }
}

TEST_CASE("the default slice of a flat grid is seen by the default view") {
    ol::Options o = options("cpu", {48, 32, 1}, {1, 1, 1});
    o.lattice = "D2Q9";
    ol::Simulation sim(o);
    for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, face("Periodic"));
    sim.init("u", "0.02*y/Ny, 0");
    ol::Window w;
    w.headless = true;
    w.view.every = 2;
    w.view.size = {96, 64};
    sim.live_window(w);
    sim.run(2);
    auto& rt = *ol::SimulationTestAccess::impl(sim).window_rt;
    const std::vector<std::uint32_t> before = rt.last_colour();
    rt.input_key(' ');
    sim.run(2);
    const std::vector<std::uint32_t> after = rt.last_colour();
    REQUIRE(before.size() == after.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < before.size(); ++i) differ += before[i] != after[i] ? 1 : 0;
    CHECK_MESSAGE(differ > before.size() / 2, "Space changes only " << differ << " of " << before.size() << " pixels");
}

TEST_CASE("a headless window with slices leaves the free-surface, thermal and phase-field states bit-identical") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            model_identity(d, "free surface", "fill", "fill_level");
            model_identity(d, "thermal", "T", "T");
            model_identity(d, "phase field", "phi", "phi");
        }
    }
}

TEST_CASE("under the strict read policy the window frames read valid fields on 1 and 2 blocks") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}}) {
                const fs::path dir = out_dir() / (std::string("strict_") + d);
                const ol::Camera v = camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0});
                ol::Simulation ctl = channel(d, p, "strict");
                ctl.output_images(images(dir, "never", v, {}));
                ctl.output_fields((dir / ("ctl_" + std::to_string(p[0]))).string(), {"rho", "u"}, 12);
                ctl.run(6);
                ctl.run(6);
                ol::Simulation sim = channel(d, p, "strict");
                sim.output_images(images(dir, "never", v, {}));
                sim.output_fields((dir / ("win_" + std::to_string(p[0]))).string(), {"rho", "u"}, 12);
                sim.live_window(window(3));
                CHECK_NOTHROW(sim.run(6));
                auto& w = *ol::SimulationTestAccess::impl(sim).window_rt;
                w.input_key('F');
                w.input_key(rd::kKeyPageUp);
                CHECK_NOTHROW(sim.run(6));
                CHECK_MESSAGE(w.frames_shown() == 4, std::string(d) << " blocks " << p[0] << ": frames at 3, 6, 9, 12: " << w.frames_shown());
                compare(state_of(ctl), state_of(sim), std::string(d) + " strict blocks " + std::to_string(p[0]));
            }
        }
    }
}

TEST_CASE("the overlay: colour bar from the slice colour table, help panel, no bar without slices") {
    const char* device = have("cpu") ? "cpu" : "gpu";
    ol::Simulation sim = channel(device, {1, 1, 1});
    ol::Window win = window(2);
    win.view.size = {640, 480};
    win.view.slices.front().colormap = "coolwarm";
    sim.live_window(win);
    sim.run(2);
    auto& w = *ol::SimulationTestAccess::impl(sim).window_rt;
    const std::uint32_t W = 640, H = 480;
    const rd::OverlayRect r = rd::overlay_bar_rect(W, H);
    REQUIRE(r.x1 > r.x0 + 4);
    REQUIRE(r.y1 > r.y0 + 100);
    const std::vector<std::uint32_t> frame = w.last_colour(), bar = w.last_picture();
    REQUIRE(frame.size() == std::size_t{W} * H);
    REQUIRE(bar.size() == frame.size());
    int wrong = 0;
    for (std::uint32_t y = r.y0; y < r.y1; ++y) {
        float rgb[3];
        rd::slm::slice_colour(2u, static_cast<float>(r.y1 - 1 - y) / static_cast<float>(r.y1 - r.y0 - 1), rgb);
        for (std::uint32_t x = r.x0; x < r.x1; ++x) wrong += bar[std::size_t{y} * W + x] != rd::dib_of(rd::cam::pack_colour(rgb)) ? 1 : 0;
    }
    CHECK_MESSAGE(wrong == 0, wrong << " pixels of the strip differ from the slice colour table");
    for (const std::uint32_t y : {H / 2, H / 3})
        for (const std::uint32_t x : {W / 2, W / 3}) CHECK(bar[std::size_t{y} * W + x] == rd::dib_of(frame[std::size_t{y} * W + x]));
    w.input_key('H');
    const std::vector<std::uint32_t> help = w.last_picture();
    std::size_t lit = 0, dark = 0;
    for (std::uint32_t y = 20; y < 120; ++y)
        for (std::uint32_t x = 20; x < 250; ++x) {
            const std::uint32_t b = bar[std::size_t{y} * W + x];
            if ((b & 0xFCFCFCu) == 0u) continue;
            ++lit;
            dark += help[std::size_t{y} * W + x] == ((b >> 2) & 0x3F3F3Fu) ? 1 : 0;
        }
    CHECK_MESSAGE(lit > 10000u, "the frame under the panel is black in most pixels (" << lit << " lit): the check says little");
    CHECK_MESSAGE(dark * 10 > lit * 7, "the help panel darkens " << dark << " of " << lit << " lit pixels");
    {
        std::vector<std::uint8_t> rgba(help.size() * 4);
        for (std::size_t i = 0; i < help.size(); ++i) {
            rgba[4 * i] = static_cast<std::uint8_t>(help[i] >> 16);
            rgba[4 * i + 1] = static_cast<std::uint8_t>(help[i] >> 8);
            rgba[4 * i + 2] = static_cast<std::uint8_t>(help[i]);
            rgba[4 * i + 3] = 255;
        }
        rd::write_png(out_dir() / "overlay.png", W, H, rgba.data(), rd::PngMode::stored);
    }
    w.input_key('H');
    w.input_key('F');
    sim.run(2);
    const std::vector<std::uint32_t> next = w.last_picture();
    const auto text = [](const std::uint32_t p) { return ((p >> 8) & 0xFFu) >= 160u; };
    std::size_t ticks = 0;
    for (std::uint32_t y = r.y0 - 8; y < r.y1 + 8; ++y)
        for (std::uint32_t x = r.x0 - 60; x < r.x0 - 7; ++x) ticks += text(next[std::size_t{y} * W + x]) != text(bar[std::size_t{y} * W + x]) ? 1 : 0;
    CHECK_MESSAGE(ticks > 20u, "F changes the tick labels in " << ticks << " pixels");
    w.input_key(' ');
    sim.run(2);
    const std::vector<std::uint32_t> off = w.last_picture(), off_frame = w.last_colour();
    std::size_t strip = 0;
    for (std::uint32_t y = r.y0; y < r.y1; ++y)
        for (std::uint32_t x = r.x0; x < r.x1; ++x) strip += off[std::size_t{y} * W + x] != rd::dib_of(off_frame[std::size_t{y} * W + x]) ? 1 : 0;
    CHECK_MESSAGE(strip == 0u, "with the slices off " << strip << " pixels of the strip are not the frame");
}

TEST_CASE("show(): the present time drawn again on view changes, no step, the state unchanged; returns on close, on stop, at once without a window") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            ol::Simulation plain = channel(d, {1, 1, 1});
            plain.run(3);
            plain.show();
            CHECK(plain.time() == 3u);
            ol::Simulation sim = channel(d, {1, 1, 1});
            sim.live_window(window(3));
            sim.run(6);
            auto& w = *ol::SimulationTestAccess::impl(sim).window_rt;
            const std::uint64_t f0 = w.frames_shown();
            sim.show();
            CHECK(w.frames_shown() == f0);
            const State before = state_of(sim);
            const auto wait_for = [&](const std::uint64_t n) {
                const auto t0 = std::chrono::steady_clock::now();
                while (w.frames_shown() < n) {
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) return false;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                return true;
            };
            std::atomic<bool> stop{false}, ok{true};
            std::thread user([&] {
                ok = ok && wait_for(f0 + 1);
                w.input_drag(0, 12, -5);
                ok = ok && wait_for(f0 + 2);
                w.input_key('F');
                ok = ok && wait_for(f0 + 3);
                w.input_key('P');
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                ok = ok && w.frames_shown() == f0 + 3;
                stop = true;
            });
            w.show(sim.time(), [&] { return stop.load(); });
            user.join();
            CHECK_MESSAGE(ok.load(), "frames " << w.frames_shown() << " from " << f0);
            std::thread closer([&] {
                ok = wait_for(f0 + 4);
                w.input_close();
            });
            w.show(sim.time(), [] { return false; });
            closer.join();
            CHECK(ok.load());
            CHECK(w.frames_shown() == f0 + 4);
            CHECK(sim.time() == 6u);
            compare(before, state_of(sim), std::string(d) + " show");
            w.show(sim.time(), [] { return false; });
            CHECK(w.frames_shown() == f0 + 4);
        }
    }
}

TEST_CASE("Simulation::show(): Ctrl+C through the stop control ends it; an old stop does not end the next one") {
    const char* d = have("cpu") ? "cpu" : "gpu";
    ol::Simulation sim = channel(d, {1, 1, 1});
    sim.live_window(window(3));
    sim.run(6);
    auto& impl = ol::SimulationTestAccess::impl(sim);
    impl.show_headless = true;
    auto& w = *impl.window_rt;
    const auto wait_for = [&](const std::uint64_t n) {
        const auto t0 = std::chrono::steady_clock::now();
        while (w.frames_shown() < n) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    };
    const std::uint64_t f0 = w.frames_shown();
    std::atomic<bool> ok{true};
    std::thread user([&] {
        ok = wait_for(f0 + 1);
        std::raise(SIGINT);
    });
    const bool stopped = sim.show();
    user.join();
    CHECK(ok.load());
    CHECK(stopped);
    CHECK(sim.stop_reason() == ol::StopReason::signal);
    std::thread closer([&] {
        ok = wait_for(f0 + 2);
        w.input_close();
    });
    const bool again = sim.show();
    closer.join();
    CHECK(ok.load());
    CHECK_FALSE(again);
    CHECK(sim.stop_reason() == ol::StopReason::none);
    CHECK(sim.time() == 6u);
}

TEST_CASE("show() under the strict read policy: after a run that ends between frames and before any run") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            for (const int steps : {4, 0}) {
                for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}}) {
                    ol::Simulation sim = channel(d, p, "strict");
                    sim.live_window(window(3));
                    auto& impl = ol::SimulationTestAccess::impl(sim);
                    impl.finalize();
                    if (steps > 0) sim.run(static_cast<std::uint64_t>(steps));
                    impl.show_headless = true;
                    auto& w = *impl.window_rt;
                    const State before = state_of(sim, false);
                    const std::uint64_t f0 = w.frames_shown();
                    std::thread closer([&] {
                        const auto t0 = std::chrono::steady_clock::now();
                        while (w.frames_shown() == f0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        w.input_close();
                    });
                    bool stopped = true;
                    CHECK_NOTHROW(stopped = sim.show());
                    closer.join();
                    CHECK_FALSE(stopped);
                    CHECK_MESSAGE(w.frames_shown() == f0 + 1, std::string(d) << " after " << steps << " steps, blocks " << p[0] << ": " << w.frames_shown() - f0 << " frames");
                    CHECK(sim.time() == static_cast<std::uint64_t>(steps));
                    compare(before, state_of(sim, false), std::string(d) + " strict show after " + std::to_string(steps) + " steps");
                }
            }
        }
    }
}

TEST_CASE("a real window shows frames, takes a key, and closing it ends the view, not the run (TURBOLBM_TEST_REAL_WINDOW=1)") {
#ifdef _WIN32
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* on = std::getenv("TURBOLBM_TEST_REAL_WINDOW");
    const char* hl = std::getenv("TURBOLBM_WINDOW_HEADLESS");
#ifdef _MSC_VER
#pragma warning(pop)
#endif
    if (on == nullptr || std::string(on) != "1" || (hl != nullptr && std::string(hl) == "1")) {
        MESSAGE("skipped: set TURBOLBM_TEST_REAL_WINDOW=1 (and not TURBOLBM_WINDOW_HEADLESS=1) to open a real window");
        return;
    }
    const char* device = have("cpu") ? "cpu" : "gpu";
    const auto wait_until = [](const auto& done) {
        const auto t0 = std::chrono::steady_clock::now();
        while (!done()) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return true;
    };
    std::uint64_t shown = 0;
    {
        ol::Simulation sim = channel(device, {1, 1, 1});
        ol::Window win = window(2);
        win.headless = false;
        sim.live_window(win);
        sim.run(10);
        auto& w = *ol::SimulationTestAccess::impl(sim).window_rt;
        void* h = own_window();
        REQUIRE_MESSAGE(h != nullptr, "no window of the class turbolbm_live_window");
        CHECK_MESSAGE(wait_until([&] { return w.frames_shown() > 0; }), "no frame shown");
        CHECK_MESSAGE(wait_until([&] {
                          wchar_t t[256] = {};
                          GetWindowTextW(h, t, 256);
                          return std::wstring(t).find(L"step 10") != std::wstring::npos;
                      }),
                      "the title does not name step 10");
        const std::uint64_t before_h = w.frames_shown();
        CHECK_MESSAGE(wait_until([&] { return !w.last_picture().empty(); }), "no picture");
        const std::vector<std::uint32_t> plain = w.last_picture();
        PostMessageW(h, 0x0100u, 'H', 0);
        CHECK_MESSAGE(wait_until([&] { return w.last_picture() != plain; }), "H did not redraw the picture");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        PostMessageW(h, 0x0100u, 'H', 0);
        CHECK_MESSAGE(wait_until([&] { return w.last_picture() == plain; }), "H again did not give the picture without the panel");
        CHECK(w.frames_shown() == before_h);
        PostMessageW(h, 0x0100u, 'R', 0);
        CHECK_MESSAGE(wait_until([&] { return w.describe().find("raytrace") != std::string::npos; }), "the posted R key did not switch to raytrace");
        sim.run(4);
        {
            std::uint64_t at_end = w.frames_shown();
            for (int k = 0; k < 100; ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                const std::uint64_t n = w.frames_shown();
                if (n == at_end) break;
                at_end = n;
            }
            bool redrawn = false;
            std::thread user([&] {
                (void)wait_until([&] { return w.frames_shown() > at_end; });
                const std::uint64_t first = w.frames_shown();
                PostMessageW(h, 0x020Au, std::uintptr_t{120} << 16, 0);
                redrawn = wait_until([&] { return w.frames_shown() > first; });
                PostMessageW(h, 0x0010u, 0, 0);
            });
            CHECK_FALSE(sim.show());
            user.join();
            CHECK_MESSAGE(redrawn, "show(): the wheel event was not drawn");
            CHECK(sim.time() == 14u);
        }
        CHECK_MESSAGE(wait_until([&] { return !sim.window_open(); }), "WM_CLOSE did not close the view");
        shown = w.frames_shown();
        sim.run(4);
        CHECK(sim.time() == 18u);
        CHECK(w.frames_shown() == shown);
        CHECK(w.describe().find("closed by the user") != std::string::npos);
        MESSAGE(std::string(device) << ": " << shown << " frames shown before the close");
    }
    CHECK(shown > 0);
    CHECK(own_window() == nullptr);
#else
    MESSAGE("not Windows: the real window does not exist");
#endif
}

TEST_CASE("pause holds the stepping thread, a view change renders again, resume finishes the run") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { pause(d); }
    }
}
