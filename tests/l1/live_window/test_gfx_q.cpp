#include <ostream>

#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "turbolbm/turbolbm.hpp"
#include "render/image/image.hpp"
#include "render/raster/composite.hpp"
#include "render/window/native_window.hpp"
#include "sim/api/images_test.hpp"
#include "sim/api/impl.hpp"
#include "render_read_only/m61b_rig.hpp"
#include "gfx_rig.hpp"

namespace {

using namespace turbolbm_gfx_live;

ol::QCriterion qcrit(double value) {
    ol::QCriterion q;
    q.value = value;
    q.range = std::array<double, 2>{0.0, 0.02};
    return q;
}

ol::Images images(const fs::path& dir, const char* name, ol::Camera c, std::optional<ol::QCriterion> q, const char* mode = "raster", std::uint64_t every = 1000000000ull) {
    ol::Images i;
    i.path = dir.string();
    i.name = name;
    i.every = every;
    i.cameras = {c};
    i.size = {160, 120};
    i.mode = mode;
    i.q_criterion = std::move(q);
    return i;
}

std::vector<float> q_global(turbolbm::sim::api::Engine& eng, const std::vector<std::vector<float>>& per) {
    const rd::BlockInputs in0 = eng.render_block(0, {"celltype"});
    const std::array<std::uint32_t, 3> n = in0.global;
    std::vector<float> g(static_cast<std::size_t>(n[0]) * n[1] * n[2], std::numeric_limits<float>::quiet_NaN());
    for (std::size_t b = 0; b < per.size(); ++b) {
        const rd::BlockInputs in = eng.render_block(b, {"celltype"});
        const turbolbm::model::BlockGeometry& geo = in.geometry;
        for (std::uint32_t z = 0; z < geo.owned[2]; ++z)
            for (std::uint32_t y = 0; y < geo.owned[1]; ++y)
                for (std::uint32_t x = 0; x < geo.owned[0]; ++x)
                    g[(in.offset[0] + x) + static_cast<std::size_t>(n[0]) * ((in.offset[1] + y) + static_cast<std::size_t>(n[1]) * (in.offset[2] + z))] = per[b][geo.owned_index(x, y, z)];
    }
    return g;
}
std::vector<float> q_global(ol::Simulation& sim, const std::size_t index) {
    auto& impl = ol::SimulationTestAccess::impl(sim);
    return q_global(*impl.engine, turbolbm::sim::api::last_q_fields(turbolbm::sim::api::image_outputs_of(*impl.image_rt.at(index))));
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), 4 * a.size()) == 0; }

constexpr Part kBox{20, 20, 12};
constexpr double kW = 0.01;

struct Field {
    const char* name;
    const char* expr;
    double exact, scale;
};

void analytic(const char* device) {
    const fs::path dir = out_dir() / (std::string("q_analytic_") + device);
    const Field fields[] = {{"rotation", "-W*(y - 9.5), W*(x - 9.5), 0", kW * kW, kW * kW}, {"shear", "W*y, 0, 0", 0.0, kW * kW}, {"strain", "W*(x - 9.5), -W*(y - 9.5), 0", -kW * kW, kW * kW},
                            {"general", "W*(0.3*(x - 9.5) - 1.0*(y - 9.5) + 0.5*(z - 5.5)), W*(0.8*(x - 9.5) - 0.1*(y - 9.5) + 0.4*(z - 5.5)), W*(-0.6*(x - 9.5) + 0.7*(y - 9.5) - 0.2*(z - 5.5))", 0.75 * kW * kW, kW * kW}};
    const ol::Camera top = camera("top", {9.5, 9.5, 40.0}, {9.5, 9.5, 5.5}, {0.0, 1.0, 0.0});
    for (const Field& f : fields) {
        std::vector<float> one;
        for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}, Part{2, 2, 1}, Part{1, 1, 2}}) {
            ol::Simulation sim(options(device, kBox, p));
            for (const char* s : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(s, face("Wall"));
            sim.init("u", f.expr, {{"W", kW}});
            sim.output_images(images(dir, f.name, top, qcrit(0.5 * kW * kW)));
            (void)turbolbm::sim::api::composite_camera_now(sim, 0, "top");
            const std::vector<float> q = q_global(sim, 0);
            if (p == Part{1, 1, 1}) {
                one = q;
                const ol::FieldArray u = sim.field_host("u");
                REQUIRE(u.element == "f32");
                REQUIRE(u.components == 3u);
                std::vector<float> uv(u.bytes.size() / 4);
                std::memcpy(uv.data(), u.bytes.data(), u.bytes.size());
                const std::size_t N = static_cast<std::size_t>(kBox[0]) * kBox[1] * kBox[2];
                const auto at = [&](int c, int x, int y, int z) { return static_cast<double>(uv[static_cast<std::size_t>(c) * N + static_cast<std::size_t>(x) + kBox[0] * (static_cast<std::size_t>(y) + kBox[1] * static_cast<std::size_t>(z))]); };
                const auto inside = [](int x, int y, int z) { return x >= 1 && x <= static_cast<int>(kBox[0]) - 2 && y >= 1 && y <= static_cast<int>(kBox[1]) - 2 && z >= 1 && z <= static_cast<int>(kBox[2]) - 2; };
                int checked = 0, checked_exact = 0, bad_exact = 0, bad_host = 0;
                double worst_exact = 0.0, worst_host = 0.0;
                for (int z = 1; z < static_cast<int>(kBox[2]) - 1; ++z)
                    for (int y = 1; y < static_cast<int>(kBox[1]) - 1; ++y)
                        for (int x = 1; x < static_cast<int>(kBox[0]) - 1; ++x) {
                            double g[3][3];
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j) {
                                    const int dx = j == 0 ? 1 : 0, dy = j == 1 ? 1 : 0, dz = j == 2 ? 1 : 0;
                                    const bool op = inside(x + dx, y + dy, z + dz), om = inside(x - dx, y - dy, z - dz);
                                    const double c = at(i, x, y, z);
                                    g[i][j] = op && om ? 0.5 * (at(i, x + dx, y + dy, z + dz) - at(i, x - dx, y - dy, z - dz)) : op ? at(i, x + dx, y + dy, z + dz) - c : om ? c - at(i, x - dx, y - dy, z - dz) : 0.0;
                                }
                            double host = 0.0;
                            for (int i = 0; i < 3; ++i)
                                for (int j = 0; j < 3; ++j) host += g[i][j] * g[j][i];
                            host *= -0.5;
                            const double dev = q[static_cast<std::size_t>(x) + kBox[0] * (static_cast<std::size_t>(y) + kBox[1] * static_cast<std::size_t>(z))];
                            const double ee = std::fabs(dev - f.exact) / f.scale, eh = std::fabs(dev - host) / f.scale;
                            const bool far = x >= 3 && x <= static_cast<int>(kBox[0]) - 4 && y >= 3 && y <= static_cast<int>(kBox[1]) - 4 && z >= 3 && z <= static_cast<int>(kBox[2]) - 4;
                            if (far) {
                                worst_exact = std::max(worst_exact, ee);
                                bad_exact += ee > 2e-3 ? 1 : 0;
                                ++checked_exact;
                            }
                            worst_host = std::max(worst_host, eh);
                            bad_host += eh > 1e-4 ? 1 : 0;
                            ++checked;
                        }
                MESSAGE(std::string(device) << " " << std::string(f.name) << ": " << checked_exact << " cells against the exact value, largest error " << worst_exact << "; " << checked << " cells against the host stencil, largest error " << worst_host
                               << " (of the scale W^2)");
                CHECK_MESSAGE(bad_exact == 0, std::string(device) << " " << std::string(f.name) << ": " << bad_exact << " cells off the exact Q " << f.exact);
                CHECK_MESSAGE(bad_host == 0, std::string(device) << " " << std::string(f.name) << ": " << bad_host << " cells off the host stencil");
                CHECK(checked == 18 * 18 * 10);
                CHECK(checked_exact == 14 * 14 * 6);
            } else {
                CHECK_MESSAGE(same_bits(q, one), std::string(device) << " " << std::string(f.name) << " blocks " << p[0] << "x" << p[1] << "x" << p[2] << ": the Q field differs from one block");
            }
        }
    }
}

constexpr Part kShape2{32, 24, 16};
constexpr double kQ0 = 5e-7;

ol::Simulation channel(const char* device, const Part& blocks) {
    ol::Simulation sim(options(device, kShape2, blocks));
    sim.boundary("x-", face("Periodic"));
    sim.boundary("x+", face("Periodic"));
    for (const char* f : {"y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
    sim.add_body_force({2e-5, 0.0, 0.0});
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args = {{"center", {12.0, 11.5, 7.5}}, {"radius", {4.0}}};
    (void)sim.geometry_add(s, "wall");
    sim.init("u", "0.01*sin(2*pi*z/Nz), 0.004*sin(2*pi*x/Nx), 0.006*sin(2*pi*y/Ny)");
    return sim;
}

void partitions(const char* device) {
    const ol::Camera view = camera("view", {46.0, -18.0, 28.0}, {15.5, 11.5, 6.5}, {0.0, 0.0, 1.0}, 50.0);
    std::map<std::string, std::vector<rd::Composite>> got;
    std::vector<std::vector<float>> qs;
    for (const Part& p : {Part{1, 1, 1}, Part{2, 1, 1}, Part{2, 2, 1}}) {
        const fs::path dir = out_dir() / (std::string("q_parts_") + device);
        ol::Simulation sim = channel(device, p);
        sim.output_images(images(dir, "raster", view, qcrit(kQ0), "raster"));
        sim.output_images(images(dir, "ray", view, qcrit(kQ0), "raytrace"));
        sim.output_images(images(dir, "plain", view, std::nullopt, "raster"));
        sim.run(20);
        got["raster"].push_back(turbolbm::sim::api::composite_camera_now(sim, 0, "view"));
        qs.push_back(q_global(sim, 0));
        got["raytrace"].push_back(turbolbm::sim::api::composite_camera_now(sim, 1, "view"));
        if (p == Part{1, 1, 1}) {
            float qmax = -1e30f, qmin = 1e30f;
            for (const float v : qs.back()) {
                qmax = std::max(qmax, v);
                qmin = std::min(qmin, v);
            }
            MESSAGE(std::string(device) << ": Q in [" << qmin << ", " << qmax << "], isovalue " << kQ0);
            for (const auto& [mode, cs] : got) {
                const std::vector<std::uint8_t> rgba = rd::composite_rgba(cs.back());
                rd::write_png(out_dir() / ("q_parts_" + mode + "_" + device + ".png"), cs.back().w, cs.back().h, rgba.data(), rd::PngMode::stored);
            }
            const rd::Composite plain = turbolbm::sim::api::composite_camera_now(sim, 2, "view");
            std::size_t differ = 0;
            for (std::size_t i = 0; i < plain.colour.size(); ++i) differ += plain.colour[i] != got["raster"].back().colour[i] ? 1 : 0;
            CHECK_MESSAGE(differ > 1500, "control: the Q surface changes only " << differ << " pixels of the frame");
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
    for (std::size_t k = 1; k < qs.size(); ++k) CHECK_MESSAGE(same_bits(qs[0], qs[k]), std::string(device) << " partition " << k << ": the Q field differs from one block");
}

void two_contexts(const char* device) {
    const bool cpu = std::string(device) == "cpu";
    turbolbm::backend::DeviceInfo info{};
    for (const turbolbm::backend::DeviceInfo& d : turbolbm::backend::enumerate())
        if (d.is_cpu == cpu) {
            info = d;
            break;
        }
    std::unique_ptr<turbolbm::backend::Device> a = turbolbm::backend::Device::open(info);
    std::unique_ptr<turbolbm::backend::Device> b = turbolbm::backend::Device::open(info);
    const turbolbm_m61b::U3 shape{48, 40, 32};
    turbolbm::model::ModelConfig cfg = turbolbm_m61b::plain_config(shape);
    M61B_NEED_HALO_REQUESTS(cfg);
    rd::RasterScene scene;
    scene.camera = rd::CameraSetup{"view", {96.0f, -40.0f, 60.0f}, {24.0f, 20.0f, 16.0f}, {0.0f, 0.0f, 1.0f}, 0.7f, 0.5f, 128, 96};
    scene.wall_colour = {0.6f, 0.6f, 0.6f};
    scene.q = rd::QScene{1e-6f, 0.0f, 0.03f, 1};
    std::vector<rd::Composite> frames;
    std::vector<std::vector<float>> qs;
    for (const bool two : {false, true}) {
        turbolbm::backend::Device* devs[2] = {a.get(), b.get()};
        std::unique_ptr<turbolbm::sim::api::Engine> eng = turbolbm::sim::api::make_engine(two ? Part{2, 1, 1} : Part{1, 1, 1}, {true, true, true}, std::span<turbolbm::backend::Device* const>(devs, two ? 2 : 1),
                                                                                  turbolbm_m61b::modules(), cfg, turbolbm::sim::DriverOptions{});
        if (two) REQUIRE(eng->device_infos().size() == 2);
        const turbolbm_m61b::Initial s = turbolbm_m61b::initial_state(shape, eng->celltypes());
        eng->upload_initial("celltype", s.celltype);
        eng->upload_initial("rho", s.rho);
        eng->upload_initial("u", s.u);
        eng->upload_initial("iso", s.iso);
        eng->setup();
        eng->run(10);
        turbolbm::sim::api::ProbeFrameOptions opt;
        opt.width = scene.camera.width;
        opt.height = scene.camera.height;
        opt.every = 1000000000ull;
        opt.raster = scene;
        opt.qcriterion = true;
        turbolbm::sim::api::ImageOutputs out(*eng, opt);
        frames.push_back(turbolbm::sim::api::composite_now(out));
        qs.push_back(q_global(*eng, turbolbm::sim::api::last_q_fields(out)));
        if (!two) {
            turbolbm::sim::api::ProbeFrameOptions plain = opt;
            plain.raster->q.reset();
            plain.qcriterion = false;
            turbolbm::sim::api::ImageOutputs po(*eng, plain);
            const rd::Composite p = turbolbm::sim::api::composite_now(po);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < p.colour.size(); ++i) differ += p.colour[i] != frames.back().colour[i] ? 1 : 0;
            float qmax = -1e30f;
            for (const float v : qs.back()) qmax = std::max(qmax, v);
            MESSAGE(std::string(device) << " two contexts: max Q " << qmax << ", the Q surface changes " << differ << " pixels");
            CHECK(differ > 500);
            const std::vector<std::uint8_t> rgba = rd::composite_rgba(frames.back());
            rd::write_png(out_dir() / (std::string("q_two_contexts_") + device + ".png"), frames.back().w, frames.back().h, rgba.data(), rd::PngMode::stored);
        }
    }
    std::size_t dc = 0, dd = 0;
    for (std::size_t i = 0; i < frames[0].colour.size(); ++i) {
        dc += frames[0].colour[i] != frames[1].colour[i] ? 1 : 0;
        dd += frames[0].depth[i] != frames[1].depth[i] ? 1 : 0;
    }
    CHECK_MESSAGE(dc == 0, std::string(device) << " two contexts: " << dc << " colours differ from one block");
    CHECK_MESSAGE(dd == 0, std::string(device) << " two contexts: " << dd << " depth keys differ from one block");
    CHECK_MESSAGE(same_bits(qs[0], qs[1]), std::string(device) << " two contexts: the Q field differs from one block");
}

ol::Window window(std::uint64_t every, const std::array<std::uint32_t, 2>& size = {96, 72}) {
    ol::Window w;
    w.headless = true;
    w.view.every = every;
    w.view.size = size;
    w.view.q_criterion = qcrit(kQ0);
    return w;
}

const ol::Camera kNever = camera("v", {70.0, -40.0, 45.0}, {15.5, 11.5, 7.5}, {0.0, 0.0, 1.0});

void identity(const char* device, const Part& blocks) {
    const fs::path dir = out_dir() / (std::string("q_identity_") + device);
    ol::Simulation a = channel(device, blocks);
    a.output_images(images(dir, "never", kNever, std::nullopt));
    a.run(20);
    a.run(20);
    ol::Simulation b = channel(device, blocks);
    b.output_images(images(dir, "never", kNever, std::nullopt));
    b.output_images(images(dir, "q", kNever, qcrit(kQ0), "raster", 4));
    b.live_window(window(4));
    b.run(20);
    auto& w = *ol::SimulationTestAccess::impl(b).window_rt;
    for (const int k : {int('Q'), int('Q'), rd::kKeyQUp, rd::kKeyQDown, rd::kKeyQUpFine, rd::kKeyQDownFine, rd::kKeyQDown, int('R')}) w.input_key(k);
    b.run(10);
    for (int i = 0; i < 200; ++i) w.input_key(rd::kKeyQDown);
    b.run(10);
    CHECK_MESSAGE(w.frames_shown() == 10, "frames at the steps 4, 8, ..., 40: " << w.frames_shown());
    CHECK(fs::exists(dir / "q_v_0000000040.png"));
    compare(state_of(a), state_of(b), std::string(device) + " Q blocks " + std::to_string(blocks[0]) + "x" + std::to_string(blocks[1]) + "x" + std::to_string(blocks[2]));
}

bool wait_for(turbolbm::sim::api::WindowRuntime& w, const std::uint64_t n) {
    const auto t0 = std::chrono::steady_clock::now();
    while (w.frames_shown() < n) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

std::size_t differ(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    std::size_t n = a.size() == b.size() ? 0 : a.size() + b.size();
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += a[i] != b[i] ? 1 : 0;
    return n;
}

void window_keys(const char* device) {
    const fs::path dir = out_dir() / (std::string("q_window_") + device);
    ol::Simulation ctl = channel(device, {1, 1, 1});
    ctl.output_images(images(dir, "never", kNever, std::nullopt));
    ctl.run(10);
    ol::Simulation sim = channel(device, {1, 1, 1});
    sim.output_images(images(dir, "never", kNever, std::nullopt));
    sim.live_window(window(5, {320, 240}));
    sim.finalize();
    auto& w = *ol::SimulationTestAccess::impl(sim).window_rt;
    w.input_key('P');
    std::atomic<bool> ok{true};
    std::string why;
    std::vector<std::uint32_t> f1, f2, f3, f4;
    std::thread user([&] {
        const auto fail = [&](const std::string& s) {
            if (ok.exchange(false)) why = s;
        };
        if (!wait_for(w, 1)) fail("no first frame");
        f1 = w.last_colour();
        w.input_key(rd::kKeyQUp);
        if (!wait_for(w, 2)) fail("no frame after a change of q0 while paused");
        f2 = w.last_colour();
        w.input_key('Q');
        if (!wait_for(w, 3)) fail("no frame after Q while paused");
        f3 = w.last_colour();
        w.input_key('Q');
        if (!wait_for(w, 4)) fail("no frame after the second Q");
        w.input_key('P');
    });
    sim.run(10);
    user.join();
    CHECK_MESSAGE(ok.load(), why);
    CHECK_MESSAGE(w.frames_shown() == 5, "frames at 5 (four times: paused) and 10: " << w.frames_shown());
    CHECK_MESSAGE(differ(f1, f2) > 50, "q0 x 2 changes only " << differ(f1, f2) << " pixels");
    CHECK_MESSAGE(differ(f2, f3) > 200, "Q off changes only " << differ(f2, f3) << " pixels");
    const State before = state_of(sim);
    compare(state_of(ctl), before, std::string(device) + " Q window pause");
    {
        const std::uint64_t n0 = w.frames_shown();
        std::thread u2([&] {
            if (!wait_for(w, n0 + 1)) ok = false;
            f4 = w.last_colour();
            w.input_key(rd::kKeyQDownFine);
            if (!wait_for(w, n0 + 2)) ok = false;
            w.input_close();
        });
        w.show(sim.time(), [] { return false; });
        u2.join();
        CHECK_MESSAGE(ok.load(), "show(): no frame after a change of q0");
        CHECK(w.frames_shown() == n0 + 2);
        CHECK_MESSAGE(differ(f4, w.last_colour()) > 20, "q0 / 1.25 in show() changes only " << differ(f4, w.last_colour()) << " pixels");
        compare(before, state_of(sim), std::string(device) + " Q window show");
        CHECK(sim.time() == 10u);
    }
    const std::vector<std::uint32_t> pic = w.last_picture();
    std::vector<std::uint8_t> rgba(pic.size() * 4);
    for (std::size_t i = 0; i < pic.size(); ++i) {
        rgba[4 * i] = static_cast<std::uint8_t>(pic[i] >> 16);
        rgba[4 * i + 1] = static_cast<std::uint8_t>(pic[i] >> 8);
        rgba[4 * i + 2] = static_cast<std::uint8_t>(pic[i]);
        rgba[4 * i + 3] = 255;
    }
    rd::write_png(out_dir() / (std::string("q_window_") + device + ".png"), 320, 240, rgba.data(), rd::PngMode::stored);
}

std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}

TEST_CASE("Q of analytic velocity fields equals the exact value, and the Q field of 2x1x1 and 2x2x1 blocks equals one block") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) {
            MESSAGE("no " << std::string(d) << " device: skipped");
            continue;
        }
        SUBCASE(d) { analytic(d); }
    }
}

TEST_CASE("Q frames on 2x1x1 and 2x2x1 blocks equal one block, raster and raytrace") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { partitions(d); }
    }
}

TEST_CASE("two blocks in two OpenCL contexts of one device (host-staged exchange of u): Q field and frame equal one block") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { two_contexts(d); }
    }
}

TEST_CASE("a window and an image output with the Q surface leave the state bit-identical on 1 and 2 blocks") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) {
            identity(d, {1, 1, 1});
            identity(d, {2, 1, 1});
        }
    }
}

TEST_CASE("window: a change of q0 and the key Q render again while paused and in show(), the state unchanged") {
    for (const char* d : {"cpu", "gpu"}) {
        if (!have(d)) continue;
        SUBCASE(d) { window_keys(d); }
    }
}

TEST_CASE("refusals: value, colormap, range, free surface, scalar, flat grid") {
    const char* d = have("cpu") ? "cpu" : "gpu";
    const fs::path dir = out_dir() / "q_refusals";
    const ol::Camera v = camera("v", {40.0, -14.0, 22.0}, {7.5, 5.5, 5.5}, {0.0, 0.0, 1.0});
    const auto declared = [&](const ol::QCriterion& q) {
        return refusal([&] {
            ol::Simulation sim(options(d, {16, 12, 12}, {1, 1, 1}));
            sim.output_images(images(dir, "r", v, q));
        });
    };
    std::vector<std::pair<std::string, ol::QCriterion>> bad;
    for (const double value : {0.0, -1e-5, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 1e-13, 1e4, 1e-60}) bad.emplace_back("value", qcrit(value));
    bad.emplace_back("colormap", qcrit(1e-5));
    bad.back().second.colormap = "jet";
    bad.emplace_back("range", qcrit(1e-5));
    bad.back().second.range = std::array<double, 2>{0.1, 0.1};
    for (const auto& [key, q] : bad) {
        const std::string m = declared(q);
        CHECK_MESSAGE(m.find("GFX-36") != std::string::npos, key << ": " << m);
        CHECK_MESSAGE(m.find(key) != std::string::npos, key << ": " << m);
    }
    CHECK(declared(qcrit(1e-5)).empty());
    {
        const std::string m = refusal([&] {
            ol::Options o = options(d, {16, 12, 12}, {1, 1, 1});
            o.collision.kind = "TRT";
            o.collision.viscosity = 0.1;
            o.free_surface = ol::FreeSurface{};
            ol::Simulation sim(o);
            for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(f, face("Wall"));
            sim.output_images(images(dir, "fs", v, qcrit(1e-5)));
            sim.run(1);
        });
        CHECK_MESSAGE(m.find("GFX-36") != std::string::npos, m);
        CHECK_MESSAGE(m.find("free-surface") != std::string::npos, m);
    }
    {
        const std::string m = refusal([&] {
            ol::Simulation sim(options(d, {16, 12, 12}, {1, 1, 1}));
            ol::Images i = images(dir, "sc", v, qcrit(1e-5));
            i.scalar = "rho";
            sim.output_images(i);
            sim.run(1);
        });
        CHECK_MESSAGE(m.find("GFX-36") != std::string::npos, m);
    }
    {
        const std::string m = refusal([&] {
            ol::Options o = options(d, {16, 12, 1}, {1, 1, 1});
            o.lattice = "D2Q9";
            ol::Simulation sim(o);
            for (const char* f : {"x-", "x+", "y-", "y+"}) sim.boundary(f, face("Periodic"));
            sim.live_window(window(2));
            sim.run(1);
        });
        CHECK_MESSAGE(m.find("GFX-36") != std::string::npos, m);
        CHECK_MESSAGE(m.find("flat grid") != std::string::npos, m);
    }
    {
        const std::string m = refusal([&] {
            ol::Simulation sim(options(d, {16, 12, 12}, {1, 1, 1}));
            ol::Window w = window(2);
            w.view.q_criterion->colormap = "jet";
            sim.live_window(w);
        });
        CHECK_MESSAGE(m.find("GFX-36") != std::string::npos, m);
    }
}
