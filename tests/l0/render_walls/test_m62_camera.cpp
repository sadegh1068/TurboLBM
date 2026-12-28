#include "m6_2_iface.hpp"

#include <algorithm>
#include <cfenv>
#include <set>

namespace {

using namespace turbolbm_m62;

#if M62_HAVE_RASTER

namespace rd = turbolbm::render;

struct Setup {
    const char* label;
    V3 p, a, v;
    double fov;
    double n;
    std::uint32_t W, H;
};

rd::CameraSetup make_setup(const Setup& s, const char* name) {
    rd::CameraSetup c;
    c.name = name;
    c.position = {static_cast<float>(s.p[0]), static_cast<float>(s.p[1]), static_cast<float>(s.p[2])};
    c.look_at = {static_cast<float>(s.a[0]), static_cast<float>(s.a[1]), static_cast<float>(s.a[2])};
    c.up = {static_cast<float>(s.v[0]), static_cast<float>(s.v[1]), static_cast<float>(s.v[2])};
    c.fov_y = static_cast<float>(s.fov);
    c.near_distance = static_cast<float>(s.n);
    c.width = s.W;
    c.height = s.H;
    return c;
}

V3 as_v3(const std::array<float, 3>& a) { return {a[0], a[1], a[2]}; }

Basis64 ref_basis(const rd::CameraSetup& c) {
    return basis64(as_v3(c.position), as_v3(c.look_at), as_v3(c.up), c.fov_y, c.near_distance, c.width, c.height);
}

constexpr double kTol = 1e-6;

struct Worst {
    double ray = 0, start = 0, xy = 0, z = 0, round_trip = 0, ctl_ray = 1e300;
};

Worst compare_camera(const Setup& s, std::uint64_t seed) {
    const rd::CameraSetup c = make_setup(s, "cam_a");
    const Basis64 b = ref_basis(c);
    const Twin t(c);
    Worst w;
    for (int k = 0; k < 3; ++k) {
        CHECK(std::abs(t.b.f[k] - b.f[k]) <= kTol);
        CHECK(std::abs(t.b.r[k] - b.r[k]) <= kTol);
        CHECK(std::abs(t.b.u[k] - b.u[k]) <= kTol);
    }
    CHECK(std::abs(t.b.h - b.h) <= kTol * b.h);
    Rng rng(seed);
    for (int n = 0; n < 2000; ++n) {
        const std::uint32_t i = rng.below(s.W), j = rng.below(s.H);
        const V3 dr = ray64(b, i, j);
        const std::array<float, 3> dt = t.ray(i, j);
        double e = 0;
        for (int k = 0; k < 3; ++k) e = std::max(e, std::abs(dt[k] - dr[k]));
        w.ray = std::max(w.ray, e);
        const V3 dc = ray64(b, i, j, 1.0);
        double ec = 0;
        for (int k = 0; k < 3; ++k) ec = std::max(ec, std::abs(dt[k] - dc[k]));
        w.ctl_ray = std::min(w.ctl_ray, ec);
        const double start_ref = b.n / dot(dr, b.f);
        w.start = std::max(w.start, std::abs(t.start(dt) - start_ref) / start_ref);
        const double sdist = rng.uniform(1.0, 200.0);
        const V3 xr = add(b.p, mul(dr, sdist));
        const std::array<float, 3> xf{static_cast<float>(xr[0]), static_cast<float>(xr[1]), static_cast<float>(xr[2])};
        float xy[2];
        float z = 0;
        const bool ok_t = t.project(xf, xy, &z);
        double xyr[2], zr = 0;
        const bool ok_r = project64(b, as_v3(xf), xyr, &zr);
        CHECK(ok_t == ok_r);
        w.xy = std::max({w.xy, std::abs(xy[0] - xyr[0]) / s.W, std::abs(xy[1] - xyr[1]) / s.H});
        w.z = std::max(w.z, std::abs(z - zr) / zr);
        w.round_trip = std::max({w.round_trip, std::abs(xy[0] - (i + 0.5)), std::abs(xy[1] - (j + 0.5))});
    }
    return w;
}

#endif

}

TEST_CASE("camera: host twin against float64, projection identity, near clip") {
#if M62_HAVE_RASTER
    {
        const Setup a{"check A", {10, -40, 25}, {32, 32, 16}, {0, 0, 1}, 50.0 * 3.14159265358979323846 / 180.0, 1.0, 640, 360};
        const Basis64 b = basis64(a.p, a.a, a.v, a.fov, a.n, a.W, a.H);
        Rng rng(11);
        double worst = 0;
        for (int n = 0; n < 2000; ++n) {
            const std::uint32_t i = rng.below(a.W), j = rng.below(a.H);
            const V3 x = add(b.p, mul(ray64(b, i, j), rng.uniform(1.0, 200.0)));
            double xy[2], z;
            project64(b, x, xy, &z);
            worst = std::max({worst, std::abs(xy[0] - (i + 0.5)), std::abs(xy[1] - (j + 0.5))});
        }
        CHECK(worst <= 1e-9);
    }
    const double deg = 3.14159265358979323846 / 180.0;
    const Setup setups[] = {
        {"check A", {10, -40, 25}, {32, 32, 16}, {0, 0, 1}, 50.0 * deg, 1.0, 640, 360},
        {"image test I1", {-30.3, 20.7, 50.2}, {19.6, 17.4, 14.8}, {0, 0, 1}, 50.0 * deg, 1.0, 160, 120},
        {"oblique up", {3.7, -12.1, 8.3}, {20.2, 15.9, 11.4}, {0.3, 0.2, 1.0}, 70.0 * deg, 0.5, 320, 240},
    };
    std::uint64_t seed = 101;
    for (const Setup& s : setups) {
        INFO("setup: " << std::string(s.label));
        const Worst w = compare_camera(s, seed++);
        MESSAGE("GFX-19 " << std::string(s.label) << ": worst ray " << w.ray << ", start " << w.start << ", pixel coordinate (relative to W, H) " << w.xy << ", z " << w.z << ", round trip (pixels) " << w.round_trip
                          << ", control ray distance (smallest) " << w.ctl_ray);
        CHECK(w.ray <= kTol);
        CHECK(w.start <= kTol);
        CHECK(w.xy <= kTol);
        CHECK(w.z <= kTol);
        CHECK(w.round_trip <= 2e-3);
        CHECK(w.ctl_ray > 10 * kTol);
    }
    {
        const rd::CameraSetup c = make_setup(setups[1], "cam_clip");
        const Twin t(c);
        const Basis64 b = ref_basis(c);
        for (const double zq : {0.25, 0.99, 1.01, 2.5}) {
            const V3 x = add(b.p, mul(b.f, zq));
            const std::array<float, 3> xf{static_cast<float>(x[0]), static_cast<float>(x[1]), static_cast<float>(x[2])};
            float xy[2], z = 0;
            const bool ok = t.project(xf, xy, &z);
            CHECK(ok == (zq >= 1.0));
            CHECK(std::abs(z - zq) <= 1e-5);
        }
    }
#else
    M62_NEED_RASTER();
#endif
}

TEST_CASE("camera: the five setup refusals name the camera and the condition") {
#if M62_HAVE_RASTER
    const auto base = [] {
        rd::CameraSetup c;
        c.name = "cam_refusals";
        c.position = {0, 0, 0};
        c.look_at = {0, 0, 10};
        c.up = {0, 1, 0};
        c.fov_y = 0.8f;
        c.near_distance = 1.0f;
        c.width = 160;
        c.height = 120;
        return c;
    };
    CHECK_NOTHROW(rd::check_camera(base()));

    const auto lower = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    struct Refusal {
        const char* condition;
        std::vector<const char*> words;
        rd::CameraSetup cam;
    };
    std::vector<Refusal> cases;
    {
        rd::CameraSetup c = base();
        c.up = {0, 0, 1};
        cases.push_back({"up parallel", {"parallel", "up"}, c});
        c.up = {0, 0, -2};
        cases.push_back({"up antiparallel", {"parallel", "up"}, c});
    }
    {
        rd::CameraSetup c = base();
        c.look_at = c.position;
        cases.push_back({"look_at == position", {"look", "position", "equal"}, c});
    }
    for (const float theta : {0.0f, -0.3f, 3.2f, 4.0f}) {
        rd::CameraSetup c = base();
        c.fov_y = theta;
        cases.push_back({"fov", {"field of view", "fov", "angle"}, c});
    }
    for (const float n : {0.0f, -1.0f}) {
        rd::CameraSetup c = base();
        c.near_distance = n;
        cases.push_back({"near <= 0", {"near"}, c});
    }
    {
        rd::CameraSetup c = base();
        c.width = 0;
        cases.push_back({"width 0", {"width", "height", "pixel", "size"}, c});
        c = base();
        c.height = 0;
        cases.push_back({"height 0", {"width", "height", "pixel", "size"}, c});
    }
    std::set<std::string> texts;
    std::set<std::string> kinds;
    for (const Refusal& r : cases) {
        INFO("condition: " << r.condition);
        bool thrown = false;
        std::string msg;
        try {
            rd::check_camera(r.cam);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            msg = lower(e.what());
        }
        REQUIRE_MESSAGE(thrown, "check_camera accepted a camera with the condition: " << r.condition);
        CHECK_MESSAGE(msg.find("cam_refusals") != std::string::npos, "the message does not name the camera: " << msg);
        bool word = false;
        for (const char* w : r.words) word = word || msg.find(w) != std::string::npos;
        CHECK_MESSAGE(word, "the message does not name the condition (" << r.condition << "): " << msg);
        texts.insert(msg);
        kinds.insert(std::string(r.words.front()));
    }
    CHECK(texts.size() >= 5);
    CHECK(kinds.size() == 5);
#else
    M62_NEED_RASTER();
#endif
}

TEST_CASE("packing, grey map, sky, flat shading") {
#if M62_HAVE_RASTER
    namespace cam = turbolbm::render::cam;
    Rng rng(32);
    std::size_t differs_from_truncation = 0;
    std::vector<std::array<float, 3>> samples;
    samples.push_back({0.0f, 0.0f, 0.0f});
    samples.push_back({1.0f, 1.0f, 1.0f});
    samples.push_back({0.5f, 0.5f, 0.5f});
    samples.push_back({-0.5f, 1.5f, 2.0f});
    samples.push_back({1.0f / 255.0f, 254.0f / 255.0f, 0.2f});
    for (int n = 0; n < 3000; ++n) samples.push_back({static_cast<float>(rng.uniform(-0.1, 1.1)), static_cast<float>(rng.uniform(-0.1, 1.1)), static_cast<float>(rng.uniform(-0.1, 1.1))});
    for (const auto& c : samples) {
        std::uint32_t want = 0, trunc = 0;
        for (int k = 0; k < 3; ++k) {
            const float v = 255.0f * std::min(1.0f, std::max(0.0f, c[k]));
            want |= static_cast<std::uint32_t>(std::nearbyintf(v)) << (8 * k);
            trunc |= static_cast<std::uint32_t>(v) << (8 * k);
        }
        CHECK(twin_pack(c) == want);
        CHECK((twin_pack(c) >> 24) == 0u);
        differs_from_truncation += want != trunc;
    }
    CHECK(differs_from_truncation > 500);
    CHECK(twin_pack({1.0f, 0.0f, 0.0f}) == 0x000000FFu);
    CHECK(twin_pack({0.0f, 1.0f, 0.0f}) == 0x0000FF00u);
    CHECK(twin_pack({0.0f, 0.0f, 1.0f}) == 0x00FF0000u);
    CHECK(twin_pack({1.0f, 1.0f, 1.0f}) < 0xFFFFFFFFu);

    CHECK(cam::grey_map(-3.0f, 0.0f, 2.0f) == 0.0f);
    CHECK(cam::grey_map(5.0f, 0.0f, 2.0f) == 1.0f);
    for (int n = 0; n < 500; ++n) {
        const double smin = rng.uniform(-3, 0), smax = smin + rng.uniform(0.5, 4), s = rng.uniform(smin - 1, smax + 1);
        const double want = std::min(1.0, std::max(0.0, (static_cast<float>(s) - static_cast<float>(smin)) / (static_cast<double>(static_cast<float>(smax)) - static_cast<float>(smin))));
        CHECK(std::abs(cam::grey_map(static_cast<float>(s), static_cast<float>(smin), static_cast<float>(smax)) - want) <= 2e-6);
    }

    {
        const std::array<float, 3> nadir{0.1f, 0.2f, 0.3f}, zenith{0.9f, 0.8f, 0.7f};
        rd::CameraSetup c;
        c.name = "cam_sky";
        c.position = {0, 0, 0};
        c.look_at = {1, 0, 0};
        c.up = {0, 0, 1};
        c.fov_y = 1.0f;
        c.near_distance = 1.0f;
        c.width = 8;
        c.height = 8;
        const Twin t(c);
        for (int n = 0; n < 500; ++n) {
            V3 d = unit({rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)});
            const std::array<float, 3> df{static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2])};
            const auto s = t.sky(df, nadir, zenith);
            for (int k = 0; k < 3; ++k) {
                const double want = nadir[k] + 0.5 * (1.0 + df[2]) * (static_cast<double>(zenith[k]) - nadir[k]);
                CHECK(std::abs(s[k] - want) <= 1e-6);
            }
        }
        const auto down = t.sky({0, 0, -1}, nadir, zenith), up = t.sky({0, 0, 1}, nadir, zenith);
        for (int k = 0; k < 3; ++k) {
            CHECK(std::abs(down[k] - nadir[k]) <= 1e-7);
            CHECK(std::abs(up[k] - zenith[k]) <= 1e-7);
        }
    }

    for (int n = 0; n < 500; ++n) {
        const V3 nv = unit({rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)}), fv = unit({rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)});
        const float nf[3] = {static_cast<float>(nv[0]), static_cast<float>(nv[1]), static_cast<float>(nv[2])}, ff[3] = {static_cast<float>(fv[0]), static_cast<float>(fv[1]), static_cast<float>(fv[2])};
        const float c0[3] = {static_cast<float>(rng.uniform()), static_cast<float>(rng.uniform()), static_cast<float>(rng.uniform())};
        float rgb[3];
        cam::flat_shade(c0, nf, ff, rgb);
        const double cosang = std::abs(static_cast<double>(nf[0]) * ff[0] + static_cast<double>(nf[1]) * ff[1] + static_cast<double>(nf[2]) * ff[2]);
        for (int k = 0; k < 3; ++k) CHECK(std::abs(rgb[k] - c0[k] * (0.2 + 0.8 * cosang)) <= 2e-6);
    }
    {
        const float c0[3] = {0.5f, 0.25f, 1.0f}, nx[3] = {1, 0, 0}, ny[3] = {0, 1, 0}, mx[3] = {-1, 0, 0};
        float rgb[3];
        cam::flat_shade(c0, nx, nx, rgb);
        CHECK(std::abs(rgb[0] - 0.5f) <= 1e-6);
        cam::flat_shade(c0, nx, mx, rgb);
        CHECK(std::abs(rgb[0] - 0.5f) <= 1e-6);
        cam::flat_shade(c0, nx, ny, rgb);
        CHECK(std::abs(rgb[2] - 0.2f) <= 1e-6);
    }
#else
    M62_NEED_RASTER();
#endif
}
