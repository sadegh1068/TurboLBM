#include "m6_4b_iface.hpp"

namespace {

using V3 = std::array<double, 3>;
constexpr float kThreshold = 0x1p-20f;

struct Stencil {
    std::array<float, 64> v{};
    std::array<unsigned char, 64> wall{};
    static int at(int i, int j, int k) { return i + 4 * (j + 4 * k); }
};

V3 ref_gradient(const Stencil& s, const V3& frac, bool substitute) {
    double sum = 0.0;
    int terms = 0;
    for (int e = 0; e < 2; ++e)
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) {
                const int p = Stencil::at(1 + a, 1 + b, 1 + e);
                if (!s.wall[static_cast<std::size_t>(p)]) {
                    sum += static_cast<double>(s.v[static_cast<std::size_t>(p)]);
                    ++terms;
                }
            }
    const double sub = terms > 0 ? sum / terms : 1.0;
    auto val = [&](int i, int j, int k) {
        const std::size_t p = static_cast<std::size_t>(Stencil::at(i, j, k));
        return (substitute && s.wall[p]) ? sub : static_cast<double>(s.v[p]);
    };
    V3 g{0, 0, 0};
    for (int e = 0; e < 2; ++e)
        for (int b = 0; b < 2; ++b)
            for (int a = 0; a < 2; ++a) {
                const int i = 1 + a, j = 1 + b, k = 1 + e;
                const double w = (a ? frac[0] : 1.0 - frac[0]) * (b ? frac[1] : 1.0 - frac[1]) * (e ? frac[2] : 1.0 - frac[2]);
                g[0] += w * -(val(i + 1, j, k) - val(i - 1, j, k)) / 2.0;
                g[1] += w * -(val(i, j + 1, k) - val(i, j - 1, k)) / 2.0;
                g[2] += w * -(val(i, j, k + 1) - val(i, j, k - 1)) / 2.0;
            }
    return g;
}
double norm2(const V3& g) { return g[0] * g[0] + g[1] * g[1] + g[2] * g[2]; }

Stencil make_stencil(double (*f)(int, int, int)) {
    Stencil s;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) s.v[static_cast<std::size_t>(Stencil::at(i, j, k))] = static_cast<float>(f(i, j, k));
    return s;
}

#if M64B_HAVE_SHADE
struct Result {
    int fallback = 0;
    std::array<float, 3> n{}, g{};
};
Result run(const Stencil& s, const std::array<float, 3>& frac, const std::array<float, 3>& d) {
    Result r;
    turbolbm::render::ray::shade_gradient(s.v.data(), s.wall.data(), frac.data(), r.g.data());
    r.fallback = turbolbm::render::ray::shade_normal(s.v.data(), s.wall.data(), frac.data(), d.data(), r.n.data());
    return r;
}
bool bits_equal_neg(const std::array<float, 3>& n, const std::array<float, 3>& d) {
    for (std::size_t k = 0; k < 3; ++k) {
        const float m = -d[k];
        if (std::memcmp(&n[k], &m, 4) != 0) return false;
    }
    return true;
}
#endif

}

TEST_CASE("vanishing normal: a one-cell sheet and a saddle give n = -d exactly, the threshold 2^-20 decides, walls are substituted in the stencil, and the colour stays finite; controls: the same stencils away from the symmetric point shade with G/|G|") {
    const std::array<float, 3> d = m64a::unit_f(0.3, -0.5, -0.8);
    (void)d;
    const Stencil sheet = make_stencil([](int, int, int k) { return k == 1 ? 1.0 : 0.0; });
    const Stencil saddle = make_stencil([](int i, int j, int) { return 0.5 + (i - 1.5) * (j - 1.5) / 8.0; });
    const V3 f_sheet{0.3, 0.6, 0.0}, f_sheet_off{0.3, 0.6, 0.5}, f_saddle{0.5, 0.5, 0.5}, f_saddle_off{0.9, 0.5, 0.5};
    REQUIRE(norm2(ref_gradient(sheet, f_sheet, true)) == 0.0);
    REQUIRE(norm2(ref_gradient(saddle, f_saddle, true)) == 0.0);
    REQUIRE_MESSAGE(norm2(ref_gradient(sheet, f_sheet_off, true)) > 1e-3, "control data of the sheet: G does not grow away from the plane");
    REQUIRE_MESSAGE(norm2(ref_gradient(saddle, f_saddle_off, true)) > 1e-3, "control data of the saddle: G does not grow away from the centre");
    const float a_hi = 0x1p-10f * (1.0f + 0x1p-6f), a_lo = 0x1p-10f * (1.0f - 0x1p-6f);
    Stencil lin_hi, lin_lo;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                lin_hi.v[static_cast<std::size_t>(Stencil::at(i, j, k))] = a_hi * static_cast<float>(i);
                lin_lo.v[static_cast<std::size_t>(Stencil::at(i, j, k))] = a_lo * static_cast<float>(i);
            }
    const V3 f_mid{0.5, 0.5, 0.5};
    REQUIRE(norm2(ref_gradient(lin_hi, f_mid, true)) > static_cast<double>(kThreshold));
    REQUIRE(norm2(ref_gradient(lin_lo, f_mid, true)) < static_cast<double>(kThreshold));
    std::array<Stencil, 3> walls;
    for (Stencil& w : walls)
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) w.v[static_cast<std::size_t>(Stencil::at(i, j, k))] = static_cast<float>(0.5 + (i - 1.5) / 10.0 + 0.03 * (j - 1.5) * (k - 1.5));
    walls[0].wall[static_cast<std::size_t>(Stencil::at(3, 1, 1))] = 1;
    walls[1].wall[static_cast<std::size_t>(Stencil::at(2, 2, 2))] = 1;
    walls[1].wall[static_cast<std::size_t>(Stencil::at(0, 1, 2))] = 1;
    for (int e = 1; e <= 2; ++e)
        for (int b = 1; b <= 2; ++b)
            for (int a = 1; a <= 2; ++a) walls[2].wall[static_cast<std::size_t>(Stencil::at(a, b, e))] = 1;
    const V3 f_wall{0.8, 0.2, 0.2};
    for (std::size_t w = 0; w < walls.size(); ++w) {
        const V3 with = ref_gradient(walls[w], f_wall, true), without = ref_gradient(walls[w], f_wall, false);
        const double dd = std::sqrt(norm2({with[0] - without[0], with[1] - without[1], with[2] - without[2]}));
        REQUIRE_MESSAGE(dd >= 5e-3, "wall case " << w << ": the substitute changes G by only " << dd << " in the reference: the case is blind");
    }

    M64B_NEED(M64B_HAVE_SHADE, "src/render/ray/shade.h (shade_gradient, shade_normal, host_trace, HostScene, TraceStats)");
#if M64B_HAVE_SHADE
    auto f3 = [](const V3& v) { return std::array<float, 3>{static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])}; };
    {
        const Result r = run(sheet, f3(f_sheet), d);
        CHECK_MESSAGE(r.fallback == 1, "one-cell sheet: the fallback normal is not used (G = " << r.g[0] << ", " << r.g[1] << ", " << r.g[2] << ")");
        CHECK_MESSAGE(bits_equal_neg(r.n, d), "one-cell sheet: n = (" << r.n[0] << ", " << r.n[1] << ", " << r.n[2] << ") is not -d bit for bit");
        const Result c = run(sheet, f3(f_sheet_off), d);
        CHECK_MESSAGE((c.fallback == 0 && !bits_equal_neg(c.n, d)), "control of the sheet: away from the plane the normal is still -d");
    }
    {
        const Result r = run(saddle, f3(f_saddle), d);
        CHECK_MESSAGE(r.fallback == 1, "saddle: the fallback normal is not used (G = " << r.g[0] << ", " << r.g[1] << ", " << r.g[2] << ")");
        CHECK_MESSAGE(bits_equal_neg(r.n, d), "saddle: n = (" << r.n[0] << ", " << r.n[1] << ", " << r.n[2] << ") is not -d bit for bit");
        const Result c = run(saddle, f3(f_saddle_off), d);
        CHECK_MESSAGE((c.fallback == 0 && !bits_equal_neg(c.n, d)), "control of the saddle: away from the centre the normal is still -d");
        const V3 g = ref_gradient(saddle, f_saddle_off, true);
        const double len = std::sqrt(norm2(g));
        for (std::size_t k = 0; k < 3; ++k) CHECK_MESSAGE(std::fabs(static_cast<double>(c.n[k]) - g[k] / len) < 1e-5, "control of the saddle: component " << k << " of n is " << c.n[k] << ", expected " << g[k] / len);
    }
    {
        const Result hi = run(lin_hi, f3(f_mid), d), lo = run(lin_lo, f3(f_mid), d);
        CHECK_MESSAGE(hi.fallback == 0, "|G|^2 above 2^-20 (G = " << hi.g[0] << "): the fallback is used");
        CHECK_MESSAGE((std::fabs(hi.n[0] + 1.0f) < 1e-6f && std::fabs(hi.n[1]) < 1e-6f && std::fabs(hi.n[2]) < 1e-6f), "|G|^2 above 2^-20: n = (" << hi.n[0] << ", " << hi.n[1] << ", " << hi.n[2] << "), expected (-1, 0, 0)");
        CHECK_MESSAGE((lo.fallback == 1 && bits_equal_neg(lo.n, d)), "|G|^2 below 2^-20 (G = " << lo.g[0] << "): n is not -d");
    }
    {
        for (std::size_t w = 0; w < walls.size(); ++w) {
            INFO("wall case " << w);
            const Result r = run(walls[w], f3(f_wall), d);
            const V3 with = ref_gradient(walls[w], f_wall, true), without = ref_gradient(walls[w], f_wall, false);
            double e_with = 0, e_without = 0;
            for (std::size_t k = 0; k < 3; ++k) {
                e_with = std::max(e_with, std::fabs(static_cast<double>(r.g[k]) - with[k]));
                e_without = std::max(e_without, std::fabs(static_cast<double>(r.g[k]) - without[k]));
            }
            CHECK_MESSAGE(e_with <= 1e-5, "G differs from the float64 evaluation with the substitute by " << e_with);
            CHECK_MESSAGE(e_without >= 1e-3, "G is within " << e_without << " of the evaluation WITHOUT the substitute: the substitute is not seen");
        }
    }
    {
        constexpr int N = 16;
        std::vector<float> phi(static_cast<std::size_t>(N) * N * N, 0.0f);
        std::vector<unsigned char> wall(phi.size(), 0);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) phi[static_cast<std::size_t>(x + N * (y + N * 8))] = 0.5f;
        M62_NEED_RASTER();
#if M62_HAVE_RASTER
        constexpr std::uint32_t W = 32, H = 24;
        const turbolbm::render::cam::Basis cam = m64b::make_cam({3.3, 4.2, 14.1}, {8.1, 8.2, 8.0}, {0.0, 0.0, 1.0}, 0.872664626, 0.5, W, H);
        for (int level : {1, 2}) {
            const turbolbm::render::ray::HostScene sc = m64b::default_scene(N, N, N, phi.data(), wall.data(), level);
            std::size_t bad = 0, hits = 0, fallbacks = 0;
            for (std::uint32_t j = 0; j < H; ++j)
                for (std::uint32_t i = 0; i < W; ++i) {
                    float dir[3], rgb[3] = {0, 0, 0};
                    turbolbm::render::cam::pixel_ray(cam, i, j, dir);
                    turbolbm::render::ray::TraceStats st;
                    turbolbm::render::ray::host_trace(sc, cam.p, dir, turbolbm::render::cam::ray_start(cam, dir), rgb, &st);
                    for (int k = 0; k < 3; ++k) bad += !(std::isfinite(rgb[k]) && rgb[k] >= -1e-5f && rgb[k] <= 1.0f + 1e-5f);
                    hits += static_cast<std::size_t>(st.surface_hits);
                    fallbacks += static_cast<std::size_t>(st.fallback_normals);
                }
            MESSAGE("sheet lattice, depth " << level << ": " << hits << " shaded surface hits, " << fallbacks << " with the fallback normal, " << bad << " colour channels not finite or outside [0, 1]");
            CHECK_MESSAGE(bad == 0, bad << " colour channels are not finite or lie outside [0, 1]");
            CHECK_MESSAGE(hits >= 200, "only " << hits << " surface hits are shaded on the sheet: the case does not exercise the fallback");
            CHECK_MESSAGE(fallbacks * 2 >= hits, "the fallback normal is used for only " << fallbacks << " of " << hits << " hits on the sheet");
        }
#endif
    }
#endif
}
