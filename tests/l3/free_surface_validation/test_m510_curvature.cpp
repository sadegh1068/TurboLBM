#include <cstdio>
#include <random>

#include "m510_rig.hpp"

using namespace turbolbm_m510;

namespace {

struct StaticCurv {
    double E = 0.0, mean_abs_kR = 0.0, mean_kR = 0.0;
    std::uint64_t count = 0, host_count = 0;
};

StaticCurv static_curvature(std::uint32_t R, bool bubble) {
    const std::uint32_t L = 2 * R + 8;
    const Dims d{L, L, L};
    const double c0 = 0.5 * (L - 1);
    const m54::Case c = sphere_case(d, {c0 + 0.31, c0 + 0.17, c0 - 0.23}, R, bubble);
    const md::ModelConfig cfg = config510(d, 1.0, 0.001, {0, 0, 0});
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    StaticCurv r;
    for (const float v : c.phi_in) r.host_count += (v > 0.0f && v < 1.0f) ? 1u : 0u;
    const double kt = bubble ? 1.0 / R : -1.0 / R;
    const sm::FsCurvatureSums a = s->drv.fs_curvature(static_cast<float>(kt));
    const sm::FsCurvatureSums b = s->drv.fs_curvature(0.0f);
    r.count = a.count;
    r.E = a.abs_dev / (static_cast<double>(a.count) / R);
    r.mean_abs_kR = b.abs_dev * R / static_cast<double>(b.count);
    r.mean_kR = b.sum * R / static_cast<double>(b.count);
    return r;
}

}

TEST_CASE("static curvature of a sphere: E <= 6.4 % (R = 8) and 8.3 % (R = 16), bias of mean |kappa| R <= 1.8 % and 1.4 %, mean kappa < 0 on the drop and > 0 on the bubble") {
    const sfs::path dir = case_dir("curvature_static");
    std::vector<std::vector<double>> rows;
    bool all_ok = true;
    for (const std::uint32_t R : {8u, 16u})
        for (const bool bubble : {false, true}) {
            const double t0 = now_s();
            const StaticCurv x = static_curvature(R, bubble);
            const double secs = now_s() - t0;
            const double bias = std::fabs(x.mean_abs_kR - 1.0);
            const std::string tag = "R = " + std::to_string(R) + (bubble ? " bubble" : " drop");
            MESSAGE("11.2.1 " << tag << ": interface cells " << x.count << " (host count of 0 < phi < 1: " << x.host_count << "), E " << 100.0 * x.E << " %, mean |kappa| R " << x.mean_abs_kR << ", mean kappa R " << x.mean_kR);
            const bool ok_e = judge_le("11.2.1 E, " + tag, "curv_static_E_r" + std::to_string(R), x.E);
            const bool ok_b = judge_le("11.2.1 bias, " + tag, "curv_static_bias_r" + std::to_string(R), bias);
            const bool ok_s = bubble ? x.mean_kR > 0.0 : x.mean_kR < 0.0;
            CHECK_MESSAGE(ok_s, "11.2.1 sign " << tag << ": mean kappa R = " << x.mean_kR);
            all_ok = all_ok && ok_e && ok_b && ok_s;
            rows.push_back({static_cast<double>(R), bubble ? 1.0 : 0.0, static_cast<double>(x.count), static_cast<double>(x.host_count), x.E, x.mean_abs_kR, x.mean_kR, bias});
            record({"11.2.1 static curvature " + tag, "FS-43 FS-28", "(2R+8)^3, R = " + std::to_string(R), "0", "E (fraction)", x.E, "frozen curv_static_E_r" + std::to_string(R), verdict_of(ok_e && ok_s), secs,
                    "interface cells " + std::to_string(x.count)});
            record({"11.2.1 static curvature " + tag, "FS-43", "(2R+8)^3, R = " + std::to_string(R), "0", "bias of mean |kappa| R", bias, "frozen curv_static_bias_r" + std::to_string(R), verdict_of(ok_b), secs,
                    "mean |kappa| R = " + std::to_string(x.mean_abs_kR)});
            if (!bubble) {
                const StaticCurv y = static_curvature(R, true);
                Freeze fe;
                fe.key = "curv_static_E_r" + std::to_string(R);
                fe.kind = "discretisation";
                fe.factor = 1.5;
                fe.reference = R == 8 ? 0.0425 : 0.0549;
                fe.published = std::nullopt;
                fe.measured = std::max(x.E, y.E);
                write_freeze(dir, fe);
                Freeze fb;
                fb.key = "curv_static_bias_r" + std::to_string(R);
                fb.kind = "discretisation";
                fb.factor = 1.5;
                fb.reference = R == 8 ? 0.0115 : 0.0087;
                fb.measured = std::max(bias, std::fabs(y.mean_abs_kR - 1.0));
                write_freeze(dir, fb);
            }
        }
    write_csv(dir / ("curvature_static_" + slug() + ".csv"), {"R", "bubble", "count", "host_count", "E", "mean_abs_kappa_R", "mean_kappa_R", "bias"}, rows);
    (void)all_ok;
}

TEST_CASE("inclined plane: |mean kappa| <= 0.017 at every angle, <= 1e-6 at 0 and 45 degrees (box 32^3, 400 offsets per angle)") {
    const std::uint32_t L = 32;
    const Dims d{L, L, L};
    const std::array<int, 7> angles{0, 2, 5, 10, 15, 30, 45};
    const int offsets = smoke() ? 40 : 400;
    const md::ModelConfig cfg = config510(d, 1.0, 0.001, {0, 0, 0}, true);
    std::unique_ptr<m54::Single> s = make_single(cfg);
    std::mt19937_64 gen(20261122ull);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    const sfs::path dir = case_dir("curvature_plane");
    std::vector<std::vector<double>> rows;
    double worst = 0.0, worst_sym = 0.0;
    const double t0 = now_s();
    for (const int deg : angles) {
        const double th = deg * 3.14159265358979323846 / 180.0;
        const Vec3 n{0.0, -std::sin(th), std::cos(th)};
        double sum = 0.0;
        std::uint64_t cnt = 0;
        for (int k = 0; k < offsets; ++k) {
            const double delta = dist(gen);
            m54::Case c;
            c.dims = d;
            const std::size_t N = c.N();
            c.kind.assign(N, FsKind::managed);
            c.phi_in.assign(N, 0.0f);
            c.rho.assign(N, 1.0f);
            c.u.assign(3 * N, 0.0f);
            for (std::uint32_t z = 0; z < L; ++z)
                for (std::uint32_t y = 0; y < L; ++y)
                    for (std::uint32_t x = 0; x < L; ++x) {
                        const double sd = (x - 15.5 - delta * n[0]) * n[0] + (y - 15.5 - delta * n[1]) * n[1] + (z - 15.5 - delta * n[2]) * n[2];
                        c.phi_in[m54::index_of(d, x, y, z)] = fill_plane(sd, n);
                    }
            load_and_setup(*s, c);
            (void)s->drv.fs_curvature(0.0f);
            const std::vector<float> kap = m54::f32_of_bytes(s->drv.read_field("curvature"));
            for (std::uint32_t z = 0; z < L; ++z)
                for (std::uint32_t y = 0; y < L; ++y)
                    for (std::uint32_t x = 0; x < L; ++x) {
                        const std::size_t i = m54::index_of(d, x, y, z);
                        const float phi = c.phi_in[i];
                        if (!(phi > 0.0f && phi < 1.0f)) continue;
                        if (x < 1 || y < 1 || z < 1 || x + 2 > L || y + 2 > L || z + 2 > L) continue;
                        sum += kap[i];
                        ++cnt;
                    }
        }
        const double mean = sum / static_cast<double>(cnt);
        const bool sym = (deg == 0 || deg == 45);
        worst = std::max(worst, std::fabs(mean));
        if (sym) worst_sym = std::max(worst_sym, std::fabs(mean));
        rows.push_back({static_cast<double>(deg), static_cast<double>(cnt), mean, std::fabs(mean)});
        std::printf("[11.3] theta %d: cells %llu, mean kappa %.6g\n", deg, static_cast<unsigned long long>(cnt), mean);
        std::fflush(stdout);
    }
    const double secs = now_s() - t0;
    write_csv(dir / ("curvature_plane_" + slug() + ".csv"), {"theta_deg", "cells", "mean_kappa", "abs_mean_kappa"}, rows);
    MESSAGE("11.3: worst |mean kappa| " << worst << " (all angles), " << worst_sym << " (0 and 45 degrees); " << secs << " s");
    const bool ok_all = judge_le("11.3 |mean kappa| over all angles", "plane_kappa", worst);
    const bool ok_sym = judge_le("11.3 |mean kappa| at 0 and 45 degrees", "plane_kappa_symm", worst_sym);
    Freeze fa;
    fa.key = "plane_kappa";
    fa.kind = "discretisation";
    fa.factor = 1.5;
    fa.reference = 0.011;
    fa.published = 0.011;
    fa.measured = worst;
    write_freeze(dir, fa);
    Freeze fs;
    fs.key = "plane_kappa_symm";
    fs.kind = "round-off";
    fs.factor = 10.0;
    fs.reference = 1e-7;
    fs.measured = worst_sym;
    write_freeze(dir, fs);
    record({"11.3 inclined plane", "FS-22 FS-24", "32^3, " + std::to_string(offsets) + " offsets x 7 angles", "0", "max |mean kappa| (all angles)", worst, "0.017", verdict_of(ok_all), secs, ""});
    record({"11.3 inclined plane", "FS-24 (round-off)", "32^3, " + std::to_string(offsets) + " offsets x 7 angles", "0", "max |mean kappa| (0 and 45 deg)", worst_sym, "1e-6", verdict_of(ok_sym), secs,
            ""});
}

namespace {

struct Relax {
    std::vector<double> t, E, count, mean_kR;
    double E_mean = 0.0, E_first_half = 0.0, E_second_half = 0.0, E_last = 0.0, dV_rel = 0.0, seconds = 0.0, mass0 = 0.0, mass1 = 0.0;
    std::uint64_t steps = 0, window_start = 0, samples = 0;
};

Relax relax(std::uint32_t R, std::uint64_t steps, std::uint64_t window_start) {
    const std::uint32_t L = 2 * R + 8;
    const Dims d{L, L, L};
    const double c0 = 0.5 * (L - 1);
    const m54::Case c = sphere_case(d, {c0 + 0.31, c0 + 0.17, c0 - 0.23}, R, false);
    const md::ModelConfig cfg = config510(d, 1.0, 0.001, {0, 0, 0});
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    Relax r;
    const MassPoint p0 = mass_point(s->drv);
    r.mass0 = p0.fluid_mass;
    const double t0 = now_s();
    const auto eval = [&]() {
        const sm::FsCurvatureSums k = s->drv.fs_curvature(static_cast<float>(-1.0 / R));
        r.count.push_back(static_cast<double>(k.count));
        r.mean_kR.push_back(k.sum * R / static_cast<double>(k.count));
        return k.abs_dev / (static_cast<double>(k.count) / R);
    };
    constexpr std::uint64_t sample = 500;
    double e = eval();
    r.t.push_back(0.0);
    r.E.push_back(e);
    std::uint64_t t = 0;
    while (t < steps) {
        s->drv.run(sample, "writing");
        t += sample;
        e = eval();
        r.t.push_back(static_cast<double>(t));
        r.E.push_back(e);
        if (t % 5000 == 0) {
            std::printf("[11.2.2 R=%u] t=%llu E=%.6g\n", R, static_cast<unsigned long long>(t), e);
            std::fflush(stdout);
        }
    }
    double sum = 0.0, sum1 = 0.0, sum2 = 0.0;
    std::uint64_t n1 = 0, n2 = 0;
    const double mid = 0.5 * static_cast<double>(window_start + steps);
    for (std::size_t i = 0; i < r.t.size(); ++i)
        if (r.t[i] >= static_cast<double>(window_start)) {
            sum += r.E[i], ++r.samples;
            if (r.t[i] < mid) sum1 += r.E[i], ++n1;
            else sum2 += r.E[i], ++n2;
        }
    r.E_mean = sum / static_cast<double>(r.samples);
    r.E_first_half = sum1 / static_cast<double>(n1);
    r.E_second_half = sum2 / static_cast<double>(n2);
    r.E_last = e;
    r.steps = t;
    r.window_start = window_start;
    const MassPoint p1 = mass_point(s->drv);
    r.mass1 = p1.fluid_mass;
    r.dV_rel = (p1.fluid_mass - p0.fluid_mass) / p0.fluid_mass;
    r.seconds = now_s() - t0;
    return r;
}

double relaxed_reference(std::uint32_t R) {
    switch (R) {
        case 8: return 0.0121;
        case 16: return 0.0106;
        case 32: return 0.0104;
        case 128: return 0.15;
        default: FAIL("11.2.2: no stated reference for R = " << R);
    }
    return 0.0;
}

bool r128_on() { return env_text("TURBOLBM_M510_R128") == "1"; }

void require_r128_entry() {
    REQUIRE_MESSAGE(!smoke(), "11.2.2 R = 128 has no smoke form (264^3 cells): unset TURBOLBM_M510_SMOKE");
    require_gpu_unless_smoke("11.2.2 R = 128");
    const double cells = 264.0 * 264.0 * 264.0;
    const double estimate = 106.0 * cells;
    const auto& di = dev().info();
    std::printf("[11.2.2 R=128] device %s: global memory %.3f GB, largest allocation %.3f GB; estimate 106 B x 264^3 = %.3f GB (populations %.3f GB)\n", di.name.c_str(), di.mem_bytes / 1e9, di.max_alloc / 1e9, estimate / 1e9, 76.0 * cells / 1e9);
    std::fflush(stdout);
    REQUIRE_MESSAGE(estimate < 0.8 * static_cast<double>(di.mem_bytes), "11.2.2 R = 128: the estimate " << estimate / 1e9 << " GB is not below 80 % of the global memory " << di.mem_bytes / 1e9 << " GB");
    REQUIRE_MESSAGE(76.0 * cells <= static_cast<double>(di.max_alloc), "11.2.2 R = 128: the population buffer " << 76.0 * cells / 1e9 << " GB exceeds the largest allocation " << di.max_alloc / 1e9 << " GB");
}

void relaxed_case(std::uint32_t R, bool judged_case) {
    if (R == 128) require_r128_entry();
    if (R >= 32 && !smoke()) require_gpu_unless_smoke("11.2.2 R = " + std::to_string(R));
    const Relax r = smoke() ? relax(R, 3000, 1500) : relax(R, 100000, 50000);
    const std::string name = "curvature_relaxed_r" + std::to_string(R);
    const sfs::path dir = case_dir(name);
    std::vector<std::vector<double>> rows;
    for (std::size_t i = 0; i < r.t.size(); ++i) rows.push_back({r.t[i], r.E[i], r.count[i], r.mean_kR[i]});
    write_csv(dir / (name + "_" + slug() + ".csv"), {"t", "E", "count", "mean_kR"}, rows);
    MESSAGE("11.2.2 R = " << R << ": E mean " << 100.0 * r.E_mean << " % over t >= " << r.window_start << " (" << r.samples << " samples), E at the last step " << 100.0 * r.E_last << " %, " << r.steps << " steps, relative volume change " << r.dV_rel << ", " << r.seconds << " s");
    bool ok = true;
    if (judged_case) {
        ok = judge_le("11.2.2 E, R = " + std::to_string(R), "curv_relaxed_E_r" + std::to_string(R), r.E_mean);
        Freeze f;
        f.key = "curv_relaxed_E_r" + std::to_string(R);
        f.kind = "discretisation";
        f.factor = 1.5;
        f.reference = relaxed_reference(R);
        f.measured = r.E_mean;
        f.steps = r.steps;
        write_freeze(dir, f);
    }
    record({"11.2.2 relaxed curvature R = " + std::to_string(R), "FS-44", std::to_string(2 * R + 8) + "^3", std::to_string(r.steps), "E mean over t >= " + std::to_string(r.window_start) + " (fraction)", r.E_mean,
            judged_case ? "frozen curv_relaxed_E_r" + std::to_string(R) : "23 % (R = 128, reported only at the gate)", judged_case ? verdict_of(ok) : "reported", r.seconds,
            std::to_string(r.samples) + " samples; E at the last step " + std::to_string(r.E_last) + "; relative volume change " + std::to_string(r.dV_rel) + "; half-window means " + std::to_string(r.E_first_half) + " and " + std::to_string(r.E_second_half) +
                " (reported, not judged)"});
}

}

TEST_CASE("config510 leaves mark_epsilon to the manifest default 0.01") {
    const Dims d{16, 16, 16};
    const md::ModelConfig cfg = config510(d, 1.0, 0.001, {0, 0, 0});
    CHECK_MESSAGE(cfg.params.find("mark_epsilon") == cfg.params.end(), "config510 must not configure mark_epsilon");
    std::unique_ptr<m54::Single> s = make_single(cfg);
    CHECK_MESSAGE(s->built.config.params.find("mark_epsilon") == s->built.config.params.end(), "the built configuration must not hold mark_epsilon");
    int found = 0;
    for (const md::Module* mod : s->built.active.modules)
        for (const md::ParamDecl& pd : mod->params)
            if (pd.name == "mark_epsilon") {
                ++found;
                REQUIRE(pd.def.size() == 1);
                CHECK(pd.def[0] == doctest::Approx(0.01));
            }
    CHECK_MESSAGE(found == 1, "mark_epsilon declared by " << found << " active modules");
}

TEST_CASE("relaxed curvature R = 8: E <= 1.9 %") { relaxed_case(8, true); }

TEST_CASE("relaxed curvature R = 16: E <= 2.3 %") {
    if (smoke()) return;
    relaxed_case(16, true);
}

TEST_CASE("relaxed curvature R = 32: E <= 3.6 % (L3, GPU)") {
    if (smoke()) return;
    relaxed_case(32, true);
}

TEST_CASE("relaxed curvature R = 128, 264^3 cells: reported, not judged" * doctest::skip(!r128_on())) { relaxed_case(128, false); }
