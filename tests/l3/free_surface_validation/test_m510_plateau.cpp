#include <cstdio>

#include "m510_rig.hpp"

using namespace turbolbm_m510;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double R0 = 8.0, A0 = 0.8, kBreak = 12.5;

m54::Case pr_case(std::uint32_t n) {
    const std::uint32_t lam = 8 * n;
    m54::Case c;
    c.dims = {64, lam, 64};
    const Dims d = c.dims;
    const std::size_t N = c.N();
    c.kind.assign(N, FsKind::managed);
    c.phi_in.assign(N, 0.0f);
    c.rho.assign(N, 1.0f);
    c.u.assign(3 * N, 0.0f);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x) {
                const double dx = x - 32.0, dz = z - 32.0;
                const double r = std::sqrt(dx * dx + dz * dz);
                const double w = 2.0 * kPi / lam;
                const double s = r - R0 - A0 * std::cos(w * y);
                float phi;
                if (s <= -2.0) phi = 1.0f;
                else if (s >= 2.0) phi = 0.0f;
                else {
                    const double gy = A0 * w * std::sin(w * y);
                    const double gx = r > 1e-12 ? dx / r : 0.0, gz = r > 1e-12 ? dz / r : 0.0;
                    const double g = std::sqrt(gx * gx + gy * gy + gz * gz);
                    phi = fill_plane(s / g, {gx / g, gy / g, gz / g});
                }
                c.phi_in[m54::index_of(d, x, y, z)] = phi;
            }
    return c;
}

std::vector<std::uint64_t> line_cells(std::uint32_t lam) {
    const Dims d{64, lam, 64};
    std::vector<std::uint64_t> cells;
    for (std::uint32_t x = 0; x < 64; ++x) cells.push_back(m54::index_of(d, x, 0, 32));
    for (std::uint32_t z = 0; z < 64; ++z) cells.push_back(m54::index_of(d, 32, 0, z));
    return cells;
}

struct PR {
    std::uint32_t n = 0;
    std::vector<double> R;
    double k = 0.0;
    bool reached = false;
    std::uint64_t t_break = 0;
    double seconds = 0.0;
    std::size_t probe_samples = 0;
};

double chord_radius(const float* v) {
    double dx = 0.0, dz = 0.0;
    for (int i = 0; i < 64; ++i) dx += v[i], dz += v[64 + i];
    return (dx + dz) / 4.0;
}

PR pr_run(std::uint32_t n, std::uint64_t steps) {
    const m54::Case c = pr_case(n);
    const md::ModelConfig cfg = config510(c.dims, 1.0, 0.1, {0, 0, 0}, false, false, true);
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    PR r;
    r.n = n;
    {
        std::vector<float> v;
        for (const std::uint64_t i : line_cells(8 * n)) v.push_back(c.phi_in[i]);
        r.R.push_back(chord_radius(v.data()));
    }
    sm::ProbeSeries ps;
    ps.field = "fill_level";
    ps.cells = line_cells(8 * n);
    ps.start = 1;
    ps.every = 1;
    ps.flush = 1000;
    const std::size_t id = s->drv.add_probe_series(ps);
    const double t0 = now_s();
    s->drv.run(steps);
    s->drv.finish();
    const std::vector<sm::ProbeSample> samples = s->drv.take_probe_series(id);
    r.seconds = now_s() - t0;
    r.probe_samples = samples.size();
    for (const sm::ProbeSample& p : samples) {
        REQUIRE(p.values.size() == 128);
        r.R.push_back(chord_radius(p.values.data()));
    }
    REQUIRE_MESSAGE(r.R.size() == steps + 1, "n = " << n << ": " << samples.size() << " probe samples for " << steps << " steps");
    std::size_t last = r.R.size() - 1;
    for (std::size_t t = 0; t < r.R.size(); ++t)
        if (r.R[t] >= kBreak) {
            last = t;
            r.reached = true;
            r.t_break = t;
            break;
        }
    double st = 0, sy = 0, stt = 0, sty = 0;
    const double m = static_cast<double>(last + 1);
    for (std::size_t t = 0; t <= last; ++t) {
        const double y = std::log(r.R[t]);
        st += t, sy += y, stt += static_cast<double>(t) * t, sty += t * y;
    }
    r.k = (m * sty - st * sy) / (m * stt - st * st);
    return r;
}

}

TEST_CASE("Plateau-Rayleigh: n = 3 to 6 decay, n = 8 to 12 reach R >= 12.5, the largest growth rate lies at n in [6, 12] and in [0.31, 0.72] x 1e-3 per step (3000 steps, line samples on the device)") {
    const std::vector<std::uint32_t> ns = smoke() ? std::vector<std::uint32_t>{3, 9} : std::vector<std::uint32_t>{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 18};
    const std::uint64_t steps = smoke() ? 600 : 3000;
    const sfs::path dir = case_dir("plateau_rayleigh");
    std::vector<PR> res;
    std::vector<std::vector<double>> summary, series;
    double total = 0.0;
    for (const std::uint32_t n : ns) {
        PR r = pr_run(n, steps);
        total += r.seconds;
        std::printf("[11.4] n=%u lambda/R=%u: k=%.4g per step, R(0)=%.3f R(end)=%.3f reached 12.5: %s%s (%.1f s)\n", n, n, r.k, r.R.front(), r.R.back(), r.reached ? "yes at t=" : "no", r.reached ? std::to_string(r.t_break).c_str() : "", r.seconds);
        std::fflush(stdout);
        summary.push_back({static_cast<double>(n), 8.0 * n, r.k, r.R.front(), r.R.back(), r.reached ? 1.0 : 0.0, static_cast<double>(r.t_break), r.seconds});
        for (std::size_t t = 0; t < r.R.size(); ++t) series.push_back({static_cast<double>(n), static_cast<double>(t), r.R[t]});
        res.push_back(std::move(r));
    }
    write_csv(dir / ("plateau_summary_" + slug() + ".csv"), {"n", "lambda_cells", "k_per_step", "R0", "R_end", "reached_12p5", "t_break", "seconds"}, summary);
    write_csv(dir / ("plateau_radius_" + slug() + ".csv"), {"n", "t", "R"}, series);

    bool ok_decay = true, ok_grow = true;
    double kpeak = -1e300;
    std::uint32_t npeak = 0;
    for (const PR& r : res) {
        if (r.n >= 3 && r.n <= 6) ok_decay = ok_decay && !r.reached && r.R.back() < r.R.front();
        if (r.n >= 8 && r.n <= 12) ok_grow = ok_grow && r.reached;
        if (r.k > kpeak) {
            kpeak = r.k;
            npeak = r.n;
        }
    }
    const turbolbm_l3::Frozen fk = fs_frozen("plateau_k_peak");
    const bool ok_peak_n = npeak >= 6 && npeak <= 12;
    const bool ok_k = kpeak >= *fk.low && kpeak <= fk.threshold;
    MESSAGE("11.4: peak k " << kpeak << " per step at n = " << npeak << " (lambda = " << 8 * npeak << " cells), decay of n = 3 to 6: " << ok_decay << ", growth of n = 8 to 12: " << ok_grow << ", " << total << " s of runs");
    if (smoke()) {
        MESSAGE("11.4 SMOKE: not judged");
    } else {
        CHECK_MESSAGE(ok_decay, "(i) a wave with n = 3 to 6 does not decay");
        CHECK_MESSAGE(ok_grow, "(ii) a wave with n = 8 to 12 does not reach R = 12.5 in 3000 steps");
        CHECK_MESSAGE(ok_peak_n, "(iii) the largest k is at n = " << npeak << ", outside [6, 12]");
        CHECK_MESSAGE(ok_k, "(iv) the peak k " << kpeak << " lies outside [" << *fk.low << ", " << fk.threshold << "]");
    }
    record({"11.4 Plateau-Rayleigh (i) decay n = 3 to 6", "FS-24", "64 x 8n x 64", std::to_string(steps), "all decay", ok_decay ? 1.0 : 0.0, "R never reaches 12.5 and R(end) < R(0)", verdict_of(ok_decay), total, ""});
    record({"11.4 Plateau-Rayleigh (ii) growth n = 8 to 12", "FS-24", "64 x 8n x 64", std::to_string(steps), "all reach R >= 12.5", ok_grow ? 1.0 : 0.0, "R >= 12.5 within 3000 steps", verdict_of(ok_grow), total, ""});
    record({"11.4 Plateau-Rayleigh (iii) peak wavelength", "FS-24", "64 x 8n x 64", std::to_string(steps), "n of the largest k", static_cast<double>(npeak), "6 to 12", verdict_of(ok_peak_n), total, ""});
    record({"11.4 Plateau-Rayleigh (iv) peak k", "FS-24", "64 x 8n x 64", std::to_string(steps), "peak k (1/step)", kpeak, "0.31e-3 to 0.72e-3", verdict_of(ok_k), total, "published 0.475e-3"});
    Freeze fz;
    fz.key = "plateau_k_peak";
    fz.kind = "band";
    fz.factor = 1.0;
    fz.reference = *fk.low;
    fz.measured = kpeak;
    fz.steps = steps;
    write_freeze(dir, fz);
}

TEST_CASE("the line samples of a free-surface run equal the fill level read at the sample step (n = 3, 40 steps, TEST-ONLY reads)") {
    const std::uint32_t n = 3;
    const m54::Case c = pr_case(n);
    const md::ModelConfig cfg = config510(c.dims, 1.0, 0.1, {0, 0, 0}, false, false, true);
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    sm::ProbeSeries ps;
    ps.field = "fill_level";
    ps.cells = line_cells(8 * n);
    ps.start = 1;
    ps.every = 1;
    ps.flush = 1000;
    const std::size_t id = s->drv.add_probe_series(ps);
    std::vector<std::vector<float>> direct;
    for (const int upto : {1, 20, 40}) {
        s->drv.run(static_cast<std::uint64_t>(upto) - s->drv.step());
        s->drv.finish();
        const std::vector<float> phi = m54::f32_of_bytes(s->drv.read_field("fill_level"));
        std::vector<float> v;
        for (const std::uint64_t i : ps.cells) v.push_back(phi[i]);
        direct.push_back(v);
    }
    const std::vector<sm::ProbeSample> samples = s->drv.take_probe_series(id);
    REQUIRE(samples.size() == 40);
    const std::size_t at[3] = {1, 20, 40};
    for (int j = 0; j < 3; ++j) {
        const sm::ProbeSample& p = samples[at[j] - 1];
        CHECK(p.step == at[j]);
        CHECK_MESSAGE(std::memcmp(p.values.data(), direct[static_cast<std::size_t>(j)].data(), 128 * sizeof(float)) == 0, "the samples at step " << at[j] << " differ from the field read");
    }
}
