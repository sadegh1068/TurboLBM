#include <cstdio>

#include "m510_rig.hpp"

using namespace turbolbm_m510;

namespace {

struct DSeries {
    std::vector<MassPoint> pts;
    std::vector<double> chunk_seconds;
    double seconds = 0.0;
};

DSeries run_series(m54::Single& s, std::uint64_t steps, std::uint64_t every, const char* tag) {
    DSeries r;
    s.drv.finish();
    r.pts.push_back(mass_point(s.drv));
    const double t0 = now_s();
    std::uint64_t done = 0;
    while (done < steps) {
        const std::uint64_t n = std::min<std::uint64_t>(every, steps - done);
        const double a = now_s();
        s.drv.run(n, "writing");
        s.drv.finish();
        r.chunk_seconds.push_back(now_s() - a);
        done += n;
        r.pts.push_back(mass_point(s.drv));
        if (done % (every * 5) == 0 || done == steps) {
            std::printf("[%s] t=%llu M_tot=%.9g N_FI=%llu chunk %.2f s\n", tag, static_cast<unsigned long long>(done), r.pts.back().mass, static_cast<unsigned long long>(r.pts.back().n_f + r.pts.back().n_i),
                        r.chunk_seconds.back());
            std::fflush(stdout);
        }
    }
    r.seconds = now_s() - t0;
    return r;
}

struct DStat {
    std::vector<double> D, nbar;
    double max_D = 0.0, max_D_t100 = 0.0;
};
DStat d_stat(const std::vector<MassPoint>& pts) {
    DStat st;
    double sum_n = 0.0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        sum_n += static_cast<double>(pts[i].n_f + pts[i].n_i);
        const double nbar = sum_n / static_cast<double>(i + 1);
        const double t = static_cast<double>(pts[i].t);
        const double D = std::fabs(pts[i].mass - pts[0].mass) / (std::ldexp(1.0, -24) * std::sqrt(std::max(t, 100.0) * nbar));
        st.D.push_back(D);
        st.nbar.push_back(nbar);
        if (i > 0) st.max_D = std::max(st.max_D, D);
        if (pts[i].t >= 100) st.max_D_t100 = std::max(st.max_D_t100, D);
    }
    return st;
}

void write_series(const sfs::path& dir, const std::string& stem, const DSeries& r, const DStat& st, double volume) {
    std::vector<std::vector<double>> rows;
    for (std::size_t i = 0; i < r.pts.size(); ++i) {
        const MassPoint& p = r.pts[i];
        rows.push_back({static_cast<double>(p.t), p.mass, p.fluid_mass, 100.0 * p.fluid_mass / volume, static_cast<double>(p.n_f), static_cast<double>(p.n_i), static_cast<double>(p.n_g), static_cast<double>(p.n_inv5), st.nbar[i],
                        st.D[i], i == 0 ? 0.0 : r.chunk_seconds[i - 1]});
    }
    write_csv(dir / (stem + "_" + slug() + ".csv"), {"t", "M_tot", "fluid_mass", "M_percent_of_box", "n_f", "n_i", "n_g", "n_inv5", "Nbar_FI", "D", "chunk_seconds"}, rows);
}

void faucet(double sigma, const std::string& name) {
    require_gpu_unless_smoke("11.1 faucet");
    const std::uint64_t steps = smoke() ? 200 : 100000, every = smoke() ? 20 : 1000;
    const m54::Case c = faucet_case();
    const Dims d = c.dims;
    const double volume = static_cast<double>(d[0]) * d[1] * d[2];
    const md::ModelConfig cfg = config510(d, 0.56, sigma, {0.0, 0.0, -2e-4});
    const double tb = now_s();
    std::unique_ptr<m54::Single> s = make_single(cfg);
    const double t_build = now_s() - tb;
    load_and_setup(*s, c);
    const MassPoint p0 = mass_point(s->drv);
    CHECK_MESSAGE(p0.n_f + p0.n_i == 358012, "initial F and I cells " << p0.n_f + p0.n_i << " against 358012 of section 11.1");
    CHECK_MESSAGE(p0.n_i == 18672, "initial interface cells " << p0.n_i << " against 94 x 190 + 812 = 18672");
    MESSAGE(name << ": build " << t_build << " s, initial N_F " << p0.n_f << ", N_I " << p0.n_i << ", M_tot(0) " << p0.mass);
    const DSeries r = run_series(*s, steps, every, name.c_str());
    const DStat st = d_stat(r.pts);
    const sfs::path dir = case_dir("faucet_" + name);
    write_series(dir, "faucet_" + name, r, st, volume);

    const bool ok_d = judge_le("11.1 (a) max D, " + name, "faucet_D", st.max_D);
    Freeze fz;
    fz.key = "faucet_D_" + name;
    fz.kind = "round-off";
    fz.factor = 10.0;
    fz.reference = 14.01;
    fz.measured = st.max_D;
    fz.steps = steps;
    write_freeze(dir, fz);
    double lo = 1e300, hi = -1e300;
    const std::uint64_t t_from = smoke() ? steps / 10 : 10000;
    for (const MassPoint& p : r.pts)
        if (p.t >= t_from) {
            const double m = 100.0 * p.fluid_mass / volume;
            lo = std::min(lo, m);
            hi = std::max(hi, m);
        }
    const double band = hi - lo;
    bool ok_b = true;
    if (sigma == 0.0) {
        ok_b = judge_le("11.1 (c) band of M in percentage points, sigma = 0", "faucet_band", band);
        Freeze fb;
        fb.key = "faucet_band";
        fb.kind = "discretisation";
        fb.factor = 1.5;
        fb.reference = 2.0;
        fb.published = 2.0;
        fb.measured = band;
        fb.steps = steps;
        write_freeze(dir, fb);
    }
    const double m_first = 100.0 * r.pts.front().fluid_mass / volume, m_last = 100.0 * r.pts.back().fluid_mass / volume;
    MESSAGE(name << ": max D " << st.max_D << " (t >= 100: " << st.max_D_t100 << "), M(0) " << m_first << " %, M(end) " << m_last << " %, band after t >= " << t_from << ": " << lo << " to " << hi << " % (" << band << " pp), run " << r.seconds << " s");
    record({"11.1 faucet " + name, "FS-24 FS-34", "96x192x128", std::to_string(steps), "max D", st.max_D, "150 (frozen: " + std::to_string(fs_frozen("faucet_D").threshold) + ")", verdict_of(ok_d), r.seconds,
            "M_tot(0) = " + std::to_string(p0.mass) + ", M_tot(end) = " + std::to_string(r.pts.back().mass) + ", N_FI(end) = " + std::to_string(r.pts.back().n_f + r.pts.back().n_i)});
    if (sigma == 0.0) record({"11.1 faucet " + name, "FS-24", "96x192x128", std::to_string(steps), "band of M (pp)", band, "3.0", verdict_of(ok_b), r.seconds, "M from " + std::to_string(lo) + " to " + std::to_string(hi) + " percent"});
    else record({"11.1 faucet " + name, "FS-24 (reported)", "96x192x128", std::to_string(steps), "M(end) (percent)", m_last, "none (reported)", "reported", r.seconds, "M(0) = " + std::to_string(m_first) + " percent"});
}

}

TEST_CASE("faucet sigma = 0: M_tot drift D <= threshold at every evaluation, band of the fluid mass fraction <= 3 percentage points (1e5 steps, L3)") { faucet(0.0, "s0"); }

TEST_CASE("faucet sigma = 0.01: M_tot drift D <= threshold at every evaluation (1e5 steps, L3)") { faucet(0.01, "s001"); }

TEST_CASE("11.1a short mass test: 32^3 periodic, drop R = 10 moving at (0.05, 0.03, 0.02), sigma = 0.01, 2000 steps, evaluation every 10 steps, D <= threshold") {
    const std::uint64_t steps = 2000, every = 10;
    const Dims d{32, 32, 32};
    const m54::Case c = sphere_case(d, {15.5, 15.5, 15.5}, 10.0, false, {0.05, 0.03, 0.02});
    const md::ModelConfig cfg = config510(d, 0.56, 0.01, {0, 0, 0});
    std::unique_ptr<m54::Single> s = make_single(cfg);
    load_and_setup(*s, c);
    const DSeries r = run_series(*s, steps, every, "11.1a");
    const DStat st = d_stat(r.pts);
    const sfs::path dir = case_dir("short_mass");
    write_series(dir, "short_mass", r, st, 32.0 * 32 * 32);
    const turbolbm_l3::Frozen f = fs_frozen("short_mass_D");
    const bool ok = st.max_D <= f.threshold;
    CHECK_MESSAGE(ok, "11.1a: max D " << st.max_D << " exceeds " << f.threshold);
    MESSAGE("11.1a: max D " << st.max_D << ", M_tot(0) " << r.pts.front().mass << ", M_tot(end) " << r.pts.back().mass << ", N_FI(end) " << r.pts.back().n_f + r.pts.back().n_i << ", run " << r.seconds << " s");
    Freeze fz;
    fz.key = "short_mass_D";
    fz.kind = "round-off";
    fz.factor = 10.0;
    fz.reference = 14.01;
    fz.measured = st.max_D;
    fz.steps = steps;
    write_freeze(dir, fz);
    record({"11.1a short mass", "FS-24 FS-34", "32^3", "2000", "max D", st.max_D, std::to_string(f.threshold), ok ? "pass" : "FAIL", r.seconds, "evaluation every 10 steps; tau = 0.56 (assumed, the chapter states none)"});
}

TEST_CASE("reported: locator of the M_tot drift (faucet every 10 steps for 1000 steps; small closed boxes with and without gravity)") {
    if (smoke()) return;
    require_gpu_unless_smoke("11.1 locator");
    std::vector<std::vector<double>> rows;
    const auto run_case = [&](const std::string& tag, const m54::Case& c, const md::ModelConfig& cfg, std::uint64_t steps, std::uint64_t every) {
        std::unique_ptr<m54::Single> s = make_single(cfg);
        load_and_setup(*s, c);
        const DSeries r = run_series(*s, steps, every, tag.c_str());
        const DStat st = d_stat(r.pts);
        double dm_max = 0.0;
        for (const MassPoint& p : r.pts) dm_max = std::max(dm_max, std::fabs(p.mass - r.pts[0].mass));
        MESSAGE("locator " << tag << ": " << steps << " steps, max |M_tot - M_tot(0)| " << dm_max << ", M_tot(end) - M_tot(0) " << r.pts.back().mass - r.pts[0].mass << ", max D " << st.max_D << ", N_FI " << r.pts[0].n_f + r.pts[0].n_i);
        for (std::size_t i = 0; i < r.pts.size(); ++i) rows.push_back({static_cast<double>(rows.empty() ? 0 : 0), static_cast<double>(r.pts[i].t), r.pts[i].mass - r.pts[0].mass, st.D[i]});
        record({"11.1 locator " + tag, "FS-34 (reported)", std::to_string(c.dims[0]) + "x" + std::to_string(c.dims[1]) + "x" + std::to_string(c.dims[2]), std::to_string(steps), "max D", st.max_D, "reported", "reported", r.seconds,
                "M_tot(end) - M_tot(0) = " + std::to_string(r.pts.back().mass - r.pts[0].mass) + "; N_FI " + std::to_string(r.pts[0].n_f + r.pts[0].n_i)});
    };
    const m54::Case fc = faucet_case();
    run_case("faucet g=-2e-4", fc, config510(fc.dims, 0.56, 0.0, {0, 0, -2e-4}), 1000, 10);
    run_case("faucet g=0", fc, config510(fc.dims, 0.56, 0.0, {0, 0, 0}), 1000, 10);
    const Dims d{32, 32, 32};
    m54::Case pool;
    pool.dims = d;
    pool.kind.assign(pool.N(), FsKind::managed);
    pool.phi_in.assign(pool.N(), 0.0f);
    pool.rho.assign(pool.N(), 1.0f);
    pool.u.assign(3 * pool.N(), 0.0f);
    for (std::uint32_t z = 0; z < 32; ++z)
        for (std::uint32_t y = 0; y < 32; ++y)
            for (std::uint32_t x = 0; x < 32; ++x) {
                const std::size_t n = m54::index_of(d, x, y, z);
                if (z == 0 || z == 31) pool.kind[n] = FsKind::wall;
                else if (z <= 12) pool.phi_in[n] = 1.0f;
            }
    run_case("pool walls z, g=-2e-4", pool, config510(d, 0.56, 0.0, {0, 0, -2e-4}), 5000, 100);
    run_case("pool walls z, g=0", pool, config510(d, 0.56, 0.0, {0, 0, 0}), 5000, 100);
    const m54::Case drop = sphere_case(d, {15.5, 15.5, 15.5}, 10.0, false);
    run_case("drop periodic, g=-2e-4, at rest", drop, config510(d, 0.56, 0.0, {0, 0, -2e-4}), 5000, 100);
    run_case("drop periodic, g=0, at rest", drop, config510(d, 0.56, 0.0, {0, 0, 0}), 5000, 100);
    write_csv(case_dir("faucet_locator") / ("locator_" + slug() + ".csv"), {"unused", "t", "dM", "D"}, rows);
}
