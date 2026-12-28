#include "m7_1_rig.hpp"

using namespace turbolbm_m71;

namespace {

struct ChannelResult {
    double err = 0, flux_in = 0, flux_out = 0, flux_b = 0;
    std::uint64_t steps = 0;
    std::vector<double> y, u, ua;
};

ChannelResult channel(std::uint32_t ny_f, const std::string& storage) {
    const double umax = 0.05, nu = 0.1;
    const std::uint32_t nx = 4 * ny_f, ny = ny_f + 2;
    ol::Simulation sim(opts({nx, ny, 1}, "D2Q9", nu, storage));
    sim.boundary("y-", cond("Wall"));
    sim.boundary("y+", cond("Wall"));
    sim.boundary("x-", inlet());
    sim.boundary("x+", outlet(1.0));
    sim.finalize();
    const double H = ny_f;
    const auto prof = [&](double y) { return 4.0 * umax * (y - 0.5) * (H + 0.5 - y) / (H * H); };
    edit(sim, "u", 0, [](std::uint32_t i, std::uint32_t j, std::uint32_t) { return i == 0 && j >= 1; }, [&](std::uint32_t, std::uint32_t j, std::uint32_t) { return j <= ny_f ? prof(j) : 0.0; });
    ChannelResult r;
    r.steps = 40000;
    sim.run(r.steps);
    const Field u = read_field(sim, "u");
    const Raw raw = read_raw(sim, storage);
    const auto plane = [&](std::uint32_t x) {
        double q = 0;
        for (std::uint32_t j = 0; j < ny; ++j)
            for (int k = 1; k < raw.lat->q; ++k) {
                const int cx = raw.lat->c[static_cast<std::size_t>(k)][0];
                if (cx > 0) q += raw.in(k, cell_index({nx, ny, 1}, x + 1, j, 0));
                if (cx < 0) q -= raw.in(k, cell_index({nx, ny, 1}, x, j, 0));
            }
        return q;
    };
    r.flux_in = plane(0);
    for (std::uint32_t j = 1; j <= ny_f; ++j) {
        double r0 = 0, rm = 0;
        for (int k = 0; k < raw.lat->q; ++k) {
            const double f = raw.in(k, cell_index({nx, ny, 1}, 0, j, 0)) + raw.lat->w[static_cast<std::size_t>(k)];
            const int cx = raw.lat->c[static_cast<std::size_t>(k)][0];
            if (cx == 0) r0 += f;
            if (cx < 0) rm += f;
        }
        r.flux_b += (r0 + 2 * rm) / (1 - prof(j)) * prof(j);
    }
    r.flux_out = plane(nx - 2);
    double e2 = 0, a2 = 0, su = 0, sa = 0;
    for (std::uint32_t j = 1; j <= ny_f; ++j) {
        su += u(0, nx / 2, j, 0);
        sa += prof(j);
    }
    for (std::uint32_t j = 1; j <= ny_f; ++j) {
        const double ua = prof(j) * su / sa, un = u(0, nx / 2, j, 0);
        r.y.push_back(j);
        r.u.push_back(un);
        r.ua.push_back(ua);
        e2 += (un - ua) * (un - ua);
        a2 += ua * ua;
    }
    r.err = std::sqrt(e2 / a2);
    return r;
}

}

TEST_CASE("test 2: 2D channel with regularised inlet and outlet") {
    const ChannelResult a = channel(10, "f32"), b = channel(20, "f32"), c = channel(20, "f16s");
    Csv prof(out() / "channel_profiles.csv", "row,y_over_H,u,u_analytic");
    Csv summ(out() / "channel_summary.csv", "row,n_y,storage,steps,flux_in,flux_out,profile_error");
    const struct { const char* name; const ChannelResult* r; std::uint32_t ny; const char* st; } rows[] = {{"ny10_f32", &a, 10, "f32"}, {"ny20_f32", &b, 20, "f32"}, {"ny20_f16s", &c, 20, "f16s"}};
    for (const auto& row : rows) {
        for (std::size_t i = 0; i < row.r->y.size(); ++i) prof.row(row.name, (row.r->y[i] - 0.5) / row.ny, row.r->u[i], row.r->ua[i]);
        summ.row(row.name, row.ny, row.st, row.r->steps, row.r->flux_in, row.r->flux_out, row.r->err);
        MESSAGE(std::string(row.name) << ": steps " << row.r->steps << ", prescribed flux " << row.r->flux_b << ", flux in " << row.r->flux_in << " out " << row.r->flux_out << ", profile error " << row.r->err);
    }
    for (const ChannelResult* r : {&a, &b}) {
        CHECK(std::abs(r->flux_in - r->flux_b) / r->flux_b < 1e-4);
        CHECK(std::abs(r->flux_out - r->flux_in) / r->flux_in < 1e-4);
    }
    CHECK(a.err < 6e-3);
    CHECK(b.err < 1.2e-3);
    const double ratio = a.err / b.err;
    MESSAGE("error ratio n_y 10 / 20: " << ratio);
    CHECK(ratio > 3.0);
    CHECK(ratio < 5.5);
    CHECK(std::abs(c.flux_out - b.flux_out) / b.flux_out < 2e-3);
}
