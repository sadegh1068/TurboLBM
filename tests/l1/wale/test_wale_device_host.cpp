#include <ostream>

#include <doctest/doctest.h>

#include "sgw_2_rig.hpp"

using namespace turbolbm_sgw2;

namespace {

struct RowResult {
    Compare cmp;
    double sensitivity = 0.0;
    Compare trace2d;
    double trace2d_max = 0.0;
    std::vector<float> dev;
    std::vector<double> host;
    Cells ct;
};

RowResult run_row(const Setup& s, int dim) {
    ol::Simulation sim = make(s);
    const Field u0 = read_field(sim, "u");
    RowResult r;
    r.ct = read_cells(sim);
    const std::array<bool, 3> per = periodic_of(s.faces);
    sim.run(1);
    r.dev = read_nu(sim);
    r.host = host_nu(u0, r.ct, per, dim, *s.wale);
    r.cmp = compare_nu(r.dev, r.host, r.ct);
    const std::vector<double> alt = host_nu(u0, r.ct, per, dim, *s.wale, Variant::wall_at_one);
    double worst = 0.0;
    for (std::uint32_t k = 0; k < r.ct.shape[2]; ++k)
        for (std::uint32_t i = 0; i < r.ct.shape[0]; ++i) {
            const std::size_t n = r.ct.index(i, 1, k);
            if (r.ct.kind[n] == K::fluid) worst = std::max(worst, std::fabs(alt[n] - r.host[n]));
        }
    r.sensitivity = r.cmp.max_host > 0.0 ? worst / r.cmp.max_host : 0.0;
    const std::vector<double> t2 = host_nu(u0, r.ct, per, dim, *s.wale, Variant::trace_2d);
    r.trace2d = compare_nu(r.dev, t2, r.ct);
    for (const double v : t2) r.trace2d_max = std::max(r.trace2d_max, v);
    return r;
}

void write_planes(const std::string& label, const RowResult& r, const std::vector<std::uint32_t>& planes) {
    const std::uint32_t nx = r.ct.shape[0], ny = r.ct.shape[1];
    NpzArray dev, host, fluid, pl;
    dev.name = "nu_dev";
    host.name = "nu_host";
    fluid.name = "fluid";
    pl.name = "planes";
    for (NpzArray* a : {&dev, &host, &fluid}) a->shape = {planes.size(), ny, nx};
    pl.shape = {planes.size()};
    for (const std::uint32_t k : planes) {
        pl.f32.push_back(static_cast<float>(k));
        for (std::uint32_t j = 0; j < ny; ++j)
            for (std::uint32_t i = 0; i < nx; ++i) {
                const std::size_t n = r.ct.index(i, j, k);
                dev.f32.push_back(r.dev[n]);
                host.f32.push_back(static_cast<float>(r.host[n]));
                fluid.u8.push_back(r.ct.kind[n] == K::fluid ? 1 : 0);
            }
    }
    write_npz(out_dir("wale_device_vs_host") / (label + ".npz"), {dev, host, fluid, pl});
}

}

TEST_CASE("device against host twin: four boundary kinds, f32 and f16s, the z faces exchanged, and D2Q9 with the 3D trace") {
    struct Row {
        const char* label;
        const char* storage;
        bool swap_z;
    };
    for (const Row& row : {Row{"f32", "f32", false}, Row{"f16s", "f16s", false}, Row{"f32_swapped_z", "f32", true}}) {
        INFO(row.label);
        Setup s = box_of_test_2(row.storage);
        if (row.swap_z) {
            for (auto& f : s.faces) {
                if (f.first == "z-") f.second = cond("PressureOutlet");
                if (f.first == "z+") f.second = cond("EquilibriumBoundary", {0.01, 0.0, 0.0}, 1.0);
            }
        }
        const RowResult r = run_row(s, 3);
        REQUIRE(r.cmp.cells == r.ct.count(K::fluid));
        REQUIRE(r.cmp.max_host > 0.0);
        CHECK(r.ct.count(K::wall) > 0u);
        CHECK(r.ct.count(K::moving_wall) > 0u);
        CHECK(r.ct.count(K::equilibrium) > 0u);
        CHECK(r.ct.count(K::pressure) > 0u);
        CHECK_MESSAGE(r.cmp.outside == 0u, r.cmp.outside << " of " << r.cmp.cells << " fluid cells outside 1e-5 max(host) + 1e-12; largest |dev - host| " << r.cmp.max_abs_diff << ", max host " << r.cmp.max_host);
        CHECK_MESSAGE(r.sensitivity > 1e-2, "placing the wall at distance 1 changes the first layer at y- by only " << r.sensitivity << " max(host): the half-way rule is not tested");
        if (std::string(row.label) == "f32") write_planes("nu_planes_f32", r, {0, 1, 8, 15});
        if (std::string(row.label) == "f16s") write_planes("nu_planes_f16s", r, {0, 1, 8, 15});
    }
    {
        Setup s;
        s.shape = {48, 32, 1};
        s.lattice = "D2Q9";
        s.tau0 = 0.6;
        s.faces = {{"y-", cond("Wall")}, {"y+", cond("MovingWall", {0.02, 0.0, 0.0})}};
        s.rho = "1";
        s.u = kBox2dU;
        const RowResult r = run_row(s, 2);
        REQUIRE(r.cmp.cells == r.ct.count(K::fluid));
        REQUIRE(r.cmp.max_host > 0.0);
        CHECK_MESSAGE(r.cmp.outside == 0u, "D2Q9: " << r.cmp.outside << " of " << r.cmp.cells << " fluid cells outside 1e-5 max(host) + 1e-12; largest difference " << r.cmp.max_abs_diff << ", max host " << r.cmp.max_host);
        CHECK_MESSAGE(r.sensitivity > 1e-2, "D2Q9: the wall at distance 1 changes the first layer at y- by only " << r.sensitivity << " max(host)");
        INFO("2D-trace variant: max " << r.trace2d_max << " against the 3D-trace maximum " << r.cmp.max_host);
        CHECK_MESSAGE(r.trace2d.outside > 0u, "the 2D-trace variant of the host twin agrees with the device: the comparison cannot tell the two traces apart");
        write_planes("nu_planes_d2q9", r, {0});
    }
}
