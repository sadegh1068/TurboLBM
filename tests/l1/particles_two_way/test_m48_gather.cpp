#include "m48_rig.hpp"

#include <fstream>

using namespace turbolbm::test::m48;

namespace {

turbolbm::backend::Device& dev() { return device_for("m48_gather"); }

constexpr double kP6a = 4.3e-5, kP6b = 1.3e-7;

CellField periodic_box(int n) { return CellField(Domain{{n, n, n}, {true, true, true}}); }

}

TEST_CASE("(gather part): force_spread is bit-identical for 20 construction histories of the same particle set (one add, chunks, add plus E2 merge, ghosts instead of owned) and for repeated runs; control: the host scatter in two orders differs and so does the gather with the bins in descending id") {
    const CellField f = periodic_box(16);
    const std::vector<HP> ps = random_set(48101, 3000, {0, 0, 0}, {16, 16, 16}, 1.0, 5, 11);
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        std::vector<float> ref;
        bool any_ghost = false;
        for (int route = 0; route < 20; ++route) {
            INFO("history " << route);
            GRig r(dev(), f, k, 4096);
            store_history(r.set, ps, route, true);
            REQUIRE(r.set.owned_count() + r.set.ghost_count() == ps.size());
            any_ghost = any_ghost || r.set.ghost_count() > 0;
            const std::vector<float> out = r.run();
            if (route == 0) {
                ref = out;
                CHECK(max_abs_diff(out, std::vector<float>(out.size(), 0.0f)) > 0.5);
                CHECK(max_abs_diff(out, gather_ref_f32(f, k, ps)) < kP6a);
                CHECK(differing_bits(r.run(), ref) == 0);
                CHECK(differing_bits(r.run(), ref) == 0);
            } else {
                CHECK(differing_bits(out, ref) == 0);
            }
        }
        CHECK(any_ghost);
        GatherOptions rev;
        rev.bin_order_reversed = true;
        GRig r(dev(), f, k, 4096, rev);
        store_history(r.set, ps, 0, false);
        CHECK(differing_bits(r.run(), ref) > 100);
    }
}

TEST_CASE("gather against the host oracle for one particle: at a node (offset 0), at a face (offset 1/2 in x), at a corner (1/2 in x, y, z), generic, near a wall (lost share), at a non-periodic face (lost share); data and plot") {
    struct Case {
        const char* name;
        Domain dom;
        std::array<int, 3> i;
        std::array<float, 3> s;
        bool walls_z;
    };
    const Domain per{{12, 12, 12}, {true, true, true}}, walled{{12, 12, 12}, {true, true, false}}, face_x{{12, 12, 12}, {false, true, true}};
    const std::vector<Case> cases{{"centre", per, {6, 6, 6}, {0.0f, 0.0f, 0.0f}, false},         {"face", per, {6, 6, 6}, {0.5f, 0.0f, 0.0f}, false},
                                  {"corner", per, {6, 6, 6}, {0.5f, 0.5f, 0.5f}, false},         {"generic", per, {5, 7, 6}, {0.3f, 0.7f, 0.1f}, false},
                                  {"wall", walled, {6, 6, 0}, {0.3f, 0.6f, 0.8f}, true},          {"face_lower", face_x, {-1, 6, 6}, {0.7f, 0.2f, 0.4f}, false},
                                  {"face_upper", face_x, {11, 6, 6}, {0.4f, 0.2f, 0.4f}, false}};
    const std::filesystem::path dir = out_dir("m48_gather_single");
    std::ofstream csv(dir / "profile.csv");
    csv << "kernel,case,x,fx_device,fx_oracle\n";
    for (const InterpKernel k : kKernels) {
        for (const Case& c : cases) {
            INFO("kernel " << kernel_name(k) << ", case " << c.name);
            CellField f(c.dom);
            if (c.walls_z) f.set_class_where([](int, int, int z) { return z == 0 || z == 11; }, CellClass::wall);
            HP p;
            p.id = 7;
            p.i = c.i;
            p.s = c.s;
            p.F = {0.7f, -0.4f, 1.3f};
            GRig r(dev(), f, k, 64);
            r.set.add(records_of({p}));
            const std::vector<float> dev_f = r.run();
            const std::vector<double> ref = scatter_ref_d(f, k, {p});
            CHECK(max_abs_diff(dev_f, ref) < 3e-6);
            CHECK(max_abs_diff(dev_f, gather_ref_f32(f, k, {p})) < 3e-6);
            std::size_t nz_dev = 0, nz_ref = 0;
            for (std::size_t q = 0; q < ref.size(); ++q) {
                nz_dev += dev_f[q] != 0.0f ? 1u : 0u;
                nz_ref += std::fabs(ref[q]) > 1e-6 ? 1u : 0u;
            }
            CHECK(nz_dev >= nz_ref);
            const double kept = 1.0 - lost_share_d(f, k, p.i, p.s);
            const std::array<double, 3> t = field_sum(dev_f);
            for (int a = 0; a < 3; ++a) CHECK(std::fabs(t[a] - kept * static_cast<double>(p.F[a])) < 3e-6);
            if (c.walls_z || c.dom.periodic[0] == false) CHECK(kept < 0.95);
            if (c.walls_z)
                for (int y = 0; y < 12; ++y)
                    for (int x = 0; x < 12; ++x)
                        for (int z : {0, 11})
                            for (int a = 0; a < 3; ++a) CHECK(dev_f[a * f.n() + f.at(x, y, z)] == 0.0f);
            if (std::string(c.name) == "centre" || std::string(c.name) == "corner" || std::string(c.name) == "wall")
                for (int x = 0; x < 12; ++x) {
                    const std::size_t cell = f.at(x, c.i[1], c.walls_z ? 1 : c.i[2]);
                    csv << kernel_name(k) << ',' << c.name << ',' << x << ',' << dev_f[cell] << ',' << ref[cell] << '\n';
                }
        }
    }
}

TEST_CASE("1e4 random particles (tracers and inactive ones included): the gather equals the FP32 oracle in the order of 2.6 and the double scatter within the P6 (a) threshold, the total within P6 (b)") {
    const CellField f = periodic_box(16);
    const std::vector<HP> ps = random_set(48102, 10000, {0, 0, 0}, {16, 16, 16}, 1.0, 7, 13);
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        GRig r(dev(), f, k, 16384);
        r.set.add(records_of(ps));
        const std::vector<float> out = r.run();
        CHECK(max_abs_diff(out, gather_ref_f32(f, k, ps)) < kP6a);
        CHECK(max_abs_diff(out, scatter_ref_d(f, k, ps)) < kP6a);
        std::array<double, 3> d = field_sum(out);
        const std::array<double, 3> want = force_sum(ps);
        for (int a = 0; a < 3; ++a) d[a] -= want[a];
        CHECK(max_abs(d) / max_abs(force_abs_sum(ps)) < kP6b);
    }
}

TEST_CASE("(b) gather completeness: 12^3 periodic box, force-carrying particles at every index cell j - o, o in O^3, with the 60 offset combinations, binning and gather over all cells; control: three bins per axis for phi3 miss forces") {
    const CellField f = periodic_box(12);
    const std::filesystem::path dir = out_dir("m48_p6");
    std::ofstream csv(dir / "p6.csv");
    csv << "kernel,particles,norm_a,norm_b,max_abs_force,threshold_a,threshold_b\n";
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        const std::vector<HP> ps = p6_sample(k);
        REQUIRE(ps.size() == (k == InterpKernel::phi2 ? 480u : 3840u));
        GRig r(dev(), f, k, 4096);
        r.set.add(records_of(ps));
        const std::vector<float> out = r.run();
        const double a = max_abs_diff(out, scatter_ref_d(f, k, ps));
        std::array<double, 3> d = field_sum(out);
        const std::array<double, 3> want = force_sum(ps);
        for (int c = 0; c < 3; ++c) d[c] -= want[c];
        const double b = max_abs(d) / max_abs(force_abs_sum(ps));
        const double top = max_abs_diff(out, std::vector<float>(out.size(), 0.0f));
        csv << kernel_name(k) << ',' << ps.size() << ',' << a << ',' << b << ',' << top << ',' << kP6a << ',' << kP6b << '\n';
        CHECK(a < kP6a);
        CHECK(b < kP6b);
        CHECK(top > 1.0);
        if (k == InterpKernel::phi3) {
            GatherOptions three;
            three.three_bins_phi3 = true;
            GRig r3(dev(), f, k, 4096, three);
            r3.set.add(records_of(ps));
            CHECK(max_abs_diff(r3.run(), scatter_ref_d(f, k, ps)) > 0.05);
        }
    }
}

TEST_CASE("the gather writes zero in every cell that is not a fluid cell (wall, moving wall, prescribed equilibrium, pressure) and skips the nodes outside a non-periodic face; particles at i = -1 with offset >= 1/2 (clamped bin 0) contribute; tracers and inactive particles do not") {
    CellField f(Domain{{16, 16, 12}, {false, true, false}});
    std::mt19937_64 g(48104);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    f.set_class_where([&](int, int, int) { return u01(g) < 0.10; }, CellClass::wall);
    f.set_class_where([&](int, int, int) { return u01(g) < 0.03; }, CellClass::equilibrium);
    f.set_class_where([&](int, int, int) { return u01(g) < 0.03; }, CellClass::moving_wall);
    f.set_class_where([&](int, int, int) { return u01(g) < 0.02; }, CellClass::pressure);
    const std::vector<HP> ps = random_set(48105, 3000, {-0.5, 0.0, -0.5}, {15.5, 16.0, 11.5}, 1.0, 9, 17);
    std::size_t edge = 0;
    for (const HP& p : ps) edge += (p.i[0] == -1 || p.i[2] == -1) ? 1u : 0u;
    REQUIRE(edge > 50);
    for (const InterpKernel k : kKernels) {
        INFO("kernel " << kernel_name(k));
        GRig r(dev(), f, k, 4096);
        r.set.add(records_of(ps));
        const std::vector<float> out = r.run();
        CHECK(max_abs_diff(out, gather_ref_f32(f, k, ps)) < kP6a);
        CHECK(max_abs_diff(out, scatter_ref_d(f, k, ps)) < kP6a);
        std::size_t nonfluid_nonzero = 0, fluid_nonzero = 0;
        for (int z = 0; z < 12; ++z)
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x)
                    for (int a = 0; a < 3; ++a) {
                        const float v = out[a * f.n() + f.at(x, y, z)];
                        if (f.cls_at(x, y, z) != CellClass::fluid) nonfluid_nonzero += v != 0.0f ? 1u : 0u;
                        else fluid_nonzero += v != 0.0f ? 1u : 0u;
                    }
        CHECK(nonfluid_nonzero == 0);
        CHECK(fluid_nonzero > 3000);
    }
}

TEST_CASE("crowded bin: 2000 particles in one index cell (the per-bin sort by id of the binning service) give the right sum, bit-identical for three construction histories; no bound, warning or refusal is set for a crowded bin (gap, reported)") {
    const CellField f = periodic_box(16);
    const std::vector<HP> ps = random_set(48106, 2000, {8, 8, 8}, {9, 9, 9}, 1.0, 0, 0);
    for (const HP& p : ps) REQUIRE((p.i == std::array<int, 3>{8, 8, 8}));
    for (const InterpKernel k : {InterpKernel::phi2, InterpKernel::phi4}) {
        INFO("kernel " << kernel_name(k));
        std::vector<float> ref;
        for (const int route : {0, 1, 2}) {
            GRig r(dev(), f, k, 4096);
            store_history(r.set, ps, route, true);
            const std::vector<float> out = r.run();
            if (route == 0) {
                ref = out;
                CHECK(max_abs_diff(out, gather_ref_f32(f, k, ps)) < 1e-4);
                CHECK(max_abs_diff(out, scatter_ref_d(f, k, ps)) < 1e-3);
                CHECK(max_abs_diff(out, std::vector<float>(out.size(), 0.0f)) > 1.0);
            } else {
                CHECK(differing_bits(out, ref) == 0);
            }
        }
    }
}

TEST_CASE("HOST-WORK RULE: 50 binnings and gathers over 3000 particles move no byte and issue no transfer or map between host and device; control: reading force_spread afterwards does transfer") {
    const CellField f = periodic_box(16);
    const std::vector<HP> ps = random_set(48107, 3000, {0, 0, 0}, {16, 16, 16}, 1.0, 5, 11);
    GRig r(dev(), f, InterpKernel::phi4, 4096);
    r.set.add(records_of(ps));
    for (int i = 0; i < 3; ++i) r.gather.step();
    const turbolbm::backend::TransferStats s0 = dev().transfer_stats();
    for (int i = 0; i < 50; ++i) r.gather.step();
    const turbolbm::backend::TransferStats s1 = dev().transfer_stats();
    CHECK(s1.to_host_bytes == s0.to_host_bytes);
    CHECK(s1.to_host_calls == s0.to_host_calls);
    CHECK(s1.to_device_bytes == s0.to_device_bytes);
    CHECK(s1.to_device_calls == s0.to_device_calls);
    CHECK(s1.maps == s0.maps);
    CHECK(s1.map_bytes == s0.map_bytes);
    const std::vector<float> out = r.gather.read_force_spread();
    const turbolbm::backend::TransferStats s2 = dev().transfer_stats();
    CHECK(s2.to_host_calls > s1.to_host_calls);
    CHECK(out.size() == 3 * f.n());
}
