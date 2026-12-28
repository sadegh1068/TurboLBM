#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "particles_blocks/m49_rig.hpp"

using namespace turbolbm::test::m49;

namespace {

constexpr double kU = 1.0 / 16777216.0;

double gamma_k(double k) { return k * kU / (1.0 - k * kU); }

Case fs_case(int kernel) {
    Case c;
    c.box = {16, 16, 16};
    c.periodic = {true, true, false};
    c.kernel = kernel;
    c.capacity = 2048;
    c.body_force = {0.0, 0.0, 0.0};
    return c;
}

std::unique_ptr<sm::BlockGroup> make_fs_group(const Case& c, const Cuts& cuts, double spreading, sm::ExchangePath path = sm::ExchangePath::merged, bool plain_add = false) {
    sm::BlockGroupConfig bc;
    bc.exchange_path = path;
    bc.model = model_of(c);
    if (plain_add) bc.model.test_faults.push_back("spread_plain_add");
    bc.model.params["spreading"] = md::ParamValue{{spreading}, false};
    bc.partition.global = c.box;
    bc.partition.cuts = cuts;
    bc.partition.periodic = c.periodic;
    bc.partition.halo = 1;
    bc.driver.allow_lagrangian = true;
    std::vector<be::Device*> devs{&be::test_device()};
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), registry(), bc);
}

std::vector<HP> fs_particles() {
    std::vector<HP> v = random_particles(4501, 400, {0.0, 0.0, 4.0}, {16.0, 16.0, 12.0}, 1e-3);
    std::vector<HP> cl = random_particles(4502, 64, {7.0, 7.0, 7.0}, {8.0, 8.0, 8.0}, 1e-3);
    for (HP& p : cl) {
        p.id += 400;
        v.push_back(p);
    }
    return v;
}

struct FsRun {
    std::vector<float> fs;
    ParticleImage image;
};

FsRun one_step(const Case& c, const Cuts& cuts, double spreading, const std::vector<HP>& ps, bool second_step_zero = false, sm::ExchangePath path = sm::ExchangePath::merged, bool plain_add = false) {
    std::unique_ptr<sm::BlockGroup> g = make_fs_group(c, cuts, spreading, path, plain_add);
    write_state(*g, c);
    g->setup();
    seed_particles(*g, c, ps);
    g->run(1, kStepClass);
    if (second_step_zero) {
        for (std::size_t b = 0; b < g->size(); ++b) {
            lag::ParticleSet& set = g->driver(b).particle_set();
            std::vector<std::uint64_t> ids;
            for (const ParticleRecord& r : set.read_owned()) ids.push_back(r.id);
            const std::vector<std::array<float, 3>> zero(ids.size(), std::array<float, 3>{0.0f, 0.0f, 0.0f});
            if (!ids.empty()) set.set_force(ids, zero);
        }
        g->run(1, kStepClass);
    }
    FsRun r;
    r.fs = turbolbm_m09b::floats_of(g->read_field("force_spread"));
    r.image = image_of(*g);
    return r;
}

struct Budget {
    std::vector<int> m;
    std::vector<double> S;
};

Budget budget(const Case& c, const ParticleImage& img) {
    Domain d;
    d.L = {static_cast<int>(c.box[0]), static_cast<int>(c.box[1]), static_cast<int>(c.box[2])};
    d.periodic = c.periodic;
    CellField f(d);
    for (std::uint32_t z = 0; z < c.box[2]; ++z)
        for (std::uint32_t y = 0; y < c.box[1]; ++y)
            for (std::uint32_t x = 0; x < c.box[0]; ++x)
                if (z == 0 || z + 1 == c.box[2]) f.cls[f.at(x, y, z)] = CellClass::wall;
    const InterpKernel k = static_cast<InterpKernel>(c.kernel);
    Budget b;
    b.m.assign(f.n(), 0);
    b.S.assign(3 * f.n(), 0.0);
    for (const ParticleRecord& r : img.owned) {
        const HP p = make_hp(r);
        if (!p.active || !p.force_carrying) continue;
        for (const Scatter& sc : scatter_nodes(f, k, p.i, p.s)) {
            if (sc.w == 0.0) continue;
            const std::size_t n = f.at(sc.cell[0], sc.cell[1], sc.cell[2]);
            ++b.m[n];
            for (int a = 0; a < 3; ++a) b.S[a * f.n() + n] += sc.w * std::fabs(static_cast<double>(p.F[a]));
        }
    }
    return b;
}

void write_compare(const std::string& kname, const std::vector<std::string>& rows) {
    try {
        const std::filesystem::path dir = std::filesystem::path("test-output") / "fs_fast";
        std::filesystem::create_directories(dir);
        const std::filesystem::path file = dir / "compare.csv";
        const bool fresh = !std::filesystem::exists(file) || kname == "phi2";
        std::ofstream out(file, fresh ? std::ios::trunc : std::ios::app);
        if (fresh) out << "kernel,blocks,cell,component,m,det,fast,abs_diff,bound\n";
        for (const std::string& r : rows) out << r << '\n';
    } catch (...) {
    }
}

}

TEST_CASE("one spread of the same particle state: fast on 1, 2 and 4 blocks against deterministic on 1 block within the FP32 summation bound 2 gamma_(m-1) S per cell; total force equals the sum of the particle forces") {
    init_cache("fs_fast_l2");
    const std::vector<HP> ps = fs_particles();
    for (const int kernel : {0, 1, 2, 3}) {
        const Case c = fs_case(kernel);
        const std::string kname = kernel_name(static_cast<InterpKernel>(kernel));
        INFO("kernel " << kname);
        const FsRun det = one_step(c, {}, 0.0, ps);
        const Budget bud = budget(c, det.image);
        const std::size_t N = c.cells();
        std::vector<std::string> rows;
        struct Part {
            const char* name;
            Cuts cuts;
        };
        const std::vector<Part> parts = {{"1", {}}, {"2", {{{8}, {}, {}}}}, {"4", {{{8}, {7}, {}}}}};
        for (const Part& pt : parts) {
            INFO("blocks " << pt.name);
            const FsRun fast = one_step(c, pt.cuts, 1.0, ps);
            REQUIRE(fast.fs.size() == det.fs.size());
            CHECK(differing_records(fast.image.owned, det.image.owned) == 0);
            std::size_t over = 0, contributing = 0, differing = 0;
            double worst_ratio = 0.0;
            for (std::size_t a = 0; a < 3; ++a)
                for (std::size_t n = 0; n < N; ++n) {
                    const double dv = det.fs[a * N + n], fv = fast.fs[a * N + n];
                    const int m = bud.m[n];
                    if (m == 0) {
                        if (dv != 0.0 || fv != 0.0) ++over;
                        continue;
                    }
                    ++contributing;
                    const double bound = 2.0 * gamma_k(static_cast<double>(m - 1)) * bud.S[a * N + n] * 1.01 + 1e-30;
                    const double diff = std::fabs(fv - dv);
                    if (diff != 0.0) ++differing;
                    if (diff > bound) ++over;
                    worst_ratio = std::max(worst_ratio, diff / bound);
                    if (a == 2 && (m > 1 || n % 7 == 0)) {
                        std::ostringstream o;
                        o << std::setprecision(9) << kname << ',' << pt.name << ',' << n << ',' << a << ',' << m << ',' << dv << ',' << fv << ',' << diff << ',' << bound;
                        rows.push_back(o.str());
                    }
                }
            INFO("cells with contributions " << contributing << ", differing " << differing << ", worst diff / bound " << worst_ratio);
            CHECK(contributing > 0);
            CHECK(over == 0);
            const std::array<double, 3> fsum = field_sum(fast.fs);
            std::array<double, 3> psum{0.0, 0.0, 0.0}, pabs{0.0, 0.0, 0.0};
            for (const ParticleRecord& r : det.image.owned) {
                const HP p = make_hp(r);
                for (int a = 0; a < 3; ++a) {
                    psum[a] += p.F[a];
                    pabs[a] += std::fabs(static_cast<double>(p.F[a]));
                }
            }
            const int mmax = *std::max_element(bud.m.begin(), bud.m.end());
            for (int a = 0; a < 3; ++a) {
                INFO("component " << a << " spread " << fsum[a] << " particles " << psum[a]);
                CHECK(std::fabs(fsum[a] - psum[a]) <= (16.0 + mmax) * kU * pabs[a]);
            }
        }
        write_compare(kname, rows);
    }
}

TEST_CASE("a step with all particle forces zero after a step with forces leaves force_spread exactly zero on 1, 2 and 4 blocks (fused-pass zeroing of owned cells, zeroing of the halo copies after E3)") {
    init_cache("fs_fast_l2");
    const std::vector<HP> ps = fs_particles();
    for (const int kernel : {0, 1}) {
        const Case c = fs_case(kernel);
        INFO("kernel " << kernel);
        for (const Cuts& cuts : {Cuts{}, Cuts{{{8}, {}, {}}}, Cuts{{{8}, {7}, {}}}}) {
            const FsRun once = one_step(c, cuts, 1.0, ps);
            std::size_t nonzero_once = 0;
            for (const float v : once.fs) nonzero_once += v != 0.0f ? 1 : 0;
            CHECK(nonzero_once > 0);
            const FsRun twice = one_step(c, cuts, 1.0, ps, true);
            std::size_t nonzero = 0;
            for (const float v : twice.fs) nonzero += v != 0.0f ? 1 : 0;
            INFO("blocks " << (cuts[0].size() + 1) * (cuts[1].size() + 1));
            CHECK(nonzero == 0);
            if (cuts[0].empty()) continue;
            std::size_t nonzero_pm = 0;
            for (const float v : one_step(c, cuts, 1.0, ps, true, sm::ExchangePath::per_message).fs) nonzero_pm += v != 0.0f ? 1 : 0;
            CHECK(nonzero_pm == 0);
        }
    }
}

TEST_CASE("a host write of force_spread is refused in fast mode; a restore whose image has non-zero ghost cells puts zero in the halo copies: a following step with zero particle forces leaves force_spread exactly zero on 2 blocks") {
    init_cache("fs_fast_l2");
    const std::vector<HP> ps = fs_particles();
    const Case c = fs_case(1);
    const Cuts cuts{{{8}, {}, {}}};
    const auto zero_forces = [](sm::BlockGroup& g) {
        for (std::size_t b = 0; b < g.size(); ++b) {
            lag::ParticleSet& set = g.driver(b).particle_set();
            std::vector<std::uint64_t> ids;
            for (const ParticleRecord& r : set.read_owned()) ids.push_back(r.id);
            const std::vector<std::array<float, 3>> zero(ids.size(), std::array<float, 3>{0.0f, 0.0f, 0.0f});
            if (!ids.empty()) set.set_force(ids, zero);
        }
    };
    const auto nonzero_of = [](sm::BlockGroup& g) {
        std::size_t k = 0;
        for (const float v : turbolbm_m09b::floats_of(g.read_field("force_spread"))) k += v != 0.0f ? 1 : 0;
        return k;
    };
    {
        std::unique_ptr<sm::BlockGroup> g = make_fs_group(c, cuts, 1.0);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        std::string text;
        try {
            g->write_field("force_spread", turbolbm_m09b::bytes_of(std::vector<float>(3 * c.cells(), 1e-6f)));
        } catch (const turbolbm::Error& e) {
            text = e.what();
        }
        INFO(text);
        CHECK(text.find("EXT-28") != std::string::npos);
        CHECK_NOTHROW(g->run(1, kStepClass));
    }
    {
        std::unique_ptr<sm::BlockGroup> g = make_fs_group(c, cuts, 1.0);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        g->run(1, kStepClass);
        std::vector<sm::RawState> states = g->raw_states();
        for (std::size_t b = 0; b < states.size(); ++b)
            for (auto& [name, bytes] : states[b].fields) {
                if (name != "force_spread") continue;
                const dm::Block& blk = g->partition().blocks()[b];
                const std::array<std::uint32_t, 3> pad = blk.pad(), pd = blk.padded();
                float* f = reinterpret_cast<float*>(bytes.data());
                for (std::uint64_t a = 0; a < 3; ++a)
                    for (std::uint32_t z = 0; z < pd[2]; ++z)
                        for (std::uint32_t y = 0; y < pd[1]; ++y)
                            for (std::uint32_t x = 0; x < pd[0]; ++x)
                                if (x < pad[0] || x >= pad[0] + blk.owned[0]) f[a * blk.cells_padded() + x + pd[0] * (y + static_cast<std::uint64_t>(pd[1]) * z)] = 1e-6f;
            }
        g->restore(states);
        zero_forces(*g);
        g->run(1, kStepClass);
        CHECK(nonzero_of(*g) == 0);
    }
}

TEST_CASE("coupled run of 20 steps with a mean flow across the cuts: fast on 1, 2 and 4 blocks against deterministic on 1 block; particles migrate (E2 without ghost copies) and fields and positions agree within the stated bounds") {
    init_cache("fs_fast_l2");
    Case c = fs_case(1);
    c.u_mean = {0.05f, 0.03f, 0.0f};
    std::vector<HP> ps = random_particles(4503, 200, {5.0, 5.0, 4.0}, {8.0, 8.0, 12.0}, 1e-3);
    const auto run20 = [&](const Cuts& cuts, double spreading, std::size_t* ghosts) {
        std::unique_ptr<sm::BlockGroup> g = make_fs_group(c, cuts, spreading);
        write_state(*g, c);
        g->setup();
        seed_particles(*g, c, ps);
        *ghosts = 0;
        for (int k = 0; k < 20; ++k) {
            g->run(1, kStepClass);
            for (std::size_t b = 0; b < g->size(); ++b) *ghosts += g->driver(b).particle_set().ghost_count();
        }
        return snapshot(*g);
    };
    std::size_t det_ghosts = 0;
    const Snapshot det = run20({}, 0.0, &det_ghosts);
    std::size_t crossed = 0;
    for (const ParticleRecord& r : det.image.owned) crossed += r.index[0] >= 8 ? 1 : 0;
    CHECK(crossed > 0);
    for (const Cuts& cuts : {Cuts{}, Cuts{{{8}, {}, {}}}, Cuts{{{8}, {7}, {}}}}) {
        INFO("blocks " << (cuts[0].size() + 1) * (cuts[1].size() + 1));
        std::size_t ghosts = 0;
        const Snapshot fast = run20(cuts, 1.0, &ghosts);
        CHECK(ghosts == 0);
        REQUIRE(fast.image.owned.size() == det.image.owned.size());
        double du = 0.0, dx = 0.0;
        for (std::size_t n = 0; n < det.u.size(); ++n) du = std::max(du, std::fabs(static_cast<double>(fast.u[n]) - det.u[n]));
        for (std::size_t q = 0; q < det.image.owned.size(); ++q) {
            const ParticleRecord& a = det.image.owned[q];
            const ParticleRecord& b = fast.image.owned[q];
            REQUIRE(a.id == b.id);
            for (int k = 0; k < 3; ++k) dx = std::max(dx, std::fabs((static_cast<double>(a.index[k]) + a.offset[k]) - (static_cast<double>(b.index[k]) + b.offset[k])));
        }
        double umax = 0.0;
        for (const float v : det.u) umax = std::max(umax, std::fabs(static_cast<double>(v)));
        INFO("max |du| " << du << ", max |dx| " << dx << ", max |u| " << umax);
        CHECK(du <= 64.0 * kU * umax);
        CHECK(dx <= 64.0 * kU);
    }
}

TEST_CASE("negative control: a non-atomic add in the scatter loses updates (cells above the bound, total force short); the atomic scatter of the same contended case stays within the bound") {
    init_cache("fs_fast_l2");
    const Case c = fs_case(0);
    std::vector<HP> ps = random_particles(4504, 256, {7.0, 7.0, 7.0}, {8.0, 8.0, 8.0}, 1.0);
    for (HP& p : ps) p.F = {1e-3f, 1e-3f, 1e-3f};
    const FsRun det = one_step(c, {}, 0.0, ps);
    const Budget bud = budget(c, det.image);
    const std::size_t N = c.cells();
    const auto over_bound = [&](const std::vector<float>& fs, double& deficit) {
        std::size_t over = 0;
        deficit = 0.0;
        for (std::size_t a = 0; a < 3; ++a)
            for (std::size_t n = 0; n < N; ++n) {
                if (bud.m[n] == 0) continue;
                const double bound = 2.0 * gamma_k(static_cast<double>(bud.m[n] - 1)) * bud.S[a * N + n] * 1.01 + 1e-30;
                if (std::fabs(static_cast<double>(fs[a * N + n]) - det.fs[a * N + n]) > bound) ++over;
                deficit += static_cast<double>(det.fs[a * N + n]) - fs[a * N + n];
            }
        return over;
    };
    double d_atomic = 0.0, d_plain = 0.0;
    const std::size_t over_atomic = over_bound(one_step(c, {}, 1.0, ps).fs, d_atomic);
    const std::size_t over_plain = over_bound(one_step(c, {}, 1.0, ps, false, sm::ExchangePath::merged, true).fs, d_plain);
    const double total = 3.0 * 256 * 1e-3;
    MESSAGE("device " << be::test_device().info().name << ": atomic scatter: " << over_atomic << " cell components above the bound; plain add: " << over_plain << " above the bound, lost force " << d_plain << " of " << total
                      << " (" << (d_plain / 1e-3) << " particle forces lost)");
    CHECK(over_atomic == 0);
    CHECK(over_plain > 0);
    CHECK(d_plain > 1e-3);
}
