#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../../common/test_devices.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/pf_checks.hpp"
#include "turbolbm/turbolbm.hpp"
#include "pf_ref.hpp"
#include "sim/api/impl.hpp"
#include "sim/case/case.hpp"

namespace {

using turbolbm::Lattice;
using turbolbm_pf::Cell;
using turbolbm_pf::Params;

const Lattice& d2q9() { return turbolbm::lattice("d2q9"); }
const Lattice& d3q19() { return turbolbm::lattice("d3q19"); }
double cc(const Lattice& L, int k, int a) { return static_cast<double>(L.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]); }

void match_phi(Cell<double>& c) {
    double s = 0.0;
    for (std::size_t k = 1; k < c.h.size(); ++k) s += c.h[k];
    c.h[0] = c.phi - s;
}

Cell<double> random_cell(const Lattice& L, std::mt19937_64& g) {
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    Cell<double> c;
    c.phi = 0.5 + 0.3 * U(g);
    const double gx = 0.1 * U(g), gy = 0.1 * U(g), gz = L.dim == 3 ? 0.1 * U(g) : 0.0;
    c.phi_nb.resize(static_cast<std::size_t>(L.q));
    for (int k = 0; k < L.q; ++k) c.phi_nb[static_cast<std::size_t>(k)] = c.phi + gx * cc(L, k, 0) + gy * cc(L, k, 1) + gz * cc(L, k, 2) + 0.01 * U(g) * (k > 0);
    c.h.resize(static_cast<std::size_t>(L.q));
    c.g.resize(static_cast<std::size_t>(L.q));
    for (int k = 0; k < L.q; ++k) {
        const double w = L.w[static_cast<std::size_t>(k)];
        c.h[static_cast<std::size_t>(k)] = c.phi * w * (1.0 + 0.05 * U(g));
        c.g[static_cast<std::size_t>(k)] = w * 0.02 * U(g);
    }
    match_phi(c);
    return c;
}

Params random_params(std::mt19937_64& g, int dim) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    Params P;
    P.rho_light = 0.05 + 0.5 * U(g);
    P.rho_heavy = 1.0;
    P.nu_light = 0.01 + 0.2 * U(g);
    P.nu_heavy = 0.01 + 0.2 * U(g);
    P.sigma = 1e-3 * (0.5 + U(g));
    P.xi = 3.0 + 2.0 * U(g);
    P.mobility = 0.02 + 0.1 * U(g);
    P.gravity = {1e-5 * (U(g) - 0.5), 1e-5 * (U(g) - 0.5), dim == 3 ? 1e-5 * (U(g) - 0.5) : 0.0};
    return P;
}

std::array<std::array<double, 9>, 9> lallemand_luo() {
    std::array<std::array<double, 9>, 9> M{};
    const Lattice& L = d2q9();
    for (int k = 0; k < 9; ++k) {
        const double x = cc(L, k, 0), y = cc(L, k, 1), c2 = x * x + y * y;
        const double row[9] = {1.0, -4.0 + 3.0 * c2, 4.0 - 10.5 * c2 + 4.5 * c2 * c2, x, (-5.0 + 3.0 * c2) * x, y, (-5.0 + 3.0 * c2) * y, x * x - y * y, x * y};
        for (int r = 0; r < 9; ++r) M[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] = row[r];
    }
    return M;
}

std::vector<double> mrt_apply(const std::array<std::array<double, 9>, 9>& M, const std::array<double, 9>& S, const std::vector<double>& d) {
    std::vector<double> out(9, 0.0);
    for (int r = 0; r < 9; ++r) {
        double m = 0.0, n2 = 0.0;
        for (int k = 0; k < 9; ++k) {
            m += M[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] * d[static_cast<std::size_t>(k)];
            n2 += M[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] * M[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)];
        }
        for (int k = 0; k < 9; ++k) out[static_cast<std::size_t>(k)] += M[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)] * S[static_cast<std::size_t>(r)] * m / n2;
    }
    return out;
}

double moment0(const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) s += x;
    return s;
}
double moment1(const Lattice& L, const std::vector<double>& v, int a) {
    double s = 0.0;
    for (int k = 0; k < L.q; ++k) s += cc(L, k, a) * v[static_cast<std::size_t>(k)];
    return s;
}

}

TEST_CASE("the [Ge15] form h - omega (h - phi Gamma - B w c.n) equals the update of the twin (the [Fa17] form)") {
    std::mt19937_64 g(171);
    double worst = 0.0;
    for (const Lattice* L : {&d2q9(), &d3q19()})
        for (int i = 0; i < 20; ++i) {
            const Params P = random_params(g, L->dim);
            const Cell<double> c = random_cell(*L, g);
            const auto r = turbolbm_pf::update(*L, P, c);
            const double gn = std::sqrt(r.grad[0] * r.grad[0] + r.grad[1] * r.grad[1] + r.grad[2] * r.grad[2]);
            const double W = P.xi, M = P.mobility, cs2 = 1.0 / 3.0, phi_ge = r.phi - 0.5;
            const double omega = 1.0 / (M / cs2 + 0.5);
            const double B = M / cs2 * (1.0 - 4.0 * phi_ge * phi_ge) / W;
            for (int k = 0; k < L->q; ++k) {
                const double cn = (cc(*L, k, 0) * r.grad[0] + cc(*L, k, 1) * r.grad[1] + cc(*L, k, 2) * r.grad[2]) / gn;
                const double heq = r.h_eq[static_cast<std::size_t>(k)] + B * L->w[static_cast<std::size_t>(k)] * cn;
                const double ge = c.h[static_cast<std::size_t>(k)] - omega * (c.h[static_cast<std::size_t>(k)] - heq);
                worst = std::max(worst, std::fabs(ge - r.h[static_cast<std::size_t>(k)]));
            }
        }
    MESSAGE("largest difference " << worst);
    CHECK(worst < 1e-15);
}

TEST_CASE("on D2Q9 the twin's g update equals the [Fa17] MRT update with the Lallemand-Luo basis; on D2Q9 and D3Q19 sum g* = p* and rho (sum c g* - j) = F (the factor 1/2)") {
    std::mt19937_64 g(175);
    const auto M = lallemand_luo();
    double worst_mrt = 0.0, worst_p = 0.0, worst_mom = 0.0;
    for (int i = 0; i < 20; ++i) {
        const Params P = random_params(g, 2);
        const Cell<double> c = random_cell(d2q9(), g);
        const auto r = turbolbm_pf::update(d2q9(), P, c);
        const double s = r.omega;
        const std::array<double, 9> S = {1, 1, 1, 1, 1, 1, 1, s, s};
        std::vector<double> d(9), Fi(9);
        for (int k = 0; k < 9; ++k) {
            const double cF = cc(d2q9(), k, 0) * r.F[0] + cc(d2q9(), k, 1) * r.F[1];
            Fi[static_cast<std::size_t>(k)] = d2q9().w[static_cast<std::size_t>(k)] * cF / (r.rho / 3.0);
            d[static_cast<std::size_t>(k)] = c.g[static_cast<std::size_t>(k)] - (r.g_eq[static_cast<std::size_t>(k)] - 0.5 * Fi[static_cast<std::size_t>(k)]);
        }
        const std::vector<double> om = mrt_apply(M, S, d);
        for (int k = 0; k < 9; ++k) {
            const double fa = c.g[static_cast<std::size_t>(k)] - om[static_cast<std::size_t>(k)] + Fi[static_cast<std::size_t>(k)];
            worst_mrt = std::max(worst_mrt, std::fabs(fa - r.g[static_cast<std::size_t>(k)]));
        }
    }
    for (const Lattice* L : {&d2q9(), &d3q19()})
        for (int i = 0; i < 20; ++i) {
            const Params P = random_params(g, L->dim);
            const Cell<double> c = random_cell(*L, g);
            const auto r = turbolbm_pf::update(*L, P, c);
            worst_p = std::max(worst_p, std::fabs(moment0(r.g) - r.p));
            for (int a = 0; a < L->dim; ++a) worst_mom = std::max(worst_mom, std::fabs(r.rho * (moment1(*L, r.g, a) - r.j[static_cast<std::size_t>(a)]) - r.F[static_cast<std::size_t>(a)]));
        }
    MESSAGE("MRT " << worst_mrt << ", sum g* - p* " << worst_p << ", rho (sum c g* - j) - F " << worst_mom);
    CHECK(worst_mrt < 1e-15);
    CHECK(worst_p < 1e-15);
    CHECK(worst_mom < 1e-17);
}

TEST_CASE("the sources have zero sum; eqs. (34), (35) are exact on quadratic fields; the second moment of g_eq is p* cs^2 I + u u (D2Q9, D3Q19)") {
    std::mt19937_64 g(178);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    double src = 0.0, grad = 0.0, lap = 0.0, sec = 0.0;
    for (const Lattice* L : {&d2q9(), &d3q19()})
        for (int i = 0; i < 20; ++i) {
            const Params P = random_params(g, L->dim);
            Cell<double> c = random_cell(*L, g);
            const double p0 = 0.5 + 0.2 * U(g);
            double a[3] = {0.05 * U(g), 0.05 * U(g), L->dim == 3 ? 0.05 * U(g) : 0.0}, B[3][3];
            for (int x = 0; x < 3; ++x)
                for (int y = x; y < 3; ++y) B[x][y] = B[y][x] = (x < L->dim && y < L->dim) ? 0.02 * U(g) : 0.0;
            c.phi = p0;
            match_phi(c);
            for (int k = 0; k < L->q; ++k) {
                double v = p0;
                for (int x = 0; x < 3; ++x) {
                    v += a[x] * cc(*L, k, x);
                    for (int y = 0; y < 3; ++y) v += 0.5 * cc(*L, k, x) * B[x][y] * cc(*L, k, y);
                }
                c.phi_nb[static_cast<std::size_t>(k)] = v;
            }
            const auto r = turbolbm_pf::update(*L, P, c);
            for (int x = 0; x < 3; ++x) grad = std::max(grad, std::fabs(r.grad[static_cast<std::size_t>(x)] - a[x]));
            lap = std::max(lap, std::fabs(r.lap - (B[0][0] + B[1][1] + B[2][2])));
            const double expect = moment0(c.h) - r.omega_phi * (moment0(c.h) - moment0(r.h_eq));
            src = std::max(src, std::fabs(moment0(r.h) - expect));
            for (int x = 0; x < L->dim; ++x)
                for (int y = 0; y < L->dim; ++y) {
                    double m = 0.0;
                    for (int k = 0; k < L->q; ++k) m += cc(*L, k, x) * cc(*L, k, y) * r.g_eq[static_cast<std::size_t>(k)];
                    sec = std::max(sec, std::fabs(m - ((x == y ? r.p / 3.0 : 0.0) + r.u[static_cast<std::size_t>(x)] * r.u[static_cast<std::size_t>(y)])));
                }
        }
    MESSAGE("source sum " << src << ", gradient " << grad << ", Laplacian " << lap << ", second moment of g_eq " << sec);
    CHECK(src < 1e-15);
    CHECK(grad < 1e-15);
    CHECK(lap < 1e-15);
    CHECK(sec < 1e-17);
}

TEST_CASE("(b) on the twin in float: the rest state maps to exact zeros; a uniform heavy cell (h = w, g = 0) is unchanged bit for bit") {
    for (const Lattice* L : {&d2q9(), &d3q19()}) {
        Params P;
        P.rho_light = 0.1;
        P.sigma = 1e-3;
        Cell<float> rest;
        rest.h.assign(static_cast<std::size_t>(L->q), 0.0f);
        rest.g.assign(static_cast<std::size_t>(L->q), 0.0f);
        rest.phi_nb.assign(static_cast<std::size_t>(L->q), 0.0f);
        const auto r = turbolbm_pf::update(*L, P, rest);
        for (int k = 0; k < L->q; ++k) {
            CHECK(std::bit_cast<std::uint32_t>(r.h[static_cast<std::size_t>(k)]) == 0u);
            CHECK(std::bit_cast<std::uint32_t>(r.g[static_cast<std::size_t>(k)]) == 0u);
        }
        Cell<float> heavy = rest;
        heavy.phi = 1.0f;
        heavy.phi_nb.assign(static_cast<std::size_t>(L->q), 1.0f);
        float r0 = 1.0f;
        for (int k = 1; k < L->q; ++k) {
            heavy.h[static_cast<std::size_t>(k)] = static_cast<float>(L->w[static_cast<std::size_t>(k)]);
            r0 = r0 - heavy.h[static_cast<std::size_t>(k)];
        }
        heavy.h[0] = r0;
        const auto s = turbolbm_pf::update(*L, P, heavy);
        for (int k = 0; k < L->q; ++k) {
            CHECK(s.h[static_cast<std::size_t>(k)] == heavy.h[static_cast<std::size_t>(k)]);
            CHECK(s.g[static_cast<std::size_t>(k)] == 0.0f);
        }
    }
}

namespace {

namespace md = turbolbm::model;
namespace ol = turbolbm;

md::ModelConfig pf_config(const char* lat = "d2q9") {
    md::ModelConfig c;
    c.modules = {std::string("phasefield.") + lat, "streaming.inplace", "boundary.wall", "output.fields"};
    c.wall = md::WallMode::one_step;
    return c;
}

std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

ol::Options pf_options(const char* lattice = "D2Q9") {
    ol::Options o;
    o.shape = {16, 16, std::string(lattice) == "D2Q9" ? 1u : 8u};
    o.lattice = lattice;
    o.devices = turbolbm_test::test_devices();
    ol::PhaseField p;
    p.rho_light = 0.1;
    p.sigma = 1e-3;
    o.phase_field = p;
    return o;
}

md::ModelConfig config_of(const ol::Options& o) {
    ol::Simulation sim(o);
    return ol::SimulationTestAccess::impl(sim).build_config();
}

}

TEST_CASE("model level: other modules, f16 storage, the implicit wall mode and parameters outside their ranges are refused naming its requirement code; the plain model is accepted") {
    CHECK(refusal([] { md::check_pf_model(pf_config()); }).empty());
    CHECK(refusal([] { md::check_pf_model(pf_config("d3q19")); }).empty());
    for (const char* m : {"collision.srt", "lattice.d2q9", "thermal.d2q5", "free_surface", "particles", "body.moving", "boundary.moving_wall", "boundary.equilibrium", "boundary.pressure", "boundary.open",
                          "force.uniform", "subgrid.smagorinsky", "subgrid.wale", "phasefield.d3q19"}) {
        md::ModelConfig c = pf_config();
        c.modules.push_back(m);
        const std::string e = refusal([&] { md::check_pf_model(c); });
        CHECK_MESSAGE(e.find("PF-13") != std::string::npos, m << ": " << e);
    }
    for (const char* set : {"h", "f"}) {
        md::ModelConfig c = pf_config();
        c.storage[set] = md::Elem::f16s;
        CHECK(refusal([&] { md::check_pf_model(c); }).find("PF-13") != std::string::npos);
    }
    {
        md::ModelConfig c = pf_config();
        c.wall = md::WallMode::implicit;
        CHECK(refusal([&] { md::check_pf_model(c); }).find("PF-13") != std::string::npos);
    }
    const std::vector<std::pair<const char*, double>> bad = {{"rho_light", 0.0}, {"rho_light", -1.0}, {"rho_heavy", 0.5}, {"nu_light", 0.0}, {"nu_heavy", -0.1}, {"sigma", -1e-3}, {"xi", 0.0}, {"mobility", 0.0}};
    for (const auto& [name, value] : bad) {
        md::ModelConfig c = pf_config();
        c.params["rho_light"] = md::ParamValue{{std::string(name) == "rho_light" ? value : 0.8}, false};
        if (std::string(name) != "rho_light") c.params[name] = md::ParamValue{{value}, false};
        const std::string e = refusal([&] { md::check_pf_model(c); });
        CHECK_MESSAGE(e.find("PF-13") != std::string::npos, name << " = " << value << ": " << e);
    }
    md::ModelConfig c = pf_config();
    c.params["gravity"] = md::ParamValue{{0.0, 1e-6, 1e-6}, false};
    CHECK(refusal([&] { md::check_pf_model(c); }).find("PF-13") != std::string::npos);
}

TEST_CASE("C++ front end: Options::phase_field selects phasefield.<lattice> with the streaming module, boundary.wall and output.fields and passes every key as a parameter; refusals name its requirement code") {
    {
        ol::Options o = pf_options();
        o.phase_field->rho_heavy = 2.0;
        o.phase_field->nu_light = 0.03;
        o.phase_field->nu_heavy = 0.04;
        o.phase_field->xi = 5.0;
        o.phase_field->mobility = 0.05;
        o.phase_field->gravity = {1e-6, -2e-6, 0.0};
        const md::ModelConfig c = config_of(o);
        CHECK(c.modules.front() == "phasefield.d2q9");
        CHECK(std::find(c.modules.begin(), c.modules.end(), "boundary.wall") != c.modules.end());
        CHECK(std::none_of(c.modules.begin(), c.modules.end(), [](const std::string& m) { return m.rfind("collision.", 0) == 0 || m.rfind("lattice.", 0) == 0; }));
        const auto v = [&](const char* n) { return c.params.at(n).v; };
        CHECK(v("rho_light") == std::vector<double>{0.1});
        CHECK(v("rho_heavy") == std::vector<double>{2.0});
        CHECK(v("nu_light") == std::vector<double>{0.03});
        CHECK(v("nu_heavy") == std::vector<double>{0.04});
        CHECK(v("sigma") == std::vector<double>{1e-3});
        CHECK(v("xi") == std::vector<double>{5.0});
        CHECK(v("mobility") == std::vector<double>{0.05});
        CHECK(v("gravity") == std::vector<double>{1e-6, -2e-6, 0.0});
        CHECK(config_of(pf_options("D3Q19")).modules.front() == "phasefield.d3q19");
    }
    const auto refused = [](const ol::Options& o, const std::function<void(ol::Simulation&)>& declare = {}) {
        return refusal([&] {
            ol::Simulation sim(o);
            if (declare) declare(sim);
            sim.finalize();
        });
    };
    for (const char* lat : {"D3Q15", "D3Q27"}) CHECK(refused(pf_options(lat)).find("PF-13") != std::string::npos);
    {
        ol::Options o = pf_options();
        o.storage = "f16s";
        CHECK(refused(o).find("PF-13") != std::string::npos);
    }
    {
        ol::Options o = pf_options();
        o.wall_mode = "implicit";
        CHECK(refused(o).find("PF-13") != std::string::npos);
    }
    {
        ol::Options o = pf_options();
        o.thermal = ol::Thermal{};
        o.thermal->tau = 0.8;
        CHECK(refused(o).find("PF-13") != std::string::npos);
    }
    {
        ol::Options o = pf_options();
        o.phase_field->mobility = -0.01;
        CHECK(refused(o).find("PF-13") != std::string::npos);
    }
    {
        ol::Options o = pf_options();
        o.collision.kind = "SRT";
        CHECK(refused(o).find("PF-13") != std::string::npos);
        CHECK(refused(pf_options(), [](ol::Simulation& s) { s.init("rho", "1"); }).find("PF-13") != std::string::npos);
        CHECK(refused(pf_options(), [](ol::Simulation& s) { s.init("phi", "0.5"); }).empty());
    }
}

TEST_CASE("case file: [[simulation.modules]] kind = \"PhaseField\" takes the keys of lb.PhaseField; a key of another kind is refused") {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "turbolbm_m91_case";
    std::filesystem::create_directories(dir);
    const auto write = [&](const std::string& name, const std::string& modules) {
        const std::filesystem::path p = dir / name;
        std::ofstream(p) << "[simulation]\nshape = [16, 16, 1]\nlattice = \"D2Q9\"\nsteps = 1\n\n[[simulation.modules]]\nkind = \"PhaseField\"\n" << modules;
        return p;
    };
    auto loaded = turbolbm::sim::cases::load_case(
        write("ok.toml", "rho_light = 0.1\nrho_heavy = 1.0\nnu_light = 0.02\nnu_heavy = 0.05\nsigma = 0.001\nxi = 4.0\nmobility = 0.03\ngravity = [0.0, -1e-6, 0.0]\n"), "auto");
    const ol::Options& opt = ol::SimulationTestAccess::impl(loaded.first).opt;
    REQUIRE(opt.phase_field.has_value());
    const ol::PhaseField& p = *opt.phase_field;
    CHECK(p.rho_light == 0.1);
    CHECK(p.rho_heavy == 1.0);
    CHECK(p.nu_light == 0.02);
    CHECK(p.nu_heavy == 0.05);
    CHECK(p.sigma == 0.001);
    CHECK(p.xi == 4.0);
    CHECK(p.mobility == 0.03);
    CHECK(p.gravity == std::array<double, 3>{0.0, -1e-6, 0.0});
    const std::string e = refusal([&] { (void)turbolbm::sim::cases::load_case(write("bad.toml", "rho_light = 0.1\nalpha = 0.1\n")); });
    CHECK_MESSAGE(e.find("alpha") != std::string::npos, e);
    const std::string all = "rho_light = 0.1\nrho_heavy = 1.0\nnu_light = 0.02\nnu_heavy = 0.05\nsigma = 0.001\nxi = 4.0\nmobility = 0.03\n";
    const std::string twice = refusal([&] { (void)turbolbm::sim::cases::load_case(write("twice.toml", all + "\n[[simulation.modules]]\nkind = \"PhaseField\"\n" + all)); });
    CHECK_MESSAGE(twice.find("declared twice") != std::string::npos, twice);
    const std::string missing = refusal([&] { (void)turbolbm::sim::cases::load_case(write("missing.toml", "rho_light = 0.1\n")); });
    CHECK_MESSAGE(missing.find("rho_heavy") != std::string::npos, missing);
}
