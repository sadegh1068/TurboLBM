#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "front.hpp"
#include "thermal_walls/thermal_bc_rig.hpp"
#include "sim/geometry/expr/expr.hpp"

namespace {

using namespace m410;
namespace m42 = turbolbm_m42;
namespace m41 = turbolbm_m41;

constexpr std::array<std::uint32_t, 3> kBox{16, 12, 1};
constexpr double kNu = 0.1, kBeta = 0.2, kT0 = 1.0, kThot = 1.5;
constexpr V3 kGravity{0.0, -0.01, 0.0};
const char* const kRho = "1+0.01*sin(2*pi*x/Nx)";
const char* const kU = "0.02*cos(2*pi*y/Ny), 0.01*sin(2*pi*x/Nx)";
const char* const kT = "1+0.2*sin(2*pi*x/Nx)*sin(pi*y/Ny)";

std::vector<float> filled(const char* expr, std::size_t components) {
    const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(expr, {}, true);
    std::vector<float> out(components * static_cast<std::size_t>(kBox[0]) * kBox[1] * kBox[2]);
    turbolbm::sim::expr::fill(c, kBox, 0.0, out);
    return out;
}

ThermalSpec spec_tau(double tau, double beta = kBeta) {
    ThermalSpec t;
    t.tau = tau;
    t.beta = beta;
    t.T0 = kT0;
    t.gravity = kGravity;
    return t;
}

ol::Simulation api_model(const ThermalSpec& t, const std::array<std::uint32_t, 3>& blocks = {1, 1, 1}, bool health = false) {
    ol::Options o = api::opts(kBox, "D2Q9", kNu);
    o.collision.kind = "SRT";
    o.health = health;
    o.blocks = blocks;
    put_thermal(o, t);
    ol::Simulation sim(std::move(o));
    sim.init("rho", kRho);
    sim.init("u", kU);
    sim.init("T", kT);
    ol::FaceCondition hot;
    hot.kind = "Wall";
    put_temperature(hot, kThot);
    sim.boundary("y-", hot);
    ol::FaceCondition cold;
    cold.kind = "Wall";
    sim.boundary("y+", cold);
    return sim;
}

struct RigRun {
    m41::Setup s;
    m42::World w;
    explicit RigRun(double tau_T, double beta = kBeta) : s(make_setup(tau_T, beta)), w(s) {
        const std::size_t N = w.cells();
        w.rho = filled(kRho, 1);
        w.u = filled(kU, 2);
        w.T = filled(kT, 1);
        for (std::uint32_t x = 0; x < kBox[0]; ++x) {
            const std::size_t lo = m41::index_of(s, x, 0, 0), hi = m41::index_of(s, x, kBox[1] - 1, 0);
            w.kind[lo] = "wall";
            w.tkind[lo] = "fixed";
            w.T[lo] = static_cast<float>(kThot);
            w.kind[hi] = "wall";
            w.tkind[hi] = "adiabatic";
        }
        (void)N;
    }
    static m41::Setup make_setup(double tau_T, double beta) {
        m41::Setup s;
        s.d3 = false;
        s.box = kBox;
        s.omega = 1.0 / (3.0 * kNu + 0.5);
        s.tau_T = tau_T;
        s.beta = beta;
        s.T0 = s.T_ref = kT0;
        s.gravity = kGravity;
        s.force_module = false;
        return s;
    }
    struct Out {
        std::vector<float> rho, u, T;
        std::vector<std::string> kind;
    };
    Out run(std::uint64_t steps) {
        m42::Sim sim(s);
        sim.load(w);
        sim.drv.setup();
        sim.drv.run(steps, "lean");
        return {sim.read_floats("rho"), sim.read_floats("u"), sim.read_floats("T"), w.kind};
    }
};

std::size_t fluid_diff(const std::vector<std::string>& kind, const std::vector<float>& a, const std::vector<float>& b, std::size_t comp) {
    if (a.size() != b.size() || a.size() != comp * kind.size()) return std::max(a.size(), b.size());
    std::size_t d = 0;
    for (std::size_t c = 0; c < comp; ++c)
        for (std::size_t n = 0; n < kind.size(); ++n)
            if (kind[n] == "fluid" && std::memcmp(&a[c * kind.size() + n], &b[c * kind.size() + n], sizeof(float)) != 0) ++d;
    return d;
}

struct Api {
    std::vector<float> rho, u, T;
};
Api api_run(ol::Simulation& sim, std::uint64_t steps) {
    sim.run(steps);
    return {floats_of(sim.field_host("rho")), floats_of(sim.field_host("u")), floats_of(sim.field_host("T"))};
}

std::size_t compare(const RigRun::Out& r, const Api& a, const std::string& what, bool check) {
    const std::size_t dr = fluid_diff(r.kind, r.rho, a.rho, 1), du = fluid_diff(r.kind, r.u, a.u, 2), dT = fluid_diff(r.kind, r.T, a.T, 1);
    if (check) {
        CHECK_MESSAGE(dr == 0, what << ": rho differs in " << dr << " fluid entries");
        CHECK_MESSAGE(du == 0, what << ": u differs in " << du << " fluid entries");
        CHECK_MESSAGE(dT == 0, what << ": T differs in " << dT << " fluid entries");
    }
    return dr + du + dT;
}

}

TEST_CASE("thermal model through the API equals the rig (one block); control: another beta") {
    const std::uint64_t n = 30;
    RigRun rig(0.8);
    const RigRun::Out ref = rig.run(n);
    REQUIRE(ref.T.size() == kBox[0] * kBox[1]);
    ol::Simulation sim = api_model(spec_tau(0.8));
    const std::vector<std::string> mods = module_set(sim);
    CHECK_MESSAGE(has_module(mods, "thermal.d2q5"), "the model of a D2Q9 flow with Thermal has no module thermal.d2q5 (IO-29: 'the thermal lattice of the dimension')");
    CHECK_MESSAGE(!has_module(mods, "thermal.d3q7"), "thermal.d3q7 enabled on a D2Q9 model");
    for (const char* m : {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"}) CHECK_MESSAGE(has_module(mods, m), "module " << m << " missing from the model of the front end");
    const Api got = api_run(sim, n);
    compare(ref, got, "one block, tau 0.8", true);
    const std::vector<float> T = floats_of(sim.field_host("T"));
    for (std::uint32_t x = 0; x < kBox[0]; ++x) CHECK_MESSAGE(T[x] == static_cast<float>(kThot), "the fixed-temperature wall cell (" << x << ", 0) holds T = " << T[x] << " not " << kThot);
    const std::vector<float> T0 = filled(kT, 1);
    std::size_t moved = 0;
    for (std::size_t i = 0; i < ref.T.size(); ++i) moved += ref.kind[i] == "fluid" && ref.T[i] != T0[i];
    CHECK_MESSAGE(moved > 100, "only " << moved << " fluid cells changed T in 30 steps");
    ol::Simulation sim_b = api_model(spec_tau(0.8, 0.0));
    const Api other = api_run(sim_b, n);
    CHECK_MESSAGE(compare(ref, other, "control", false) > 0, "the control (beta changed) compares equal: the bit comparison is vacuous");
}

TEST_CASE("thermal model through the API on a split group equals the rig; control: another beta") {
    const std::uint64_t n = 30;
    RigRun rig(0.8);
    const RigRun::Out ref = rig.run(n);
    ol::Simulation sim = api_model(spec_tau(0.8), {2, 1, 1});
    const Api got = api_run(sim, n);
    compare(ref, got, "2 x 1 x 1 blocks", true);
    ol::Simulation sim_b = api_model(spec_tau(0.8, 0.0), {2, 1, 1});
    const Api other = api_run(sim_b, n);
    CHECK_MESSAGE(compare(ref, other, "control", false) > 0, "the control (beta changed) compares equal on the group");
}

TEST_CASE("alpha maps to tau_T = alpha / cs_T^2 + 1/2; control: alpha changed") {
    const double cs2 = turbolbm::lattice("d2q5").cs2, alpha = 0.075, tau = alpha / cs2 + 0.5;
    RigRun rig(tau);
    const RigRun::Out ref = rig.run(20);
    ThermalSpec t = spec_tau(tau);
    t.tau.reset();
    t.alpha = alpha;
    ol::Simulation sim = api_model(t);
    compare(ref, api_run(sim, 20), "alpha " + std::to_string(alpha), true);
    ThermalSpec t2 = t;
    t2.alpha = 0.09;
    ol::Simulation sim2 = api_model(t2);
    CHECK_MESSAGE(compare(ref, api_run(sim2, 20), "control", false) > 0, "alpha 0.09 gives the same bits as alpha 0.075");
}

TEST_CASE("T_ref defaults to T0 and storage to the hydrodynamic storage; control: T_ref changed") {
    ThermalSpec t = spec_tau(0.8);
    t.T0 = 1.1;
    ThermalSpec explicit_t = t;
    explicit_t.T_ref = 1.1;
    explicit_t.storage = "f32";
    ol::Simulation a = api_model(t), b = api_model(explicit_t);
    const Api ra = api_run(a, 15), rb = api_run(b, 15);
    CHECK(api::same_bytes(api::bytes(ra.T), api::bytes(rb.T)));
    CHECK(api::same_bytes(api::bytes(ra.u), api::bytes(rb.u)));
    ThermalSpec c = t;
    c.T_ref = 0.7;
    ol::Simulation d = api_model(c);
    const Api rc = api_run(d, 15);
    CHECK_MESSAGE(!api::same_bytes(api::bytes(ra.T), api::bytes(rc.T)), "T_ref 0.7 gives the same T bits as T_ref = T0 (the comparison cannot see T_ref)");
}

TEST_CASE("thermal and particle declarations are refused with the requirement named") {
    const auto finalize_with = [](const ThermalSpec& t, const std::string& wall_mode = "one_step") {
        ol::Options o = api::opts({8, 8, 1}, "D2Q9");
        o.wall_mode = wall_mode;
        put_thermal(o, t);
        ol::Simulation sim(std::move(o));
        sim.finalize();
    };
    const auto check_names = [](const api::Thrown& t, const char* what, std::initializer_list<const char*> any_of) {
        INFO(what);
        REQUIRE_MESSAGE(t.thrown, "accepted: " << what);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        bool ok = false;
        for (const char* r : any_of) ok = ok || api::has(t.message, r);
        CHECK_MESSAGE(ok, "the message names none of the requirements: " << t.message);
    };
    ThermalSpec ok = spec_tau(0.8);
    CHECK_NOTHROW(finalize_with(ok));
    ThermalSpec both = ok;
    both.alpha = 0.1;
    check_names(refused([&] { finalize_with(both); }), "alpha and tau both given", {"IO-29", "EXT-18"});
    ThermalSpec neither = ok;
    neither.tau.reset();
    check_names(refused([&] { finalize_with(neither); }), "neither alpha nor tau given", {"IO-29", "EXT-18"});
    ThermalSpec low = ok;
    low.tau = 0.5;
    check_names(refused([&] { finalize_with(low); }), "tau_T = 1/2 (EXT-18: tau^T <= 1/2 is rejected)", {"EXT-18"});
    check_names(refused([&] { finalize_with(ok, "implicit"); }), "reflect = implicit with the thermal module", {"EXT-37"});

    const auto particles_with = [](const ParticlesSpec& p) {
        ol::Options o = api::opts({8, 8, 1}, "D2Q9");
        put_particles(o, p);
        ol::Simulation sim(std::move(o));
        sim.finalize();
    };
    ParticlesSpec good;
    CHECK_NOTHROW(particles_with(good));
    ParticlesSpec zero = good;
    zero.capacity = 0;
    CHECK_NOTHROW(particles_with(zero));
    ParticlesSpec bad = good;
    bad.kernel = "phi5";
    check_names(refused([&] { particles_with(bad); }), "unknown kernel", {"IO-29"});
    bad = good;
    bad.integrator = "rk4";
    check_names(refused([&] { particles_with(bad); }), "unknown integrator", {"IO-29"});
    bad = good;
    bad.coupling = "three_way";
    check_names(refused([&] { particles_with(bad); }), "unknown coupling", {"IO-29"});
    for (const char* k : {"phi2", "phi3", "phi4", "phi4c"})
        for (const char* i : {"euler", "adams_bashforth"})
            for (const char* c : {"one_way", "two_way"}) {
                ParticlesSpec p;
                p.kernel = k;
                p.integrator = i;
                p.coupling = c;
                CHECK_NOTHROW(particles_with(p));
            }
}

TEST_CASE("temperatures on boundaries: PressureOutlet takes none, inlets require one with thermal on") {
    const auto build = [](const char* kind, std::optional<double> T) {
        ol::Options o = api::opts({10, 8, 1}, "D2Q9");
        put_thermal(o, spec_tau(0.8));
        ol::Simulation sim(std::move(o));
        ol::FaceCondition c;
        c.kind = kind;
        c.velocity = {0.02, 0.0, 0.0};
        put_temperature(c, T);
        sim.boundary("x-", c);
        sim.finalize();
    };
    CHECK_NOTHROW(build("VelocityInlet", 1.4));
    CHECK_NOTHROW(build("EquilibriumBoundary", 1.4));
    const api::Thrown miss = refused([&] { build("VelocityInlet", std::nullopt); });
    REQUIRE_MESSAGE(miss.thrown, "a velocity inlet without a temperature was accepted with the thermal module on");
    CHECK_MESSAGE((api::has(miss.message, "EXT-39") || api::has(miss.message, "IO-29")), miss.message);
    const api::Thrown miss2 = refused([&] { build("EquilibriumBoundary", std::nullopt); });
    REQUIRE_MESSAGE(miss2.thrown, "an equilibrium boundary without a temperature was accepted with the thermal module on");
    const api::Thrown outl = refused([&] { build("PressureOutlet", 1.4); });
    REQUIRE_MESSAGE(outl.thrown, "a temperature on a pressure outlet was accepted");
    CHECK_MESSAGE((api::has(outl.message, "EXT-38") || api::has(outl.message, "IO-29")), outl.message);
}

TEST_CASE("thermal with a pressure outlet gets the module thermal.outlet; without an outlet or without thermal it does not") {
    const auto modules_of = [](bool thermal, bool outlet) {
        ol::Options o = api::opts({16, 8, 1}, "D2Q9");
        o.health = false;
        if (thermal) put_thermal(o, spec_tau(0.8));
        ol::Simulation sim(std::move(o));
        ol::FaceCondition in;
        in.kind = "VelocityInlet";
        in.velocity = {0.02, 0.0, 0.0};
        put_temperature(in, thermal ? std::optional<double>(1.2) : std::nullopt);
        sim.boundary("x-", in);
        if (outlet) {
            ol::FaceCondition out;
            out.kind = "PressureOutlet";
            sim.boundary("x+", out);
        }
        ol::FaceCondition w;
        w.kind = "Wall";
        sim.boundary("y-", w);
        sim.boundary("y+", w);
        return module_set(sim);
    };
    const std::vector<std::string> with = modules_of(true, true);
    CHECK_MESSAGE(has_module(with, "thermal.outlet"), "thermal + pressure outlet: no module thermal.outlet (the outlet would be silently adiabatic)");
    CHECK(has_module(with, "boundary.pressure"));
    CHECK(has_module(with, "thermal.d2q5"));
    CHECK_MESSAGE(!has_module(modules_of(true, false), "thermal.outlet"), "thermal.outlet enabled without a pressure outlet");
    CHECK_MESSAGE(!has_module(modules_of(false, true), "thermal.outlet"), "thermal.outlet enabled without the thermal module");
}

TEST_CASE("harness: the thermal rig is deterministic, moves T and is sensitive to beta") {
    RigRun a(0.8), b(0.8), c(0.8, 0.0);
    const RigRun::Out ra = a.run(30), rb = b.run(30), rc = c.run(30);
    CHECK(fluid_diff(ra.kind, ra.T, rb.T, 1) == 0);
    CHECK(fluid_diff(ra.kind, ra.u, rb.u, 2) == 0);
    CHECK_MESSAGE(fluid_diff(ra.kind, ra.u, rc.u, 2) > 0, "beta 0.2 and 0 give the same velocity: the buoyancy is not active in the rig");
    const std::vector<float> T0 = filled(kT, 1);
    CHECK(fluid_diff(ra.kind, ra.T, T0, 1) > 100);
    for (std::uint32_t x = 0; x < kBox[0]; ++x) CHECK(ra.T[x] == static_cast<float>(kThot));
}
