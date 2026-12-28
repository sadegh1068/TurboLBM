#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "bodies_front_rig.hpp"
#include "front.hpp"
#include "sim/geometry/expr/expr.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "thermal_body_rig.hpp"

namespace {

using namespace m410;
namespace m45 = turbolbm_m45;
namespace m41 = turbolbm_m41;
namespace m42 = turbolbm_m42;
namespace bd = turbolbm_m311a;
namespace fb = m311b;
namespace ck = turbolbm::sim::ckpt;
namespace fs = std::filesystem;
namespace sm = turbolbm::sim;

constexpr double kTw = 1.6, kTauT = 0.8, kNu = 0.1, kInT = 1.2;
const char* const kRho = "1+0.01*sin(2*pi*x/Nx)";
const char* const kU = "0.02*sin(2*pi*y/Ny), 0.01*cos(2*pi*x/Nx)";
const char* const kT = "1.3+0.1*sin(2*pi*x/Nx)*cos(2*pi*y/Ny)";

std::vector<float> filled(const std::array<std::uint32_t, 3>& box, const char* expr, std::size_t components) {
    const turbolbm::sim::expr::Compiled c = turbolbm::sim::expr::compile(expr, {}, true);
    std::vector<float> out(components * static_cast<std::size_t>(box[0]) * box[1] * box[2]);
    turbolbm::sim::expr::fill(c, box, 0.0, out);
    return out;
}

struct Scn {
    fb::Scenario sc;
    bool fixed = false;
    bool prescribed = false;
};

fb::Scenario approach_scenario() {
    fb::Scenario s;
    s.name = "disc towards the prescribed face";
    s.spec = api::sphere({7.0, 16.0, 0.0}, 3.3);
    s.declared = [](double x, double y) { return (x - 7.0) * (x - 7.0) + (y - 16.0) * (y - 16.0) <= 3.3 * 3.3; };
    s.motion.times = {0.0, 25.0, 50.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {-3.4, 0.4, 0.0}, {0.0, 0.0, 0.0}};
    s.motion.point = {7.0, 16.0, 0.0};
    return s;
}

ol::Simulation make_api(const Scn& c, const std::array<std::uint32_t, 3>& blocks = {1, 1, 1}) {
    ol::Options o = api::opts(c.sc.shape, "D2Q9", kNu);
    o.collision.kind = "SRT";
    o.health = false;
    o.blocks = blocks;
    ThermalSpec t;
    t.tau = kTauT;
    put_thermal(o, t);
    ol::Simulation sim(std::move(o));
    sim.init("rho", kRho);
    sim.init("u", kU);
    sim.init("T", kT);
    if (c.prescribed)
        for (const char* face : {"x-", "x+"}) {
            ol::FaceCondition f;
            f.kind = "EquilibriumBoundary";
            f.velocity = {0.02, 0.0, 0.0};
            put_temperature(f, kInT);
            sim.boundary(face, f);
        }
    add_moving(sim, c.sc.spec, c.sc.motion.to_api(), c.fixed ? std::optional<double>(kTw) : std::nullopt);
    return sim;
}

struct Snap {
    std::uint64_t step = 0;
    std::vector<std::uint8_t> body;
    std::vector<float> rho, u, T;
};
Snap api_snap(ol::Simulation& sim, std::size_t cells) {
    Snap s;
    s.step = sim.time();
    s.body = fb::nonzero_mask(sim.field_host("celltype").bytes, cells);
    s.rho = floats_of(sim.field_host("rho"));
    s.u = floats_of(sim.field_host("u"));
    s.T = floats_of(sim.field_host("T"));
    return s;
}

struct Oracle {
    std::vector<Snap> snaps;
    m45::Stats stats;
    std::size_t revox = 0, empty_q = 0;
};
Oracle run_oracle(const Scn& c, const std::vector<std::uint64_t>& at, m45::Rule rule = m45::Rule::production, double T_w = kTw) {
    const fb::Scenario& sc = c.sc;
    m41::Setup s;
    s.d3 = false;
    s.box = sc.shape;
    s.omega = 1.0 / (3.0 * kNu + 0.5);
    s.tau_T = kTauT;
    s.T0 = s.T_ref = 1.0;
    s.force_module = false;
    m45::BodyDecl b;
    b.thermal_kind = c.fixed ? "fixed" : "adiabatic";
    b.T_w = T_w;
    const std::uint64_t total = at.back();
    fb::HandFront front(sc);
    m42::World w(s, 1.0f);
    w.rho = filled(sc.shape, kRho, 1);
    w.u = filled(sc.shape, kU, 2);
    w.T = filled(sc.shape, kT, 1);
    const std::size_t N = w.cells();
    if (c.prescribed)
        for (std::uint32_t y = 0; y < sc.shape[1]; ++y)
            for (const std::uint32_t x : {0u, sc.shape[0] - 1}) {
                const std::size_t n = m41::index_of(s, x, y, 0);
                w.kind[n] = "equilibrium";
                w.rho[n] = 1.0f;
                w.u[n] = 0.02f;
                w.u[N + n] = 0.0f;
                w.T[n] = static_cast<float>(kInT);
            }
    m45::Hand h(m45::config_of(s, b, c.prescribed));
    m45::Mover mv(w, h.built.registry.celltypes, b);
    for (std::size_t n = 0; n < N; ++n)
        if (front.mask()[n] != 0)
            for (std::size_t a = 0; a < 2; ++a) w.u[a * N + n] = 0.0f;
    mv.stamp(w, front.mask());
    mv.load(h.drv, w);
    sm::ParamTable U, Om, R;
    fb::wall_tables(sc, total + 1, U, Om, R);
    h.drv.set_parameter("body1_U", U);
    h.drv.set_parameter("body1_Omega", Om);
    h.drv.set_parameter("body1_R", R);
    h.drv.setup();
    const bd::Codes codes{0, 1, 4};
    Oracle o;
    std::size_t next = 0;
    for (std::uint64_t t = 1; t <= total; ++t) {
        h.drv.run(1, "lean");
        bd::Conversion cv;
        front.update(t, cv, codes);
        const m45::Conv conv = mv.convert(front.mask());
        o.empty_q += conv.cv.empty_q;
        mv.move(h.drv, front.mask(), rule);
        if (next < at.size() && t == at[next]) {
            Snap sn;
            sn.step = t;
            sn.body = fb::nonzero_mask(h.drv.read_field("celltype"), N);
            sn.rho = turbolbm_m09b::floats_of(h.drv.read("rho"));
            sn.u = turbolbm_m09b::floats_of(h.drv.read("u"));
            sn.T = turbolbm_m09b::floats_of(h.drv.read("T"));
            o.snaps.push_back(std::move(sn));
            ++next;
        }
    }
    o.stats = mv.stats;
    o.revox = front.steps.size();
    return o;
}

std::size_t compare(const Snap& a, const Snap& b, const std::string& what, bool check) {
    std::size_t db = 0, dr = 0, dT = 0, du = 0;
    if (a.body.size() != b.body.size() || a.rho.size() != b.rho.size() || a.T.size() != b.T.size() || a.u.size() != b.u.size()) {
        if (check) FAIL_CHECK(what << ": array sizes differ");
        return 1;
    }
    for (std::size_t n = 0; n < a.body.size(); ++n) {
        db += a.body[n] != b.body[n];
        if (a.body[n] == 0 && b.body[n] == 0) {
            dr += std::memcmp(&a.rho[n], &b.rho[n], sizeof(float)) != 0;
            dT += std::memcmp(&a.T[n], &b.T[n], sizeof(float)) != 0;
        }
    }
    std::size_t du_body = 0;
    for (std::size_t i = 0; i < a.u.size(); ++i) {
        const bool d = std::memcmp(&a.u[i], &b.u[i], sizeof(float)) != 0;
        du += d;
        du_body += d && (a.body[i % a.body.size()] != 0 || b.body[i % a.body.size()] != 0);
    }
    if (check) {
        CHECK_MESSAGE(a.step == b.step, what << ": steps " << a.step << " and " << b.step);
        CHECK_MESSAGE(db == 0, what << ": body masks differ in " << db << " cells at step " << a.step);
        CHECK_MESSAGE(dr == 0, what << ": rho differs in " << dr << " fluid cells at step " << a.step);
        CHECK_MESSAGE(dT == 0, what << ": T differs in " << dT << " fluid cells at step " << a.step);
        CHECK_MESSAGE(du == 0, what << ": u differs in " << du << " entries at step " << a.step << " (" << du_body << " of them at body cells: IO-6 (a), a body cell holds u = 0 after stamping)");
    }
    return db + dr + dT + du;
}

std::vector<std::uint64_t> times_of(const fb::Scenario& sc, std::uint64_t every, std::uint64_t total) { return fb::read_times(sc, every, total); }

void run_equal(const Scn& c, const std::array<std::uint32_t, 3>& blocks, const std::string& label) {
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 60);
    REQUIRE(at.size() == 3);
    const Oracle ref = run_oracle(c, at);
    REQUIRE(ref.snaps.size() == at.size());
    CHECK_MESSAGE(ref.revox >= 8, label << ": only " << ref.revox << " re-voxelisations: the case is not testing a moving body");
    CHECK(ref.stats.covered > 0);
    CHECK(ref.stats.uncovered > 0);
    ol::Simulation sim = make_api(c, blocks);
    const std::size_t cells = static_cast<std::size_t>(c.sc.shape[0]) * c.sc.shape[1] * c.sc.shape[2];
    std::uint64_t t = 0;
    for (std::size_t i = 0; i < at.size(); ++i) {
        sim.run(at[i] - t);
        t = at[i];
        compare(ref.snaps[i], api_snap(sim, cells), label, true);
    }
    if (c.fixed) {
        const Snap last = api_snap(sim, cells);
        std::size_t body = 0, ok = 0;
        for (std::size_t n = 0; n < cells; ++n)
            if (last.body[n] != 0) {
                ++body;
                ok += last.T[n] == static_cast<float>(kTw);
            }
        CHECK_MESSAGE((body > 0 && ok == body), label << ": " << ok << " of " << body << " body cells hold T_w = " << kTw);
    }
}

}

TEST_CASE("harness: the thermal Driver oracle of the moving body is non-vacuous and sensitive to T_w, to the kind and to the T_a rule") {
    Scn c;
    c.sc = fb::disc_scenario();
    c.fixed = true;
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 60);
    const Oracle fixed = run_oracle(c, at);
    REQUIRE(fixed.snaps.size() == at.size());
    CHECK(fixed.revox >= 8);
    CHECK(fixed.stats.covered > 0);
    CHECK(fixed.stats.uncovered > 0);
    Scn a = c;
    a.fixed = false;
    const Oracle adiab = run_oracle(a, at);
    CHECK_MESSAGE(compare(fixed.snaps.back(), adiab.snaps.back(), "kind", false) > 0, "fixed and adiabatic body give the same state");
    const Oracle other_Tw = run_oracle(c, at, m45::Rule::production, 1.9);
    CHECK_MESSAGE(compare(fixed.snaps.back(), other_Tw.snaps.back(), "T_w", false) > 0, "T_w 1.6 and 1.9 give the same state");
    const Oracle d4 = run_oracle(a, at, m45::Rule::draft4);
    CHECK_MESSAGE(compare(adiab.snaps.back(), d4.snaps.back(), "draft4", false) > 0, "the rule of draft 4 gives the same state as the rule of EXT-50");
    const Oracle again = run_oracle(c, at);
    CHECK_MESSAGE(compare(fixed.snaps.back(), again.snaps.back(), "repeat", false) == 0, "the oracle is not deterministic");
}

TEST_CASE("front-end motion of an adiabatic body on a thermal model equals the Driver oracle (one block); control: draft-4 rule differs") {
    Scn c;
    c.sc = fb::disc_scenario();
    run_equal(c, {1, 1, 1}, "adiabatic, one block");
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 60);
    const Oracle d4 = run_oracle(c, at, m45::Rule::draft4);
    ol::Simulation sim = make_api(c);
    sim.run(at.back());
    const Snap api_last = api_snap(sim, 48 * 32);
    CHECK_MESSAGE(compare(d4.snaps.back(), api_last, "control", false) > 0, "the control (rule of draft 4) compares equal to the front end: the comparison cannot see T_a");
}

TEST_CASE("fixed-temperature body (declaration temperature -> body1_T_w) equals the Driver oracle on one block and on a 2 x 1 x 1 group; control: another T_w differs") {
    Scn c;
    c.sc = fb::disc_scenario();
    c.fixed = true;
    run_equal(c, {1, 1, 1}, "fixed T_w, one block");
    run_equal(c, {2, 1, 1}, "fixed T_w, 2 x 1 x 1 blocks");
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 60);
    const Oracle other = run_oracle(c, at, m45::Rule::production, 1.9);
    ol::Simulation sim = make_api(c);
    sim.run(at.back());
    CHECK_MESSAGE(compare(other.snaps.back(), api_snap(sim, 48 * 32), "control", false) > 0, "the control (T_w 1.9 in the oracle) compares equal: the comparison cannot see T_w");
}

TEST_CASE("rotating bar with a fixed temperature on a group equals the Driver oracle") {
    Scn c;
    c.sc = fb::bar_scenario();
    c.fixed = true;
    run_equal(c, {2, 1, 1}, "rotating bar, fixed T_w, 2 x 1 x 1 blocks");
}

TEST_CASE("a body next to prescribed-equilibrium cells (input temperature in Q_T) equals the Driver oracle on one block and a group; the count of empty activations is the oracle's") {
    Scn c;
    c.sc = approach_scenario();
    c.prescribed = true;
    c.fixed = false;
    run_equal(c, {1, 1, 1}, "prescribed neighbour, one block");
    run_equal(c, {2, 1, 1}, "prescribed neighbour, 2 x 1 x 1 blocks");
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 60);
    const Oracle ref = run_oracle(c, at);
    const fs::path dir = api::out_dir("m410_empty_count");
    ol::Simulation sim = make_api(c);
    sim.output_fields(dir.string(), {"rho"}, 1000000);
    sim.run(at.back());
    const toml::table m = api::read_toml(dir / "run_manifest.toml");
    CHECK_MESSAGE(api::int_of(m, "run.empty_activation_count", -1) == static_cast<std::int64_t>(ref.empty_q), "empty_activation_count " << api::int_of(m, "run.empty_activation_count", -1) << " against the oracle's " << ref.empty_q);
}

TEST_CASE("a temperature on a body or a wall of a model without Thermal is refused naming its requirement code") {
    const auto build = [](bool moving) {
        ol::Options o = api::opts({16, 12, 1}, "D2Q9");
        ol::Simulation sim(std::move(o));
        if (moving) add_moving(sim, api::sphere({6.0, 6.0, 0.0}, 2.0), fb::disc_scenario().motion.to_api(), 1.5);
        else add_geometry(sim, api::sphere({6.0, 6.0, 0.0}, 2.0), "wall", std::nullopt, 1.5);
        sim.finalize();
    };
    for (const bool moving : {false, true}) {
        const api::Thrown t = refused([&] { build(moving); });
        REQUIRE_MESSAGE(t.thrown, "a temperature without the thermal module was accepted (moving = " << moving << ")");
        CHECK_MESSAGE(api::has(t.message, "IO-29"), t.message);
    }
}

TEST_CASE("checkpoint round trip of a thermal model with a moving fixed-temperature body is bit-identical; body1_T_w, T_ref and the thermal parameters are in the stored configuration") {
    Scn c;
    c.sc = fb::disc_scenario();
    c.fixed = true;
    const std::vector<std::uint64_t> at = times_of(c.sc, 20, 40);
    REQUIRE(at.size() == 2);
    const std::size_t cells = 48 * 32;
    const fs::path dir = api::out_dir("m410_ckpt");
    Snap straight;
    {
        ol::Simulation sim = make_api(c);
        sim.run(at.back());
        straight = api_snap(sim, cells);
    }
    ol::Simulation first = make_api(c);
    first.checkpoint(dir / "ck", 1000000);
    first.run(at[0]);
    first.write_checkpoint();
    const ck::Loaded loaded = ck::read(dir / "ck");
    const auto& params = loaded.meta.config.params;
    REQUIRE_MESSAGE(params.count("body1_T_w") == 1, "the checkpoint configuration has no parameter body1_T_w (the declared temperature of the body, IO-29, EXT-50)");
    CHECK(params.at("body1_T_w").v.at(0) == doctest::Approx(kTw));
    REQUIRE_MESSAGE(params.count("T_ref") == 1, "the checkpoint configuration has no T_ref (a finalisation constant, IO-29)");
    CHECK(params.at("T_ref").v.at(0) == doctest::Approx(1.0));
    for (const char* k : {"tau_T", "beta", "gravity", "T0"}) CHECK_MESSAGE(params.count(k) == 1, "the checkpoint configuration has no parameter " << k);
    CHECK(std::count(loaded.meta.config.modules.begin(), loaded.meta.config.modules.end(), "thermal.d2q5") == 1);

    CHECK_NOTHROW(ck::check_same_config(loaded.meta.config, loaded.meta.config));
    for (const char* key : {"tau_T", "beta", "T0", "T_ref", "gravity", "body1_T_w"}) {
        turbolbm::model::ModelConfig other = loaded.meta.config;
        for (double& v : other.params.at(key).v) v += 0.25;
        const api::Thrown t = refused([&] { ck::check_same_config(loaded.meta.config, other); });
        REQUIRE_MESSAGE(t.thrown, "a changed " << key << " was accepted by check_same_config");
        CHECK_MESSAGE(api::has(t.message, key), "the message does not name " << key << ": " << t.message);
        if (std::string(key) == "T_ref") CHECK_MESSAGE((api::has(t.message, "EXT-36") || api::has(t.message, "IO-29")), t.message);
    }

    first.run(at[1] - at[0]);
    const Snap cont = api_snap(first, cells);
    compare(straight, cont, "continued after write_checkpoint", true);
    ol::Simulation again = ol::Simulation::restart(dir / "ck");
    REQUIRE(again.time() == at[0]);
    again.run(at[1] - at[0]);
    compare(straight, api_snap(again, cells), "restart from the checkpoint", true);
    Scn twin = c;
    twin.fixed = false;
    ol::Simulation adi = make_api(twin);
    adi.run(at.back());
    CHECK_MESSAGE(compare(straight, api_snap(adi, cells), "control", false) > 0, "the adiabatic twin equals the fixed-temperature run: the comparison cannot see T_w");
}
