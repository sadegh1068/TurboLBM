#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "m114c_rig.hpp"

using namespace m114;
namespace l3 = turbolbm_l3;

namespace {

constexpr double kUmax = 0.1;
constexpr std::uint32_t kR = 63;
constexpr double kNu = 1.0 / 6.0;

double f_channel(std::uint32_t R, double nu, double umax) { return 2.0 * nu * umax / (static_cast<double>(R) * R); }

l3::CaseConfig p2_config(l3::Op op, l3::Variant variant) {
    l3::CaseConfig c;
    c.lat = l3::Lat::d2q9;
    c.op = op;
    c.store = md::Elem::f32;
    c.variant = variant;
    c.box = {1, 2 * kR + 2, 1};
    c.force = true;
    c.health = true;
    c.tau = 1.0;
    c.body_force = {f_channel(kR, kNu, kUmax), 0.0, 0.0};
    return c;
}
l3::Init p2_init() {
    l3::Init s = l3::make_init(l3::Lat::d2q9, 2 * kR + 2);
    const std::vector<std::uint8_t> m = turbolbm_geom::channel_2d(kR, 1);
    for (std::size_t n = 0; n < m.size(); ++n) s.kind[n] = m[n];
    return s;
}
l3::PoisCase p2_case(double fscale = 1.0) { return l3::channel_case(kR, f_channel(kR, kNu, kUmax) * fscale, kNu); }

struct P2Program {
    l3::CaseConfig cfg;
    sm::BuiltModel built;
    P2Program(l3::Op op, l3::Variant variant, const std::string& module = {}) : cfg(p2_config(op, variant)), built(build(make_cfg(cfg, module))) {}
    static md::ModelConfig make_cfg(const l3::CaseConfig& c, const std::string& module) {
        md::ModelConfig m = l3::l3_config(c);
        m.modules.insert(std::find(m.modules.begin(), m.modules.end(), std::string("output.fields")), "observe.sums");
        if (!module.empty()) m = with_collision(std::move(m), module);
        return m;
    }
    std::unique_ptr<sm::Driver> driver(double fscale = 1.0) {
        sm::DriverOptions opt;
        opt.health_interval = 10000u;
        auto d = driver_computed(built, opt);
        l3::load(*d, built, p2_init());
        d->set_parameter("body_force", {cfg.body_force[0] * fscale, 0.0, 0.0});
        d->setup();
        return d;
    }
};

struct Sample {
    std::uint64_t t = 0;
    double E = 1.0, umax = 0.0, Px = 0.0;
    std::string Px_raw;
};
double umax_of(const std::vector<float>& u, const l3::PoisCase& pc) {
    double m = -1e300;
    for (const std::size_t n : pc.cells) m = std::max(m, static_cast<double>(u[n]));
    return m;
}
Sample sample_of(sm::Driver& d, const l3::PoisCase& pc, std::uint64_t t, bool with_u = true) {
    Sample s;
    s.t = t;
    const sm::IncomingSums sums = d.sum_incoming("f");
    s.Px_raw = to_decimal(sums.momentum_raw[0]);
    s.Px = sums.momentum_raw[0].to_double(62);
    if (with_u) {
        const std::vector<float> u = turbolbm_m09b::floats_of(d.read("u"));
        s.E = l3::magnitude_error(u, 2 * kR + 2, 2, pc.cells, pc.ua);
        s.umax = umax_of(u, pc);
    }
    return s;
}

struct History {
    std::vector<Sample> h;
    bool criterion = false;
};
History run_p2(sm::Driver& d, const l3::PoisCase& pc) {
    History r;
    Sample s0 = sample_of(d, pc, 0, false);
    r.h.push_back(s0);
    double prev = 1.0;
    std::uint64_t steps = 0;
    while (steps < pc.limit) {
        const std::uint64_t n = std::min<std::uint64_t>(1000, pc.limit - steps);
        d.run(n, "lean");
        steps += n;
        r.h.push_back(sample_of(d, pc, steps));
        const double E = r.h.back().E;
        if (!std::isfinite(E)) break;
        if (std::fabs(E - prev) <= 1e-6 * E) {
            r.criterion = true;
            break;
        }
        prev = E;
    }
    return r;
}

void compare_history(CaseCsv& csv, const History& r, const std::string& test, const std::string& cas, bool check_E, bool check_P) {
    const Expected& ex = Expected::get();
    const std::vector<ExpectedRow>& eE = ex.rows(test, cas, "E");
    const std::vector<ExpectedRow>& eP = ex.rows(test, cas, "Px_raw_2m62");
    REQUIRE_MESSAGE(!eE.empty(), "c2_expected has no E rows for " << test << " / " << cas);
    if (check_P) REQUIRE(eE.size() == eP.size());
    INFO(cas << ": the run has " << r.h.size() << " samples (stop " << r.h.back().t << "), the table " << eE.size() << " (stop " << eE.back().t << ")");
    CHECK(r.h.size() == eE.size());
    std::size_t badE = 0, badP = 0;
    std::string firstE, firstP;
    for (std::size_t i = 0; i < std::min(r.h.size(), eE.size()); ++i) {
        const Sample& s = r.h[i];
        const bool okE = s.t == eE[i].t && same_as(s.E, eE[i].value);
        const bool okP = !check_P || (s.t == eP[i].t && s.Px_raw == eP[i].value);
        csv.row(cas, s.t, "E", g17(s.E), eE[i].value, okE ? "identical" : "DIFFERENT");
        if (check_P) csv.row(cas, s.t, "Px_raw_2m62", s.Px_raw, eP[i].value, okP ? "identical" : "DIFFERENT");
        if (!okE && badE++ == 0) firstE = "t = " + std::to_string(s.t) + ": measured " + g17(s.E) + ", expected " + eE[i].value;
        if (check_P && !okP && badP++ == 0) firstP = "t = " + std::to_string(s.t) + ": measured " + s.Px_raw + ", expected " + eP[i].value;
    }
    if (check_E) CHECK_MESSAGE(badE == 0, cas << ": E differs from the table at " << badE << " samples, the first at " << firstE);
    if (check_P) CHECK_MESSAGE(badP == 0, cas << ": P_x differs from the table at " << badP << " samples, the first at " << firstP);
}

struct InplaceRun {
    History hist;
    std::vector<Sample> off;
};
const InplaceRun& inplace_run(l3::Op op) {
    static std::map<int, InplaceRun> cache;
    auto it = cache.find(static_cast<int>(op));
    if (it != cache.end()) return it->second;
    P2Program prog(op, l3::Variant::inplace);
    auto drv = prog.driver();
    const l3::PoisCase pc = p2_case();
    InplaceRun r;
    r.hist = run_p2(*drv, pc);
    const std::uint64_t stop = r.hist.h.back().t;
    drv->set_parameter("body_force", {0.0, 0.0, 0.0});
    for (std::uint64_t k = 1; k <= 100; ++k) {
        drv->run(1000, "lean");
        r.off.push_back(sample_of(*drv, pc, stop + 1000 * k));
    }
    return cache.emplace(static_cast<int>(op), std::move(r)).first->second;
}

const char* op_case(l3::Op op) { return op == l3::Op::mrt_trt ? "P2_mrt_trt" : "P2_mrt_unity"; }

}

TEST_CASE("two-array P2 MRT" * doctest::test_suite("channel")) {
    announce_device();
    CaseCsv csv;
    for (const l3::Op op : {l3::Op::mrt_unity, l3::Op::mrt_trt}) {
        P2Program prog(op, l3::Variant::two_array);
        auto drv = prog.driver();
        const History r = run_p2(*drv, p2_case());
        MESSAGE("[m114 M1] two-array " << l3::name(op) << ": " << r.h.back().t << " steps (" << std::string(r.criterion ? "criterion met" : "step limit") << "), E = " << g17(r.h.back().E) << ", " << r.h.size() << " blocks read (u 1 024 B + sum_incoming 96 B each)");
        compare_history(csv, r, "M1M2", op_case(op), true, true);
    }
    csv.write("M1");
}

TEST_CASE("exact momentum per 1000 steps" * doctest::test_suite("channel")) {
    announce_device();
    CaseCsv csv;
    const InplaceRun& r = inplace_run(l3::Op::mrt_trt);
    MESSAGE("[m114 M2] in place, mrt_trt: " << r.hist.h.back().t << " steps (" << std::string(r.hist.criterion ? "criterion met" : "step limit") << "), E = " << g17(r.hist.h.back().E));
    compare_history(csv, r.hist, "M1M2", "P2_mrt_trt", false, true);
    csv.write("M2");
}

TEST_CASE("force off at the stop" * doctest::test_suite("channel")) {
    announce_device();
    CaseCsv csv;
    const Expected& ex = Expected::get();
    for (const l3::Op op : {l3::Op::mrt_trt, l3::Op::mrt_unity}) {
        const InplaceRun& r = inplace_run(op);
        const std::string cas = std::string(op_case(op)) + "_off";
        const std::uint64_t stop = r.hist.h.back().t;
        MESSAGE("[m114 M3] " << l3::name(op) << ": force switched off at the stop " << stop);
        std::vector<Sample> pick;
        pick.push_back(r.hist.h.back());
        for (const std::uint64_t k : {1u, 10u, 30u, 100u}) pick.push_back(r.off[k - 1]);
        for (const Sample& s : pick) {
            const std::string* eP = ex.at("M3", cas, "Px_raw_2m62", s.t);
            const std::string* eU = ex.at("M3", cas, "u_max", s.t);
            REQUIRE_MESSAGE((eP != nullptr && eU != nullptr), "c2_expected has no M3 row at t = " << s.t << " for " << cas);
            const bool okP = s.Px_raw == *eP, okU = same_as(s.umax, *eU);
            csv.row(cas, s.t, "Px_raw_2m62", s.Px_raw, *eP, okP ? "identical" : "DIFFERENT");
            csv.row(cas, s.t, "u_max", g17(s.umax), *eU, okU ? "identical" : "DIFFERENT");
            INFO(cas << " at t = " << s.t << " (stop + " << s.t - stop << "): P_x measured " << s.Px_raw << ", expected " << *eP << "; u_max measured " << g17(s.umax) << ", expected " << *eU);
            CHECK(okP);
            CHECK(okU);
        }
        for (const Sample& s : r.off) csv.row(cas, s.t, "Px_all_blocks", s.Px_raw, "", "measured");
        const double ratio = std::fabs(pick.back().Px) / std::fabs(pick.front().Px);
        INFO(cas << ": P_x(stop + 100 000) / P_x(stop) = " << g17(ratio) << " (port 3.1e-5)");
        csv.row(cas, pick.back().t, "Px_end_over_Px_stop", g17(ratio), "<1e-4", ratio < 1e-4 ? "below" : "ABOVE");
        CHECK(ratio < 1e-4);
    }
    csv.write("M3");
}

TEST_CASE("force term in binary64" * doctest::test_suite("channel")) {
    announce_device();
    CaseCsv csv;
    std::optional<P2Program> prog;
    {
        std::optional<sm::BuiltModel> probe;
        if (!try_build("M4", P2Program::make_cfg(p2_config(l3::Op::mrt_trt, l3::Variant::inplace), "collision.mrt.d2q9_force64"), probe)) return;
        prog.emplace(l3::Op::mrt_trt, l3::Variant::inplace, "collision.mrt.d2q9_force64");
    }
    MESSAGE("[m114 M4] `double` accepted in collision.mrt.d2q9_force64 on " << be::test_device().info().name);
    auto drv = prog->driver();
    const History r = run_p2(*drv, p2_case());
    MESSAGE("[m114 M4] force64 mrt_trt: " << r.h.back().t << " steps (" << std::string(r.criterion ? "criterion met" : "step limit") << "), E = " << g17(r.h.back().E) << " (port 7.4722e-06 after 198 000)");
    compare_history(csv, r, "M4", "P2_mrt_trt_force64", true, false);
    csv.write("M4");
}

TEST_CASE("force perturbed by 3e-4" * doctest::test_suite("channel")) {
    announce_device();
    CaseCsv csv;
    constexpr double kScale = 1.0003;
    P2Program prog(l3::Op::mrt_unity, l3::Variant::inplace);
    auto drv = prog.driver(kScale);
    const l3::PoisCase pc = p2_case(kScale);
    for (std::uint64_t t = 0; t < 500000; t += 1000) drv->run(1000, "lean");
    const std::vector<float> u = turbolbm_m09b::floats_of(drv->read("u"));
    const double E = l3::magnitude_error(u, 2 * kR + 2, 2, pc.cells, pc.ua);
    REQUIRE(drv->step() == 500000);
    const std::string* e = Expected::get().at("M5", "P2_mrt_unity_f1.0003", "E", 500000);
    REQUIRE(e != nullptr);
    std::string thr = "n/a";
    try {
        thr = g17(l3::frozen("P2/mrt_unity/f32").threshold);
    } catch (const std::exception&) {
    }
    MESSAGE("[m114 M5] MRT unity, force x " << g17(kScale) << ", 500 000 steps: E = " << g17(E) << " (port " << *e << "); frozen threshold of the unperturbed row " << thr << "; report only, no threshold judgement");
    csv.row("P2_mrt_unity_f1.0003", 500000, "E", g17(E), *e, same_as(E, *e) ? "identical" : "DIFFERENT");
    INFO("M5: measured E " << g17(E) << ", expected " << *e);
    CHECK(same_as(E, *e));
    csv.write("M5");
}
