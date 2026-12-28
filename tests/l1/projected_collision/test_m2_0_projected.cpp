#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "m114c_rig.hpp"

using namespace m114;
namespace l3 = turbolbm_l3;

namespace {
PropRow row_of(Lat l, Op o) { return PropRow{l, o, Store::f32}; }
std::string projected(Op o) { return o == Op::srt ? "collision.srt_projected" : "collision.trt_projected"; }
}

TEST_CASE("projected collision: momentum box without the weight bias (D2Q9, SRT and TRT)") {
    for (const Op op : {Op::srt, Op::trt}) {
        const md::ModelConfig base = turbolbm_l2::prop_config(row_of(Lat::d2q9, op), false);
        sm::BuiltModel prod = build(base), proj = build(with_collision(base, projected(op)));
        const Series sp = momentum_series(prod, row_of(Lat::d2q9, op), 0, 1000, 10000);
        const Series sq = momentum_series(proj, row_of(Lat::d2q9, op), 0, 1000, 10000);
        const double closed = closed_form_slope(op == Op::srt ? float_omega() : float_omega_minus(0.1875), sp);
        INFO((op == Op::srt ? "SRT" : "TRT") << ": slope production " << g17(sp.slope(1000, 10000)) << " (closed form " << g17(closed) << "), projected " << g17(sq.slope(1000, 10000)) << ", drift at 10 000 " << g17(sq.at(10000)));
        CHECK(std::fabs(sp.slope(1000, 10000) / closed - 1.0) < 0.01);
        CHECK(std::fabs(sq.slope(1000, 10000)) < 1e-10);
        CHECK(sq.at(10000) < 1e-7);
    }
}

TEST_CASE("projected collision: mass box seed 3 (D3Q19 SRT)") {
    const md::ModelConfig base = turbolbm_l2::prop_config(row_of(Lat::d3q19, Op::srt), false);
    sm::BuiltModel prod = build(base), proj = build(with_collision(base, projected(Op::srt)));
    const Series sp = mass_series(prod, row_of(Lat::d3q19, Op::srt), 3, 1000, 10000);
    const Series sq = mass_series(proj, row_of(Lat::d3q19, Op::srt), 3, 1000, 10000);
    INFO("mass drift at 10 000: production " << g17(sp.at(10000)) << ", projected " << g17(sq.at(10000)));
    CHECK(std::fabs(sp.at(10000)) > 5e-7);
    CHECK(std::fabs(sq.at(10000)) < 1.2e-7);
}

TEST_CASE("projected collision: forced Poiseuille channel (TRT, 100 000 steps from rest)") {
    constexpr std::uint32_t kR = 63;
    const double f = 2.0 * (1.0 / 6.0) * 0.1 / (static_cast<double>(kR) * kR);
    const l3::PoisCase pc = l3::channel_case(kR, f, 1.0 / 6.0);
    std::ofstream out(turbolbm_m08::output_dir("m2_0") / "l1_channel.csv");
    out << "variant,t,mass_change,E\n";
    double mass[3] = {0.0, 0.0, 0.0}, E[3] = {1.0, 1.0, 1.0};
    const char* const variant[3] = {"production", "projected", "projected_without_pin"};
    const char* const module[3] = {"collision.trt", "collision.trt_projected", "collision.trt_proj"};
    for (int v = 0; v < 3; ++v) {
        l3::CaseConfig c;
        c.lat = l3::Lat::d2q9;
        c.op = l3::Op::trt;
        c.store = md::Elem::f32;
        c.variant = l3::Variant::inplace;
        c.box = {1, 2 * kR + 2, 1};
        c.force = true;
        c.tau = 1.0;
        c.body_force = {f, 0.0, 0.0};
        md::ModelConfig m = l3::l3_config(c);
        m.modules.insert(std::find(m.modules.begin(), m.modules.end(), std::string("output.fields")), "observe.sums");
        sm::BuiltModel built = build(with_collision(std::move(m), module[v]));
        auto d = driver_computed(built);
        l3::Init s = l3::make_init(l3::Lat::d2q9, 2 * kR + 2);
        const std::vector<std::uint8_t> kind = turbolbm_geom::channel_2d(kR, 1);
        for (std::size_t n = 0; n < kind.size(); ++n) s.kind[n] = kind[n];
        l3::load(*d, built, s);
        d->set_parameter("body_force", {f, 0.0, 0.0});
        d->setup();
        const sm::IncomingSums s0 = d->sum_incoming("f");
        for (std::uint64_t t = 10000; t <= 100000; t += 10000) {
            d->run(10000, "lean");
            mass[v] = turbolbm_l2::minus(d->sum_incoming("f").mass_raw, s0.mass_raw);
            E[v] = l3::magnitude_error(turbolbm_m09b::floats_of(d->read("u")), 2 * kR + 2, 2, pc.cells, pc.ua);
            out << variant[v] << "," << t << "," << g17(mass[v]) << "," << g17(E[v]) << "\n";
        }
    }
    INFO("at 100 000 steps: mass change " << g17(mass[0]) << " / " << g17(mass[1]) << " / " << g17(mass[2]) << ", E " << g17(E[0]) << " / " << g17(E[1]) << " / " << g17(E[2])
                                          << " (production / projected / without the pin)");
    CHECK(std::fabs(mass[0]) < 1e-6);
    CHECK(std::fabs(mass[1]) < 1e-6);
    CHECK(std::fabs(mass[2]) > 1e-4);
    CHECK(E[1] <= E[0]);
}

TEST_CASE("projected collision with the Smagorinsky model: the program assembles and runs (the fragment order of `after`)") {
    for (const Op op : {Op::srt, Op::trt}) {
        md::ModelConfig cfg = with_collision(turbolbm_l2::prop_config(row_of(Lat::d2q9, op), true), projected(op));
        cfg.modules.push_back("subgrid.smagorinsky");
        sm::BuiltModel b = build(cfg);
        auto d = driver_prototype(b);
        d->setup();
        d->run(10, "lean");
        CHECK(d->step() == 10u);
    }
}
