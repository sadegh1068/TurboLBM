#include <doctest/doctest.h>

#include <cmath>
#include <string>
#include <vector>

#include "m114c_rig.hpp"

using namespace m114;

namespace {

constexpr std::uint64_t kDt = 1000, kEnd = 10000;
constexpr double kLambda[3] = {1.0 / 12.0, 0.1875, 0.25};
const char* const kLambdaName[3] = {"1/12", "3/16", "1/4"};

PropRow row_of(Lat l, Op o) { return PropRow{l, o, Store::f32}; }

void check_closed_form(CaseCsv& csv, const std::string& cas, const Series& s, double rate, std::uint64_t a, std::uint64_t b, double rel_tol) {
    const double slope = s.slope(a, b);
    const double closed = closed_form_slope(rate, s);
    const double ratio = slope / closed;
    INFO(cas << ": slope over " << a << ".." << b << " = " << g17(slope) << ", closed form rate " << g17(rate) << " x 2^-27 |P(0)| / (0.05 M(0)) = " << g17(closed) << ", ratio " << g17(ratio));
    csv.row(cas, b, "slope_over_closed_form", g17(ratio), "1", std::fabs(ratio - 1.0) < rel_tol ? "within" : "OUTSIDE");
    CHECK(std::fabs(ratio - 1.0) < rel_tol);
}
void check_below(CaseCsv& csv, const std::string& cas, const Series& s, std::uint64_t a, std::uint64_t b, double limit) {
    const double slope = std::fabs(s.slope(a, b));
    INFO(cas << ": |slope| over " << a << ".." << b << " = " << g17(slope) << ", limit " << g17(limit));
    csv.row(cas, b, "abs_slope", g17(slope), "<" + g17(limit), slope < limit ? "below" : "ABOVE");
    CHECK(slope < limit);
}

void check_against_table_slope(CaseCsv& csv, const std::string& test, const std::string& cas, const Series& s, double rel_tol) {
    const double want = table_slope(test, cas, "momentum_drift", 1000, 10000);
    const double got = s.slope(1000, 10000);
    const double rel = got / want - 1.0;
    MESSAGE("[m114 " << test << "] " << cas << ": slope over 1000..10000 " << g17(got) << ", port " << g17(want) << ", relative difference " << g17(rel));
    INFO(cas << ": slope over 1000..10000 " << g17(got) << ", port " << g17(want) << ", relative difference " << g17(rel));
    csv.row(cas, 10000, "slope", g17(got), g17(want), std::fabs(rel) < rel_tol ? "within" : "OUTSIDE");
    CHECK(std::fabs(rel) < rel_tol);
}

void write_series(CaseCsv& csv, const Series& s, const std::string& cas, const std::string& quantity) {
    for (std::size_t i = 0; i < s.t.size(); ++i) csv.row(cas, s.t[i], quantity, g17(s.value[i]), "", "measured");
}

std::vector<double> mrt_q_free(const turbolbm::Lattice& lat, const std::vector<double>& s) {
    const std::span<const std::int8_t> m = md::mrt_matrix(lat);
    const std::size_t q = static_cast<std::size_t>(lat.q);
    std::vector<double> out(q * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
        double n = 0.0;
        for (std::size_t i = 0; i < q; ++i) n += static_cast<double>(m[j * q + i]) * m[j * q + i];
        for (std::size_t a = 0; a < q; ++a)
            for (std::size_t b = 0; b < q; ++b) out[a * q + b] += m[j * q + a] * (s[j] / n) * m[j * q + b];
    }
    return out;
}

void require_w64_lattice(Lat lat) {
    if (lat != Lat::d2q9 && lat != Lat::d3q19)
        throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "m114: the exact-weight (W64) module copies exist for D2Q9 and D3Q19 only");
}

}

TEST_CASE("run 1 D2Q9 momentum box drift SRT TRT MRT" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d2q9, Op::srt), false));
        const Series s = momentum_series(b, row_of(Lat::d2q9, Op::srt), 0, kDt, kEnd);
        sums += s.sums;
        compare_bit_identical(csv, s, "run1", "d2q9_srt", "momentum_drift");
        check_closed_form(csv, "d2q9_srt", s, float_omega(), 1000, 10000, 0.01);
    }
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d2q9, Op::trt), false));
        for (int i = 0; i < 3; ++i) {
            const std::string cas = std::string("d2q9_trt_") + kLambdaName[i];
            const Series s = momentum_series(b, row_of(Lat::d2q9, Op::trt), 0, kDt, kEnd, [&](sm::Driver& d) { d.set_parameter("trt_lambda", {kLambda[i]}); });
            sums += s.sums;
            compare_bit_identical(csv, s, "run1", cas, "momentum_drift");
            check_closed_form(csv, cas, s, float_omega_minus(kLambda[i]), 1000, 10000, 0.01);
        }
    }
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d2q9, Op::mrt), false));
        for (int i = 0; i < 3; ++i) {
            const std::string cas = i == 1 ? "d2q9_mrt_trt" : std::string("d2q9_mrt_trt_") + kLambdaName[i];
            md::MrtRates rates;
            rates.omega = turbolbm_l2::kOmega;
            rates.lambda = kLambda[i];
            const std::vector<double> q = md::mrt_collision_matrix(turbolbm::lattice("d2q9"), rates);
            const Series s = momentum_series(b, row_of(Lat::d2q9, Op::mrt), 0, kDt, kEnd, [&](sm::Driver& d) { d.set_parameter("mrt_q", q); });
            sums += s.sums;
            compare_bit_identical(csv, s, "run1", cas, "momentum_drift");
            check_below(csv, cas, s, 1000, 10000, 1e-10);
        }
    }
    MESSAGE("[m114 run 1] 7 rows, " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("run1");
}

TEST_CASE("run 2b MRT fragment with SRT rates" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    for (const Lat lat : {Lat::d2q9, Lat::d3q19}) {
        const turbolbm::Lattice& L = turbolbm_l2::lattice_of(lat);
        const std::span<const md::MrtMoment> kinds = md::mrt_moments(L);
        std::vector<double> rates(static_cast<std::size_t>(L.q), turbolbm_l2::kOmega);
        for (std::size_t j = 0; j < rates.size(); ++j)
            if (kinds[j] == md::MrtMoment::conserved) rates[j] = 0.0;
        md::ModelConfig cfg = turbolbm_l2::prop_config(row_of(lat, Op::mrt), false);
        cfg.params["mrt_q"] = md::ParamValue{mrt_q_free(L, rates), false};
        sm::BuiltModel b = build(cfg);
        const std::string cas = std::string(lat == Lat::d2q9 ? "d2q9" : "d3q19") + "_mrt_srt_rates";
        const Series s = momentum_series(b, row_of(lat, Op::mrt), 0, kDt, kEnd);
        sums += s.sums;
        compare_bit_identical(csv, s, "run2b", cas, "momentum_drift");
        check_below(csv, cas, s, 1000, 10000, 1e-11);
    }
    MESSAGE("[m114 run 2b] 2 rows (D2Q9, D3Q19), " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("run2b");
}

TEST_CASE("run 2 binary64 probe with float weights" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    struct Row {
        Lat lat;
        Op op;
        const char* module;
        const char* cas;
    };
    const Row rows[] = {{Lat::d2q9, Op::srt, "collision.srt_f64probe", "d2q9_srt_store_only"},
                        {Lat::d2q9, Op::trt, "collision.trt_f64probe", "d2q9_trt_store_only"},
                        {Lat::d3q19, Op::srt, "collision.srt_f64probe", "d3q19_srt_store_only"}};
    for (const Row& r : rows) {
        std::optional<sm::BuiltModel> b;
        if (!try_build("run 2", with_collision(turbolbm_l2::prop_config(row_of(r.lat, r.op), false), r.module), b)) return;
        MESSAGE("[m114 run 2] `double` accepted in " << std::string(r.module) << " on " << be::test_device().info().name);
        const Series s = momentum_series(*b, row_of(r.lat, r.op), 0, kDt, kEnd);
        sums += s.sums;
        write_series(csv, s, r.cas, "momentum_drift");
        check_against_table_slope(csv, "run2", r.cas, s, 0.01);
    }
    MESSAGE("[m114 run 2] 3 rows, " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("run2");
}

TEST_CASE("run 2c binary64 probe with exact weights" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    struct Row {
        Lat lat;
        Op op;
        const char* module;
        const char* cas;
    };
    const Row rows[] = {{Lat::d2q9, Op::srt, "collision.srt_f64probe_w64", "d2q9_srt_store_only_w64"},
                        {Lat::d2q9, Op::trt, "collision.trt_f64probe_w64", "d2q9_trt_store_only_w64"},
                        {Lat::d3q19, Op::srt, "collision.srt_f64probe_w64", "d3q19_srt_store_only_w64"}};
    for (const Row& r : rows) {
        require_w64_lattice(r.lat);
        std::optional<sm::BuiltModel> b;
        if (!try_build("run 2c", with_collision(turbolbm_l2::prop_config(row_of(r.lat, r.op), false), r.module), b)) return;
        MESSAGE("[m114 run 2c] `double` accepted in " << std::string(r.module) << " on " << be::test_device().info().name);
        const Series s = momentum_series(*b, row_of(r.lat, r.op), 0, kDt, kEnd);
        sums += s.sums;
        write_series(csv, s, r.cas, "momentum_drift");
        compare_bit_identical(csv, s, "run2c", r.cas, "momentum_drift");
        check_below(csv, r.cas, s, 1000, 10000, 1e-10);
        const double want = table_slope("run2c", r.cas, "momentum_drift", 1000, 10000);
        MESSAGE("[m114 run 2c] " << std::string(r.cas) << ": |slope| " << g17(std::fabs(s.slope(1000, 10000))) << " (port " << g17(std::fabs(want)) << ")");
    }
    MESSAGE("[m114 run 2c] 3 rows, " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("run2c");
}

TEST_CASE("run 3 D3Q19 box" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d3q19, Op::srt), false));
        const Series s = momentum_series(b, row_of(Lat::d3q19, Op::srt), 0, kDt, kEnd);
        sums += s.sums;
        compare_bit_identical(csv, s, "run3", "d3q19_srt", "momentum_drift");
        check_closed_form(csv, "d3q19_srt", s, float_omega(), 0, 2000, 0.005);
    }
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d3q19, Op::trt), false));
        const Series s = momentum_series(b, row_of(Lat::d3q19, Op::trt), 0, kDt, kEnd);
        sums += s.sums;
        compare_bit_identical(csv, s, "run3", "d3q19_trt_3/16", "momentum_drift");
        check_closed_form(csv, "d3q19_trt_3/16", s, float_omega_minus(0.1875), 0, 2000, 0.005);
    }
    {
        sm::BuiltModel b = build(turbolbm_l2::prop_config(row_of(Lat::d3q19, Op::mrt), false));
        const Series s = momentum_series(b, row_of(Lat::d3q19, Op::mrt), 0, kDt, kEnd);
        sums += s.sums;
        compare_bit_identical(csv, s, "run3", "d3q19_mrt_trt", "momentum_drift");
        check_below(csv, "d3q19_mrt_trt", s, 1000, 10000, 1e-10);
    }
    MESSAGE("[m114 run 3] 3 rows, " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("run3");
}

TEST_CASE("mass box D from the unrounded sum" * doctest::test_suite("bias")) {
    announce_device();
    CaseCsv csv;
    std::size_t sums = 0;
    const PropRow row = row_of(Lat::d3q19, Op::srt);
    sm::BuiltModel prod = build(turbolbm_l2::prop_config(row, false));
    std::optional<sm::BuiltModel> copy;
    const bool have_copy = try_build("Q25", with_collision(turbolbm_l2::prop_config(row, false), "collision.srt_rho_unrounded"), copy);
    for (const int seed : {0, 3}) {
        const std::string tag = "d3q19_srt_seed" + std::to_string(seed);
        {
            const Series s = mass_series(prod, row, seed, kDt, kEnd);
            sums += s.sums;
            compare_bit_identical(csv, s, "q25", tag + "_frag", "mass_drift");
        }
        if (have_copy) {
            const Series s = mass_series(*copy, row, seed, kDt, kEnd);
            sums += s.sums;
            compare_bit_identical(csv, s, "q25", tag + "_rho_unrounded", "mass_drift");
        }
    }
    MESSAGE("[m114 Q25] 2 seeds x 2 programs, " << sums << " sum_incoming calls of 96 bytes = " << sums * 96 << " bytes read in all; no other read");
    csv.write("q25");
}

TEST_CASE("W64 copies refuse a lattice other than D2Q9 and D3Q19" * doctest::test_suite("bias")) {
    CHECK_NOTHROW(require_w64_lattice(Lat::d2q9));
    CHECK_NOTHROW(require_w64_lattice(Lat::d3q19));
    CHECK_THROWS_AS(require_w64_lattice(Lat::d3q15), turbolbm::Error);
    CHECK_THROWS_AS(require_w64_lattice(Lat::d3q27), turbolbm::Error);
}
