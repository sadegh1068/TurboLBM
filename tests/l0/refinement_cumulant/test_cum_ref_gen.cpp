#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <string>

#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"
#include "sim/refine/multilevel.hpp"

namespace rf = turbolbm::sim::refine;
namespace md = turbolbm::model;

namespace {

rf::CouplerSpec q27_spec() {
    rf::CouplerSpec sp;
    sp.lat = &turbolbm::lattice("d3q27");
    sp.shape_c = {16, 16, 16};
    sp.shape_f = {20, 20, 20};
    sp.lo = {4, 4, 4};
    sp.hi = {12, 12, 12};
    sp.pad_lo = {2, 2, 2};
    sp.pad_hi = {2, 2, 2};
    return sp;
}

std::size_t count(const std::string& s, const std::string& what) {
    std::size_t n = 0;
    for (std::size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
    return n;
}

void erase_all(std::string& s, const std::string& what) {
    for (std::size_t at = s.find(what); at != std::string::npos; at = s.find(what, at)) s.erase(at, what.size());
}

void erase_lines(std::string& s, const std::string& what) {
    for (std::size_t at = s.find(what); at != std::string::npos; at = s.find(what)) {
        const std::size_t b = s.rfind('\n', at) + 1;
        s.erase(b, s.find('\n', at) + 1 - b);
    }
}

}

TEST_CASE("level_bulk_rate and scale_model_config keep the bulk viscosity of every level") {
    CHECK(rf::level_bulk_rate(1.3, 0) == 1.3);
    CHECK(rf::level_bulk_rate(1.0, 1) == doctest::Approx(1.0 / 1.5).epsilon(1e-15));
    CHECK(rf::level_bulk_rate(1.0, 6) == doctest::Approx(1.0 / 32.5).epsilon(1e-15));
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q27");
    md::ModelConfig root;
    root.params["omega"] = md::ParamValue{{1.0 / 0.53}, false};
    for (const double w : {0.4, 1.0, 1.9}) {
        root.params["cum_omega_bulk"] = md::ParamValue{{w}, false};
        for (std::uint32_t l = 0; l < 5; ++l) {
            rf::PatchGeometry g;
            g.level = l;
            g.shape = {20, 20, 20};
            const md::ModelConfig c = rf::scale_model_config(root, lat, g, false, 0.01, "cumulant", std::nullopt, "", std::nullopt);
            const double got = c.params.at("cum_omega_bulk").v.at(0);
            CHECK(std::fabs((1.0 / got - 0.5) / (std::ldexp(1.0, static_cast<int>(l)) * (1.0 / w - 0.5)) - 1.0) < 1e-14);
            CHECK(got == rf::level_bulk_rate(w, l));
            CHECK(got > 0.0);
            CHECK(got < 2.0);
        }
    }
    root.params.erase("cum_omega_bulk");
    rf::PatchGeometry g;
    g.level = 1;
    g.shape = {20, 20, 20};
    CHECK(rf::scale_model_config(root, lat, g, false, 0.01, "srt", std::nullopt, "", std::nullopt).params.count("cum_omega_bulk") == 0u);
}

TEST_CASE("the coupler text: the cumulant collision adds the bulk relaxation times and the trace term, and nothing else") {
    for (const rf::LesMode les : {rf::LesMode::none, rf::LesMode::smagorinsky, rf::LesMode::wale}) {
        CAPTURE(static_cast<int>(les));
        rf::CouplerSpec sp = q27_spec();
        sp.les_mode = les;
        sp.les_cs = les == rf::LesMode::smagorinsky ? 0.1 : 0.0;
        const std::string plain = rf::generate_coupler_source(sp, 500);
        CHECK(plain.find('@') == std::string::npos);
        CHECK(plain.find("tau2_") == std::string::npos);
        CHECK(plain.find("cum_iso") == std::string::npos);
        sp.cumulant = true;
        const std::string cum = rf::generate_coupler_source(sp, 500);
        CHECK(cum.find('@') == std::string::npos);
        CHECK(count(cum, "(tau2_f / (2.0f * tau2_c) - neq_scale)") == 1u);
        CHECK(count(cum, "((2.0f * tau2_c) / tau2_f - neq_scale)") == 1u);
        std::string back = cum;
        erase_all(back, ",\n    const float tau2_c, const float tau2_f");
        erase_all(back, " + cum_iso * W[k] * (float)(CX[k] * CX[k] + CY[k] * CY[k] + CZ[k] * CZ[k] - 1)");
        erase_lines(back, "// CUMULANT:");
        erase_lines(back, "neq_tr");
        CHECK(back == plain);
        sp.trace_shear_ratio = true;
        CHECK(rf::generate_coupler_source(sp, 500) != cum);
    }
}
