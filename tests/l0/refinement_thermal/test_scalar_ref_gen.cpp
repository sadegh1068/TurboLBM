#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <regex>
#include <string>

#include "model/lattice/lattice.hpp"
#include "sim/refine/coupler.hpp"
#include "sim/refine/multilevel.hpp"

namespace rf = turbolbm::sim::refine;
namespace md = turbolbm::model;

namespace {

std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

rf::CouplerSpec pin_spec(const char* lat) {
    rf::CouplerSpec sp;
    const bool d2 = std::string(lat) == "d2q9";
    sp.lat = &turbolbm::lattice(lat);
    sp.shape_c = {16, 16, d2 ? 1u : 16u};
    sp.shape_f = {20, 20, d2 ? 1u : 20u};
    sp.lo = {4, 4, 0};
    sp.hi = {12, 12, d2 ? 1u : 12u};
    sp.pad_lo = {2, 2, d2 ? 0u : 2u};
    sp.pad_hi = sp.pad_lo;
    return sp;
}

struct Pin {
    const char* lat;
    std::uint64_t length, hash;
};
const Pin kPins[] = {
    {"d2q9", 23932ull, 0xf715add473b28336ull},
    {"d3q19", 24403ull, 0x5a1830190a19cfcaull},
};

}

TEST_CASE("the coupler source without a scalar set is byte-identical to the source before scalar sets") {
    for (const Pin& p : kPins) {
        CAPTURE(p.lat);
        const std::string s = rf::generate_coupler_source(pin_spec(p.lat), 500);
        CHECK(s.size() == p.length);
        CHECK(fnv1a(s) == p.hash);
        CHECK(s.find("G_Q") == std::string::npos);
        CHECK(s.find("REF_SCALAR") == std::string::npos);
    }
}

TEST_CASE("with D3Q7 and D2Q5 the text has the scalar tables and 1/c_sT^2") {
    struct C {
        const char* hydro;
        const char* scal;
        int inv_cs2;
    };
    for (const C c : {C{"d3q19", "d3q7", 4}, C{"d2q9", "d2q5", 3}}) {
        CAPTURE(c.scal);
        rf::CouplerSpec sp = pin_spec(c.hydro);
        sp.lat_g = &turbolbm::lattice(c.scal);
        sp.tauT_c = 0.6;
        sp.tauT_f = 0.7;
        sp.T_ref = 1.0;
        const std::string s = rf::generate_coupler_source(sp, 500);
        for (const char* name : {"G_Q", "G_CX", "G_CY", "G_CZ", "G_W", "G_SLOT_P0", "G_SLOT_P1", "G_DIR_P0", "G_DIR_P1", "G_INV_CS2", "T_REF"}) {
            CAPTURE(name);
            CHECK(s.find(name) != std::string::npos);
        }
        const std::regex re("G_INV_CS2[^0-9\\n]*([0-9.]+(?:e[+-]?[0-9]+)?)");
        std::smatch m;
        REQUIRE(std::regex_search(s, m, re));
        CHECK(std::fabs(std::stod(m[1].str()) - c.inv_cs2) < 1e-6);
        CHECK(s != rf::generate_coupler_source(pin_spec(c.hydro), 500));
        rf::CouplerSpec sf = sp;
        sf.g_neq_unscaled = true;
        CHECK(rf::generate_coupler_source(sf, 500) != s);
    }
}

TEST_CASE("scale_model_config scales tau_T like the shear rate and leaves omega and body_force as before") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    md::ModelConfig root;
    const double nu = 0.1, tauT0 = 0.6;
    root.params["omega"] = md::ParamValue{{1.0 / (0.5 + 3.0 * nu)}, false};
    root.params["tau_T"] = md::ParamValue{{tauT0}, false};
    root.params["body_force"] = md::ParamValue{{1e-4, 0.0, 0.0}, false};
    for (std::uint32_t level : {0u, 1u, 2u, 3u}) {
        CAPTURE(level);
        rf::PatchGeometry g;
        g.level = level;
        g.index = level;
        g.shape = {32, 32, 32};
        const md::ModelConfig c = rf::scale_model_config(root, lat, g, false, nu, "srt", std::nullopt, "", std::nullopt);
        const double s = static_cast<double>(1u << level);
        CHECK(c.params.at("tau_T").v[0] == doctest::Approx(0.5 + s * (tauT0 - 0.5)).epsilon(1e-12));
        CHECK(c.params.at("omega").v[0] == doctest::Approx(1.0 / (0.5 + 3.0 * nu * s)).epsilon(1e-12));
        CHECK(c.params.at("body_force").v[0] == doctest::Approx(1e-4 / s).epsilon(1e-12));
    }
    root.params.erase("tau_T");
    rf::PatchGeometry g1;
    g1.level = 1;
    g1.index = 1;
    g1.shape = {32, 32, 32};
    CHECK(rf::scale_model_config(root, lat, g1, false, nu, "srt", std::nullopt, "", std::nullopt).params.count("tau_T") == 0u);
}
