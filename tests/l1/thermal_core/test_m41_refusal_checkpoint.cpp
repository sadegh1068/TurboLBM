#include <ostream>

#include <doctest/doctest.h>

#include <filesystem>
#include <span>
#include <string>

#include "base/error.hpp"
#include "modules_core/m08_output.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"
#include "thermal_rig.hpp"

using namespace turbolbm_m41;
namespace ck = turbolbm::sim::ckpt;

namespace {

Setup cp_setup(double T_ref) {
    Setup s;
    s.d3 = true;
    s.box = {8, 6, 6};
    s.T_ref = s.T0 = T_ref;
    s.tau_T = 0.8;
    s.beta = 0.01;
    s.gravity = {0.0, 0.0, -0.5};
    s.body_force = {1e-5, -2e-5, 1.5e-5};
    return s;
}

ck::Meta meta_of(const sm::BuiltModel& b, const sm::RawState& st) {
    ck::Meta m;
    m.code_version = "turbolbm-test 0.0.1";
    m.step = st.step;
    m.config = b.config;
    m.shape = b.config.block.owned;
    ck::BlockPlace bp;
    bp.index = 0;
    bp.owned = b.config.block.owned;
    bp.offset = {0, 0, 0};
    bp.split = b.config.block.split;
    bp.halo = b.config.block.halo;
    m.partition = {bp};
    m.celltype_table = ck::celltype_to_toml(b.registry.celltypes);
    return m;
}

std::size_t raw_diff(const sm::RawState& a, const sm::RawState& b) {
    REQUIRE(a.fields.size() == b.fields.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.fields.size(); ++i) {
        REQUIRE(a.fields[i].first == b.fields[i].first);
        REQUIRE(a.fields[i].second.size() == b.fields[i].second.size());
        for (std::size_t k = 0; k < a.fields[i].second.size(); ++k) d += a.fields[i].second[k] != b.fields[i].second[k] ? 1u : 0u;
    }
    return d;
}

bool has_field(const sm::RawState& st, const std::string& name) {
    for (const auto& f : st.fields)
        if (f.first == name) return true;
    return false;
}

}

TEST_CASE("a thermal set with reflect = implicit walls is refused at assembly naming its requirement code") {
    for (const bool d3 : {true, false}) {
        Setup s = cp_setup(1.0);
        s.d3 = d3;
        s.box = d3 ? std::array<std::uint32_t, 3>{8, 6, 6} : std::array<std::uint32_t, 3>{10, 8, 1};
        if (!d3) {
            s.gravity = {0.0, -0.5, 0.0};
            s.body_force[2] = 0.0;
        }
        md::ModelConfig cfg = config_of(s);
        cfg.wall = md::WallMode::implicit;
        std::string what;
        try {
            sm::BuiltModel b = sm::build_model(be::test_device(), modules(), cfg);
        } catch (const turbolbm::Error& e) {
            what = e.what();
        }
        INFO((d3 ? "D3Q19 + D3Q7" : "D2Q9 + D2Q5"));
        REQUIRE(!what.empty());
        CHECK(what.find("EXT-37") != std::string::npos);
        CHECK_NOTHROW((void)sm::BuiltModel(sm::build_model(be::test_device(), modules(), config_of(s))));
    }
}

TEST_CASE("a checkpoint of a thermal run restores bit-identically (f, g, T) and continues identically; another T_ref is refused naming its requirement code") {
    const Setup s = cp_setup(293.15);
    const State st = random_state(s, 20261123u, 0.10);

    Sim a(s);
    a.load(st);
    a.drv.setup();
    a.drv.run(7, "lean");
    const sm::RawState raw = a.drv.raw_state();
    REQUIRE(raw.step == 7);
    CHECK(has_field(raw, "g"));
    CHECK(has_field(raw, "T"));
    CHECK(has_field(raw, "f"));

    const std::filesystem::path root = turbolbm_m08::output_dir("m41_checkpoint") / "ckpt";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    ck::write(root, meta_of(a.built, raw), std::span<const sm::RawState>(&raw, 1), a.built.registry.fields, 1);
    const ck::Loaded loaded = ck::read(root);
    REQUIRE(loaded.states.size() == 1);
    CHECK(raw_diff(raw, loaded.states[0]) == 0);

    Sim b(s);
    b.load(st);
    b.drv.setup();
    b.drv.restore(loaded.states[0]);
    CHECK(b.drv.step() == 7);
    CHECK(raw_diff(raw, b.drv.raw_state()) == 0);
    CHECK(differing(a.drv.incoming("g"), b.drv.incoming("g")) == 0);
    CHECK(differing(a.read_floats("T"), b.read_floats("T")) == 0);

    a.drv.run(10, "lean");
    b.drv.run(10, "lean");
    CHECK(differing(a.drv.incoming("g"), b.drv.incoming("g")) == 0);
    CHECK(differing(a.drv.incoming("f"), b.drv.incoming("f")) == 0);
    CHECK(differing(a.read_floats("T"), b.read_floats("T")) == 0);

    Sim c(s);
    c.load(st);
    c.drv.setup();
    c.drv.run(3, "lean");
    c.drv.run(10, "lean");
    CHECK(differing(a.drv.incoming("g"), c.drv.incoming("g")) > 0);

    CHECK_NOTHROW(ck::check_same_config(loaded.meta.config, a.built.config));
    md::ModelConfig other = a.built.config;
    other.params["T_ref"] = md::ParamValue{{293.0}, false};
    std::string what;
    try {
        ck::check_same_config(loaded.meta.config, other);
    } catch (const turbolbm::Error& e) {
        what = e.what();
    }
    REQUIRE(!what.empty());
    CHECK(what.find("EXT-36") != std::string::npos);
    CHECK(what.find("T_ref") != std::string::npos);
}
