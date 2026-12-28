#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <vector>

#include "thermal_rig.hpp"

using namespace turbolbm_m41;

namespace {

const md::ModuleRegistry& registry_c() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() {
            reg.load_tree(turbolbm_m08::modules_root());
            reg.add(md::parse_manifest(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m4_1" / "scalar_c" / "module.toml"));
        }
    };
    static Holder h;
    return h.reg;
}

md::ModelConfig config_c(double C_ref) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "test.scalar_c", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.storage["h"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{{10, 8, 1}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.5}, false};
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    cfg.params["tau_C"] = md::ParamValue{{0.8}, false};
    cfg.params["C_ref"] = md::ParamValue{{C_ref}, false};
    return cfg;
}

struct CSim {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit CSim(double C_ref)
        : built(sm::build_model(be::test_device(), registry_c(), config_c(C_ref))), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(registry_c(), built)) {}
    void load(const State& st) {
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t w = md::elem_bytes(built.registry.celltypes.elem());
        std::vector<std::byte> ct(st.cells() * w);
        for (std::size_t n = 0; n < st.cells(); ++n) {
            const std::uint32_t word = st.wall[n] ? kind->code("wall") : 0u;
            std::memcpy(&ct[n * w], &word, w);
        }
        drv.write_field("celltype", ct);
        drv.write_field("rho", turbolbm_m09b::bytes_of(st.rho));
        drv.write_field("u", turbolbm_m09b::bytes_of(st.u));
        drv.write_field("C", turbolbm_m09b::bytes_of(st.T));
    }
};

Setup shape_of(double C_ref) {
    Setup s;
    s.d3 = false;
    s.box = {10, 8, 1};
    s.T_ref = s.T0 = C_ref;
    return s;
}

}

TEST_CASE("F4 a scalar set named h with field C (not g, T) on D2Q9: the rest state C = C_ref, u = 0 stays exactly zero") {
    const double C_ref = 0.8;
    const Setup s = shape_of(C_ref);
    State st(s, static_cast<float>(C_ref));
    for (std::uint32_t y = 0; y < s.box[1]; ++y)
        for (std::uint32_t x = 0; x < s.box[0]; ++x)
            if (y == 0 || y == s.box[1] - 1) st.wall[index_of(s, x, y, 0)] = 1;
    CSim sim(C_ref);
    sim.load(st);
    sim.drv.setup();
    sim.drv.run(20, "lean");
    CHECK(nonzero_count(sim.drv.incoming("h")) == 0);
    sim.drv.run(1, "writing");
    const std::vector<float> C = floats_of(sim.drv.read_field("C"));
    std::size_t off = 0;
    for (std::size_t n = 0; n < st.cells(); ++n)
        if (!st.wall[n] && bits_of(C[n]) != bits_of(static_cast<float>(C_ref))) ++off;
    CHECK(off == 0);
}

TEST_CASE("F4 the initial store of the set h reads the field C: own shifted equilibrium of C and u, reflected at wall links") {
    const double C_ref = 0.8;
    const Setup s = shape_of(C_ref);
    const State st = random_state(s, 20261124u, 0.10);
    CSim sim(C_ref);
    sim.load(st);
    sim.drv.setup();
    const std::vector<float> h = sim.drv.incoming("h");
    const turbolbm::Lattice& L = turbolbm::lattice("d2q5");
    const std::size_t N = st.cells();
    REQUIRE(h.size() == static_cast<std::size_t>(L.q) * N);
    double worst = 0.0;
    std::size_t checked = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (st.wall[n]) continue;
        const std::array<double, 3> u{st.u[n], st.u[N + n], 0.0};
        for (int k = 0; k < L.q; ++k) {
            const std::size_t src = shifted(s, n, L.c[static_cast<std::size_t>(k)], -1);
            const int use = (k > 0 && st.wall[src]) ? L.opp[static_cast<std::size_t>(k)] : k;
            worst = std::max(worst, std::fabs(static_cast<double>(h[static_cast<std::size_t>(k) * N + n]) - geq_sh(L, use, st.T[n], C_ref, u)));
            ++checked;
        }
    }
    MESSAGE("largest difference " << worst << " over " << checked << " loaded values");
    CHECK(worst <= 2e-6);
    CHECK(checked > 200);
}

TEST_CASE("F4 one step of the set h on the device: a uniform C = 1.3 at rest stays 1.3") {
    const double C_ref = 0.8;
    const Setup s = shape_of(C_ref);
    State st(s, 1.3f);
    CSim sim(C_ref);
    sim.load(st);
    sim.drv.setup();
    sim.drv.run(1, "lean");
    sim.drv.run(1, "writing");
    const std::vector<float> C = floats_of(sim.drv.read_field("C"));
    double worst = 0.0;
    for (const float c : C) worst = std::max(worst, std::fabs(static_cast<double>(c) - 1.3));
    CHECK(worst <= 1e-6);
    CHECK(sim.drv.step() == 2);
}
