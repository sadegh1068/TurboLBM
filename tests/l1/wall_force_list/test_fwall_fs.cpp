#include "fwall_rig.hpp"

#include "free_surface_init/fs_setup_rig.hpp"

using namespace turbolbm_fwall;

namespace {

std::vector<std::byte> fs_words(const md::ModelRegistry& reg, const turbolbm_m54::Case& c) {
    const md::BitGroup* k = reg.celltypes.find("kind");
    const md::BitGroup* u = reg.celltypes.find("user");
    REQUIRE(k != nullptr);
    REQUIRE(u != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::byte> out(c.kind.size() * w);
    for (std::size_t n = 0; n < c.kind.size(); ++n) {
        std::uint32_t code = k->code("fluid");
        if (c.kind[n] == turbolbm::test::m54::FsKind::wall) {
            const std::array<std::uint32_t, 3> p = turbolbm::test::m54::coords_of(c.dims, n);
            const bool box = p[0] == 0 || p[1] == 0 || p[2] == 0 || p[0] + 1 == c.dims[0] || p[1] + 1 == c.dims[1] || p[2] + 1 == c.dims[2];
            code = k->code("wall") | u->code(box ? "u2" : "u1");
        }
        std::memcpy(&out[n * w], &code, w);
    }
    return out;
}

struct FsSide {
    sm::BuiltModel built;
    sm::Driver drv;
    FsSide(const md::ModelConfig& cfg, sm::ForcePass p)
        : built(sm::build_model(be::test_device(), m13::modules(), cfg)), drv(be::test_device(), built, turbolbm_m12b::computed_schedule(m13::modules(), built), pass_options(p)) {}
    void load(const turbolbm_m54::Case& c) {
        drv.write_field("celltype", fs_words(built.registry, c));
        drv.write_field("rho", turbolbm_m54::bytes_of_f32(c.rho));
        drv.write_field("u", turbolbm_m54::bytes_of_f32(c.u));
        drv.write_field("fill_level", turbolbm_m54::bytes_of_f32(c.phi_in));
        drv.setup();
    }
};

}

TEST_CASE("C12 free surface: fwall_f equals force_f bit for bit (only updated fluid ends count)") {
    const turbolbm_m54::Case c = turbolbm_m54::make_case();
    md::ModelConfig cfg = turbolbm_m54::fs_config(c.dims);
    cfg.modules.push_back("observe.force");
    cfg.modules.push_back("observe.force_wall");
    FsSide a(cfg, sm::ForcePass::automatic), b(cfg, sm::ForcePass::full);
    a.load(c);
    b.load(c);
    REQUIRE(a.drv.force_pass_kind("f") == "fwall");
    REQUIRE(b.drv.force_pass_kind("f") == "full");
    const std::vector<sm::ForceBody> bodies = {by_user(1, {6.5, 1.5, 1.5}), by_user(2, {7.0, 6.0, 5.0})};
    const sm::ForceSeries ser = turbolbm_m19b::ser_series("f", bodies, 0, 2, 3);
    const std::size_t sa = a.drv.add_force_series(ser), sb = b.drv.add_force_series(ser);
    Csv csv("c12_free_surface");
    bool same = true;
    std::uint64_t links = 0;
    double load = 0.0;
    for (std::uint64_t T = 0; T <= 12; ++T) {
        if (T > 0) {
            a.drv.run(1, "writing");
            b.drv.run(1, "writing");
        }
        const ForceResults ra = a.drv.forces("f", bodies), rb = b.drv.forces("f", bodies);
        same = compare(ra, rb, bodies.size(), csv, static_cast<std::size_t>(T)) && same;
        links += links_of(rb);
        load = std::max(load, max_load(rb));
        REQUIRE(rb[0].links > 0);
    }
    const ForceResults ta = a.drv.take_force_series(sa), tb = b.drv.take_force_series(sb);
    CHECK(ta.size() == 6 * bodies.size());
    CHECK(compare(ta, tb, bodies.size(), csv, 100));
    MESSAGE("free surface: links " << links << ", max |F| " << load);
    CHECK(same);
    CHECK(load > 1e-6);
    std::string first;
    CHECK(same_state(a.drv.raw_state(), b.drv.raw_state(), &first));
    INFO("first difference: " << first);
}
