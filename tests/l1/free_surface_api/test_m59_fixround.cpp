#include "m59_rig.hpp"
#include "case_rig.hpp"
#include "sim/api/support.hpp"

using namespace turbolbm_m59;
namespace oc = turbolbm_case;

TEST_CASE("B1 mass_total under the strict policy") {
    World w;
    {
        ol::Options o = options_of(w);
        o.policy = "strict";
        ol::Simulation s(std::move(o));
        declare(s, w);
        s.run(6);
        const auto t = catch_error([&] { (void)mass_of(s); });
        CHECK(t.thrown);
        CHECK_MESSAGE(has(t.message, "ARCH-9"), t.message);
    }
    ol::Simulation a = make(w);
    a.run(6);
    const Mass ma = mass_of(a);
    ol::Options o = options_of(w);
    o.policy = "strict";
    ol::Simulation c(std::move(o));
    declare(c, w);
    c.output_fields(out_dir("m59_b1").string(), {"rho"}, 6);
    c.run(6);
    const Mass mc = mass_of(c);
    CHECK(bits(mc.mass) == bits(ma.mass));
    CHECK(bits(mc.fluid_mass) == bits(ma.fluid_mass));
    CHECK(mc.n_f == ma.n_f);
    CHECK(mc.n_i == ma.n_i);
    CHECK(mc.n_g == ma.n_g);
}

TEST_CASE("B1 20 mass_total calls transfer less than one field of rho") {
    World w;
    ol::Simulation s = make(w);
    s.run(6);
    (void)mass_of(s);
    const auto dev = turbolbm::sim::api::open_device(turbolbm_test::test_devices());
    std::uint64_t used = 0;
    for (int i = 0; i < 20; ++i) {
        s.run(1);
        const std::uint64_t before = dev->transfer_stats().to_host_bytes;
        (void)mass_of(s);
        used += dev->transfer_stats().to_host_bytes - before;
    }
    const std::uint64_t one_field = static_cast<std::uint64_t>(w.shape[0]) * w.shape[1] * w.shape[2] * sizeof(float);
    CHECK_MESSAGE(used < one_field, "20 calls moved " << used << " bytes to the host; one field of rho is " << one_field);
}

TEST_CASE("B2 a curvature read in the middle of a run changes nothing") {
    World w;
    w.curvature = true;
    ol::Simulation a = make(w), b = make(w);
    a.run(6);
    b.run(6);
    (void)a.field_host("curvature");
    (void)curv_of(a, 0.0);
    a.run(6);
    b.run(6);
    CHECK(same(snap(a), snap(b)));
    CHECK(turbolbm_api::same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
    CHECK(turbolbm_api::same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
    CHECK(bits(mass_of(a).mass) == bits(mass_of(b).mass));
}

TEST_CASE("B3 host writes are refused on two blocks and the phase view equals the one-block view") {
    World w;
    w.blocks = {2, 1, 1};
    ol::Simulation s = make(w);
    World w1;
    ol::Simulation one = make(w1);
    CHECK(phase_of(s) == phase_of(one));
    s.run(9);
    one.run(9);
    CHECK(phase_of(s) == phase_of(one));
    const std::size_t es_cells = static_cast<std::size_t>(w.shape[0]) * w.shape[1] * w.shape[2];
    for (const char* name : {"fill_level", "celltype", "mass", "excess_mass", "phase"}) {
        const Snap before = snap(s);
        const Mass mb = mass_of(s);
        const ol::FieldArray base = s.field_host(name);
        ol::FieldArray edited = base;
        const std::size_t es = base.bytes.size() / es_cells;
        edited.bytes[lin(w.shape, 7, 5, 4) * es] ^= std::byte{1};
        const auto t = catch_error([&] { s.field_upload(name, base, edited); });
        REQUIRE_MESSAGE(t.thrown, name << ": accepted");
        CHECK_MESSAGE(has(t.message, "FS-4"), name << ": " << t.message);
        CHECK_MESSAGE(has(t.message, "after finalisation is refused"), name << ": " << t.message);
        CHECK_MESSAGE(same(before, snap(s)), name);
        CHECK(bits(mass_of(s).mass) == bits(mb.mass));
    }
}

TEST_CASE("B4 op on a fill entry without with is refused naming fill.op") {
    const std::string dir = out_dir("m59_b4_op").string();
    const fs::path d(dir);
    std::string text = oc::replace_all(oc::read_text(oc::data_dir() / "m5_9_free_surface_keys.toml"), "\r", "");
    text = oc::replace_all(text, "@MODULES@", (fs::path(TURBOLBM_SOURCE_DIR) / "modules").generic_string());
    const std::string needle = "radius = 3.5\nsi = false\n";
    REQUIRE(text.find(needle) != std::string::npos);
    oc::write_text(d / "mut.toml", oc::replace_all(text, needle, "radius = 3.5\nsi = false\nop = \"union\"\n"));
    const auto t = catch_error([&] { (void)turbolbm::sim::cases::load_case(d / "mut.toml"); });
    REQUIRE(t.thrown);
    CHECK_MESSAGE(has(t.message, "fill.op"), t.message);
    CHECK_MESSAGE(has(t.message, "mut.toml"), t.message);
    CHECK_MESSAGE(has(t.message, "line "), t.message);
}
