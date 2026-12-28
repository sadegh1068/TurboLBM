#include <doctest/doctest.h>

#include <string>

#include "thermal_body_rig.hpp"

using namespace turbolbm_m45;
using turbolbm_m09b::bits_of;
using turbolbm_m09b::floats_of;

namespace {

template <class F>
std::string what_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}
bool has(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

Setup small_setup() {
    Setup s;
    s.d3 = false;
    s.box = {32, 24, 1};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    return s;
}

}

TEST_CASE("body<id>_T_w as a time table is refused naming its requirement code and \"constant\"; a constant value works and the covered cells hold it") {
    const Setup s = small_setup();
    BodyDecl b;
    b.thermal_kind = "fixed";
    b.T_w = 1.5;
    b.U = {0.0431, -0.0217, 0.0};
    const auto make = [&](Hand& h, Mover& mv, World& w, const std::vector<std::uint8_t>& old_m) {
        mv.stamp(w, old_m);
        mv.load(h.drv, w);
        h.drv.setup();
        h.drv.run(3, "lean");
    };
    {
        World w = random_world(s, 4531, 1.3f, 0.2f);
        Hand h(config_of(s, b));
        Mover mv(w, h.built.registry.celltypes, b);
        const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
        make(h, mv, w, old_m);
        sm::ParamTable table;
        table.times = {0.0, 100.0};
        table.values = {{1.5}, {1.8}};
        const std::string what = what_of([&] {
            h.drv.set_parameter("body1_T_w", table);
            h.drv.run(1, "lean");
            mv.move(h.drv, new_m);
        });
        INFO("message: " << what);
        CHECK_FALSE(what.empty());
        CHECK(has(what, "EXT-50"));
        CHECK(has(what, "constant"));
    }
    {
        World w = random_world(s, 4531, 1.3f, 0.2f);
        Hand h(config_of(s, b));
        Mover mv(w, h.built.registry.celltypes, b);
        const std::vector<std::uint8_t> old_m = bd::ball_mask(mv.c, 12.0, 12.0, 0.0, 4.0), new_m = bd::ball_mask(mv.c, 13.0, 12.0, 0.0, 4.0);
        make(h, mv, w, old_m);
        const Conv r = mv.convert(new_m);
        REQUIRE(r.cv.covered >= 3);
        CHECK_NOTHROW(h.drv.set_parameter("body1_T_w", std::vector<double>{1.7}));
        CHECK(mv.move(h.drv, new_m));
        const std::vector<float> T = floats_of(h.drv.read_field("T"));
        const float want = 1.7f;
        std::size_t bad = 0, covered = 0;
        for (std::size_t j = 0; j < r.cv.cells.size(); ++j)
            if (new_m[r.cv.cells[j]] != 0) {
                ++covered;
                bad += bits_of(T[r.cv.cells[j]]) != bits_of(want) ? 1u : 0u;
            }
        CHECK(covered >= 3);
        CHECK(bad == 0);
    }
}

TEST_CASE("a configured body<id>_T_w on a model without body.moving is refused at build naming the parameter; the model without it builds") {
    const Setup s = small_setup();
    turbolbm_m42::Extras x;
    x.moving = true;
    md::ModelConfig cfg = turbolbm_m42::config_of(s, x);
    CHECK(what_of([&] { sm::build_model(be::test_device(), turbolbm_m41::modules(), cfg); }).empty());
    cfg.params["body1_T_w"] = md::ParamValue{{1.5}, false};
    const std::string what = what_of([&] { sm::build_model(be::test_device(), turbolbm_m41::modules(), cfg); });
    INFO("message: " << what);
    CHECK_FALSE(what.empty());
    CHECK(has(what, "body1_T_w"));
}

TEST_CASE("host work of body_input_temperatures: one device-to-host transfer for any number of cells, the bytes proportional to the cells (4 and 100 prescribed cells)") {
    Setup s;
    s.d3 = false;
    s.box = {128, 24, 1};
    s.omega = 1.25;
    s.tau_T = 0.8;
    s.T0 = s.T_ref = 1.0;
    BodyDecl b;
    b.U = {0.0431, -0.0217, 0.0};
    World w = random_world(s, 4532, 1.3f, 0.2f);
    for (std::uint32_t x = 0; x < 128; ++x) {
        const std::size_t n = turbolbm_m41::index_of(s, x, 0, 0);
        w.kind[n] = "equilibrium";
        w.tkind[n] = "fixed";
        w.T[n] = 1.9f + 0.001f * static_cast<float>(x);
        w.set_u(n, {0.02, 0.0, 0.0});
    }
    Hand h(config_of(s, b, true));
    Mover mv(w, h.built.registry.celltypes, b);
    mv.stamp(w, bd::ball_mask(mv.c, 40.0, 12.0, 0.0, 4.0));
    mv.load(h.drv, w);
    h.drv.setup();
    h.drv.run(3, "lean");
    (void)h.drv.read_field("T");
    const auto measure = [&](std::size_t count, std::vector<float>& out) {
        std::vector<std::uint64_t> cells;
        for (std::size_t x = 0; x < count; ++x) cells.push_back(turbolbm_m41::index_of(s, static_cast<std::uint32_t>(x), 0, 0));
        const be::TransferStats t0 = be::test_device().transfer_stats();
        out = body_input_temperatures_of(h.drv, cells);
        const be::TransferStats t1 = be::test_device().transfer_stats();
        struct R {
            std::uint64_t host_calls, host_bytes, dev_calls, dev_bytes;
        };
        return R{t1.to_host_calls - t0.to_host_calls, t1.to_host_bytes - t0.to_host_bytes, t1.to_device_calls - t0.to_device_calls, t1.to_device_bytes - t0.to_device_bytes};
    };
    std::vector<float> v4, v100;
    const auto a = measure(4, v4);
    const auto c = measure(100, v100);
    INFO("4 cells: " << a.host_calls << " reads, " << a.host_bytes << " B; " << a.dev_calls << " writes, " << a.dev_bytes << " B. 100 cells: " << c.host_calls << " reads, " << c.host_bytes << " B; " << c.dev_calls << " writes, "
                     << c.dev_bytes << " B");
    REQUIRE(v4.size() == 4);
    REQUIRE(v100.size() == 100);
    std::size_t bad = 0;
    for (std::size_t x = 0; x < 100; ++x) bad += bits_of(v100[x]) != bits_of(w.T[turbolbm_m41::index_of(s, static_cast<std::uint32_t>(x), 0, 0)]) ? 1u : 0u;
    CHECK(bad == 0);
    CHECK(a.host_calls == 1);
    CHECK(c.host_calls == a.host_calls);
    CHECK(c.dev_calls == a.dev_calls);
    CHECK(c.host_bytes >= 20 * a.host_bytes);
    CHECK(c.host_bytes <= 30 * a.host_bytes);
}
