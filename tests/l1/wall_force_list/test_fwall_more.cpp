#include "fwall_rig.hpp"

using namespace turbolbm_fwall;

namespace {

m13::Row row_of(const char* lat, bool pressure, bool moving = true) {
    m13::Row r{m13::lat_spec(lat), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    r.moving = moving;
    r.pressure = pressure;
    return r;
}

void set_ibb(ForceSide& side, const Geometry& g) {
    const md::FieldSpec* fs = side.built->registry.fields.find("ibb_q");
    REQUIRE(fs != nullptr);
    const std::size_t C = fs->components;
    std::vector<std::uint64_t> cells;
    std::vector<std::vector<float>> rows;
    for (std::size_t n = 0; n < g.cells(); ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        std::vector<float> q(C, 0.5f);
        bool any = false;
        for (int k = 1; k < g.hs.L->q; ++k)
            if (g.hs.wall_link(n, k)) {
                q[static_cast<std::size_t>(k)] = 0.15f + 0.1f * static_cast<float>((n * 7 + static_cast<std::size_t>(k) * 3) % 8);
                any = true;
            }
        if (!any) continue;
        cells.push_back(n);
        rows.push_back(std::move(q));
    }
    REQUIRE(!cells.empty());
    const std::size_t E = cells.size();
    std::vector<std::byte> payload(E * C * sizeof(float));
    for (std::size_t e = 0; e < E; ++e)
        for (std::size_t c = 0; c < C; ++c) std::memcpy(payload.data() + (c * E + e) * sizeof(float), &rows[e][c], sizeof(float));
    side.drv->set_sparse_list("ibb_q", cells, payload);
}

struct Caught {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};
template <class F>
Caught catch_of(F&& f) {
    Caught c;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        c.thrown = true;
        c.kind = e.kind();
        c.what = e.what();
    }
    return c;
}

}

TEST_CASE("C6 interpolated walls (q != 1/2): fwall_f equals force_f, D2Q9 and D3Q19") {
    for (const char* lat : {"d2q9", "d3q19"}) {
        INFO(std::string(lat));
        const m13::Row row = row_of(lat, false);
        const Geometry g = turbolbm_m19b::box_geometry(row.lat, false);
        md::ModelConfig cfg = with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace"));
        cfg.modules.push_back("boundary.interpolated");
        AB ab(cfg);
        ab.load(g, true);
        set_ibb(ab.fw, g);
        set_ibb(ab.full, g);
        ab.setup();
        ab.require_kinds();
        const bool d3 = std::string(lat) == "d3q19";
        const std::array<double, 3> centre = {(row.lat.box[0] - 1) / 2.0, (row.lat.box[1] - 1) / 2.0, d3 ? (row.lat.box[2] - 1) / 2.0 : 0.0};
        const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2), by_user(1, centre)};
        Csv csv(std::string("c6_ibb_") + lat);
        turbolbm_m19b::MirrorOptions opt;
        opt.moving_module = true;
        double load = 0.0;
        std::uint64_t links = 0;
        std::size_t bad = 0, mirror_differs = 0;
        for (std::uint64_t T = 0; T <= 8; ++T) {
            if (T > 0) ab.run(1);
            const auto [a, b] = ab.forces(bodies);
            if (!compare(a, b, bodies.size(), csv, static_cast<std::size_t>(T))) ++bad;
            load = std::max(load, max_load(b));
            links += links_of(b);
            const turbolbm_m19b::MirrorInput in = ab.fw.gather(g);
            for (std::size_t j = 0; j < bodies.size(); ++j) mirror_differs += turbolbm_m19b::check_body(a[j], in, g, bodies[j], opt, T).equal ? 0u : 1u;
        }
        MESSAGE(lat << ": links " << links << ", max |F| " << load << ", results that differ from the mirror without interpolation: " << mirror_differs << " of 27");
        CHECK(bad == 0);
        CHECK(links > 0);
        CHECK(load > 1e-6);
        CHECK(mirror_differs > 0);
        CHECK(ab.same_states());
    }
}

TEST_CASE("C9 an enclosed body (0 links) and a model without walls (empty list) give zero results equal to force_f") {
    const m13::Row row = row_of("d2q9", false);
    {
        Geometry g = turbolbm_m19b::blank_geometry(row.lat);
        for (std::uint32_t y = 6; y <= 12; ++y)
            for (std::uint32_t x = 8; x <= 14; ++x) {
                const bool inner = x >= 10 && x <= 12 && y >= 8 && y <= 10;
                turbolbm_m19b::set_cell(g, g.index(x, y), m13::Kind::wall, inner ? 2u : 1u, 0u);
            }
        AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace")));
        ab.load(g, true);
        ab.setup();
        ab.require_kinds();
        ab.run(3);
        const std::vector<sm::ForceBody> bodies = {by_id(2), by_id(1), by_id(2, std::array<double, 3>{0.0, 0.0, 0.0})};
        const auto [a, b] = ab.forces(bodies);
        Csv csv("c9_enclosed");
        CHECK(compare(a, b, bodies.size(), csv));
        CHECK(a[0].links == 0);
        CHECK(a[2].links == 0);
        CHECK(a[1].links > 0);
        for (std::size_t c = 0; c < 3; ++c) CHECK(a[0].force[c] == 0.0);
    }
    {
        const Geometry g = turbolbm_m19b::blank_geometry(row.lat);
        AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace", false)));
        ab.load(g, false);
        ab.setup();
        ab.require_kinds();
        ab.run(2);
        const std::vector<sm::ForceBody> bodies = {by_user(1, {3.0, 4.0, 0.0}), by_user(2, {1.0, 1.0, 0.0})};
        const std::size_t s_fw = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 1, 2));
        const std::size_t s_full = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 1, 2));
        ab.run(3);
        const auto [a, b] = ab.forces(bodies);
        Csv csv("c9_empty_list");
        CHECK(compare(a, b, bodies.size(), csv));
        CHECK(links_of(a) == 0);
        const ForceResults sa = ab.fw.drv->take_force_series(s_fw), sb = ab.full.drv->take_force_series(s_full);
        CHECK(sa.size() == 6);
        CHECK(compare(sa, sb, bodies.size(), csv));
        CHECK(links_of(sa) == 0);
        CHECK(ab.same_states());
    }
}

TEST_CASE("C10 a NaN next to body 1: forces() and a series fail with the same text on both passes") {
    const m13::Row row = row_of("d2q9", true);
    const Geometry g = turbolbm_m19b::box_geometry(row.lat, true);
    const std::vector<sm::ForceBody> bodies = {by_id(2), by_id(1), by_user(1, {11.5, 9.5, 0.0})};
    {
        AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace")));
        ab.load(g, true);
        ab.setup();
        ab.require_kinds();
        ab.run(1);
        plant(ab.fw, g, row.mode, std::numeric_limits<float>::quiet_NaN());
        plant(ab.full, g, row.mode, std::numeric_limits<float>::quiet_NaN());
        ab.run(2);
        const Caught a = catch_of([&] { (void)ab.fw.drv->forces("f", bodies); });
        const Caught b = catch_of([&] { (void)ab.full.drv->forces("f", bodies); });
        MESSAGE("fwall: " << a.what);
        MESSAGE("full:  " << b.what);
        CHECK(a.thrown);
        CHECK(b.thrown);
        CHECK(a.kind == b.kind);
        CHECK(a.what == b.what);
        CHECK(a.what.find("ARCH-33") != std::string::npos);
        CHECK(a.what.find("(body 1)") != std::string::npos);
    }
    {
        AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace")));
        ab.load(g, true);
        ab.setup();
        const std::size_t s_fw = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 1, 3));
        const std::size_t s_full = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 1, 3));
        ab.run(1);
        plant(ab.fw, g, row.mode, std::numeric_limits<float>::infinity());
        plant(ab.full, g, row.mode, std::numeric_limits<float>::infinity());
        const Caught ra = catch_of([&] { ab.fw.drv->run(4, "lean"); });
        const Caught rb = catch_of([&] { ab.full.drv->run(4, "lean"); });
        CHECK(ra.thrown == rb.thrown);
        CHECK(ra.what == rb.what);
        const Caught a = catch_of([&] { (void)ab.fw.drv->take_force_series(s_fw); });
        const Caught b = catch_of([&] { (void)ab.full.drv->take_force_series(s_full); });
        MESSAGE("run: " << ra.what << " | take fwall: " << a.what);
        MESSAGE("take full: " << b.what);
        CHECK((ra.thrown || a.thrown));
        CHECK(a.thrown == b.thrown);
        CHECK(a.kind == b.kind);
        CHECK(a.what == b.what);
    }
}

TEST_CASE("C11 restore into fresh drivers rebuilds force_cells: the forces equal those before the restore and those of force_f") {
    const m13::Row row = row_of("d3q19", true);
    const Geometry g = turbolbm_m19b::box_geometry(row.lat, true);
    AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace")));
    ab.load(g, true);
    ab.setup();
    ab.run(12);
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2), by_user(1, {5.5, 4.5, 3.5})};
    const auto [a0, b0] = ab.forces(bodies);
    const sm::RawState sa = ab.fw.drv->raw_state(), sb = ab.full.drv->raw_state();
    ab.fw.new_driver();
    ab.full.new_driver();
    ab.fw.drv->restore(sa);
    ab.full.drv->restore(sb);
    ab.require_kinds();
    const auto [a1, b1] = ab.forces(bodies);
    Csv csv("c11_restore");
    CHECK(compare(a1, b1, bodies.size(), csv));
    CHECK(turbolbm_m19b::ser_same(a1, a0));
    CHECK(links_of(a1) > 0);
    CHECK(max_load(a1) > 1e-6);
    const std::size_t s_fw = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 12, 2, 3));
    const std::size_t s_full = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 12, 2, 3));
    ab.run(8);
    const ForceResults ta = ab.fw.drv->take_force_series(s_fw), tb = ab.full.drv->take_force_series(s_full);
    CHECK(ta.size() == 4 * bodies.size());
    CHECK(compare(ta, tb, bodies.size(), csv, 1));
    CHECK(ab.same_states());
}

TEST_CASE("C13 two series (K 3 every 5, K 1 every 7) and forces() calls with other lists between their samples; a point change between unflushed samples") {
    const m13::Row row = row_of("d3q19", true);
    Geometry g = turbolbm_m19b::box_geometry(row.lat, true);
    add_ids_34(g);
    AB ab(with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace")));
    ab.load(g, true);
    ab.setup();
    ab.require_kinds();
    const std::array<double, 3> c = {5.5, 4.5, 3.5};
    const std::vector<sm::ForceBody> s1 = {by_id(1), by_id(2), by_user(1, c)}, s2 = {by_id(3)};
    const std::size_t a1 = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", s1, 0, 5, 4)), b1 = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", s1, 0, 5, 4));
    const std::size_t a2 = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", s2, 0, 7, 4)), b2 = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", s2, 0, 7, 4));
    Csv csv("c13_calls");
    std::size_t call = 0;
    bool calls_same = true;
    const auto call_both = [&](const std::vector<sm::ForceBody>& bodies) {
        const auto [a, b] = ab.forces(bodies);
        calls_same = compare(a, b, bodies.size(), csv, call++) && calls_same;
        CHECK(links_of(b) > 0);
    };
    const std::vector<sm::ForceBody> A = {by_id(4), by_id(1)}, B = {by_id(2, c)}, A_R = {by_id(4, std::array<double, 3>{1.0, 2.0, 3.0}), by_id(1)};
    ab.run(6);
    call_both(A);
    ab.run(4);
    ab.fw.drv->set_force_series_point(a1, 2, {6.0, 5.0, 2.0});
    ab.full.drv->set_force_series_point(b1, 2, {6.0, 5.0, 2.0});
    call_both(B);
    call_both(B);
    call_both(A);
    call_both(A_R);
    const std::vector<sm::ForceBody> K5 = {by_id(1), by_id(2), by_id(3), by_id(4), by_user(1, c)};
    call_both(K5);
    ab.run(3);
    const std::size_t a3 = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", K5, 0, 4, 2)), b3 = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", K5, 0, 4, 2));
    ab.run(6);
    ab.fw.drv->set_force_extent({20, 20, 20});
    ab.full.drv->set_force_extent({20, 20, 20});
    call_both(A_R);
    ab.run(21);
    const ForceResults ta1 = ab.fw.drv->take_force_series(a1), tb1 = ab.full.drv->take_force_series(b1);
    const ForceResults ta2 = ab.fw.drv->take_force_series(a2), tb2 = ab.full.drv->take_force_series(b2);
    Csv csv1("c13_series1"), csv2("c13_series2");
    CHECK(ta1.size() == 8 * s1.size());
    CHECK(ta2.size() == 5 * s2.size());
    CHECK(compare(ta1, tb1, s1.size(), csv1));
    CHECK(compare(ta2, tb2, s2.size(), csv2));
    const ForceResults ta3 = ab.fw.drv->take_force_series(a3), tb3 = ab.full.drv->take_force_series(b3);
    Csv csv3("c13_series3");
    CHECK(ta3.size() == 7 * K5.size());
    CHECK(compare(ta3, tb3, K5.size(), csv3));
    CHECK(calls_same);
    REQUIRE(ta1.size() >= 6);
    CHECK(ta1[2].point == std::array<double, 3>{c[0], c[1], c[2]});
    CHECK(ta1.back().point == std::array<double, 3>{6.0, 5.0, 2.0});
    CHECK(max_load(ta1) > 1e-6);
    CHECK(ab.same_states());
}

TEST_CASE("refusals: cell types written after setup() and change_cells on a model with observe.force_wall; the same model without it is not refused") {
    const m13::Row row = row_of("d2q9", false, false);
    const Geometry g = turbolbm_m19b::box_geometry(row.lat, false);
    const md::ModelConfig base = turbolbm_m19b::force_config(row, "streaming.two_array", false);
    const std::vector<sm::ForceBody> bodies = {by_user(1, {11.5, 9.5, 0.0})};
    ForceSide with(with_fwall(base)), without(base);
    for (ForceSide* s : {&with, &without}) {
        s->load(g, false);
        s->drv->setup();
        s->drv->run(2, "lean");
    }
    {
        const std::vector<std::byte> ct = with.drv->read_field("celltype");
        const Caught a = catch_of([&] { with.drv->change_cells(ct, {}); });
        MESSAGE("with the module: " << a.what);
        CHECK(a.thrown);
        CHECK(a.kind == turbolbm::ErrorKind::Configuration);
        CHECK(a.what.find("force_cells") != std::string::npos);
        const std::vector<std::byte> ct2 = without.drv->read_field("celltype");
        const Caught b = catch_of([&] { without.drv->change_cells(ct2, {}); });
        MESSAGE("without the module: " << (b.thrown ? b.what : std::string("accepted")));
        CHECK(!b.thrown);
    }
    with.new_driver();
    without.new_driver();
    for (ForceSide* s : {&with, &without}) {
        s->load(g, false);
        s->drv->setup();
        s->drv->run(2, "lean");
        s->drv->write_field("celltype", s->drv->read_field("celltype"));
    }
    const Caught f = catch_of([&] { (void)with.drv->forces("f", bodies); });
    const Caught r = catch_of([&] { with.drv->run(1, "lean"); });
    CHECK(f.thrown);
    CHECK(f.what.find("ARCH-47") != std::string::npos);
    CHECK(r.thrown);
    CHECK(r.what.find("ARCH-47") != std::string::npos);
    with.new_driver();
    with.load(g, false);
    with.drv->setup();
    with.drv->write_field("celltype", with.drv->read_field("celltype"));
    const Caught s = catch_of([&] { (void)with.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 1, 1)); });
    CHECK(s.thrown);
    CHECK(s.what.find("ARCH-47") != std::string::npos);
    with.drv->setup();
    const std::vector<sm::ForceResult> ok = with.drv->forces("f", bodies);
    CHECK(ok.size() == 1);
    CHECK(ok[0].links > 0);
    const Caught c = catch_of([&] { (void)without.drv->forces("f", bodies); });
    MESSAGE("without the module after the write: " << (c.thrown ? c.what : std::string("accepted")));
    CHECK(!c.thrown);
}
