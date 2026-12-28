#include "fwall_rig.hpp"

using namespace turbolbm_fwall;

namespace {

m13::Row d2_row(bool pressure = true) {
    m13::Row r{m13::lat_spec("d2q9"), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    r.moving = true;
    r.pressure = pressure;
    return r;
}
m13::Row d3_row(bool pressure = true) {
    m13::Row r{m13::lat_spec("d3q19"), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    r.moving = true;
    r.pressure = pressure;
    return r;
}

Geometry wrapped_ball(const m13::LatSpec& lat, std::array<double, 3> c, double radius) {
    Geometry g = turbolbm_m19b::blank_geometry(lat);
    const bool d3 = g.hs.L->dim == 3;
    const auto wrap = [](double d, double L) { d = std::fmod(d, L); if (d > L / 2) d -= L; if (d < -L / 2) d += L; return d; };
    for (std::uint32_t z = 0; z < lat.box[2]; ++z)
        for (std::uint32_t y = 0; y < lat.box[1]; ++y)
            for (std::uint32_t x = 0; x < lat.box[0]; ++x) {
                const double dx = wrap(x - c[0], lat.box[0]), dy = wrap(y - c[1], lat.box[1]), dz = d3 ? wrap(z - c[2], lat.box[2]) : 0.0;
                if (dx * dx + dy * dy + dz * dz > radius * radius) continue;
                turbolbm_m19b::set_cell(g, g.index(x, y, z), m13::Kind::wall, 1u, dx >= -0.5 ? 2u : 0u);
            }
    return g;
}

std::size_t steps_compare(AB& ab, const std::vector<sm::ForceBody>& bodies, std::uint64_t steps, Csv& csv, double& load, std::uint64_t& links) {
    std::size_t bad = 0;
    for (std::uint64_t i = 0; i <= steps; ++i) {
        if (i > 0) ab.run(1);
        const auto [a, b] = ab.forces(bodies);
        if (!compare(a, b, bodies.size(), csv, static_cast<std::size_t>(ab.fw.drv->step()))) ++bad;
        load = std::max(load, max_load(b));
        links += links_of(b);
    }
    return bad;
}

}

TEST_CASE("C4 a body across the periodic wrap, D2Q9 (both axes) and D3Q19 (x and z), id and mask selection") {
    struct R { m13::Row row; std::array<double, 3> c; double radius; const char* name; };
    const std::vector<R> rows = {{d2_row(false), {0.4, 0.3, 0.0}, 3.2, "c4_wrap_d2q9"}, {d3_row(false), {0.4, 4.6, 0.3}, 2.6, "c4_wrap_d3q19"}};
    for (const R& r : rows) {
        INFO(r.name);
        const Geometry g = wrapped_ball(r.row.lat, r.c, r.radius);
        AB ab(with_fwall(turbolbm_m19b::force_config(r.row, "streaming.inplace")));
        ab.load(g, true);
        ab.setup();
        ab.require_kinds();
        Csv csv(r.name);
        double load = 0.0;
        std::uint64_t links = 0;
        const std::vector<sm::ForceBody> bodies = {by_id(1), by_user(2, r.c), by_id(1, std::array<double, 3>{r.c[0] + 1.0, r.c[1], r.c[2]})};
        CHECK(steps_compare(ab, bodies, 10, csv, load, links) == 0);
        CHECK(links > 0);
        CHECK(load > 1e-6);
        CHECK(ab.same_states());
        turbolbm_m19b::MirrorOptions opt;
        opt.moving_module = true;
        const turbolbm_m19b::MirrorInput in = ab.fw.gather(g);
        const std::vector<sm::ForceResult> a = ab.fw.drv->forces("f", bodies);
        for (std::size_t j = 0; j < bodies.size(); ++j) CHECK(turbolbm_m19b::check_body(a[j], in, g, bodies[j], opt, ab.fw.drv->step()).equal);
    }
}
