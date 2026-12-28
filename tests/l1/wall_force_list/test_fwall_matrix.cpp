#include "fwall_rig.hpp"

using namespace turbolbm_fwall;

namespace {

struct RowSpec {
    const char* lat;
    const char* streaming;
    md::Elem storage;
    md::WallMode mode;
    bool moving, local, pressure;
};

std::string name_of(const RowSpec& r) {
    std::string s = std::string(r.lat) + "_" + (std::string(r.streaming) == "streaming.inplace" ? "inplace" : "twoarray") + "_" + m13::storage_name(r.storage) + (r.mode == md::WallMode::one_step ? "_onestep" : "_implicit");
    if (r.moving) s += r.local ? "_moving_local" : "_moving";
    if (r.pressure) s += "_pressure";
    return s;
}

void run_row(const RowSpec& spec) {
    const std::string name = name_of(spec);
    INFO("row: " << name);
    m13::Row row{m13::lat_spec(spec.lat), m13::Coll::trt, spec.storage, spec.mode};
    row.moving = spec.moving;
    row.local = spec.local;
    row.pressure = spec.pressure;
    Geometry g = turbolbm_m19b::box_geometry(row.lat, spec.pressure);
    add_ids_34(g);
    const bool d3 = g.hs.L->dim == 3;
    AB ab(with_fwall(turbolbm_m19b::force_config(row, spec.streaming)));
    ab.load(g, true);
    ab.setup();
    ab.require_kinds();

    const std::array<std::uint32_t, 3> box = row.lat.box;
    const std::array<double, 3> centre = {(box[0] - 1) / 2.0, (box[1] - 1) / 2.0, d3 ? (box[2] - 1) / 2.0 : 0.0};
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2), by_id(3), by_id(4), by_user(1, centre)};
    const std::size_t K = bodies.size();
    const std::size_t s_fw = ab.fw.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 3, 4));
    const std::size_t s_full = ab.full.drv->add_force_series(turbolbm_m19b::ser_series("f", bodies, 0, 3, 4));

    turbolbm_m19b::MirrorOptions opt;
    opt.moving_module = spec.moving;
    opt.local = spec.local;
    opt.pressure = spec.pressure;

    Csv csv("matrix_" + name);
    std::vector<std::uint64_t> links(K, 0);
    double load = 0.0;
    bool calls_same = true, mirror_same = true;
    const std::uint64_t last = 13;
    for (std::uint64_t T = 0; T <= last; ++T) {
        if (T > 0) ab.run(1);
        const auto [a, b] = ab.forces(bodies);
        REQUIRE(a.size() == K);
        calls_same = compare(a, b, K, csv, static_cast<std::size_t>(T)) && calls_same;
        load = std::max(load, max_load(b));
        for (std::size_t j = 0; j < K; ++j) links[j] += b[j].links;
        const turbolbm_m19b::MirrorInput in = ab.fw.gather(g);
        for (std::size_t j = 0; j < K; ++j) {
            const turbolbm_m19b::Check c = turbolbm_m19b::check_body(a[j], in, g, bodies[j], opt, T);
            if (!c.equal) {
                mirror_same = false;
                MESSAGE("fwall differs from the host mirror: T " << T << ", body " << j << ", links " << a[j].links << " vs mirror " << c.want.links);
            }
        }
    }
    const ForceResults sa = ab.fw.drv->take_force_series(s_fw);
    const ForceResults sb = ab.full.drv->take_force_series(s_full);
    CHECK(sa.size() == (last / 3) * K);
    Csv csv_s("matrix_" + name + "_series");
    const bool series_same = compare(sa, sb, K, csv_s);

    MESSAGE(name << ": links per body over T 0.." << last << ": " << links[0] << ", " << links[1] << ", " << links[2] << ", " << links[3] << ", " << links[4] << "; max |F| " << load << "; max relative difference " << std::max(csv.max_rel(), csv_s.max_rel()));
    for (std::size_t j = 0; j < K; ++j) CHECK(links[j] > 0);
    CHECK(load > 1e-6);
    CHECK(calls_same);
    CHECK(series_same);
    CHECK(mirror_same);
    CHECK(csv.max_rel() <= 1e-5);
    CHECK(ab.same_states());
}

}

TEST_CASE("C1 C2 C3 C5 C7 fwall_f equals force_f bit for bit: forces() and a series of five overlapping bodies, every lattice, f32 and f16s, both streamings") {
    using S = md::WallMode;
    const md::Elem f32 = md::Elem::f32, f16s = md::Elem::f16s;
    const std::vector<RowSpec> rows = {
        {"d2q9", "streaming.inplace", f32, S::one_step, true, false, true},    {"d2q9", "streaming.two_array", f32, S::one_step, true, true, true},
        {"d2q9", "streaming.inplace", f16s, S::one_step, true, true, true},    {"d2q9", "streaming.two_array", f16s, S::one_step, false, false, false},
        {"d3q19", "streaming.inplace", f32, S::one_step, true, true, true},    {"d3q19", "streaming.two_array", f32, S::one_step, true, false, true},
        {"d3q19", "streaming.inplace", f16s, S::one_step, true, false, true},  {"d3q19", "streaming.inplace", f32, S::implicit, true, false, false},
        {"d3q15", "streaming.inplace", f32, S::one_step, true, true, true},    {"d3q15", "streaming.two_array", f16s, S::one_step, false, false, false},
        {"d3q27", "streaming.two_array", f32, S::one_step, true, false, true}, {"d3q27", "streaming.inplace", f16s, S::one_step, true, true, true},
    };
    MESSAGE("device: " << be::test_device().info().name);
    for (const RowSpec& r : rows) run_row(r);
}
