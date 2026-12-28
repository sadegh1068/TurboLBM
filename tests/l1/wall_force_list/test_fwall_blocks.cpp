#include "fwall_rig.hpp"

#include "blocks/blocks_rig.hpp"
#include "domain/partition.hpp"
#include "sim/core/blocks.hpp"

using namespace turbolbm_fwall;
namespace m24 = turbolbm_m24;

namespace {

std::vector<std::byte> words_ids_user(const md::ModelRegistry& reg, const m24::Case& c, const std::vector<std::uint8_t>& wall) {
    const md::BitGroup* kind = reg.celltypes.find("kind");
    const md::BitGroup* user = reg.celltypes.find("user");
    REQUIRE(kind != nullptr);
    REQUIRE(user != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::byte> out(wall.size() * w);
    for (std::size_t n = 0; n < wall.size(); ++n) {
        std::uint32_t code = kind->code(wall[n] != 0 ? "wall" : "fluid");
        const std::uint32_t y = static_cast<std::uint32_t>((n / c.global[0]) % c.global[1]);
        if (wall[n] != 0 && y < c.global[1] / 2) code |= user->code("u1");
        std::memcpy(&out[n * w], &code, w);
    }
    return out;
}

void run_case(const m24::Case& c, const char* name) {
    INFO(c.label());
    const m13::Row row{m13::LatSpec{c.lattice, c.global}, m13::Coll::srt, md::Elem::f32, c.mode};
    md::ModelConfig cfg = with_fwall(turbolbm_m19b::force_config(row, "streaming.inplace", true));
    const m24::Global g = m24::make_global(c);
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> ids;
    for (std::size_t n = 0; n < g.wall.size(); ++n)
        if (g.wall[n] != 0) {
            cells.push_back(n);
            ids.push_back((n % c.global[0]) < c.global[0] / 2 ? 1u : 2u);
        }
    REQUIRE(!cells.empty());
    std::vector<std::byte> payload(ids.size() * 4);
    std::memcpy(payload.data(), ids.data(), payload.size());

    m24::Single single(cfg);
    std::vector<be::Device*> devs{&be::test_device()};
    const auto make = [&](sm::ForcePass p) {
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = c.partition();
        bc.driver.force_pass = p;
        return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), m13::modules(), bc);
    };
    std::unique_ptr<sm::BlockGroup> ga = make(sm::ForcePass::automatic), gb = make(sm::ForcePass::full);
    const std::vector<std::byte> ct = words_ids_user(single.built.registry, c, g.wall);
    const std::vector<std::byte> rho = turbolbm_m09b::bytes_of(g.rho), u = turbolbm_m09b::bytes_of(g.u);
    single.drv.write_field("celltype", ct);
    single.drv.write_field("rho", rho);
    single.drv.write_field("u", u);
    single.drv.set_sparse_list("body_id", cells, payload);
    for (sm::BlockGroup* grp : {ga.get(), gb.get()}) {
        grp->write_field("celltype", ct);
        grp->write_field("rho", rho);
        grp->write_field("u", u);
        grp->set_sparse_list("body_id", cells, payload);
    }
    single.drv.setup();
    ga->setup();
    gb->setup();
    REQUIRE(single.drv.force_pass_kind("f") == "fwall");
    REQUIRE(ga->size() > 1);
    for (std::size_t b = 0; b < ga->size(); ++b) {
        CHECK(ga->driver(b).force_pass_kind("f") == "fwall");
        CHECK(gb->driver(b).force_pass_kind("f") == "full");
    }

    const bool d3 = c.dim() == 3;
    const std::array<double, 3> centre = {c.global[0] / 2.0, c.global[1] / 2.0, d3 ? c.global[2] / 2.0 : 0.0};
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2), by_user(1, centre)};
    const sm::ForceSeries ser = turbolbm_m19b::ser_series("f", bodies, 0, 2, 3);
    const std::size_t s0 = single.drv.add_force_series(ser), sa = ga->add_force_series(ser), sb = gb->add_force_series(ser);

    Csv csv_a(std::string(name) + "_group_vs_full"), csv_s(std::string(name) + "_single_vs_full");
    bool same = true;
    std::uint64_t links = 0;
    double load = 0.0;
    for (std::uint64_t T = 0; T <= 8; ++T) {
        if (T > 0) {
            single.drv.run(1, "lean");
            ga->run(1, "lean");
            gb->run(1, "lean");
        }
        const ForceResults r0 = single.drv.forces("f", bodies), ra = ga->forces("f", bodies), rb = gb->forces("f", bodies);
        same = compare(ra, rb, bodies.size(), csv_a, static_cast<std::size_t>(T)) && same;
        same = compare(r0, rb, bodies.size(), csv_s, static_cast<std::size_t>(T)) && same;
        links += links_of(rb);
        load = std::max(load, max_load(rb));
    }
    const ForceResults t0 = single.drv.take_force_series(s0), ta = ga->take_force_series(sa), tb = gb->take_force_series(sb);
    CHECK(ta.size() == 4 * bodies.size());
    Csv csv_t(std::string(name) + "_series");
    CHECK(compare(ta, tb, bodies.size(), csv_t));
    CHECK(compare(t0, tb, bodies.size(), csv_t, 100));
    MESSAGE(std::string(name) << ": blocks " << ga->size() << ", links " << links << ", max |F| " << load);
    CHECK(same);
    CHECK(links > 0);
    CHECK(load > 1e-6);
    CHECK(ga->raw_owned("f") == gb->raw_owned("f"));
}

}

TEST_CASE("C8 unequal block partitions: the group on fwall equals the group on full and the single block, forces() and a series") {
    {
        m24::Case c;
        c.lattice = "d2q9";
        c.global = {24, 18, 1};
        c.cuts = {std::vector<std::uint32_t>{9}, std::vector<std::uint32_t>{7}, {}};
        c.seed = 11;
        run_case(c, "c8_d2q9_2x2");
    }
    {
        m24::Case c;
        c.lattice = "d3q19";
        c.global = {12, 10, 8};
        c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{3}};
        c.seed = 12;
        run_case(c, "c8_d3q19_2x2x2");
    }
}
