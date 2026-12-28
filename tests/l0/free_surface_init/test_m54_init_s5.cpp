#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/m54_fs_init_rig.hpp"

using namespace turbolbm::test::m54;

namespace {

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

std::string refusal(FsInitGrid g) {
    try {
        static_cast<void>(fs_initialise(g));
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        return e.what();
    }
    return {};
}

FsInitGrid box_with_pool() {
    const Dims d{8, 8, 8};
    std::vector<float> phi(cells_of(d), 0.0f);
    for (std::uint32_t z = 1; z + 1 < d[2]; ++z)
        for (std::uint32_t y = 1; y + 1 < d[1]; ++y)
            for (std::uint32_t x = 1; x <= 3; ++x) phi[index_of(d, x, y, z)] = 1.0f;
    return make_grid(d, {false, false, false}, "d3q19", phi, closed_box_kind(d));
}

}

TEST_CASE("S5: a gas cell with a prescribed-equilibrium cell in N_q is a setup error that names their requirement codes and the first gas cell") {
    FsInitGrid g = box_with_pool();
    const Dims d = g.dims;
    g.kind[index_of(d, 6, 5, 5)] = FsKind::prescribed;
    g.kind[index_of(d, 5, 2, 2)] = FsKind::prescribed;
    const Ref r = ref_init(g);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::size_t first = g.phase.size();
    for (std::size_t n = 0; n < g.phase.size() && first == g.phase.size(); ++n) {
        if (r.phase[n] != PG) continue;
        for_neighbours(d, g.periodic, lat, n, [&](int, std::size_t m) { if (g.kind[m] == FsKind::prescribed) first = n; });
    }
    REQUIRE(first < g.phase.size());
    const std::string msg = refusal(g);
    REQUIRE_FALSE(msg.empty());
    CHECK(contains(msg, "INV-5"));
    CHECK(contains(msg, "FS-52"));
    CHECK(contains(msg, cell_text(d, first)));
    INFO(msg);

    FsInitGrid ok = box_with_pool();
    ok.kind[index_of(d, 6, 5, 5)] = FsKind::prescribed;
    ok.kind[index_of(d, 5, 2, 2)] = FsKind::prescribed;
    for (const std::size_t p : {index_of(d, 6, 5, 5), index_of(d, 5, 2, 2)})
        for_neighbours(d, ok.periodic, lat, p, [&](int, std::size_t m) { if (ok.kind[m] == FsKind::managed) ok.fill_level[m] = 0.5f; });
    CHECK(refusal(ok).empty());
}

TEST_CASE("S5: the outermost layer of every non-periodic face must be wall or prescribed cells; the first managed cell of the layer is named") {
    const Dims d{8, 8, 8};
    const std::array<bool, 3> periodic{false, true, true};
    std::vector<FsKind> kind(cells_of(d), FsKind::managed);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y) {
            kind[index_of(d, 0, y, z)] = FsKind::wall;
            kind[index_of(d, d[0] - 1, y, z)] = FsKind::prescribed;
        }
    std::vector<float> phi(cells_of(d), 1.0f);
    FsInitGrid good = make_grid(d, periodic, "d3q19", phi, kind);
    CHECK(refusal(good).empty());

    FsInitGrid bad = make_grid(d, periodic, "d3q19", phi, kind);
    bad.kind[index_of(d, 0, 5, 5)] = FsKind::managed;
    bad.kind[index_of(d, 7, 2, 2)] = FsKind::managed;
    std::size_t first = bad.kind.size();
    for (std::size_t n = 0; n < bad.kind.size() && first == bad.kind.size(); ++n) {
        const auto c = coords_of(d, n);
        if ((c[0] == 0 || c[0] + 1 == d[0]) && bad.kind[n] == FsKind::managed) first = n;
    }
    REQUIRE(first < bad.kind.size());
    const std::string msg = refusal(bad);
    REQUIRE_FALSE(msg.empty());
    CHECK(contains(msg, "FS-40"));
    CHECK(contains(msg, cell_text(d, first)));
    CHECK(cell_text(d, first) == "(7, 2, 2)");

    FsInitGrid wrap = make_grid(d, {true, true, true}, "d3q19", phi, kind);
    wrap.kind[index_of(d, 0, 5, 5)] = FsKind::managed;
    CHECK(refusal(wrap).empty());
}

TEST_CASE("S5: an F cell with a G cell in N_q after S2 is a setup error naming its requirement code and the first F cell (test switch: S2 skipped)") {
    FsInitGrid g = box_with_pool();
    const Dims d = g.dims;
    CHECK(refusal(g).empty());

    g.skip_repair_for_test = true;
    const Ref r = ref_init(g, true);
    std::size_t first = g.phase.size();
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (std::size_t n = 0; n < g.phase.size() && first == g.phase.size(); ++n) {
        if (r.phase[n] != PF) continue;
        for_neighbours(d, g.periodic, lat, n, [&](int, std::size_t m) { if (r.phase[m] == PG) first = n; });
    }
    REQUIRE(first < g.phase.size());
    const std::string msg = refusal(g);
    REQUIRE_FALSE(msg.empty());
    CHECK(contains(msg, "INV-1"));
    CHECK(contains(msg, cell_text(d, first)));
}

TEST_CASE("S5: sigma must satisfy 0 <= sigma < 1/6, a value outside is a setup error that names its requirement code") {
    for (const double sigma : {0.0, 0.01, 0.1667 - 1e-4, 0.16666}) {
        INFO("sigma " << sigma);
        FsInitGrid g = box_with_pool();
        g.sigma = sigma;
        CHECK(refusal(g).empty());
    }
    for (const double sigma : {1.0 / 6.0, 0.1667, 0.2, 1.0, -1e-3}) {
        INFO("sigma " << sigma);
        FsInitGrid g = box_with_pool();
        g.sigma = sigma;
        const std::string msg = refusal(g);
        REQUIRE_FALSE(msg.empty());
        CHECK(contains(msg, "FS-45"));
    }
}
