#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "m51c_rig.hpp"

using namespace turbolbm_m51c_l1;

namespace {

struct Host {
    std::vector<float> s, b;
};

Host host_gather(const std::vector<float>& a, float scale, int dx = 1) {
    Host h;
    h.s.resize(kCells);
    h.b.resize(kCells);
    for (std::size_t i = 0; i < kCells; ++i) h.s[i] = a[i] * 2.0f + 1.0f;
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) {
                float acc = 0.0f;
                acc += h.s[cell_index(x + dx, y, z)];
                acc += h.s[cell_index(x - 1, y, z)];
                acc += h.s[cell_index(x + 2, y, z)];
                acc += h.s[cell_index(x, y - 2, z)];
                acc += h.s[cell_index(x, y, z + 1)];
                h.b[cell_index(x, y, z)] = acc * scale;
            }
    return h;
}

struct Result {
    std::vector<float> s, b;
    std::uint64_t exchange_points = 0;
};

std::vector<float> zeros(std::size_t n) { return std::vector<float>(n, 0.0f); }

Result run_single(const Mocks& m, const std::vector<float>& a) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.gather"});
    Rig r(m.reg, cfg);
    upload_state(r.drv, kCells, md::elem_bytes(r.built.registry.celltypes.elem()), std::vector<float>(kCells, 1.0f), zeros(3 * kCells));
    r.drv.write_field("a", bytes_of_floats(a));
    r.drv.setup();
    r.drv.run(1, "lean");
    Result res;
    res.s = floats_of_bytes(r.drv.read_field("s"));
    res.b = floats_of_bytes(r.drv.read_field("b"));
    return res;
}

Result run_group(const Mocks& m, const std::vector<float>& a, const std::vector<std::string>& drop) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.gather"});
    std::unique_ptr<sm::BlockGroup> g = make_group(m.reg, cfg, drop);
    REQUIRE(g->size() == 2);
    upload_state(*g, kCells, md::elem_bytes(g->model(0).registry.celltypes.elem()), std::vector<float>(kCells, 1.0f), zeros(3 * kCells));
    g->write_field("a", bytes_of_floats(a));
    g->setup();
    g->run(1, "lean");
    Result res;
    res.s = floats_of_bytes(g->read_field("s"));
    res.b = floats_of_bytes(g->read_field("b"));
    for (const sm::ExchangeCounters& c : g->counters()) res.exchange_points += c.points;
    return res;
}

}

TEST_CASE("gather pass on one block: fill then gather through nb_at equal the host bit for bit; a wrong host reference differs") {
    const Mocks m({"m51c_gather"});
    const std::vector<float> a = make_a();
    const Result r = run_single(m, a);
    const Host h = host_gather(a, 2.0f);
    REQUIRE(r.s.size() == kCells);
    REQUIRE(r.b.size() == kCells);
    CHECK_MESSAGE(differing(r.s, h.s) == 0u, differing(r.s, h.s) << " of " << kCells << " values of s differ from the host (the pass fill)");
    CHECK_MESSAGE(differing(r.b, h.b) == 0u, differing(r.b, h.b) << " of " << kCells << " values of b differ from the host (the pass gather)");

    CHECK(differing(r.b, host_gather(a, 3.0f).b) > kCells / 2);
    CHECK(differing(r.b, host_gather(a, 2.0f, 0).b) > kCells / 2);
    CHECK(*std::max_element(r.b.begin(), r.b.end()) > *std::min_element(r.b.begin(), r.b.end()));
}

TEST_CASE("gather pass on two blocks: the exchange of s between the passes makes the result equal the host bit for bit; dropping that record makes it fail at the block faces only") {
    const Mocks m({"m51c_gather"});
    const std::vector<float> a = make_a();
    const Host h = host_gather(a, 2.0f);

    const Result r = run_group(m, a, {});
    CHECK_MESSAGE(differing(r.s, h.s) == 0u, differing(r.s, h.s) << " values of s differ from the host");
    CHECK_MESSAGE(differing(r.b, h.b) == 0u, differing(r.b, h.b) << " of " << kCells << " values of b differ from the host");
    CHECK(r.exchange_points > 0);

    const Result d = run_group(m, a, {"s"});
    CHECK(differing(d.s, h.s) == 0u);
    const std::size_t bad = differing(d.b, h.b);
    CHECK_MESSAGE(bad > 0u, "the run without the exchange of s agrees with the host: the test would not notice a missing exchange");
    CHECK(d.exchange_points < r.exchange_points);
    std::set<std::int64_t> xs_ok = {0, 4, 5, 6, 10, 11};
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) {
                const std::size_t i = cell_index(x, y, z);
                if (std::memcmp(&d.b[i], &h.b[i], sizeof(float)) != 0) CHECK(xs_ok.count(x) == 1);
            }
}

TEST_CASE("gather pass: one block and two blocks give the same b, bit for bit (for module passes)") {
    const Mocks m({"m51c_gather"});
    const std::vector<float> a = make_a();
    const Result one = run_single(m, a);
    const Result two = run_group(m, a, {});
    CHECK(differing(one.b, two.b) == 0u);
    CHECK(differing(one.s, two.s) == 0u);
}
