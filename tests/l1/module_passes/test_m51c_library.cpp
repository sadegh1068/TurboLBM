#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "m51c_rig.hpp"

using namespace turbolbm_m51c_l1;

namespace {

float mix(float x, float y) { return x * 2.0f + y; }

struct Host {
    std::vector<float> s, c, b;
};

Host host_lib(const std::vector<float>& a, bool swapped_args = false) {
    Host h;
    h.s.resize(kCells);
    h.c.resize(kCells);
    h.b.resize(kCells);
    for (std::size_t i = 0; i < kCells; ++i) {
        h.s[i] = a[i] * 2.0f + 1.0f;
        h.c[i] = swapped_args ? mix(1.0f, a[i]) : mix(a[i], 1.0f);
    }
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) {
                float acc = 0.0f;
                acc += h.s[cell_index(x + 1, y, z)];
                acc += h.s[cell_index(x, y + 1, z)];
                acc += h.s[cell_index(x - 1, y, z)];
                h.b[cell_index(x, y, z)] = swapped_args ? mix(3.0f, acc) : mix(acc, 3.0f);
            }
    return h;
}

struct Result {
    std::vector<float> c, b;
};

Result run_single(const Mocks& m, const std::vector<float>& a) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.lib"});
    Rig r(m.reg, cfg);
    upload_state(r.drv, kCells, md::elem_bytes(r.built.registry.celltypes.elem()), std::vector<float>(kCells, 1.0f), std::vector<float>(3 * kCells, 0.0f));
    r.drv.write_field("a", bytes_of_floats(a));
    r.drv.setup();
    r.drv.run(1, "lean");
    return {floats_of_bytes(r.drv.read_field("c")), floats_of_bytes(r.drv.read_field("b"))};
}

Result run_group(const Mocks& m, const std::vector<float>& a, const std::vector<std::string>& drop) {
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.lib"});
    std::unique_ptr<sm::BlockGroup> g = make_group(m.reg, cfg, drop);
    REQUIRE(g->size() == 2);
    upload_state(*g, kCells, md::elem_bytes(g->model(0).registry.celltypes.elem()), std::vector<float>(kCells, 1.0f), std::vector<float>(3 * kCells, 0.0f));
    g->write_field("a", bytes_of_floats(a));
    g->setup();
    g->run(1, "lean");
    return {floats_of_bytes(g->read_field("c")), floats_of_bytes(g->read_field("b"))};
}

}

TEST_CASE("library on one block: the fragment and the pass call the same library function; c and b equal the host bit for bit") {
    const Mocks m({"m51c_lib"});
    const std::vector<float> a = make_a();
    const Result r = run_single(m, a);
    const Host h = host_lib(a);
    CHECK_MESSAGE(differing(r.c, h.c) == 0u, differing(r.c, h.c) << " values of c (the fragment) differ from the host");
    CHECK_MESSAGE(differing(r.b, h.b) == 0u, differing(r.b, h.b) << " values of b (the pass) differ from the host");
    const Host w = host_lib(a, true);
    CHECK(differing(r.c, w.c) > kCells / 2);
    CHECK(differing(r.b, w.b) > kCells / 2);
}

TEST_CASE("library on two blocks: c and b equal the host bit for bit, equal the one-block run; dropping the exchange of s fails at the block faces") {
    const Mocks m({"m51c_lib"});
    const std::vector<float> a = make_a();
    const Host h = host_lib(a);
    const Result two = run_group(m, a, {});
    CHECK_MESSAGE(differing(two.c, h.c) == 0u, differing(two.c, h.c) << " values of c differ from the host");
    CHECK_MESSAGE(differing(two.b, h.b) == 0u, differing(two.b, h.b) << " values of b differ from the host");
    const Result one = run_single(m, a);
    CHECK(differing(one.b, two.b) == 0u);
    CHECK(differing(one.c, two.c) == 0u);

    const Result d = run_group(m, a, {"s"});
    CHECK(differing(d.c, h.c) == 0u);
    CHECK_MESSAGE(differing(d.b, h.b) > 0u, "the run without the exchange of s agrees with the host");
    const std::set<std::int64_t> xs_ok = {0, 5, 6, 11};
    for (std::int64_t z = 0; z < kGlobal[2]; ++z)
        for (std::int64_t y = 0; y < kGlobal[1]; ++y)
            for (std::int64_t x = 0; x < kGlobal[0]; ++x) {
                const std::size_t i = cell_index(x, y, z);
                if (std::memcmp(&d.b[i], &h.b[i], sizeof(float)) != 0) CHECK(xs_ok.count(x) == 1);
            }
}
