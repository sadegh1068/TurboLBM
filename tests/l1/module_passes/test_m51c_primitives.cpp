#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "m51c_rig.hpp"

using namespace turbolbm_m51c_l1;

namespace {

constexpr U3 kP{8, 6, 4};
constexpr std::size_t kN = 8u * 6u * 4u;
constexpr std::size_t kQ = 19;

struct State {
    std::vector<float> rho, u;
};

State make_state(std::size_t cells) {
    std::mt19937 g(20261120);
    State s;
    s.rho.resize(cells);
    s.u.resize(3 * cells);
    for (float& r : s.rho) r = 1.0f + 1e-4f * static_cast<float>(g() % 100u);
    for (float& v : s.u) v = 0.005f * (static_cast<float>(g() % 2001u) / 1000.0f - 1.0f);
    return s;
}

void start(Rig& r, const State& s, std::size_t cells) {
    upload_state(r.drv, cells, md::elem_bytes(r.built.registry.celltypes.elem()), s.rho, s.u);
    r.drv.setup();
}

std::vector<float> streamed(const std::vector<float>& out) {
    REQUIRE(out.size() == kQ * kN);
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    REQUIRE(lat.q == static_cast<int>(kQ));
    std::vector<float> in(out.size());
    for (std::size_t k = 0; k < kQ; ++k)
        for (std::int64_t z = 0; z < kP[2]; ++z)
            for (std::int64_t y = 0; y < kP[1]; ++y)
                for (std::int64_t x = 0; x < kP[0]; ++x) {
                    const auto& c = lat.c[k];
                    in[k * kN + cell_index(x, y, z, kP)] = out[k * kN + cell_index(x - c[0], y - c[1], z - c[2], kP)];
                }
    return in;
}

struct Views {
    std::vector<float> in, out;
};

Views expected(const std::string& cls, int steps, float pre_add, float post_add) {
    const Mocks m(std::vector<std::string>{});
    Rig r(m.reg, core_config(kP, md::WallMode::one_step, {}));
    start(r, make_state(kN), kN);
    std::vector<float> in = r.drv.incoming("f"), out;
    for (int s = 0; s < steps; ++s) {
        if (s > 0)
            for (std::size_t n = 0; n < kN; ++n) in[kN + n] = in[kN + n] + post_add;
        for (std::size_t n = 0; n < kN; ++n) in[kN + n] = in[kN + n] + pre_add;
        r.drv.write_incoming("f", in);
        r.drv.run(1, cls);
        in = r.drv.incoming("f");
        out = r.drv.outgoing("f");
    }
    for (std::size_t n = 0; n < kN; ++n) out[kN + n] = out[kN + n] + post_add;
    return {streamed(out), out};
}

}

TEST_CASE("test rig: after one step of the plain model the incoming view is the outgoing view streamed along the lattice velocities") {
    const Mocks m(std::vector<std::string>{});
    Rig r(m.reg, core_config(kP, md::WallMode::one_step, {}));
    start(r, make_state(kN), kN);
    r.drv.run(1, "lean");
    const std::vector<float> in = r.drv.incoming("f"), out = r.drv.outgoing("f");
    REQUIRE(in.size() == kQ * kN);
    REQUIRE(out.size() == kQ * kN);
    CHECK_MESSAGE(differing(in, streamed(out)) == 0u, differing(in, streamed(out)) << " incoming values differ from the streamed outgoing view: the host mapping of tests/l1/module_passes is wrong");
    CHECK(differing(in, out) > kN);
}

TEST_CASE("primitives from passes over two steps (both parities): pre and post give the incoming and outgoing views of the host expectation") {
    for (const char* cls : {"lean", "writing"}) {
        INFO(cls);
        const Views want = expected(cls, 2, 0.5f, 0.25f);

        const Mocks m({"m51c_pops"});
        Rig r(m.reg, core_config(kP, md::WallMode::one_step, {"m51c.pops"}));
        start(r, make_state(kN), kN);
        r.drv.run(2, cls);
        const std::vector<float> got_in = r.drv.incoming("f");
        const std::vector<float> got_out = r.drv.outgoing("f");
        REQUIRE(got_in.size() == kQ * kN);
        REQUIRE(got_out.size() == kQ * kN);
        CHECK_MESSAGE(differing(got_out, want.out) == 0u, differing(got_out, want.out) << " of " << kQ * kN << " outgoing values differ from the host expectation after two steps");
        CHECK_MESSAGE(differing(got_in, want.in) == 0u, differing(got_in, want.in) << " of " << kQ * kN << " incoming values differ from the host expectation after two steps");

        if (std::string(cls) != "lean") continue;
        CHECK(differing(got_out, expected(cls, 2, 0.0f, 0.25f).out) > kN / 2);
        CHECK(differing(got_out, expected(cls, 2, 0.5f, 0.0f).out) > kN / 2);
        CHECK(differing(got_in, expected(cls, 2, 0.5f, 0.0f).in) > kN / 2);
        CHECK(differing(got_out, expected(cls, 1, 0.5f, 0.25f).out) > kN / 2);
    }
}

TEST_CASE("primitives from passes: two steps on two blocks are bit-equal to one block") {
    const Mocks m({"m51c_pops"});
    const md::ModelConfig cfg = core_config(kGlobal, md::WallMode::one_step, {"m51c.pops"});
    const State st = make_state(kCells);

    Rig one(m.reg, cfg);
    start(one, st, kCells);
    one.drv.run(2, "lean");

    std::unique_ptr<sm::BlockGroup> g = make_group(m.reg, cfg);
    REQUIRE(g->size() == 2);
    upload_state(*g, kCells, md::elem_bytes(g->model(0).registry.celltypes.elem()), st.rho, st.u);
    g->setup();
    g->run(2, "lean");

    CHECK(differing(g->incoming("f"), one.drv.incoming("f")) == 0u);
    CHECK(differing(g->outgoing("f"), one.drv.outgoing("f")) == 0u);
    const Mocks plain(std::vector<std::string>{});
    Rig p(plain.reg, core_config(kGlobal, md::WallMode::one_step, {}));
    start(p, st, kCells);
    p.drv.run(2, "lean");
    CHECK(differing(p.drv.outgoing("f"), one.drv.outgoing("f")) > kCells / 2);
}
